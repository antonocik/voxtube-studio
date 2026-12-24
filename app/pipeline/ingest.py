"""Fetch the source media: YouTube/direct URL via yt-dlp, or an uploaded/local file."""

from __future__ import annotations

import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from ..utils import ToolError, ffmpeg_extract_audio, ffprobe_duration, have, safe_slug

MEDIA_EXTS = {".mp4", ".mkv", ".webm", ".mov", ".m4v", ".avi", ".mp3", ".m4a", ".wav", ".opus", ".flac"}
SUB_EXTS = {".srt", ".vtt"}
VIDEO_EXTS = {".mp4", ".mkv", ".webm", ".mov", ".m4v", ".avi"}


@dataclass
class Media:
    audio: Path
    reference: Path
    duration: float
    title: str
    video: Path | None = None
    uploader: str | None = None
    webpage_url: str | None = None
    thumbnail: Path | None = None
    subtitles: dict[str, Path] = field(default_factory=dict)  # "en" manual, "en.auto" automatic
    sidecar_subtitle: Path | None = None

    @property
    def has_video(self) -> bool:
        return self.video is not None


def _pick_media_file(directory: Path) -> Path | None:
    candidates = [
        p for p in directory.iterdir()
        if p.is_file() and p.suffix.lower() in MEDIA_EXTS and not p.name.startswith(".")
    ]
    if not candidates:
        return None
    videos = [p for p in candidates if p.suffix.lower() in VIDEO_EXTS]
    pool = videos or candidates
    return max(pool, key=lambda p: p.stat().st_size)


def _collect_subtitles(directory: Path, info: dict[str, Any] | None) -> dict[str, Path]:
    manual = set((info or {}).get("subtitles") or {})
    auto = set((info or {}).get("automatic_captions") or {})
    found: dict[str, Path] = {}
    for path in sorted(directory.iterdir()):
        if path.suffix.lower() not in SUB_EXTS:
            continue
        parts = path.name.split(".")
        if len(parts) < 3:
            continue
        lang = parts[-2]
        kind = "auto" if lang in auto and lang not in manual else "manual"
        key = f"{lang}.auto" if kind == "auto" else lang
        existing = found.get(key)
        if existing is None or (existing.suffix.lower() == ".vtt" and path.suffix.lower() == ".srt"):
            found[key] = path
    return found


def _download_thumbnail(url: str, dest: Path, log: Callable[[str], None]) -> Path | None:
    try:
        import httpx

        response = httpx.get(url, timeout=15.0, follow_redirects=True)
        if response.status_code == 200 and response.content:
            dest.write_bytes(response.content)
            return dest
    except Exception as exc:  # thumbnails are cosmetic
        log(f"thumbnail download skipped: {exc}")
    return None


def _base_opts(settings) -> dict[str, Any]:
    opts: dict[str, Any] = {
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
        "consoletitle": False,
        "retries": 3,
        "fragment_retries": 3,
    }
    if settings.ytdlp_cookies:
        opts["cookiefile"] = settings.ytdlp_cookies
    if settings.ytdlp_proxy:
        opts["proxy"] = settings.ytdlp_proxy
    if settings.ytdlp_player_client:
        opts["extractor_args"] = {"youtube": {"player_client": [settings.ytdlp_player_client]}}
    if settings.ytdlp_remote_components:
        opts["remote_components"] = [
            part.strip() for part in settings.ytdlp_remote_components.split(",") if part.strip()
        ]
    return opts


def _ytdlp_download(
    url: str,
    workdir: Path,
    *,
    settings,
    log: Callable[[str], None],
    on_progress: Callable[[float], None] | None = None,
) -> tuple[Path, dict[str, Any]]:
    import yt_dlp

    src_dir = workdir / "source"
    src_dir.mkdir(parents=True, exist_ok=True)

    class _Logger:
        def debug(self, msg: str) -> None:
            pass

        def info(self, msg: str) -> None:
            pass

        def warning(self, msg: str) -> None:
            log(f"yt-dlp: {msg}", )

        def error(self, msg: str) -> None:
            log(f"yt-dlp error: {msg}")

    def _hook(status: dict[str, Any]) -> None:
        if status.get("status") == "downloading" and on_progress:
            total = status.get("total_bytes") or status.get("total_bytes_estimate") or 0
            done = status.get("downloaded_bytes") or 0
            if total:
                on_progress(min(1.0, done / total))

    opts = _base_opts(settings)
    opts.update(
        {
            "outtmpl": {"default": str(src_dir / "%(title).80B-%(id)s.%(ext)s")},
            "format": (
                "bestvideo[height<=1080][ext=mp4]+bestaudio[ext=m4a]"
                "/bestvideo[height<=1080]+bestaudio/best[ext=mp4]/best"
            ),
            "merge_output_format": "mp4",
            "writethumbnail": False,
            "logger": _Logger(),
            "progress_hooks": [_hook],
            "ignoreerrors": False,
        }
    )
    if settings.max_duration:
        opts["match_filter"] = yt_dlp.utils.match_filter_func(f"duration < {int(settings.max_duration)}")

    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=True)
        if info is None:
            raise ToolError("yt-dlp returned no metadata (video unavailable or age/region restricted)")
        info = ydl.sanitize_info(info)

    downloaded: Path | None = None
    for item in info.get("requested_downloads") or []:
        candidate = item.get("filepath")
        if candidate and Path(candidate).exists():
            downloaded = Path(candidate)
            break
    if downloaded is None:
        downloaded = _pick_media_file(src_dir)
    if downloaded is None:
        raise ToolError("download finished but no media file was produced")
    return downloaded, info


def _choose_subtitle_langs(info: dict[str, Any], source_lang: str) -> list[str]:
    manual = list((info.get("subtitles") or {}).keys())
    auto = list((info.get("automatic_captions") or {}).keys())
    ordered: list[str] = []

    def add(lang: str) -> None:
        if lang and lang not in ordered:
            ordered.append(lang)

    if source_lang and source_lang != "auto":
        add(source_lang)
        add(f"{source_lang}.*")
    for lang in ("en", "id"):
        add(lang)
    if manual:
        add(manual[0])
    elif auto:
        add(auto[0])
    return ordered[:3]


def _ytdlp_subtitles(
    url: str,
    src_dir: Path,
    *,
    langs: list[str],
    settings,
    log: Callable[[str], None],
) -> None:
    """Captions are a nice-to-have: never fail the job when YouTube throttles them."""
    if not langs:
        return
    import yt_dlp

    opts = _base_opts(settings)
    opts.update(
        {
            "outtmpl": {"default": str(src_dir / "%(title).80B-%(id)s.%(ext)s")},
            "skip_download": True,
            "writesubtitles": True,
            "writeautomaticsub": True,
            "subtitleslangs": langs,
            "subtitlesformat": "srt/vtt/best",
            "sleep_interval_subtitles": 1,
            "ignoreerrors": True,
        }
    )
    log(f"fetching captions ({', '.join(langs)})")
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            ydl.extract_info(url, download=True)
    except Exception as exc:
        log(f"captions unavailable, continuing without them: {exc}", level="warning")


def ingest(
    workdir: Path,
    *,
    source: str,
    source_lang: str,
    settings,
    uploads_dir: Path,
    log: Callable[[str], None],
    on_progress: Callable[[float], None] | None = None,
) -> Media:
    src_dir = workdir / "source"
    src_dir.mkdir(parents=True, exist_ok=True)
    info: dict[str, Any] = {}
    sidecar: Path | None = None
    media_path: Path | None = None

    upload_dir = uploads_dir / source
    if upload_dir.is_dir():
        for path in sorted(upload_dir.iterdir()):
            if path.suffix.lower() in SUB_EXTS:
                sidecar = path
            elif path.suffix.lower() in MEDIA_EXTS and media_path is None:
                media_path = path
        if media_path is None:
            raise ToolError(f"upload {source} contains no media file")
        log(f"using uploaded media: {media_path.name}")
    elif Path(source).expanduser().exists():
        media_path = Path(source).expanduser().resolve()
        log(f"using local media: {media_path}")
        for sibling in media_path.parent.glob(f"{media_path.stem}*"):
            if sibling.suffix.lower() in SUB_EXTS and sidecar is None:
                sidecar = sibling
                log(f"using sidecar subtitles: {sidecar.name}")
    else:
        if not have("ffmpeg"):
            raise ToolError("ffmpeg is required to process media")
        log(f"downloading {source} with yt-dlp")
        media_path, info = _ytdlp_download(
            source, workdir, settings=settings, log=log, on_progress=on_progress
        )
        log(f"downloaded: {media_path.name}")
        _ytdlp_subtitles(
            source,
            src_dir,
            langs=_choose_subtitle_langs(info, source_lang),
            settings=settings,
            log=log,
        )

    is_video = media_path.suffix.lower() in VIDEO_EXTS
    duration = ffprobe_duration(media_path)
    max_duration = settings.max_duration
    if max_duration and duration > max_duration:
        raise ToolError(
            f"media is {duration/60:.1f} min long, above the {max_duration/60:.0f} min limit "
            "(raise VOXTUBE_MAX_DURATION to allow it)"
        )

    audio = ffmpeg_extract_audio(media_path, workdir / "audio" / "asr16k.wav", sample_rate=16000, log=log)
    reference = ffmpeg_extract_audio(
        media_path,
        workdir / "audio" / "reference24k.wav",
        sample_rate=24000,
        filters="highpass=f=70,dynaudnorm=f=200:g=15",
        log=log,
    )

    subtitles = _collect_subtitles(src_dir, info) if info else {}
    if not subtitles:
        subtitles = _collect_subtitles(media_path.parent, info) if not info else subtitles

    thumbnail_url = info.get("thumbnail")
    thumbnail = None
    if thumbnail_url:
        thumbnail = _download_thumbnail(thumbnail_url, workdir / "thumbnail.jpg", log)

    title = info.get("title") or safe_slug(media_path.stem, fallback="media")
    return Media(
        audio=audio,
        reference=reference,
        duration=duration,
        title=title,
        video=media_path if is_video else None,
        uploader=info.get("uploader") or info.get("channel"),
        webpage_url=info.get("webpage_url") or (source if source.startswith("http") else None),
        thumbnail=thumbnail,
        subtitles=subtitles,
        sidecar_subtitle=sidecar,
    )
