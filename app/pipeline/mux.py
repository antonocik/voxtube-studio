"""Mux the dubbed audio and bilingual subtitles back into playable media files."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

from ..utils import ToolError, ffprobe_streams, run
from .ingest import Media

LOUDNESS = "loudnorm=I=-16:TP=-1.5:LRA=11"
COPYABLE = {"h264", "hevc", "av1"}


def _video_info(path: Path) -> tuple[str | None, int]:
    try:
        streams = ffprobe_streams(path)
    except ToolError:
        return None, 0
    for stream in streams.get("streams", []):
        if stream.get("codec_type") == "video":
            return stream.get("codec_name"), int(stream.get("height") or 0)
    return None, 0


def _video_args(source: Path, settings, *, allow_filter: bool = True) -> tuple[list[str], str | None]:
    """Copy the video when browsers can play it, otherwise transcode (height capped)."""
    codec, height = _video_info(source)
    if codec in COPYABLE and source.suffix.lower() == ".mp4":
        return ["-c:v", "copy"], None
    args = [
        "-c:v", "libx264",
        "-preset", settings.video_preset,
        "-crf", str(settings.video_crf),
        "-pix_fmt", "yuv420p",
    ]
    needs_scale = bool(height) and height > settings.video_max_height
    scale = f"scale=-2:{settings.video_max_height}"
    if needs_scale and allow_filter:
        return args + ["-vf", scale], None
    return args, (scale if needs_scale else None)


def _artifact(path: Path, label: str, kind: str) -> dict:
    mime = {
        "video": "video/mp4",
        "audio": "audio/mp4",
        "subtitle": "text/plain; charset=utf-8",
        "data": "application/json",
    }.get(kind, "application/octet-stream")
    return {
        "name": path.name,
        "label": label,
        "kind": kind,
        "mime": mime,
        "size": path.stat().st_size if path.exists() else 0,
    }


def build_outputs(
    *,
    output_dir: Path,
    media: Media,
    dub_wav: Path,
    bilingual_srt: Path | None,
    target_lang: str,
    source_lang: str,
    settings,
    mix_gain: float = 0.0,
    log: Callable[[str], None] = lambda msg: None,
) -> list[dict]:
    output_dir.mkdir(parents=True, exist_ok=True)
    artifacts: list[dict] = []
    src_lang_tag = "und" if source_lang in ("auto", None) else source_lang

    if media.video and media.video.exists():
        dubbed = output_dir / "dubbed.mp4"
        video_args, _ = _video_args(media.video, settings)
        cmd = ["ffmpeg", "-hide_banner", "-nostdin", "-y", "-i", str(media.video), "-i", str(dub_wav)]
        maps = ["-map", "0:v:0", "-map", "1:a:0", "-map", "0:a:0?"]
        if bilingual_srt and bilingual_srt.exists():
            cmd += ["-i", str(bilingual_srt)]
            maps += ["-map", "2:s:0"]
        cmd += maps + video_args
        cmd += [
            "-filter:a:0", LOUDNESS,
            "-c:a:0", "aac", "-b:a:0", "192k", "-ar:a:0", "48000",
            "-c:a:1", "aac", "-b:a:1", "128k",
            "-metadata:s:a:0", f"language={target_lang}",
            "-metadata:s:a:0", "title=Dub (VoxCPM)",
            "-metadata:s:a:1", f"language={src_lang_tag}",
            "-metadata:s:a:1", "title=Original",
            "-disposition:a:0", "default",
            "-disposition:a:1", "0",
        ]
        if bilingual_srt and bilingual_srt.exists():
            cmd += [
                "-c:s", "mov_text",
                "-metadata:s:s:0", f"language={target_lang}",
                "-metadata:s:s:0", "title=Bilingual subtitles",
                "-disposition:s:0", "default",
            ]
        cmd += ["-movflags", "+faststart", str(dubbed)]
        run(cmd, log=log)
        artifacts.append(_artifact(dubbed, "Video dubbed (MP4, dub + original audio tracks)", "video"))

        original = output_dir / "original.mp4"
        try:
            original_args, _ = _video_args(media.video, settings)
            run(
                ["ffmpeg", "-hide_banner", "-nostdin", "-y", "-i", str(media.video)]
                + original_args
                + ["-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", str(original)],
                log=log,
            )
            artifacts.append(_artifact(original, "Original video (for A/B comparison)", "video"))
        except ToolError as exc:
            log(f"could not build original.mp4: {exc}")

        if mix_gain > 0:
            bilingual = output_dir / "dubbed-bilingual.mp4"
            video_args, scale = _video_args(media.video, settings, allow_filter=False)
            graph = (
                f"[0:a]volume={mix_gain:.2f},aformat=sample_rates=48000:channel_layouts=stereo[bg];"
                f"[1:a]aformat=sample_rates=48000:channel_layouts=stereo[dub];"
                f"[dub][bg]amix=inputs=2:duration=first:normalize=0[aout]"
            )
            video_map = ["-map", "0:v:0"]
            if scale:
                graph = f"[0:v]{scale}[vout];" + graph
                video_map = ["-map", "[vout]"]
            try:
                run(
                    ["ffmpeg", "-hide_banner", "-nostdin", "-y", "-i", str(media.video), "-i", str(dub_wav)]
                    + video_args
                    + ["-filter_complex", graph]
                    + video_map
                    + ["-map", "[aout]", "-c:a", "aac", "-b:a", "192k",
                       "-movflags", "+faststart", str(bilingual)],
                    log=log,
                )
                artifacts.append(
                    _artifact(bilingual, "Video bilingual mix (dub + original bed)", "video")
                )
            except ToolError as exc:
                log(f"could not build the bilingual mix: {exc}")
    else:
        audio_out = output_dir / "dubbed.m4a"
        run(
            ["ffmpeg", "-hide_banner", "-nostdin", "-y", "-i", str(dub_wav),
             "-af", LOUDNESS, "-c:a", "aac", "-b:a", "192k", "-ar", "48000", str(audio_out)],
            log=log,
        )
        artifacts.append(_artifact(audio_out, "Dubbed audio (M4A)", "audio"))

    wav_out = output_dir / "dubbed.wav"
    if wav_out.exists():
        wav_out.unlink()
    run(
        ["ffmpeg", "-hide_banner", "-nostdin", "-y", "-i", str(dub_wav),
         "-af", LOUDNESS, "-ar", "48000", "-c:a", "pcm_s16le", str(wav_out)],
        log=log,
    )
    artifacts.append(_artifact(wav_out, "Dubbed audio (WAV 48 kHz)", "audio"))
    return artifacts
