"""Upload storage for source media and reference voices."""

from __future__ import annotations

import json
import re
import uuid
from pathlib import Path

from .config import Settings

MEDIA_EXTS = {".mp4", ".mkv", ".webm", ".mov", ".m4v", ".avi", ".mp3", ".m4a", ".wav", ".opus", ".flac"}
SUBTITLE_EXTS = {".srt", ".vtt"}
AUDIO_EXTS = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".opus"}

MAX_UPLOAD_BYTES = 2 * 1024 * 1024 * 1024  # 2 GB


class UploadError(ValueError):
    pass


def _clean_filename(name: str) -> str:
    name = Path(name or "upload").name
    name = re.sub(r"[^\w.\- ]+", "_", name).strip() or "upload"
    return name[:120]


def save_upload(
    settings: Settings,
    *,
    filename: str,
    data: bytes,
    kind: str = "media",
    content_type: str | None = None,
    group: str | None = None,
) -> dict:
    safe_name = _clean_filename(filename)
    suffix = Path(safe_name).suffix.lower()
    allowed = SUBTITLE_EXTS if kind == "subtitle" else AUDIO_EXTS if kind == "reference" else MEDIA_EXTS
    if suffix not in allowed:
        raise UploadError(f"unsupported file type for {kind}: {suffix or 'unknown'}")
    if not data:
        raise UploadError("empty upload")
    if len(data) > MAX_UPLOAD_BYTES:
        raise UploadError("upload exceeds the 2 GB limit")

    upload_id = group if group and (settings.uploads_dir / group).is_dir() else uuid.uuid4().hex[:12]
    directory = settings.uploads_dir / upload_id
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / safe_name
    path.write_bytes(data)
    meta = {
        "id": upload_id,
        "filename": safe_name,
        "kind": kind,
        "size": len(data),
        "content_type": content_type,
    }
    (directory / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return meta


def get_upload(settings: Settings, upload_id: str) -> dict | None:
    directory = settings.uploads_dir / upload_id
    meta_path = directory / "meta.json"
    if not meta_path.exists():
        return None
    try:
        return json.loads(meta_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def upload_file(settings: Settings, upload_id: str, kind: str | None = None) -> Path | None:
    directory = settings.uploads_dir / upload_id
    if not directory.is_dir():
        return None
    allowed = SUBTITLE_EXTS if kind == "subtitle" else AUDIO_EXTS if kind == "reference" else None
    for path in sorted(directory.iterdir()):
        if path.name == "meta.json" or not path.is_file():
            continue
        if allowed is None or path.suffix.lower() in allowed:
            return path
    return None
