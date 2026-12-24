"""Small helpers shared by the pipeline: subprocess/ffmpeg wrappers, audio IO."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Callable, Sequence

import numpy as np


class ToolError(RuntimeError):
    """Raised when an external tool (ffmpeg, yt-dlp) fails."""


LogFn = Callable[[str], None]


def have(binary: str) -> bool:
    return shutil.which(binary) is not None


def run(cmd: Sequence[str], *, timeout: float | None = None, log: LogFn | None = None) -> str:
    """Run a command, returning stdout. Raises ToolError with a trimmed stderr tail."""
    if log:
        log("$ " + " ".join(str(c) for c in cmd))
    try:
        proc = subprocess.run(
            [str(c) for c in cmd],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except FileNotFoundError as exc:
        raise ToolError(f"{cmd[0]} not found on PATH") from exc
    except subprocess.TimeoutExpired as exc:
        raise ToolError(f"{cmd[0]} timed out after {timeout}s") from exc
    if proc.returncode != 0:
        tail = "\n".join((proc.stderr or proc.stdout or "").strip().splitlines()[-12:])
        raise ToolError(f"{cmd[0]} exited with {proc.returncode}:\n{tail}")
    return proc.stdout


def ffprobe_duration(path: Path) -> float:
    out = run(
        [
            "ffprobe", "-v", "error", "-show_entries", "format=duration",
            "-of", "json", str(path),
        ]
    )
    try:
        return float(json.loads(out)["format"]["duration"])
    except (KeyError, ValueError, json.JSONDecodeError):
        return 0.0


def ffprobe_streams(path: Path) -> dict:
    out = run(
        [
            "ffprobe", "-v", "error", "-show_entries",
            "stream=index,codec_type,codec_name,width,height:format=duration,size",
            "-of", "json", str(path),
        ]
    )
    try:
        return json.loads(out)
    except json.JSONDecodeError:
        return {}


def ffmpeg_extract_audio(
    src: Path,
    dst: Path,
    *,
    sample_rate: int = 16000,
    channels: int = 1,
    start: float | None = None,
    duration: float | None = None,
    filters: str | None = None,
    log: LogFn | None = None,
) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd: list[str] = ["ffmpeg", "-hide_banner", "-nostdin", "-y"]
    if start is not None:
        cmd += ["-ss", f"{max(0.0, start):.3f}"]
    if duration is not None:
        cmd += ["-t", f"{max(0.01, duration):.3f}"]
    cmd += ["-i", str(src), "-vn", "-ac", str(channels), "-ar", str(sample_rate)]
    if filters:
        cmd += ["-af", filters]
    cmd += ["-c:a", "pcm_s16le", str(dst)]
    run(cmd, log=log)
    return dst


def atempo_filter(speed: float) -> str:
    """ffmpeg atempo only accepts 0.5-2.0, so chain it for wider ratios."""
    speed = max(0.25, min(4.0, speed))
    parts: list[str] = []
    while speed > 2.0:
        parts.append("atempo=2.0")
        speed /= 2.0
    while speed < 0.5:
        parts.append("atempo=0.5")
        speed /= 0.5
    parts.append(f"atempo={speed:.4f}")
    return ",".join(parts)


def read_audio(path: Path) -> tuple[np.ndarray, int]:
    """Read an audio file as mono float32 plus its sample rate."""
    import soundfile as sf

    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    return data.mean(axis=1), int(sr)


def write_audio(path: Path, samples: np.ndarray, sample_rate: int) -> Path:
    import soundfile as sf

    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.clip(samples, -1.0, 1.0), sample_rate)
    return path


def rms(samples: np.ndarray) -> float:
    if samples.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(samples, dtype=np.float64))))


def safe_slug(text: str, *, fallback: str = "media", limit: int = 60) -> str:
    slug = re.sub(r"[^\w\s.-]", "", text, flags=re.UNICODE).strip()
    slug = re.sub(r"\s+", "-", slug)
    slug = re.sub(r"-{2,}", "-", slug).strip("-._")
    return (slug or fallback)[:limit]


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def format_timestamp(seconds: float, *, sep: str = ",") -> str:
    seconds = max(0.0, seconds)
    hours, rem = divmod(seconds, 3600)
    minutes, secs = divmod(rem, 60)
    whole = int(secs)
    millis = int(round((secs - whole) * 1000))
    if millis == 1000:
        whole += 1
        millis = 0
    return f"{int(hours):02d}:{int(minutes):02d}:{whole:02d}{sep}{millis:03d}"
