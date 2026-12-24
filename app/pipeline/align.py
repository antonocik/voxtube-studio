"""Time-fit synthesised clips into their slots and lay them on the original timeline."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from ..utils import atempo_filter, ffmpeg_extract_audio, ffprobe_duration, read_audio, run
from .segment import Segment

FADE = 0.02
GAP = 0.06


@dataclass
class FittedClip:
    path: Path
    duration: float
    speed: float = 1.0


def fit_clip(
    clip: Path,
    dest: Path,
    *,
    target: float,
    sample_rate: int = 48000,
    max_speed: float = 1.35,
    min_speed: float = 0.82,
    log: Callable[[str], None] | None = None,
) -> FittedClip:
    base = ffmpeg_extract_audio(clip, dest.with_name(dest.stem + "_48k.wav"), sample_rate=sample_rate, log=log)
    duration = ffprobe_duration(base)
    if duration <= 0:
        return FittedClip(base, 0.0, 1.0)

    ratio = duration / max(target, 0.05)
    speed = 1.0
    if ratio > 1.02:
        speed = min(ratio, max_speed)
    elif ratio < 0.85:
        speed = max(ratio, min_speed)

    if abs(speed - 1.0) > 0.01:
        dest.parent.mkdir(parents=True, exist_ok=True)
        run(
            [
                "ffmpeg", "-hide_banner", "-nostdin", "-y", "-i", str(base),
                "-af", atempo_filter(speed), "-ar", str(sample_rate), "-ac", "1",
                "-c:a", "pcm_s16le", str(dest),
            ]
        )
        return FittedClip(dest, ffprobe_duration(dest), round(speed, 3))
    return FittedClip(base, duration, 1.0)


def _fade(samples: np.ndarray, sample_rate: int) -> np.ndarray:
    n = min(len(samples) // 2, max(1, int(FADE * sample_rate)))
    if n <= 1:
        return samples
    ramp = np.linspace(0.0, 1.0, n, dtype=np.float32)
    samples = samples.copy()
    samples[:n] *= ramp
    samples[-n:] *= ramp[::-1]
    return samples


def build_track(
    segments: list[Segment],
    clips: list[FittedClip],
    *,
    total_duration: float,
    sample_rate: int = 48000,
) -> np.ndarray:
    last_end = max((s.end for s in segments), default=0.0)
    total = int(max(total_duration, last_end) * sample_rate) + int(0.5 * sample_rate)
    track = np.zeros(total, dtype=np.float32)

    for i, (segment, clip) in enumerate(zip(segments, clips)):
        if clip is None or clip.duration <= 0:
            continue
        samples, rate = read_audio(clip.path)
        if rate != sample_rate:
            continue
        start = int(segment.start * sample_rate)
        if start >= total:
            continue
        next_start = segments[i + 1].start if i + 1 < len(segments) else total_duration
        limit = int(max(0.15, next_start - segment.start - GAP) * sample_rate)
        if len(samples) > limit:
            samples = samples[:limit]
        samples = _fade(samples, sample_rate)
        end = min(total, start + len(samples))
        track[start:end] += samples[: end - start]

    peak = float(np.max(np.abs(track))) if track.size else 0.0
    if peak > 0.99:
        track *= 0.99 / peak
    return track


def mix_background(dub: np.ndarray, background: np.ndarray, gain: float) -> np.ndarray:
    length = max(len(dub), len(background))
    out = np.zeros(length, dtype=np.float32)
    out[: len(dub)] += dub
    out[: len(background)] += background * float(gain)
    peak = float(np.max(np.abs(out))) if out.size else 0.0
    if peak > 0.99:
        out *= 0.99 / peak
    return out
