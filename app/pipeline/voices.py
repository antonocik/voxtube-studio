"""Pick the reference voice clips used for zero-shot cloning of each segment."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from ..utils import ffmpeg_extract_audio, read_audio, rms
from .ingest import Media
from .segment import Segment

MIN_REF = 3.0
MAX_REF = 8.0
SILENCE_RMS = 0.004


@dataclass
class VoicePlan:
    mode: str
    description: str | None = None
    references: list[Path | None] | None = None
    global_reference: Path | None = None
    user_reference: Path | None = None

    def reference_for(self, segment: Segment) -> Path | None:
        if self.mode == "design":
            return None
        if self.mode == "upload":
            return self.user_reference
        if self.references and segment.index < len(self.references):
            return self.references[segment.index] or self.global_reference
        return self.global_reference


def _extract_window(source: Path, dest: Path, start: float, duration: float, log: Callable[[str], None]) -> Path:
    return ffmpeg_extract_audio(
        source,
        dest,
        sample_rate=16000,
        start=max(0.0, start),
        duration=duration,
        filters="highpass=f=70,loudnorm=I=-18:TP=-2:LRA=11",
        log=log,
    )


def _is_speech(path: Path) -> bool:
    try:
        samples, _ = read_audio(path)
    except Exception:
        return False
    return rms(samples) >= SILENCE_RMS


def prepare_voices(
    segments: list[Segment],
    media: Media,
    workdir: Path,
    *,
    mode: str,
    description: str | None,
    user_reference: Path | None,
    log: Callable[[str], None],
) -> VoicePlan:
    if mode == "design":
        log(f"voice design mode: {description or 'default voice'}")
        return VoicePlan(mode="design", description=description)

    if mode == "upload":
        if not user_reference or not Path(user_reference).exists():
            raise ValueError("voice mode 'upload' needs a reference audio upload")
        log(f"using uploaded reference voice: {Path(user_reference).name}")
        return VoicePlan(mode="upload", user_reference=Path(user_reference))

    voice_dir = workdir / "voices"
    voice_dir.mkdir(parents=True, exist_ok=True)

    # One global fallback reference: the loudest window of the first two minutes.
    best_segment = max(
        (s for s in segments[:60] if s.end - s.start > 0.8),
        key=lambda s: s.end - s.start,
        default=segments[0] if segments else None,
    )
    global_ref: Path | None = None
    if best_segment is not None:
        start = max(0.0, best_segment.start - 0.2)
        length = min(MAX_REF, max(MIN_REF, best_segment.slot + 0.6))
        if media.duration:
            length = min(length, max(0.5, media.duration - start))
        candidate = _extract_window(media.reference, voice_dir / "global.wav", start, length, log)
        if _is_speech(candidate):
            global_ref = candidate
        else:
            log("global reference looked silent; cloning will rely on per-segment clips")

    references: list[Path | None] = []
    for segment in segments:
        start = max(0.0, segment.start - 0.2)
        length = min(MAX_REF, max(MIN_REF, segment.slot + 0.5))
        if media.duration:
            length = min(length, max(0.5, media.duration - start))
        path = _extract_window(media.reference, voice_dir / f"seg_{segment.index:04d}.wav", start, length, log)
        references.append(path if _is_speech(path) else None)

    usable = sum(1 for ref in references if ref)
    log(f"prepared {usable}/{len(segments)} segment reference clips for voice cloning")
    return VoicePlan(mode="clone", references=references, global_reference=global_ref)
