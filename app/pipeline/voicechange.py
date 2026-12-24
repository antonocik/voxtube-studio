"""Voice changer: re-pitch and re-tone an existing track without re-synthesising it."""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from ..utils import ToolError, run

# preset -> (pitch semitones, bass dB, treble dB)
PRESETS: dict[str, dict[str, float]] = {
    "neutral": {"pitch": 0.0, "bass": 0.0, "treble": 0.0},
    "deep": {"pitch": -3.0, "bass": 2.5, "treble": -1.0},
    "female": {"pitch": 4.0, "bass": -1.5, "treble": 1.5},
    "child": {"pitch": 7.0, "bass": -1.0, "treble": 2.0},
    "warm": {"pitch": -1.0, "bass": 3.0, "treble": -1.5},
    "bright": {"pitch": 0.0, "bass": -1.0, "treble": 3.0},
}

_rubberband: bool | None = None


def rubberband_available() -> bool:
    """True when ffmpeg was built with the formant-preserving rubberband filter."""
    global _rubberband
    if _rubberband is None:
        try:
            listing = run(["ffmpeg", "-hide_banner", "-filters"])
            _rubberband = " rubberband " in listing
        except ToolError:
            _rubberband = False
    return _rubberband


def dub_track(job_dir: Path) -> Path | None:
    """The audible dub of a job; a re-voiced render wins over the raw synthesis."""
    for name in ("dub-voiced.wav", "dub.wav"):
        candidate = job_dir / "dub" / name
        if candidate.exists():
            return candidate
    return None


@dataclass(frozen=True)
class VoiceChange:
    preset: str = "neutral"
    pitch_semitones: float = 0.0
    bass_db: float = 0.0
    treble_db: float = 0.0
    formant_preserved: bool = True

    @classmethod
    def from_options(cls, options) -> "VoiceChange | None":
        if options is None:
            return None
        base = PRESETS.get(getattr(options, "preset", "neutral"), PRESETS["neutral"])
        return cls(
            preset=getattr(options, "preset", "neutral"),
            pitch_semitones=base["pitch"] if options.pitch_semitones is None else options.pitch_semitones,
            bass_db=base["bass"] if options.bass_db is None else options.bass_db,
            treble_db=base["treble"] if options.treble_db is None else options.treble_db,
            formant_preserved=getattr(options, "formant_preserved", True),
        )

    @property
    def is_identity(self) -> bool:
        return (
            abs(self.pitch_semitones) < 0.05
            and abs(self.bass_db) < 0.1
            and abs(self.treble_db) < 0.1
        )

    def describe(self) -> str:
        return (
            f"preset {self.preset}, pitch {self.pitch_semitones:+.1f} st, "
            f"bass {self.bass_db:+.1f} dB, treble {self.treble_db:+.1f} dB"
        )


def build_filter(change: VoiceChange, sample_rate: int) -> str | None:
    parts: list[str] = []
    ratio = 2 ** (change.pitch_semitones / 12)
    if abs(ratio - 1.0) > 0.002:
        if rubberband_available():
            formant = "preserved" if change.formant_preserved else "shifted"
            parts.append(f"rubberband=pitch={ratio:.5f}:formant={formant}:pitchq=quality")
        else:
            # keeps the duration while shifting pitch (and formants with it)
            parts.append(
                f"asetrate={int(round(sample_rate * ratio))},"
                f"aresample={sample_rate},atempo={1 / ratio:.6f}"
            )
    if abs(change.bass_db) >= 0.1:
        parts.append(f"bass=g={change.bass_db:.1f}:f=140")
    if abs(change.treble_db) >= 0.1:
        parts.append(f"treble=g={change.treble_db:.1f}:f=3200")
    if not parts:
        return None
    parts.append(f"aresample={sample_rate}")
    return ",".join(parts)


def apply_voice_change(
    src: Path,
    dst: Path,
    change: VoiceChange,
    *,
    sample_rate: int,
    log: Callable[[str], None] = lambda message: None,
    channels: int | None = None,
) -> Path:
    """Write ``src`` re-voiced into ``dst``; copies the file when the change is a no-op."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    spec = build_filter(change, sample_rate)
    if spec is None:
        if src.resolve() != dst.resolve():
            shutil.copy2(src, dst)
        return dst
    log(f"voice changer: {change.describe()}")
    cmd = ["ffmpeg", "-hide_banner", "-nostdin", "-y", "-i", str(src), "-af", spec, "-ar", str(sample_rate)]
    if channels:
        cmd += ["-ac", str(channels)]
    cmd += ["-c:a", "pcm_s16le", str(dst)]
    run(cmd, log=log)
    return dst
