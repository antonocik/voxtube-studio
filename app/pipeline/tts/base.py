"""TTS backend interface shared by the VoxCPM, HTTP and demo engines."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


class TTSError(RuntimeError):
    """Raised when a backend cannot synthesise a clip."""


@dataclass
class TTSRequest:
    text: str
    out_path: Path
    reference_wav: Path | None = None
    voice_description: str | None = None
    language: str | None = None
    seed: int | None = None


class TTSBackend:
    name = "base"
    sample_rate = 48000
    needs_reference = False

    def synthesize(self, request: TTSRequest) -> Path:
        raise NotImplementedError

    def warmup(self) -> None:
        """Optional hook to load weights before the first segment."""

    def close(self) -> None:
        """Release resources (GPU memory, HTTP client...)."""

    def describe(self) -> str:
        return self.name
