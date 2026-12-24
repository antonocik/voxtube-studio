"""Offline placeholder voice: keeps the whole pipeline runnable without model weights.

The audio is a formant-ish buzz whose length follows the text, so timing, mixing
and muxing can be verified on any machine. It is clearly labelled as a demo.
"""

from __future__ import annotations

import re
import zlib
from pathlib import Path

import numpy as np

from ...utils import write_audio
from .base import TTSBackend, TTSError, TTSRequest

FORMANTS = ((520.0, 90.0), (1480.0, 120.0), (2480.0, 160.0))


def _syllable(sr: int, f0: float, duration: float, brightness: float) -> np.ndarray:
    n = max(1, int(duration * sr))
    t = np.arange(n) / sr
    contour = f0 * (1.0 - 0.18 * t / max(duration, 1e-6))
    phase = 2 * np.pi * np.cumsum(contour) / sr
    signal = np.zeros(n)
    for harmonic in range(1, 26):
        freq = harmonic * f0
        gain = 0.02
        for center, bandwidth in FORMANTS:
            gain += brightness * np.exp(-0.5 * ((freq - center) / bandwidth) ** 2)
        signal += gain * np.sin(harmonic * phase)
    attack = int(0.02 * sr)
    release = int(0.04 * sr)
    envelope = np.ones(n)
    if attack:
        envelope[:attack] = np.linspace(0, 1, attack)
    if release:
        envelope[-release:] = np.linspace(1, 0, release)
    return (signal * envelope).astype(np.float32)


def synthesize_placeholder(text: str, sr: int = 48000) -> np.ndarray:
    words = re.findall(r"[\w']+|[.,!?;:]", text)
    if not words:
        raise TTSError("nothing to synthesise")
    chunks: list[np.ndarray] = []
    for word in words:
        if not word[0].isalnum():
            chunks.append(np.zeros(int(0.12 * sr), dtype=np.float32))
            continue
        seed = zlib.crc32(word.encode("utf-8"))
        syllables = max(1, min(4, round(len(word) / 3)))
        for index in range(syllables):
            local = zlib.crc32(f"{word}{index}".encode("utf-8"))
            f0 = 105.0 + (local % 11) * 6.0
            duration = 0.11 + 0.02 * (local % 5)
            brightness = 0.6 + (local % 7) / 10.0
            chunks.append(_syllable(sr, f0, duration, brightness))
        chunks.append(np.zeros(int((0.02 + (seed % 5) * 0.012) * sr), dtype=np.float32))
    audio = np.concatenate(chunks) if chunks else np.zeros(int(0.4 * sr), dtype=np.float32)
    peak = float(np.max(np.abs(audio))) or 1.0
    return (audio / peak * 0.55).astype(np.float32)


class DemoBackend(TTSBackend):
    name = "demo"
    sample_rate = 48000

    def __init__(self, settings=None, log=None):
        self.settings = settings
        self.log = log or (lambda msg: None)

    def synthesize(self, request: TTSRequest) -> Path:
        audio = synthesize_placeholder(request.text, self.sample_rate)
        return write_audio(request.out_path, audio, self.sample_rate)

    def describe(self) -> str:
        return "demo placeholder voice (no model)"
