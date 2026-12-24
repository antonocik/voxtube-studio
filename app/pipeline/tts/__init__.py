"""Backend registry: pick the best available VoxCPM engine for this machine."""

from __future__ import annotations

import importlib.util
from typing import Callable

from .base import TTSBackend, TTSError, TTSRequest
from .demo import DemoBackend
from .http_backend import OpenAISpeechBackend
from .voxcpm_local import VoxCPMBackend

__all__ = [
    "TTSBackend",
    "TTSError",
    "TTSRequest",
    "VoxCPMBackend",
    "OpenAISpeechBackend",
    "DemoBackend",
    "available_backends",
    "resolve_backend_name",
    "build_backend",
]


def voxcpm_installed() -> bool:
    try:
        return importlib.util.find_spec("voxcpm") is not None
    except (ImportError, ValueError):
        return False


def available_backends(settings) -> list[str]:
    backends = ["demo"]
    if voxcpm_installed():
        backends.insert(0, "voxcpm")
    if settings.tts_http_base:
        backends.insert(0, "http")
    return backends


def resolve_backend_name(settings) -> str:
    requested = (settings.tts_backend or "auto").lower()
    if requested in {"voxcpm", "http", "demo"}:
        return requested
    if voxcpm_installed():
        return "voxcpm"
    if settings.tts_http_base:
        return "http"
    return "demo"


def build_backend(settings, log: Callable[[str], None] | None = None, name: str | None = None) -> TTSBackend:
    name = (name or resolve_backend_name(settings)).lower()
    if name == "voxcpm":
        return VoxCPMBackend(settings, log=log)
    if name == "http":
        return OpenAISpeechBackend(settings, log=log)
    if name == "demo":
        return DemoBackend(settings, log=log)
    raise TTSError(f"unknown TTS backend '{name}'")
