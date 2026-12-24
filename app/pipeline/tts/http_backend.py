"""OpenAI-compatible speech endpoint (vLLM-Omni, Nano-vLLM-VoxCPM, hosted APIs)."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import httpx

from .base import TTSBackend, TTSError, TTSRequest


class OpenAISpeechBackend(TTSBackend):
    name = "http"

    def __init__(self, settings, log: Callable[[str], None] | None = None):
        if not settings.tts_http_base:
            raise TTSError("VOXTUBE_TTS_HTTP_BASE is not configured")
        self.base = settings.tts_http_base.rstrip("/")
        self.model = settings.tts_http_model
        self.api_key = settings.tts_http_key
        self.log = log or (lambda msg: None)
        self._warned_reference = False
        self.sample_rate = 24000

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def synthesize(self, request: TTSRequest) -> Path:
        text = request.text.strip()
        if not text:
            raise TTSError("empty text")
        if request.voice_description and not request.reference_wav:
            text = f"({request.voice_description.strip()}){text}"
        if request.reference_wav and not self._warned_reference:
            self._warned_reference = True
            self.log(
                "the HTTP TTS server does not receive reference audio; "
                "use the local VoxCPM backend for speaker cloning"
            )
        payload = {
            "model": self.model,
            "input": text,
            "voice": "default",
            "response_format": "wav",
        }
        try:
            with httpx.Client(timeout=600.0) as client:
                response = client.post(f"{self.base}/audio/speech", json=payload, headers=self._headers())
                response.raise_for_status()
                request.out_path.parent.mkdir(parents=True, exist_ok=True)
                request.out_path.write_bytes(response.content)
        except Exception as exc:
            raise TTSError(f"HTTP TTS failed: {exc}") from exc
        return request.out_path

    def describe(self) -> str:
        return f"OpenAI-compatible TTS ({self.base})"
