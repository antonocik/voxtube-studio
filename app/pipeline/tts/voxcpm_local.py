"""Local VoxCPM backend — VoxCPM2 zero-shot voice cloning on torch."""

from __future__ import annotations

import inspect
import threading
from pathlib import Path
from typing import Callable

from .base import TTSBackend, TTSError, TTSRequest


class VoxCPMBackend(TTSBackend):
    name = "voxcpm"
    needs_reference = True

    def __init__(self, settings, log: Callable[[str], None] | None = None):
        self.settings = settings
        self.log = log or (lambda msg: None)
        self._model = None
        self._lock = threading.Lock()
        self._sample_rate = 48000
        self._params: set[str] = set()

    # --- model lifecycle -------------------------------------------------
    def _ensure_model(self):
        with self._lock:
            if self._model is not None:
                return self._model
            try:
                import torch
                from voxcpm import VoxCPM
            except Exception as exc:  # pragma: no cover - depends on install
                raise TTSError(
                    "voxcpm is not importable in this environment "
                    f"({exc}). Install it with `uv pip install --torch-backend=cpu voxcpm`."
                ) from exc

            try:
                torch.set_num_threads(max(1, int(self.settings.torch_threads)))
            except Exception:
                pass

            device = self.settings.voxcpm_device or "auto"
            self.log(f"loading VoxCPM model '{self.settings.voxcpm_model}' on {device} (first run downloads ~5 GB)")
            try:
                model = VoxCPM.from_pretrained(
                    self.settings.voxcpm_model,
                    load_denoiser=False,
                    device=None if device == "auto" else device,
                    optimize=False,
                )
            except Exception as exc:  # pragma: no cover - depends on install
                raise TTSError(f"failed to load VoxCPM: {exc}") from exc

            try:
                self._sample_rate = int(model.tts_model.sample_rate)
            except Exception:
                self._sample_rate = 48000
            self._params = set(inspect.signature(model._generate).parameters)
            self._model = model
            self.log(f"VoxCPM ready ({self._sample_rate} Hz output)")
            return model

    def warmup(self) -> None:
        self._ensure_model()

    @property
    def sample_rate(self) -> int:  # type: ignore[override]
        return self._sample_rate

    # --- synthesis -------------------------------------------------------
    def synthesize(self, request: TTSRequest) -> Path:
        model = self._ensure_model()
        text = request.text.strip()
        if not text:
            raise TTSError("empty text")
        if request.voice_description and not request.reference_wav:
            text = f"({request.voice_description.strip()}){text}"

        kwargs: dict = {
            "text": text,
            "cfg_value": float(self.settings.voxcpm_cfg),
            "inference_timesteps": int(self.settings.voxcpm_timesteps),
        }
        if request.reference_wav and "reference_wav_path" in self._params:
            kwargs["reference_wav_path"] = str(request.reference_wav)
        if request.seed is not None and "seed" in self._params:
            kwargs["seed"] = int(request.seed)

        try:
            import soundfile as sf

            wav = model.generate(**kwargs)
            request.out_path.parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(request.out_path), wav, self._sample_rate)
        except Exception as exc:
            raise TTSError(f"VoxCPM synthesis failed: {exc}") from exc
        return request.out_path

    def describe(self) -> str:
        return f"VoxCPM local ({self.settings.voxcpm_model}, {self.settings.voxcpm_device})"

    def close(self) -> None:
        self._model = None
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
