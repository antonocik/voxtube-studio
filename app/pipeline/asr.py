"""Transcript acquisition: sidecar subtitles, YouTube captions, or faster-whisper."""

from __future__ import annotations

import importlib.util

import numpy as np
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .ingest import Media
from .subtitles import Cue, parse_subtitles

LANG_ALIASES = {
    "en-us": "en", "en-gb": "en", "pt-br": "pt", "zh-hans": "zh", "zh-hant": "zh",
    "zh-cn": "zh", "zh-tw": "zh", "es-419": "es", "es-es": "es", "fr-fr": "fr",
    "de-de": "de", "id-id": "id", "ms-my": "ms", "ja-jp": "ja", "ko-kr": "ko",
}


@dataclass
class Transcript:
    cues: list[Cue]
    language: str | None
    source: str


def normalize_lang(code: str | None) -> str | None:
    if not code:
        return None
    code = code.strip().lower().replace("_", "-")
    if code in LANG_ALIASES:
        return LANG_ALIASES[code]
    return code.split("-")[0]


def whisper_available() -> bool:
    return importlib.util.find_spec("faster_whisper") is not None


def _pick_youtube_subtitles(media: Media, source_lang: str) -> tuple[str, Path] | None:
    if not media.subtitles:
        return None
    preferred = [] if source_lang == "auto" else [source_lang, f"{source_lang}.auto"]
    preferred += ["en", "en.auto", "id", "id.auto"]
    for key in preferred:
        if key in media.subtitles:
            return key, media.subtitles[key]
    manual = [k for k in media.subtitles if not k.endswith(".auto")]
    if manual:
        key = manual[0]
        return key, media.subtitles[key]
    key = next(iter(media.subtitles))
    return key, media.subtitles[key]


def _transcribe_with_whisper(media: Media, source_lang: str, settings, log: Callable[[str], None]) -> Transcript:
    from faster_whisper import WhisperModel

    cache = _transcribe_with_whisper.__dict__.setdefault("_models", {})
    key = (settings.whisper_model, settings.whisper_device)
    if key not in cache:
        device = settings.whisper_device
        if device == "auto":
            try:
                import torch

                device = "cuda" if torch.cuda.is_available() else "cpu"
            except Exception:
                device = "cpu"
        log(f"loading faster-whisper '{settings.whisper_model}' on {device}")
        cache[key] = WhisperModel(
            settings.whisper_model,
            device=device,
            compute_type="int8" if device == "cpu" else "float16",
        )
    model = cache[key]

    language = None if source_lang == "auto" else source_lang
    # Decode ourselves: faster-whisper's PyAV path breaks with some av releases.
    audio_input: str | np.ndarray = str(media.audio)
    try:
        import soundfile as sf

        samples, rate = sf.read(str(media.audio), dtype="float32", always_2d=False)
        if rate == 16000:
            audio_input = samples
    except Exception as exc:
        log(f"could not preload audio, letting faster-whisper decode it: {exc}")

    segments, info = model.transcribe(audio_input, language=language, vad_filter=True, beam_size=5)
    cues: list[Cue] = []
    for segment in segments:
        text = (segment.text or "").strip()
        if text:
            cues.append(Cue(start=float(segment.start), end=float(segment.end), text=text))
    detected = normalize_lang(getattr(info, "language", None)) or language
    return Transcript(cues=cues, language=detected, source="whisper")


def get_transcript(
    media: Media,
    *,
    source_lang: str,
    settings,
    log: Callable[[str], None],
) -> Transcript:
    mode = settings.asr

    if mode in {"auto", "sidecar"} and media.sidecar_subtitle:
        cues = parse_subtitles(media.sidecar_subtitle.read_text(encoding="utf-8", errors="ignore"))
        if cues:
            log(f"using sidecar subtitles: {media.sidecar_subtitle.name} ({len(cues)} cues)")
            return Transcript(cues=cues, language=None if source_lang == "auto" else source_lang, source="sidecar")
        log("sidecar subtitles were empty, continuing")

    if mode in {"auto", "youtube"}:
        picked = _pick_youtube_subtitles(media, source_lang)
        if picked:
            key, path = picked
            cues = parse_subtitles(path.read_text(encoding="utf-8", errors="ignore"))
            if cues:
                lang = normalize_lang(key.replace(".auto", ""))
                kind = "auto-captions" if key.endswith(".auto") else "captions"
                log(f"using YouTube {kind} '{lang}' ({len(cues)} cues)")
                return Transcript(cues=cues, language=lang, source=f"youtube-{key}")

    if mode in {"auto", "whisper"} and whisper_available():
        log("no usable captions found, transcribing with faster-whisper")
        return _transcribe_with_whisper(media, source_lang, settings, log)

    if mode == "whisper" and not whisper_available():
        raise RuntimeError(
            "ASR mode is 'whisper' but faster-whisper is not installed "
            "(pip install faster-whisper)"
        )
    raise RuntimeError(
        "no transcript available: this media has no captions and faster-whisper is not "
        "installed. Install it (pip install faster-whisper) or upload an .srt/.vtt file."
    )
