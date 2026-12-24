"""Request/response schemas and the language catalogue."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

# Languages supported by VoxCPM2 (30) — code -> (English name, Indonesian name)
LANGUAGES: dict[str, tuple[str, str]] = {
    "ar": ("Arabic", "Arab"),
    "my": ("Burmese", "Burma"),
    "zh": ("Chinese", "Mandarin"),
    "da": ("Danish", "Denmark"),
    "nl": ("Dutch", "Belanda"),
    "en": ("English", "Inggris"),
    "fi": ("Finnish", "Finlandia"),
    "fr": ("French", "Prancis"),
    "de": ("German", "Jerman"),
    "el": ("Greek", "Yunani"),
    "he": ("Hebrew", "Ibrani"),
    "hi": ("Hindi", "Hindi"),
    "id": ("Indonesian", "Indonesia"),
    "it": ("Italian", "Italia"),
    "ja": ("Japanese", "Jepang"),
    "km": ("Khmer", "Khmer"),
    "ko": ("Korean", "Korea"),
    "lo": ("Lao", "Laos"),
    "ms": ("Malay", "Melayu"),
    "no": ("Norwegian", "Norwegia"),
    "pl": ("Polish", "Polandia"),
    "pt": ("Portuguese", "Portugis"),
    "ru": ("Russian", "Rusia"),
    "es": ("Spanish", "Spanyol"),
    "sw": ("Swahili", "Swahili"),
    "sv": ("Swedish", "Swedia"),
    "tl": ("Tagalog", "Tagalog"),
    "th": ("Thai", "Thailand"),
    "tr": ("Turkish", "Turki"),
    "vi": ("Vietnamese", "Vietnam"),
}

VOICE_MODES = ("clone", "design", "upload")


def language_name(code: str, ui: str = "en") -> str:
    entry = LANGUAGES.get(code)
    if not entry:
        return code
    return entry[0] if ui == "en" else entry[1]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


VOICE_PRESETS = ("neutral", "deep", "female", "child", "warm", "bright")


class VoiceChangeOptions(BaseModel):
    """Post-synthesis voice change; unset fields inherit the preset values."""

    preset: str = "neutral"
    pitch_semitones: float | None = Field(default=None, ge=-12, le=12)
    bass_db: float | None = Field(default=None, ge=-12, le=12)
    treble_db: float | None = Field(default=None, ge=-12, le=12)
    formant_preserved: bool = True

    @field_validator("preset")
    @classmethod
    def _known_preset(cls, value: str) -> str:
        value = value.strip().lower()
        if value not in VOICE_PRESETS:
            raise ValueError(f"unsupported voice preset: {value}")
        return value


class JobOptions(BaseModel):
    voice_mode: Literal["clone", "design", "upload"] = "clone"
    voice_description: str | None = Field(default=None, max_length=400)
    reference_upload_id: str | None = None
    cfg_value: float | None = Field(default=None, ge=1.0, le=4.0)
    inference_timesteps: int | None = Field(default=None, ge=4, le=32)
    max_speed: float | None = Field(default=None, ge=1.0, le=1.8)
    bilingual_subtitles: bool = True
    mix_original_gain: float = Field(default=0.0, ge=0.0, le=0.5)
    translator: str | None = None
    tts_backend: str | None = None
    asr: str | None = None
    max_duration: float | None = Field(default=None, ge=10, le=21600)
    voice_change: VoiceChangeOptions | None = None
    revoice_from: str | None = Field(default=None, description="Re-render an existing job with a new voice")


class JobSpec(BaseModel):
    source: str = Field(min_length=1, description="YouTube URL, direct media URL, upload id or local path")
    source_lang: str = "auto"
    target_lang: str = "id"
    title: str | None = None
    options: JobOptions = Field(default_factory=JobOptions)

    @field_validator("target_lang")
    @classmethod
    def _known_target(cls, value: str) -> str:
        value = value.strip().lower()
        if value not in LANGUAGES:
            raise ValueError(f"unsupported target language: {value}")
        return value

    @field_validator("source_lang")
    @classmethod
    def _known_source(cls, value: str) -> str:
        value = value.strip().lower()
        if value != "auto" and value not in LANGUAGES:
            raise ValueError(f"unsupported source language: {value}")
        return value


class Artifact(BaseModel):
    name: str
    label: str
    kind: Literal["video", "audio", "subtitle", "data"]
    size: int = 0
    mime: str = "application/octet-stream"


class SegmentOut(BaseModel):
    index: int
    start: float
    end: float
    text: str
    translation: str
    speed: float | None = None
    duration: float | None = None


class JobResult(BaseModel):
    title: str | None = None
    uploader: str | None = None
    webpage_url: str | None = None
    duration: float = 0.0
    source_lang: str = "auto"
    detected_lang: str | None = None
    target_lang: str = "id"
    transcript_source: str | None = None
    tts_backend: str | None = None
    translator: str | None = None
    voice_mode: str | None = None
    stats: dict[str, Any] = Field(default_factory=dict)
    artifacts: list[Artifact] = Field(default_factory=list)
    segments: list[SegmentOut] = Field(default_factory=list)


class JobOut(BaseModel):
    id: str
    status: Literal["queued", "running", "done", "failed", "canceled"]
    stage: str | None = None
    progress: float = 0.0
    version: int = 0
    created_at: str = ""
    updated_at: str = ""
    spec: JobSpec
    result: JobResult | None = None
    error: str | None = None
    logs: list[dict[str, Any]] = Field(default_factory=list)


class JobCreated(BaseModel):
    id: str
    status: str


class TranslatePreviewRequest(BaseModel):
    text: str = Field(min_length=1, max_length=4000)
    source_lang: str = "auto"
    target_lang: str = "id"


class TranslatePreviewResponse(BaseModel):
    text: str
    translated: str
    provider: str
    detected_lang: str | None = None


class TTSPreviewRequest(BaseModel):
    text: str = Field(min_length=1, max_length=600)
    language: str = "en"
    voice_mode: Literal["clone", "design", "upload"] = "design"
    voice_description: str | None = None
    reference_upload_id: str | None = None


class UploadOut(BaseModel):
    id: str
    filename: str
    kind: str
    size: int
    content_type: str | None = None


class Capabilities(BaseModel):
    tts_backend: str
    tts_backends_available: list[str]
    translator: str
    translators_available: list[str]
    asr_available: list[str]
    ffmpeg: bool
    ytdlp: bool
    voxcpm_installed: bool
    whisper_installed: bool
    llm_configured: bool
    max_duration: float
    voice_modes: list[str]
    languages: list[dict[str, str]]
    notes: list[str] = Field(default_factory=list)
