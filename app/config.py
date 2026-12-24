"""Runtime configuration, read from environment variables (see .env.example)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

TRUE_VALUES = {"1", "true", "yes", "on"}


def _env(name: str, default: str | None = None) -> str | None:
    value = os.environ.get(name)
    if value is None or value.strip() == "":
        return default
    return value.strip()


def _env_float(name: str, default: float) -> float:
    try:
        return float(_env(name, str(default)))
    except (TypeError, ValueError):
        return default


def _env_int(name: str, default: int) -> int:
    try:
        return int(float(_env(name, str(default))))
    except (TypeError, ValueError):
        return default


def _env_bool(name: str, default: bool) -> bool:
    return str(_env(name, str(default))).lower() in TRUE_VALUES


@dataclass
class Settings:
    data_dir: Path = Path("./data")
    max_jobs: int = 1
    max_duration: float = 3600.0

    tts_backend: str = "auto"
    voxcpm_model: str = "openbmb/VoxCPM2"
    voxcpm_device: str = "auto"
    voxcpm_cfg: float = 2.0
    voxcpm_timesteps: int = 10
    voice_mode: str = "clone"
    torch_threads: int = 8

    tts_http_base: str | None = None
    tts_http_key: str | None = None
    tts_http_model: str = "openbmb/VoxCPM2"

    translator: str = "auto"
    llm_base_url: str = "https://api.openai.com/v1"
    llm_api_key: str | None = None
    llm_model: str = "gpt-4o-mini"

    asr: str = "auto"
    whisper_model: str = "small"
    whisper_device: str = "auto"

    ytdlp_cookies: str | None = None
    ytdlp_proxy: str | None = None
    ytdlp_player_client: str | None = None
    ytdlp_remote_components: str | None = None
    allow_local_sources: bool = True

    max_segment_chars: int = 180
    max_speed: float = 1.35
    min_speed: float = 0.82
    sample_rate: int = 48000
    keep_intermediate: bool = True
    video_preset: str = "veryfast"
    video_crf: int = 22
    video_max_height: int = 1080

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            data_dir=Path(_env("VOXTUBE_DATA_DIR", "./data")),
            max_jobs=max(1, _env_int("VOXTUBE_MAX_JOBS", 1)),
            max_duration=_env_float("VOXTUBE_MAX_DURATION", 3600.0),
            tts_backend=(_env("VOXTUBE_TTS_BACKEND", "auto") or "auto").lower(),
            voxcpm_model=_env("VOXTUBE_VOXCPM_MODEL", "openbmb/VoxCPM2"),
            voxcpm_device=_env("VOXTUBE_VOXCPM_DEVICE", "auto"),
            voxcpm_cfg=_env_float("VOXTUBE_VOXCPM_CFG", 2.0),
            voxcpm_timesteps=_env_int("VOXTUBE_VOXCPM_TIMESTEPS", 10),
            voice_mode=(_env("VOXTUBE_VOICE_MODE", "clone") or "clone").lower(),
            torch_threads=_env_int("VOXTUBE_TORCH_THREADS", 8),
            tts_http_base=_env("VOXTUBE_TTS_HTTP_BASE"),
            tts_http_key=_env("VOXTUBE_TTS_HTTP_KEY"),
            tts_http_model=_env("VOXTUBE_TTS_HTTP_MODEL", "openbmb/VoxCPM2"),
            translator=(_env("VOXTUBE_TRANSLATOR", "auto") or "auto").lower(),
            llm_base_url=_env("VOXTUBE_LLM_BASE_URL", "https://api.openai.com/v1"),
            llm_api_key=_env("VOXTUBE_LLM_API_KEY"),
            llm_model=_env("VOXTUBE_LLM_MODEL", "gpt-4o-mini"),
            asr=(_env("VOXTUBE_ASR", "auto") or "auto").lower(),
            whisper_model=_env("VOXTUBE_WHISPER_MODEL", "small"),
            whisper_device=_env("VOXTUBE_WHISPER_DEVICE", "auto"),
            ytdlp_cookies=_env("VOXTUBE_YTDLP_COOKIES"),
            ytdlp_proxy=_env("VOXTUBE_YTDLP_PROXY"),
            ytdlp_player_client=_env("VOXTUBE_YTDLP_PLAYER_CLIENT"),
            ytdlp_remote_components=_env("VOXTUBE_YTDLP_REMOTE_COMPONENTS"),
            allow_local_sources=_env_bool("VOXTUBE_ALLOW_LOCAL_SOURCES", True),
            max_segment_chars=_env_int("VOXTUBE_MAX_SEGMENT_CHARS", 180),
            max_speed=_env_float("VOXTUBE_MAX_SPEED", 1.35),
            min_speed=_env_float("VOXTUBE_MIN_SPEED", 0.82),
            sample_rate=_env_int("VOXTUBE_SAMPLE_RATE", 48000),
            keep_intermediate=_env_bool("VOXTUBE_KEEP_INTERMEDIATE", True),
            video_preset=_env("VOXTUBE_VIDEO_PRESET", "veryfast"),
            video_crf=_env_int("VOXTUBE_VIDEO_CRF", 22),
            video_max_height=_env_int("VOXTUBE_VIDEO_MAX_HEIGHT", 1080),
        )

    # --- derived paths ---------------------------------------------------
    @property
    def jobs_dir(self) -> Path:
        return self.data_dir / "jobs"

    @property
    def uploads_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def db_path(self) -> Path:
        return self.data_dir / "voxtube.sqlite3"

    def ensure_dirs(self) -> None:
        for path in (self.data_dir, self.jobs_dir, self.uploads_dir):
            path.mkdir(parents=True, exist_ok=True)

    def job_dir(self, job_id: str) -> Path:
        return self.jobs_dir / job_id


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings.from_env()
    settings.ensure_dirs()
    return settings


def reset_settings_cache() -> None:
    get_settings.cache_clear()
