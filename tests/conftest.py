import os
import subprocess
from pathlib import Path

import pytest

SRT = """1
00:00:00,400 --> 00:00:02,000
Welcome back to the studio, today we test dubbing.

2
00:00:03,400 --> 00:00:05,000
The pipeline keeps the original timing intact.

3
00:00:06,400 --> 00:00:08,000
VoxCPM clones the speaker's voice in another language.

4
00:00:09,400 --> 00:00:11,200
Subtitles stay bilingual, so nothing gets lost.
"""


@pytest.fixture(scope="session")
def sample_media(tmp_path_factory) -> Path:
    """12 s test video (320x180) with a spoken-length subtitle file next to it."""
    directory = tmp_path_factory.mktemp("media")
    video = directory / "sample.mp4"
    subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=15:duration=12",
            "-f", "lavfi", "-i", "sine=frequency=220:duration=12",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "96k", "-shortest", str(video),
        ],
        check=True,
    )
    video.with_suffix(".srt").write_text(SRT, encoding="utf-8")
    return video


@pytest.fixture()
def settings_env(tmp_path, monkeypatch, sample_media):
    data_dir = tmp_path / "data"
    monkeypatch.setenv("VOXTUBE_DATA_DIR", str(data_dir))
    monkeypatch.setenv("VOXTUBE_TTS_BACKEND", "demo")
    monkeypatch.setenv("VOXTUBE_TRANSLATOR", "identity")
    monkeypatch.setenv("VOXTUBE_ASR", "sidecar")
    monkeypatch.setenv("VOXTUBE_MAX_DURATION", "600")
    monkeypatch.setenv("VOXTUBE_LLM_API_KEY", "")
    from app.config import reset_settings_cache

    reset_settings_cache()
    yield data_dir
    reset_settings_cache()


@pytest.fixture()
def settings(settings_env):
    from app.config import get_settings

    return get_settings()
