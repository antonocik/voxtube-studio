import numpy as np
import pytest

from app.pipeline.voicechange import PRESETS, VoiceChange, build_filter, rubberband_available
from app.utils import read_audio
from app.pipeline.voicechange import apply_voice_change


def _peak_frequency(path, sample_rate=48000):
    samples, sr = read_audio(path)
    window = samples[: sample_rate * 2]
    spectrum = np.abs(np.fft.rfft(window * np.hanning(len(window))))
    freqs = np.fft.rfftfreq(len(window), 1 / sr)
    return float(freqs[int(np.argmax(spectrum))])


def test_default_change_is_identity():
    assert VoiceChange().is_identity
    assert build_filter(VoiceChange(), 48000) is None


def test_preset_supplies_defaults():
    change = VoiceChange.from_options(
        type("Options", (), {"preset": "deep", "pitch_semitones": None, "bass_db": None, "treble_db": None})()
    )
    assert change.pitch_semitones == PRESETS["deep"]["pitch"]
    assert change.bass_db == PRESETS["deep"]["bass"]
    assert not change.is_identity


def test_explicit_values_override_the_preset():
    change = VoiceChange.from_options(
        type("Options", (), {"preset": "female", "pitch_semitones": -2.0, "bass_db": 0.0, "treble_db": None})()
    )
    assert change.pitch_semitones == -2.0
    assert change.bass_db == 0.0
    assert change.treble_db == PRESETS["female"]["treble"]


def test_filter_chain_contains_pitch_and_eq():
    change = VoiceChange(preset="child", pitch_semitones=7.0, bass_db=-1.0, treble_db=2.0)
    spec = build_filter(change, 48000)
    assert spec is not None
    assert spec.endswith("aresample=48000")
    assert "bass=" in spec and "treble=" in spec
    if rubberband_available():
        assert "rubberband=" in spec and "formant=preserved" in spec
    else:
        assert "asetrate=" in spec and "atempo=" in spec


@pytest.fixture(scope="module")
def tone(tmp_path_factory):
    import subprocess

    path = tmp_path_factory.mktemp("tone") / "tone.wav"
    subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", "sine=frequency=220:duration=3",
            "-ac", "1", "-ar", "48000", str(path),
        ],
        check=True,
    )
    return path


def test_pitch_shift_moves_the_fundamental_and_keeps_duration(tone, tmp_path):
    out = tmp_path / "shifted.wav"
    change = VoiceChange(preset="female", pitch_semitones=12.0)
    apply_voice_change(tone, out, change, sample_rate=48000)

    assert out.exists() and out.stat().st_size > 1024
    samples, sr = read_audio(out)
    assert len(samples) / sr == pytest.approx(3.0, abs=0.1)
    assert _peak_frequency(out) / _peak_frequency(tone) == pytest.approx(2.0, rel=0.03)


def test_identity_change_copies_the_file(tone, tmp_path):
    out = tmp_path / "copy.wav"
    apply_voice_change(tone, out, VoiceChange(), sample_rate=48000)
    assert out.read_bytes() == tone.read_bytes()
