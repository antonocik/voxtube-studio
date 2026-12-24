import numpy as np
import soundfile as sf

from app.pipeline import align
from app.pipeline.segment import Segment


def _tone(path, seconds=2.0, sr=48000, freq=220.0):
    t = np.arange(int(seconds * sr)) / sr
    sf.write(str(path), 0.3 * np.sin(2 * np.pi * freq * t), sr)
    return path


def test_fit_clip_speeds_up_long_audio(tmp_path):
    clip = _tone(tmp_path / "clip.wav", seconds=2.0)
    fitted = align.fit_clip(clip, tmp_path / "fit.wav", target=1.0, max_speed=1.35)
    assert fitted.speed == 1.35
    assert 1.3 < fitted.duration < 1.7


def test_fit_clip_keeps_near_matching_audio(tmp_path):
    clip = _tone(tmp_path / "clip.wav", seconds=2.0)
    fitted = align.fit_clip(clip, tmp_path / "fit.wav", target=2.05, max_speed=1.35)
    assert fitted.speed == 1.0
    assert abs(fitted.duration - 2.0) < 0.1


def test_build_track_places_clips_at_segment_offsets(tmp_path):
    clip = _tone(tmp_path / "clip.wav", seconds=1.0)
    fitted = align.FittedClip(clip, 1.0, 1.0)
    segments = [
        Segment(index=0, start=0.5, end=1.5, text="a"),
        Segment(index=1, start=2.5, end=3.5, text="b"),
    ]
    track = align.build_track(segments, [fitted, fitted], total_duration=4.0, sample_rate=48000)
    assert track.dtype == np.float32
    assert len(track) >= 4 * 48000
    first = track[int(0.5 * 48000) : int(1.5 * 48000)]
    second = track[int(2.5 * 48000) : int(3.5 * 48000)]
    gap = track[int(1.6 * 48000) : int(2.4 * 48000)]
    assert np.abs(first).max() > 0.1
    assert np.abs(second).max() > 0.1
    assert np.abs(gap).max() < 0.01


def test_mix_background_adds_bed_without_clipping():
    dub = np.full(1000, 0.5, dtype=np.float32)
    background = np.full(1000, 0.5, dtype=np.float32)
    mixed = align.mix_background(dub, background, 0.2)
    assert np.abs(mixed).max() <= 0.99
    assert np.allclose(mixed, 0.6, atol=1e-3)
