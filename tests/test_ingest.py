from app.main import _looks_like_local_path
from app.pipeline.ingest import _choose_subtitle_langs


def test_choose_langs_prefers_source_language():
    info = {"subtitles": {"de": [{}], "en": [{}]}, "automatic_captions": {"id": [{}]}}
    assert _choose_subtitle_langs(info, "de")[0] == "de"
    assert _choose_subtitle_langs(info, "de")[1] == "de.*"


def test_choose_langs_auto_prefers_english_then_manual():
    info = {"subtitles": {"ja": [{}]}, "automatic_captions": {"en": [{}]}}
    langs = _choose_subtitle_langs(info, "auto")
    assert langs[:2] == ["en", "id"]
    assert "ja" in langs
    assert len(langs) <= 3


def test_choose_langs_without_captions_still_returns_defaults():
    assert _choose_subtitle_langs({}, "auto") == ["en", "id"]


def test_local_path_detection():
    assert _looks_like_local_path("/tmp/clip.mp4") is True
    assert _looks_like_local_path("~/clip.mp4") is True
    assert _looks_like_local_path("https://youtu.be/abc") is False
    assert _looks_like_local_path("not a path") is False
