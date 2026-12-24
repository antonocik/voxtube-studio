from app.pipeline.subtitles import Cue, dedupe_cues, parse_subtitles, write_srt

SRT = """1
00:00:00,400 --> 00:00:02,600
Welcome back to the studio.

2
00:00:03,000 --> 00:00:05,200
<i>The pipeline keeps timing intact.</i>
"""

VTT = """WEBVTT

NOTE this is a comment

00:00:01.000 --> 00:00:02.500 align:start position:0%
<v Speaker>Hello there</v>

00:00:03.000 --> 00:00:04.000
Second &amp; last line
"""


def test_parse_srt():
    cues = parse_subtitles(SRT)
    assert len(cues) == 2
    assert cues[0].start == 0.4
    assert cues[0].end == 2.6
    assert cues[1].text == "The pipeline keeps timing intact."


def test_parse_vtt_strips_markup_and_settings():
    cues = parse_subtitles(VTT)
    assert [cue.text for cue in cues] == ["Hello there", "Second & last line"]
    assert cues[0].start == 1.0
    assert cues[1].end == 4.0


def test_dedupe_rolling_captions():
    cues = [
        Cue(0.0, 1.0, "we are testing"),
        Cue(1.0, 2.0, "we are testing the dubbing"),
        Cue(2.0, 3.0, "we are testing the dubbing"),
        Cue(3.0, 4.0, "the dubbing pipeline"),
    ]
    cleaned = dedupe_cues(cues)
    assert [cue.text for cue in cleaned] == ["we are testing the dubbing", "the dubbing pipeline"]
    assert cleaned[0].end == 3.0


def test_write_bilingual_srt(tmp_path):
    cues = [Cue(0.0, 1.0, "Hello"), Cue(1.5, 2.5, "World")]
    path = write_srt(cues, tmp_path / "out.srt", secondary=["Halo", "Dunia"])
    body = path.read_text(encoding="utf-8")
    assert "00:00:00,000 --> 00:00:01,000" in body
    assert "Hello\nHalo" in body
    assert "World\nDunia" in body
