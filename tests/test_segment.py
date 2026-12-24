from app.pipeline.segment import merge_cues, split_cue
from app.pipeline.subtitles import Cue


def test_short_cues_merge_into_one_segment():
    cues = [Cue(0.0, 1.0, "Hello"), Cue(1.1, 2.0, "world"), Cue(2.1, 3.0, "again")]
    segments = merge_cues(cues, max_chars=100, max_duration=9.0)
    assert len(segments) == 1
    assert segments[0].text == "Hello world again"
    assert segments[0].start == 0.0
    assert segments[0].end == 3.0


def test_gap_and_length_split_segments():
    cues = [
        Cue(0.0, 1.0, "first part"),
        Cue(5.0, 6.0, "after a long pause"),
        Cue(6.1, 7.0, "x" * 200),
    ]
    segments = merge_cues(cues, max_chars=60, max_duration=4.0)
    assert len(segments) >= 3
    assert segments[0].text == "first part"
    assert segments[1].text == "after a long pause"


def test_long_cue_is_split_with_proportional_timing():
    cue = Cue(0.0, 10.0, "First sentence here. Second sentence follows. Third one ends it.")
    pieces = split_cue(cue, max_chars=40, max_duration=4.0)
    assert len(pieces) >= 2
    assert pieces[0].start == 0.0
    assert pieces[-1].end == 10.0
    for left, right in zip(pieces, pieces[1:]):
        assert left.end == right.start
    assert "".join(piece.text for piece in pieces).replace(" ", "") != ""


def test_segment_indices_are_sequential():
    cues = [Cue(float(i), float(i) + 0.9, f"line {i}") for i in range(6)]
    segments = merge_cues(cues, max_chars=20, max_duration=2.0)
    assert [segment.index for segment in segments] == list(range(len(segments)))
    assert all(segment.end > segment.start for segment in segments)
