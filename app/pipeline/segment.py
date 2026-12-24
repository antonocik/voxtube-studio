"""Turn subtitle cues into dubbing segments (speakable, time-boxed chunks)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .subtitles import Cue

SENTENCE_END = re.compile(r"(?<=[.!?。！？])\s+|(?<=[;；])\s+")
CLAUSE_END = re.compile(r"(?<=[,，、:])\s*")
WORD_RE = re.compile(r"\w", re.UNICODE)
NON_SPEECH = re.compile(
    r"^[\s\[\](){}♪♫\-–—.,!?…'\"]*$|^\[?(music|applause|laughter|silence|inaudible)\]?$",
    re.IGNORECASE,
)

MAX_GAP = 1.2


def is_speakable(text: str) -> bool:
    """Skip caption lines that carry no words (music markers, punctuation only)."""
    stripped = text.strip()
    if not stripped or NON_SPEECH.match(stripped):
        return False
    return bool(WORD_RE.search(stripped))


@dataclass
class Segment:
    index: int
    start: float
    end: float
    text: str
    translation: str = ""
    speed: float | None = None
    duration: float | None = None
    reference: str | None = None
    extra: dict = field(default_factory=dict)

    @property
    def slot(self) -> float:
        return max(0.2, self.end - self.start)


def _split_by_chars(text: str, limit: int) -> list[str]:
    words = text.split()
    chunks: list[str] = []
    current = ""
    for word in words:
        candidate = f"{current} {word}".strip()
        if current and len(candidate) > limit:
            chunks.append(current)
            current = word
        else:
            current = candidate
    if current:
        chunks.append(current)
    return chunks or [text]


def split_cue(cue: Cue, max_chars: int, max_duration: float) -> list[Cue]:
    """Split an over-long cue into pieces, allocating time by character count."""
    text = cue.text.strip()
    if not text:
        return []
    if len(text) <= max_chars and cue.duration <= max_duration:
        return [cue]

    pieces: list[str] = []
    for sentence in SENTENCE_END.split(text):
        sentence = sentence.strip()
        if not sentence:
            continue
        if len(sentence) <= max_chars:
            pieces.append(sentence)
            continue
        for clause in CLAUSE_END.split(sentence):
            clause = clause.strip()
            if not clause:
                continue
            pieces.extend(_split_by_chars(clause, max_chars) if len(clause) > max_chars else [clause])

    merged: list[str] = []
    for piece in pieces:
        if merged and len(merged[-1]) + len(piece) + 1 <= max_chars:
            merged[-1] = f"{merged[-1]} {piece}"
        else:
            merged.append(piece)

    total_chars = sum(len(p) for p in merged) or 1
    cursor = cue.start
    out: list[Cue] = []
    for piece in merged:
        share = len(piece) / total_chars
        duration = max(0.4, cue.duration * share)
        end = min(cue.end, cursor + duration)
        out.append(Cue(start=round(cursor, 3), end=round(end, 3), text=piece))
        cursor = end
    if out:
        out[-1].end = cue.end
    return out


def merge_cues(
    cues: list[Cue],
    *,
    max_chars: int = 180,
    max_duration: float = 9.0,
    min_duration: float = 1.2,
) -> list[Segment]:
    expanded: list[Cue] = []
    for cue in cues:
        expanded.extend(split_cue(cue, max_chars, max_duration))

    segments: list[Segment] = []
    bucket: list[Cue] = []

    def flush() -> None:
        if not bucket:
            return
        start, end = bucket[0].start, bucket[-1].end
        text = " ".join(c.text.strip() for c in bucket).strip()
        if end - start < min_duration:
            end = start + min_duration
        segments.append(Segment(index=len(segments), start=round(start, 3), end=round(end, 3), text=text))
        bucket.clear()

    for cue in expanded:
        if not is_speakable(cue.text):
            continue
        if not bucket:
            bucket.append(cue)
            continue
        joined_len = len(" ".join([c.text for c in bucket] + [cue.text]))
        gap = cue.start - bucket[-1].end
        span = cue.end - bucket[0].start
        if joined_len <= max_chars and span <= max_duration and gap <= MAX_GAP:
            bucket.append(cue)
        else:
            flush()
            bucket.append(cue)
    flush()

    segments = [segment for segment in segments if is_speakable(segment.text)]
    for i, segment in enumerate(segments):
        segment.index = i
    return segments


def segments_from_text_cues(cues: list[Cue], **kwargs) -> list[Segment]:
    return merge_cues(cues, **kwargs)
