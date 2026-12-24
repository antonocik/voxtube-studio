"""Subtitle parsing and writing (SRT / WebVTT), including YouTube auto-caption cleanup."""

from __future__ import annotations

import html
import re
from dataclasses import dataclass, replace
from pathlib import Path

from ..utils import format_timestamp

TAG_RE = re.compile(r"<[^>]*>|\{\\[^}]*\}")
TIME_RE = re.compile(r"(?:(\d{1,3}):)?(\d{1,2}):(\d{2})[.,](\d{1,3})")
ARROW_RE = re.compile(r"-->")


@dataclass
class Cue:
    start: float
    end: float
    text: str

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


def parse_timestamp(token: str) -> float:
    match = TIME_RE.search(token.strip())
    if not match:
        return 0.0
    hours = int(match.group(1) or 0)
    minutes = int(match.group(2))
    seconds = int(match.group(3))
    frac = match.group(4)
    millis = int(frac.ljust(3, "0")[:3])
    return hours * 3600 + minutes * 60 + seconds + millis / 1000.0


def clean_text(raw: str) -> str:
    text = TAG_RE.sub(" ", raw)
    text = html.unescape(text)
    text = text.replace("\u200b", " ").replace("\ufeff", " ")
    text = re.sub(r"^\s*>>\s*", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def parse_subtitles(text: str) -> list[Cue]:
    """Parse SRT or WebVTT content. Tolerant of missing indices and cue settings."""
    cues: list[Cue] = []
    block: list[str] = []

    def flush() -> None:
        if not block:
            return
        timing_idx = next((i for i, line in enumerate(block) if ARROW_RE.search(line)), None)
        if timing_idx is None:
            block.clear()
            return
        start_raw, _, end_raw = block[timing_idx].partition("-->")
        start = parse_timestamp(start_raw)
        end = parse_timestamp(end_raw)
        body = " ".join(clean_text(line) for line in block[timing_idx + 1 :] if clean_text(line))
        block.clear()
        if not body or end <= start:
            return
        cues.append(Cue(start=start, end=end, text=body))

    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            flush()
            continue
        if stripped.upper().startswith(("WEBVTT", "NOTE ", "STYLE", "REGION")):
            continue
        block.append(stripped)
    flush()

    cues.sort(key=lambda cue: (cue.start, cue.end))
    return dedupe_cues(cues)


def dedupe_cues(cues: list[Cue]) -> list[Cue]:
    """Collapse the rolling duplicates YouTube auto-captions produce."""
    result: list[Cue] = []
    for cue in cues:
        text = cue.text.strip()
        if not text:
            continue
        if result:
            prev = result[-1]
            prev_key = prev.text.strip().lower()
            key = text.lower()
            if key == prev_key:
                prev.end = max(prev.end, cue.end)
                continue
            if key.startswith(prev_key) and len(key) > len(prev_key):
                prev.text = text
                prev.end = max(prev.end, cue.end)
                continue
            if prev_key.endswith(key) and len(prev_key) > len(key):
                prev.end = max(prev.end, cue.end)
                continue
        result.append(replace(cue, text=text))
    return result


def write_srt(cues: list[Cue], path: Path, secondary: list[str] | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    for i, cue in enumerate(cues, start=1):
        lines.append(str(i))
        lines.append(f"{format_timestamp(cue.start)} --> {format_timestamp(cue.end)}")
        lines.append(cue.text.strip())
        if secondary and i - 1 < len(secondary):
            extra = (secondary[i - 1] or "").strip()
            if extra:
                lines.append(extra)
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def write_vtt(cues: list[Cue], path: Path, secondary: list[str] | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["WEBVTT", ""]
    for i, cue in enumerate(cues):
        lines.append(str(i + 1))
        lines.append(
            f"{format_timestamp(cue.start, sep='.')} --> {format_timestamp(cue.end, sep='.')}"
        )
        lines.append(cue.text.strip())
        if secondary and i < len(secondary):
            extra = (secondary[i] or "").strip()
            if extra:
                lines.append(extra)
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def cues_from_segments(segments) -> list[Cue]:
    return [Cue(start=s.start, end=s.end, text=s.text) for s in segments]
