"""Pipeline orchestration: source -> transcript -> translation -> VoxCPM dub -> muxed video."""

from __future__ import annotations

import dataclasses
import json
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from ..config import Settings
from ..schemas import Artifact, JobResult, JobSpec, SegmentOut
from ..store import JobStore
from ..utils import ToolError, ffprobe_duration, write_audio
from . import align, mux, voices
from .asr import get_transcript
from .ingest import Media, ingest
from .segment import Segment, merge_cues
from .subtitles import cues_from_segments, write_srt, write_vtt
from .translate import build_translator, translate_segments
from .tts import TTSBackend, TTSError, TTSRequest, build_backend

STAGE_WEIGHTS: list[tuple[str, float]] = [
    ("ingest", 0.10),
    ("transcript", 0.08),
    ("translate", 0.14),
    ("voices", 0.05),
    ("tts", 0.48),
    ("align", 0.04),
    ("subtitles", 0.02),
    ("mux", 0.09),
]

STAGE_LABELS = {
    "queued": "Queued",
    "ingest": "Fetching media",
    "transcript": "Reading transcript",
    "translate": "Translating",
    "voices": "Preparing voice references",
    "tts": "Synthesising dub with VoxCPM",
    "align": "Time-fitting audio",
    "subtitles": "Writing subtitles",
    "mux": "Muxing outputs",
    "done": "Done",
    "failed": "Failed",
    "canceled": "Canceled",
}


class JobCanceled(RuntimeError):
    pass


@dataclass
class JobContext:
    job_id: str
    workdir: Path
    settings: Settings
    store: JobStore
    cancel_event: threading.Event
    backend: TTSBackend | None = None
    backend_factory: Callable[[str | None], TTSBackend] | None = None
    log_hook: Callable[[str], None] | None = None
    _stage_index: int = 0
    _fractions: dict[str, float] = field(default_factory=dict)

    # --- logging ---------------------------------------------------------
    def log(self, message: str, level: str = "info") -> None:
        self.store.append_log(self.job_id, message, level)
        if self.log_hook:
            try:
                self.log_hook(message)
            except Exception:
                pass

    # --- progress --------------------------------------------------------
    def set_stage(self, stage: str, fraction: float = 0.0) -> None:
        self.store.update(self.job_id, stage=stage, status="running")
        self.progress(stage, fraction)

    def progress(self, stage: str, fraction: float | None = None) -> None:
        if fraction is not None:
            self._fractions[stage] = max(0.0, min(1.0, fraction))
        done = 0.0
        for name, weight in STAGE_WEIGHTS:
            if name == stage:
                done += weight * self._fractions.get(name, 0.0)
                break
            done += weight
        self.store.update(self.job_id, stage=stage, progress=round(done, 4), status="running")

    # --- cancellation ----------------------------------------------------
    @property
    def canceled(self) -> bool:
        return self.cancel_event.is_set()

    def check_cancel(self) -> None:
        if self.cancel_event.is_set():
            raise JobCanceled("job canceled by user")


def _subtitles_bilingual(cues, translations) -> list[str]:
    return [f"{c.text}\n{t}".strip() for c, t in zip(cues, translations)]


def run_job(ctx: JobContext, spec: JobSpec) -> dict:
    settings = ctx.settings
    opts = spec.options
    overrides = {}
    if opts.asr:
        overrides["asr"] = opts.asr
    if opts.translator:
        overrides["translator"] = opts.translator
    if overrides:
        settings = dataclasses.replace(settings, **overrides)
    workdir = ctx.workdir
    workdir.mkdir(parents=True, exist_ok=True)

    # 1. ingest -----------------------------------------------------------
    ctx.set_stage("ingest", 0.0)
    media: Media = ingest(
        workdir,
        source=spec.source,
        source_lang=spec.source_lang,
        settings=settings,
        uploads_dir=settings.uploads_dir,
        log=ctx.log,
        on_progress=lambda f: ctx.progress("ingest", f),
    )
    ctx.log(f"media ready: {media.title!r} ({media.duration:.1f}s, video={media.has_video})")
    ctx.progress("ingest", 1.0)

    # 2. transcript -------------------------------------------------------
    ctx.set_stage("transcript", 0.0)
    transcript = get_transcript(media, source_lang=spec.source_lang, settings=settings, log=ctx.log)
    if not transcript.cues:
        raise RuntimeError("no speech segments were found in this media")
    ctx.progress("transcript", 1.0)

    segments: list[Segment] = merge_cues(
        transcript.cues,
        max_chars=settings.max_segment_chars,
        max_duration=9.0,
    )
    ctx.log(f"{len(segments)} dubbing segments prepared")
    detected = transcript.language or (None if spec.source_lang == "auto" else spec.source_lang)

    # 3. translate --------------------------------------------------------
    ctx.set_stage("translate", 0.0)
    translator = build_translator(settings, log=ctx.log)
    translations, google_detected = translate_segments(
        segments,
        translator=translator,
        source_lang=spec.source_lang,
        target_lang=spec.target_lang,
        log=ctx.log,
        on_progress=lambda f: ctx.progress("translate", f),
    )
    for segment, translation in zip(segments, translations):
        segment.translation = translation
    detected = detected or google_detected
    ctx.log(f"translated {len(segments)} segments with {translator.name}")
    ctx.progress("translate", 1.0)

    # 4. voice references -------------------------------------------------
    ctx.set_stage("voices", 0.0)
    user_ref = None
    if opts.voice_mode == "upload" and opts.reference_upload_id:
        upload_dir = settings.uploads_dir / opts.reference_upload_id
        if upload_dir.is_dir():
            candidates = sorted(p for p in upload_dir.iterdir() if p.is_file())
            if candidates:
                user_ref = candidates[0]
    plan = voices.prepare_voices(
        segments,
        media,
        workdir,
        mode=opts.voice_mode,
        description=opts.voice_description,
        user_reference=user_ref,
        log=ctx.log,
    )
    ctx.progress("voices", 1.0)

    # 5. TTS --------------------------------------------------------------
    ctx.set_stage("tts", 0.0)
    backend = ctx.backend
    if backend is None:
        backend = build_backend(settings, log=ctx.log, name=opts.tts_backend)
    if opts.cfg_value or opts.inference_timesteps:
        backend_settings = dataclasses.replace(
            settings,
            voxcpm_cfg=opts.cfg_value or settings.voxcpm_cfg,
            voxcpm_timesteps=opts.inference_timesteps or settings.voxcpm_timesteps,
        )
        setattr(backend, "settings", backend_settings)
    ctx.log(f"TTS backend: {backend.describe()}")

    tts_dir = workdir / "tts"
    tts_dir.mkdir(parents=True, exist_ok=True)
    synth_started = time.time()
    spoken_seconds = 0.0
    failures: list[str] = []

    for i, segment in enumerate(segments):
        ctx.check_cancel()
        out_path = tts_dir / f"{segment.index:04d}.wav"
        reference = plan.reference_for(segment)
        request = TTSRequest(
            text=segment.translation or segment.text,
            out_path=out_path,
            reference_wav=reference,
            voice_description=plan.description,
            language=spec.target_lang,
            seed=segment.index,
        )
        try:
            if not (out_path.exists() and out_path.stat().st_size > 1024):
                backend.synthesize(request)
            spoken_seconds += ffprobe_duration(out_path)
        except TTSError as exc:
            failures.append(f"segment {segment.index}: {exc}")
            ctx.log(f"segment {segment.index} failed: {exc}", level="error")
        ctx.progress("tts", (i + 1) / len(segments))
        if (i + 1) % 5 == 0 or i + 1 == len(segments):
            ctx.log(f"synthesised {i + 1}/{len(segments)} segments")

    synth_seconds = time.time() - synth_started
    if failures and len(failures) == len(segments):
        raise RuntimeError("every segment failed to synthesise:\n" + "\n".join(failures[:5]))
    if failures:
        ctx.log(f"{len(failures)} segment(s) fell back to silence", level="warning")
    ctx.log(
        f"TTS finished in {synth_seconds:.1f}s for {spoken_seconds:.1f}s of speech "
        f"(RTF {synth_seconds / spoken_seconds:.2f})" if spoken_seconds else "TTS finished"
    )
    ctx.progress("tts", 1.0)

    # 6. align ------------------------------------------------------------
    ctx.set_stage("align", 0.0)
    fitted = []
    max_speed = opts.max_speed or settings.max_speed
    for segment in segments:
        ctx.check_cancel()
        clip = tts_dir / f"{segment.index:04d}.wav"
        if not clip.exists():
            fitted.append(align.FittedClip(clip, 0.0, 1.0))
            continue
        result = align.fit_clip(
            clip,
            workdir / "fitted" / f"{segment.index:04d}.wav",
            target=segment.slot,
            sample_rate=settings.sample_rate,
            max_speed=max_speed,
            min_speed=settings.min_speed,
            log=None,
        )
        segment.speed = result.speed
        segment.duration = result.duration
        fitted.append(result)

    track = align.build_track(
        segments,
        fitted,
        total_duration=media.duration,
        sample_rate=settings.sample_rate,
    )
    dub_wav = write_audio(workdir / "dub" / "dub.wav", track, settings.sample_rate)
    if opts.mix_original_gain > 0:
        from ..utils import read_audio

        background, _ = read_audio(media.audio)
        mixed = align.mix_background(track, background, opts.mix_original_gain)
        write_audio(workdir / "dub" / "dub-bilingual.wav", mixed, settings.sample_rate)
    ctx.log(f"dub track built: {len(track) / settings.sample_rate:.1f}s")
    ctx.progress("align", 1.0)

    # 7. subtitles --------------------------------------------------------
    ctx.set_stage("subtitles", 0.0)
    output_dir = workdir / "output"
    output_dir.mkdir(parents=True, exist_ok=True)
    cues = cues_from_segments(segments)
    translations_list = [segment.translation or segment.text for segment in segments]
    source_tag = detected or "source"
    same_language = source_tag == spec.target_lang
    if same_language:
        ctx.log("source and target language are identical, translation skipped")
    secondary = None if same_language else translations_list
    original_srt = write_srt(cues, output_dir / f"subtitles.{source_tag}.srt")
    translated_srt = (
        None
        if same_language
        else write_srt(
            [type(cue)(start=cue.start, end=cue.end, text=t) for cue, t in zip(cues, translations_list)],
            output_dir / f"subtitles.{spec.target_lang}.srt",
        )
    )
    bilingual_srt = write_srt(cues, output_dir / "subtitles.bilingual.srt", secondary=secondary)
    bilingual_vtt = write_vtt(cues, output_dir / "subtitles.bilingual.vtt", secondary=secondary)
    ctx.progress("subtitles", 1.0)

    # 8. mux --------------------------------------------------------------
    ctx.set_stage("mux", 0.0)
    artifacts = mux.build_outputs(
        output_dir=output_dir,
        media=media,
        dub_wav=dub_wav,
        bilingual_srt=bilingual_srt if opts.bilingual_subtitles else None,
        target_lang=spec.target_lang,
        source_lang=detected or spec.source_lang,
        settings=settings,
        mix_gain=opts.mix_original_gain,
        log=ctx.log,
    )
    subtitle_entries = [
        (original_srt, "Subtitles — original", "subtitle"),
        (translated_srt, "Subtitles — translation", "subtitle"),
        (bilingual_srt, "Subtitles — bilingual (SRT)", "subtitle"),
        (bilingual_vtt, "Subtitles — bilingual (VTT)", "subtitle"),
    ]
    for path, label, kind in (entry for entry in subtitle_entries if entry[0] is not None):
        artifacts.append(
            {
                "name": path.name,
                "label": label,
                "kind": kind,
                "mime": "text/plain; charset=utf-8",
                "size": path.stat().st_size,
            }
        )
    ctx.progress("mux", 1.0)

    result = JobResult(
        title=media.title,
        uploader=media.uploader,
        webpage_url=media.webpage_url,
        duration=round(media.duration, 2),
        source_lang=spec.source_lang,
        detected_lang=detected,
        target_lang=spec.target_lang,
        transcript_source=transcript.source,
        tts_backend=backend.name,
        translator=translator.name,
        voice_mode=plan.mode,
        stats={
            "segments": len(segments),
            "synth_seconds": round(synth_seconds, 1),
            "speech_seconds": round(spoken_seconds, 1),
            "rtf": round(synth_seconds / spoken_seconds, 2) if spoken_seconds else None,
            "failed_segments": len(failures),
        },
        artifacts=artifacts,
        segments=[
            SegmentOut(
                index=segment.index,
                start=segment.start,
                end=segment.end,
                text=segment.text,
                translation=segment.translation,
                speed=segment.speed,
                duration=segment.duration,
            )
            for segment in segments
        ],
    )

    manifest = output_dir / "manifest.json"
    manifest.write_text(
        json.dumps(result.model_dump(), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    result.artifacts.append(
        Artifact(
            name=manifest.name,
            label="Manifest (JSON)",
            kind="data",
            mime="application/json",
            size=manifest.stat().st_size,
        )
    )
    ctx.log("dubbing finished")
    return result.model_dump()
