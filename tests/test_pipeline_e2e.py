import json
import subprocess
import threading

import pytest

from app.pipeline.runner import JobCanceled, JobContext, run_job
from app.schemas import JobOptions, JobSpec, VoiceChangeOptions
from app.store import JobStore


def _run(settings, spec):
    store = JobStore(settings.db_path)
    record = store.create(spec.model_dump())
    ctx = JobContext(
        job_id=record.id,
        workdir=settings.job_dir(record.id),
        settings=settings,
        store=store,
        cancel_event=threading.Event(),
    )
    result = run_job(ctx, spec)
    return record, result, store


def test_end_to_end_dub_with_demo_backend(settings, sample_media):
    spec = JobSpec(
        source=str(sample_media),
        source_lang="en",
        target_lang="id",
        options=JobOptions(voice_mode="clone", mix_original_gain=0.15),
    )
    record, result, store = _run(settings, spec)

    assert result["stats"]["segments"] == 4
    assert result["transcript_source"] == "sidecar"
    assert result["tts_backend"] == "demo"
    assert result["detected_lang"] == "en"
    assert all(segment["translation"] for segment in result["segments"])

    output = settings.job_dir(record.id) / "output"
    names = {item["name"] for item in result["artifacts"]}
    assert {"dubbed.mp4", "original.mp4", "dubbed-bilingual.mp4", "dubbed.wav",
            "subtitles.en.srt", "subtitles.id.srt", "subtitles.bilingual.srt",
            "subtitles.bilingual.vtt", "manifest.json"} <= names

    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "stream=codec_type",
         "-of", "json", str(output / "dubbed.mp4")],
        capture_output=True, text=True, check=True,
    )
    kinds = [stream["codec_type"] for stream in json.loads(probe.stdout)["streams"]]
    assert kinds.count("audio") == 2
    assert kinds.count("video") == 1
    assert kinds.count("subtitle") == 1

    manifest = json.loads((output / "manifest.json").read_text())
    assert len(manifest["segments"]) == 4
    assert manifest["target_lang"] == "id"

    progress = store.get(record.id)
    assert progress.logs
    assert any("synthesised" in entry["message"] for entry in progress.logs)


def test_design_voice_mode_needs_no_reference(settings, sample_media):
    spec = JobSpec(
        source=str(sample_media),
        source_lang="en",
        target_lang="es",
        options=JobOptions(voice_mode="design", voice_description="warm male narrator"),
    )
    _, result, _ = _run(settings, spec)
    assert result["voice_mode"] == "design"
    assert result["stats"]["segments"] == 4
    assert result["artifacts"]


def test_cancel_stops_the_run(settings, sample_media):
    store = JobStore(settings.db_path)
    spec = JobSpec(source=str(sample_media), source_lang="en", target_lang="id")
    record = store.create(spec.model_dump())
    event = threading.Event()
    event.set()
    ctx = JobContext(
        job_id=record.id,
        workdir=settings.job_dir(record.id),
        settings=settings,
        store=store,
        cancel_event=event,
    )
    with pytest.raises(JobCanceled):
        run_job(ctx, spec)


def test_same_language_skips_translation_artifacts(settings, sample_media):
    spec = JobSpec(source=str(sample_media), source_lang="id", target_lang="id")
    record, result, _ = _run(settings, spec)

    names = [item["name"] for item in result["artifacts"]]
    assert len(names) == len(set(names)), names
    assert "subtitles.id.srt" in names
    assert "subtitles.bilingual.srt" in names

    output = settings.job_dir(record.id) / "output"
    bilingual = (output / "subtitles.bilingual.srt").read_text(encoding="utf-8").strip().splitlines()
    texts = [line for line in bilingual if line and "-->" not in line and not line.isdigit()]
    assert len(texts) == 4


def test_voice_change_is_applied_to_the_dub(settings, sample_media):
    spec = JobSpec(
        source=str(sample_media),
        source_lang="en",
        target_lang="id",
        options=JobOptions(voice_change=VoiceChangeOptions(preset="female")),
    )
    record, result, _ = _run(settings, spec)

    assert "female" in result["stats"]["voice_change"]
    workdir = settings.job_dir(record.id)
    assert (workdir / "dub" / "dub-voiced.wav").exists()
    assert (workdir / "output" / "dubbed.mp4").exists()


def test_revoice_reuses_the_existing_dub(settings, sample_media):
    base_spec = JobSpec(source=str(sample_media), source_lang="en", target_lang="id")
    base_record, base_result, _ = _run(settings, base_spec)

    spec = JobSpec(
        source=str(sample_media),
        source_lang="en",
        target_lang="id",
        options=JobOptions(
            voice_change=VoiceChangeOptions(preset="deep", pitch_semitones=-4),
            revoice_from=base_record.id,
        ),
    )
    record, result, _ = _run(settings, spec)

    assert result["stats"]["revoice_of"] == base_record.id
    assert "deep" in result["stats"]["voice_change"]
    assert len(result["segments"]) == len(base_result["segments"])
    names = {item["name"] for item in result["artifacts"]}
    assert {"dubbed.mp4", "dubbed.wav", "subtitles.bilingual.srt", "manifest.json"} <= names
    output = settings.job_dir(record.id) / "output"
    assert (output / "dubbed.mp4").stat().st_size > 10_000
