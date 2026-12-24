"""Command line interface: dub a video without opening the web UI.

    python -m app.cli dub "https://youtu.be/XXXX" --to id
    python -m app.cli dub ./clip.mp4 --to en --voice design --desc "warm male narrator"
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

from .config import get_settings
from .pipeline.runner import JobContext, STAGE_LABELS, run_job
from .pipeline.tts import resolve_backend_name
from .schemas import JobOptions, JobSpec, VoiceChangeOptions
from .store import JobStore


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="voxtube", description="Bilingual YouTube dubbing studio")
    sub = parser.add_subparsers(dest="command", required=True)

    dub = sub.add_parser("dub", help="download/ingest, translate and dub a video")
    dub.add_argument("source", help="YouTube URL, direct media URL, upload id or local file")
    dub.add_argument("--to", dest="target_lang", default="id", help="target language code (default: id)")
    dub.add_argument("--from", dest="source_lang", default="auto", help="source language code (default: auto)")
    dub.add_argument("--voice", dest="voice_mode", default=None, choices=["clone", "design", "upload"])
    dub.add_argument("--desc", dest="voice_description", default=None, help="voice design description")
    dub.add_argument("--reference", dest="reference_upload_id", default=None, help="reference voice upload id")
    dub.add_argument("--backend", dest="tts_backend", default=None, choices=["voxcpm", "http", "demo"])
    dub.add_argument("--mix", dest="mix_original_gain", type=float, default=0.0, help="original audio bed gain")
    dub.add_argument("--asr", dest="asr", default=None, choices=["youtube", "whisper", "sidecar"],
                     help="transcript source override")
    dub.add_argument("--translator", dest="translator", default=None,
                     choices=["llm", "google", "identity"], help="translation provider override")
    dub.add_argument("--max-speed", dest="max_speed", type=float, default=None,
                     help="maximum atempo speed-up for time fitting (default 1.35)")
    dub.add_argument("--voice-preset", dest="voice_preset", default=None,
                     help="voice changer preset: neutral|deep|female|child|warm|bright")
    dub.add_argument("--pitch", dest="pitch_semitones", type=float, default=None,
                     help="voice changer pitch shift in semitones (-12..12)")
    dub.add_argument("--out", dest="output_dir", default=None, help="copy finished files here")

    caps = sub.add_parser("capabilities", help="show detected backends")
    caps.add_argument("--json", action="store_true")

    sub.add_parser("jobs", help="list recent jobs")
    return parser


def _log(message: str) -> None:
    print(f"  {message}", flush=True)


def _voice_change(args: argparse.Namespace) -> VoiceChangeOptions | None:
    preset = args.voice_preset or "neutral"
    if preset == "neutral" and args.pitch_semitones is None:
        return None
    return VoiceChangeOptions(preset=preset, pitch_semitones=args.pitch_semitones)


def _cmd_dub(args: argparse.Namespace) -> int:
    settings = get_settings()
    store = JobStore(settings.db_path)
    spec = JobSpec(
        source=args.source,
        source_lang=args.source_lang,
        target_lang=args.target_lang,
        options=JobOptions(
            voice_mode=args.voice_mode or settings.voice_mode,
            voice_description=args.voice_description,
            reference_upload_id=args.reference_upload_id,
            tts_backend=args.tts_backend,
            mix_original_gain=args.mix_original_gain,
            asr=args.asr,
            translator=args.translator,
            max_speed=args.max_speed,
            voice_change=_voice_change(args),
        ),
    )
    record = store.create(spec.model_dump())
    workdir = Path(settings.job_dir(record.id))
    ctx = JobContext(
        job_id=record.id,
        workdir=workdir,
        settings=settings,
        store=store,
        cancel_event=__import__("threading").Event(),
        log_hook=_log,
    )

    print(f"job {record.id}: {args.source} -> {args.target_lang} "
          f"(tts backend: {args.tts_backend or resolve_backend_name(settings)})", flush=True)
    started = time.time()
    store.update(record.id, status="running", stage="ingest")
    store.claim(record.id)
    try:
        result = run_job(ctx, spec)
    except KeyboardInterrupt:
        store.update(record.id, status="canceled", stage="canceled", error="canceled by user")
        print("\ncanceled", file=sys.stderr)
        return 130
    except Exception as exc:
        store.update(record.id, status="failed", stage="failed", error=str(exc))
        store.append_log(record.id, f"job failed: {exc}", level="error")
        print(f"\nfailed: {exc}", file=sys.stderr)
        return 1
    store.update(record.id, status="done", stage="done", progress=1.0, result=result)
    store.append_log(record.id, "job completed")

    elapsed = time.time() - started
    print(f"\nfinished in {elapsed:.1f}s")
    print(json.dumps(result.get("stats", {}), indent=2))
    out_dir = workdir / "output"
    if args.output_dir:
        target = Path(args.output_dir).expanduser()
        target.mkdir(parents=True, exist_ok=True)
        for path in out_dir.iterdir():
            if path.is_file():
                (target / path.name).write_bytes(path.read_bytes())
        out_dir = target
    print("\nartifacts:")
    for path in sorted(out_dir.iterdir()):
        print(f"  {path}")
    return 0


def _cmd_capabilities(args: argparse.Namespace) -> int:
    settings = get_settings()
    from .pipeline.tts import available_backends

    data = {
        "tts_backend": resolve_backend_name(settings),
        "tts_backends_available": available_backends(settings),
        "translator": settings.translator,
        "llm_configured": bool(settings.llm_api_key),
        "data_dir": str(settings.data_dir),
    }
    if args.json:
        print(json.dumps(data, indent=2))
    else:
        for key, value in data.items():
            print(f"{key:28s} {value}")
    return 0


def _cmd_jobs(_: argparse.Namespace) -> int:
    settings = get_settings()
    store = JobStore(settings.db_path)
    for record in store.list(20):
        print(f"{record.id}  {record.status:9s} {record.progress * 100:5.1f}%  "
              f"{record.stage or '-':12s} {record.spec.get('source', '')[:70]}")
    return 0


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.WARNING)
    parser = _build_parser()
    args = parser.parse_args(argv)
    handlers = {"dub": _cmd_dub, "capabilities": _cmd_capabilities, "jobs": _cmd_jobs}
    return handlers[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
