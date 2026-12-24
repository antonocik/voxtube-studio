# AGENTS.md

VoxTube Studio: bilingual YouTube dubbing studio built on VoxCPM2. FastAPI + vanilla JS UI, no build step.

## Commands

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt
uv pip install --python .venv/bin/python --torch-backend=cpu -r requirements-tts.txt  # VoxCPM2 (~5 GB weights, cached)
uv pip install --python .venv/bin/python "faster-whisper>=1.0"                        # ASR fallback

.venv/bin/uvicorn app.main:app --host 0.0.0.0 --port 8000      # UI + API
.venv/bin/python -m app.cli dub "<url|path>" --to id --from en # one-shot CLI
.venv/bin/python -m pytest -q                                  # ~2 min, no model/network needed
```

Tests build their own media with ffmpeg, use the `demo` TTS backend and the `identity` translator
(`tests/conftest.py`), so they run on any machine. Do not add tests that need HF weights or network.

## Layout

- `app/config.py` — all settings come from `VOXTUBE_*` env vars; `get_settings()` is cached, tests reset it with `reset_settings_cache()`.
- `app/main.py` — FastAPI app, REST endpoints, SSE stream, static mount. `_looks_like_local_path` guards local `source` values.
- `app/jobs.py` / `app/store.py` — job manager (thread pool, `max_jobs`), SQLite store with pid-based reaping of jobs orphaned by a restart.
- `app/pipeline/` — `ingest → asr → segment → translate → tts → align → mux`, orchestrated by `runner.run_job`. Each stage logs through `ctx.log` and reports `ctx.progress`.
- `app/pipeline/voicechange.py` — ffmpeg pitch/EQ chain (`rubberband` with formant preservation, falling back to `asetrate`+`atempo`) applied to a finished dub. `runner._run_revoice` re-renders an existing job from its dub track; `dub_track()` picks the audible one (`dub-voiced.wav` before `dub.wav`).
- `app/static/` — `index.html`, `styles.css`, `i18n.js` (id/en dictionary), `app.js` (no framework, SSE-driven).

## Conventions

- Log messages shown in the UI are English; user-facing strings live in `i18n.js` under both `id` and `en`.
- Subprocess calls go through `app/utils.run()` so the exact ffmpeg command is logged and `ToolError` carries stderr.
- Stages must stay tolerant: a missing caption, thumbnail, or `original.mp4` should degrade to a warning, not fail the job.
- `subtitles.<lang>.srt` collides when source == target; the runner skips translation and emits one subtitle artifact in that case.
- Keep the pipeline importable without torch/voxcpm: heavy imports stay inside functions (`_transcribe_with_whisper`, TTS backends).
- Revoice jobs skip ingest/ASR/translate: the UI builds its stage rail from `stagesFor(job)` (`REVOICE_STAGES`) instead of the fixed `STAGES` list.
- `ingest` writes `source/media.json` with the resolved video/audio paths; a revoice job needs it because local-path sources are never copied into the job dir.

## Gotchas

- VoxCPM2 runs on CPU at ~2.5 s/inference step (~3 min for 7 s of speech). Long jobs need a GPU or `VOXTUBE_TTS_BACKEND=http` with vLLM-Omni.
- `faster-whisper` + new PyAV releases break `av.open(..., metadata_errors=...)`; `asr.py` decodes audio with `soundfile` and passes a numpy array instead.
- YouTube increasingly needs a JS runtime: install Deno on `PATH` and set `VOXTUBE_YTDLP_REMOTE_COMPONENTS=ejs:github`. Some videos still return 403; captions failing (429) must never kill a job.
- `[hidden] { display: none !important; }` in `styles.css` is load-bearing: `.field`/`.panel` set `display`, which would otherwise override the `hidden` attribute.
- Static assets are served with `Cache-Control: no-cache` (middleware in `main.py`) so UI edits appear on reload.
