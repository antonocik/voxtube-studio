"""FastAPI app: REST API + SSE progress + the single-page studio UI."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import logging
import shutil
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from . import uploads
from .config import Settings, get_settings
from .jobs import JobManager
from .pipeline.tts import TTSError, TTSRequest, available_backends, resolve_backend_name
from .pipeline.voicechange import PRESETS as VOICE_CHANGE_PRESETS
from .pipeline.voicechange import VoiceChange, apply_voice_change, dub_track
from .schemas import (
    LANGUAGES,
    VOICE_MODES,
    Capabilities,
    JobCreated,
    JobOut,
    JobSpec,
    TranslatePreviewRequest,
    TranslatePreviewResponse,
    TTSPreviewRequest,
    UploadOut,
    VoiceChangeOptions,
)
from .store import JobStore
from .utils import ToolError, have, run

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("voxtube")

STATIC_DIR = Path(__file__).parent / "static"
TERMINAL_STATES = {"done", "failed", "canceled"}


def _whisper_installed() -> bool:
    try:
        return importlib.util.find_spec("faster_whisper") is not None
    except (ImportError, ValueError):
        return False


def _voxcpm_installed() -> bool:
    try:
        return importlib.util.find_spec("voxcpm") is not None
    except (ImportError, ValueError):
        return False


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    store = JobStore(settings.db_path)
    manager = JobManager(settings, store)
    manager.start()
    app.state.settings = settings
    app.state.store = store
    app.state.manager = manager
    try:
        yield
    finally:
        manager.shutdown()


def _looks_like_local_path(source: str) -> bool:
    value = source.strip()
    if not value or value.startswith(("http://", "https://")):
        return False
    return value.startswith(("/", "./", "../", "~")) or Path(value).expanduser().exists()


def create_app() -> FastAPI:
    app = FastAPI(
        title="VoxTube Studio",
        description="Bilingual YouTube dubbing studio powered by VoxCPM",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.middleware("http")
    async def revalidate_static(request: Request, call_next):
        response = await call_next(request)
        if request.url.path.startswith("/static/") or request.url.path == "/":
            response.headers["Cache-Control"] = "no-cache"
        return response

    def settings_of(request: Request) -> Settings:
        return request.app.state.settings

    def store_of(request: Request) -> JobStore:
        return request.app.state.store

    def manager_of(request: Request) -> JobManager:
        return request.app.state.manager

    # --- UI --------------------------------------------------------------
    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/favicon.ico", include_in_schema=False)
    async def favicon():
        icon = STATIC_DIR / "favicon.svg"
        if icon.exists():
            return FileResponse(icon, media_type="image/svg+xml")
        return JSONResponse(status_code=204, content=None)

    # --- meta ------------------------------------------------------------
    @app.get("/api/health")
    async def health() -> dict:
        return {"status": "ok"}

    @app.get("/api/capabilities", response_model=Capabilities)
    async def capabilities(request: Request) -> Capabilities:
        settings = settings_of(request)
        voxcpm = _voxcpm_installed()
        whisper = _whisper_installed()
        backends = available_backends(settings)
        notes: list[str] = []
        if not have("ffmpeg"):
            notes.append("ffmpeg is missing: install it before dubbing")
        if not voxcpm and not settings.tts_http_base:
            notes.append(
                "VoxCPM is not installed here, so the demo voice is used. "
                "Run `uv pip install --torch-backend=cpu voxcpm` for real cloning."
            )
        if not settings.llm_api_key:
            notes.append("No LLM key configured: translation uses the public Google endpoint.")
        if not whisper:
            notes.append("faster-whisper is not installed: videos without captions cannot be transcribed.")
        return Capabilities(
            tts_backend=resolve_backend_name(settings),
            tts_backends_available=backends,
            translator=settings.translator,
            translators_available=(
                (["llm"] if settings.llm_api_key else []) + ["google", "identity"]
            ),
            asr_available=(["sidecar", "youtube"] + (["whisper"] if whisper else [])),
            ffmpeg=have("ffmpeg"),
            ytdlp=importlib.util.find_spec("yt_dlp") is not None,
            voxcpm_installed=voxcpm,
            whisper_installed=whisper,
            llm_configured=bool(settings.llm_api_key),
            max_duration=settings.max_duration,
            voice_modes=list(VOICE_MODES),
            languages=[
                {"code": code, "en": en, "id": id_name} for code, (en, id_name) in LANGUAGES.items()
            ],
            notes=notes,
        )

    # --- uploads ---------------------------------------------------------
    @app.post("/api/uploads", response_model=UploadOut)
    async def create_upload(
        request: Request,
        file: UploadFile = File(...),
        kind: str = Form("media"),
        group: str | None = Form(None),
    ) -> UploadOut:
        if kind not in {"media", "reference", "subtitle"}:
            raise HTTPException(status_code=400, detail="kind must be media, reference or subtitle")
        payload = await file.read()
        try:
            meta = uploads.save_upload(
                settings_of(request),
                filename=file.filename or "upload",
                data=payload,
                kind=kind,
                content_type=file.content_type,
                group=group,
            )
        except uploads.UploadError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return UploadOut(**meta)

    @app.get("/api/uploads/{upload_id}", response_model=UploadOut)
    async def read_upload(request: Request, upload_id: str) -> UploadOut:
        meta = uploads.get_upload(settings_of(request), upload_id)
        if not meta:
            raise HTTPException(status_code=404, detail="upload not found")
        return UploadOut(**meta)

    # --- jobs ------------------------------------------------------------
    @app.post("/api/jobs", response_model=JobCreated, status_code=202)
    async def create_job(request: Request, spec: JobSpec) -> JobCreated:
        manager = manager_of(request)
        store = store_of(request)
        if _looks_like_local_path(spec.source) and not settings_of(request).allow_local_sources:
            raise HTTPException(
                status_code=400,
                detail="local paths are disabled on this server (set VOXTUBE_ALLOW_LOCAL_SOURCES=1)",
            )
        if store.count_active() >= max(4, manager.settings.max_jobs * 4):
            raise HTTPException(status_code=429, detail="too many active jobs, try again shortly")
        record = manager.submit(spec)
        return JobCreated(id=record.id, status=record.status)

    @app.get("/api/jobs", response_model=list[JobOut])
    async def list_jobs(request: Request, limit: int = 30) -> list[JobOut]:
        records = store_of(request).list(limit=max(1, min(limit, 100)))
        return [JobOut(**record.to_dict()) for record in records]

    @app.get("/api/jobs/{job_id}", response_model=JobOut)
    async def get_job(request: Request, job_id: str) -> JobOut:
        record = store_of(request).get(job_id)
        if record is None:
            raise HTTPException(status_code=404, detail="job not found")
        return JobOut(**record.to_dict())

    @app.post("/api/jobs/{job_id}/cancel", response_model=JobOut)
    async def cancel_job(request: Request, job_id: str) -> JobOut:
        manager = manager_of(request)
        if not manager.cancel(job_id):
            raise HTTPException(status_code=404, detail="job not found")
        record = manager.store.get(job_id)
        return JobOut(**record.to_dict())

    @app.delete("/api/jobs/{job_id}", status_code=204)
    async def delete_job(request: Request, job_id: str) -> JSONResponse:
        manager = manager_of(request)
        store = store_of(request)
        record = store.get(job_id)
        if record is None:
            raise HTTPException(status_code=404, detail="job not found")
        if record.status == "running":
            manager.cancel(job_id)
        store.delete(job_id)
        shutil.rmtree(settings_of(request).job_dir(job_id), ignore_errors=True)
        return JSONResponse(status_code=204, content=None)

    @app.get("/api/jobs/{job_id}/events")
    async def job_events(request: Request, job_id: str) -> StreamingResponse:
        store = store_of(request)

        async def stream():
            last_version = -1
            idle = 0
            while True:
                if await request.is_disconnected():
                    break
                record = store.get(job_id)
                if record is None:
                    yield "event: error\ndata: {\"detail\":\"job not found\"}\n\n"
                    break
                if record.version != last_version:
                    last_version = record.version
                    payload = json.dumps(record.to_dict(), ensure_ascii=False)
                    yield f"event: job\ndata: {payload}\n\n"
                    idle = 0
                    if record.status in TERMINAL_STATES:
                        break
                else:
                    idle += 1
                    if idle >= 30:
                        idle = 0
                        yield ": keep-alive\n\n"
                await asyncio.sleep(0.5)

        return StreamingResponse(
            stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.get("/api/jobs/{job_id}/files/{filename}")
    async def job_file(request: Request, job_id: str, filename: str):
        job_dir = settings_of(request).job_dir(job_id).resolve()
        candidate = (job_dir / "output" / filename).resolve()
        if not candidate.is_file():
            candidate = (job_dir / filename).resolve()
        if not candidate.is_file() or not str(candidate).startswith(str(job_dir)):
            raise HTTPException(status_code=404, detail="file not found")
        return FileResponse(candidate, filename=candidate.name)

    # --- previews --------------------------------------------------------
    @app.post("/api/jobs/{job_id}/revoice", response_model=JobCreated, status_code=202)
    async def revoice_job(
        request: Request, job_id: str, payload: VoiceChangeOptions
    ) -> JobCreated:
        manager = manager_of(request)
        record = store_of(request).get(job_id)
        if record is None:
            raise HTTPException(status_code=404, detail="job not found")
        if record.status != "done":
            raise HTTPException(status_code=409, detail="only finished jobs can be re-voiced")
        change = VoiceChange.from_options(payload)
        if change is None or change.is_identity:
            raise HTTPException(status_code=400, detail="choose a voice preset or pitch shift")
        base = JobSpec(**record.spec)
        spec = base.model_copy(
            update={
                "options": base.options.model_copy(
                    update={"voice_change": payload, "revoice_from": job_id}
                )
            }
        )
        created = manager.submit(spec)
        return JobCreated(id=created.id, status=created.status)

    @app.post("/api/jobs/{job_id}/voice-preview")
    async def voice_preview(request: Request, job_id: str, payload: VoiceChangeOptions):
        settings = settings_of(request)
        if store_of(request).get(job_id) is None:
            raise HTTPException(status_code=404, detail="job not found")
        workdir = settings.job_dir(job_id)
        dub = dub_track(workdir)
        if dub is None:
            raise HTTPException(status_code=409, detail="this job has no dub track to preview")
        change = VoiceChange.from_options(payload)
        if change is None or change.is_identity:
            raise HTTPException(status_code=400, detail="choose a voice preset or pitch shift")

        start = 0.0
        manifest = workdir / "output" / "manifest.json"
        if manifest.exists():
            try:
                segments = json.loads(manifest.read_text(encoding="utf-8")).get("segments") or []
                if segments:
                    start = max(0.0, float(segments[0]["start"]))
            except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                start = 0.0

        preview_dir = settings.data_dir / "previews"
        preview_dir.mkdir(parents=True, exist_ok=True)
        clip = preview_dir / f"{uuid.uuid4().hex[:10]}-clip.wav"
        run(
            [
                "ffmpeg", "-hide_banner", "-nostdin", "-y",
                "-ss", f"{start:.3f}", "-t", "6", "-i", str(dub),
                "-c:a", "pcm_s16le", str(clip),
            ]
        )
        out_path = preview_dir / f"{uuid.uuid4().hex[:10]}-preview.wav"
        try:
            apply_voice_change(
                clip,
                out_path,
                change,
                sample_rate=settings.sample_rate,
                log=lambda message: log.info(message),
            )
        except ToolError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        return FileResponse(
            out_path,
            media_type="audio/wav",
            filename="voice-preview.wav",
            headers={"X-Voice-Preset": change.preset},
        )

    @app.get("/api/voice-presets")
    async def voice_presets() -> dict:
        return {
            "presets": [
                {"id": name, "pitch": values["pitch"], "bass": values["bass"], "treble": values["treble"]}
                for name, values in VOICE_CHANGE_PRESETS.items()
            ],
            "formant_preserved": True,
        }

    @app.post("/api/preview/voice-change")
    async def preview_voice_change(
        request: Request,
        file: UploadFile | None = File(default=None),
        upload_id: str | None = Form(default=None),
        preset: str = Form(default="neutral"),
        pitch_semitones: float | None = Form(default=None),
        bass_db: float | None = Form(default=None),
        treble_db: float | None = Form(default=None),
        formant_preserved: bool = Form(default=True),
    ):
        settings = settings_of(request)
        try:
            options = VoiceChangeOptions(
                preset=preset,
                pitch_semitones=pitch_semitones,
                bass_db=bass_db,
                treble_db=treble_db,
                formant_preserved=formant_preserved,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        change = VoiceChange.from_options(options)
        source_path: Path | None = None
        if file is not None:
            preview_dir = settings.data_dir / "previews"
            preview_dir.mkdir(parents=True, exist_ok=True)
            source_path = preview_dir / f"{uuid.uuid4().hex[:10]}{Path(file.filename or '.wav').suffix}"
            source_path.write_bytes(await file.read())
        elif upload_id:
            source_path = uploads.upload_file(settings, upload_id, kind="media")
        if source_path is None or not source_path.exists():
            raise HTTPException(status_code=400, detail="send a file or an upload_id to change")
        out_path = settings.data_dir / "previews" / f"{uuid.uuid4().hex[:10]}-voice.wav"
        try:
            apply_voice_change(
                source_path,
                out_path,
                change,
                sample_rate=settings.sample_rate,
                log=lambda message: log.info(message),
            )
        except ToolError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        return FileResponse(
            out_path,
            media_type="audio/wav",
            filename="voice-change.wav",
            headers={"X-Voice-Preset": change.preset},
        )

    @app.post("/api/preview/translate", response_model=TranslatePreviewResponse)
    async def preview_translate(request: Request, payload: TranslatePreviewRequest) -> TranslatePreviewResponse:
        from .pipeline.translate import build_translator

        translator = build_translator(settings_of(request))
        result = translator.translate([payload.text], payload.source_lang, payload.target_lang)
        return TranslatePreviewResponse(
            text=payload.text,
            translated=result.texts[0],
            provider=result.provider,
            detected_lang=result.detected,
        )

    @app.post("/api/preview/tts")
    async def preview_tts(request: Request, payload: TTSPreviewRequest):
        settings = settings_of(request)
        manager = manager_of(request)
        reference = None
        if payload.voice_mode == "upload" and payload.reference_upload_id:
            reference = uploads.upload_file(settings, payload.reference_upload_id, kind="reference")
            if reference is None:
                raise HTTPException(status_code=400, detail="reference upload not found")
        backend = manager.get_backend()
        preview_dir = settings.data_dir / "previews"
        preview_dir.mkdir(parents=True, exist_ok=True)
        out_path = preview_dir / f"{uuid.uuid4().hex[:10]}.wav"
        try:
            backend.synthesize(
                TTSRequest(
                    text=payload.text,
                    out_path=out_path,
                    reference_wav=reference,
                    voice_description=payload.voice_description,
                    language=payload.language,
                )
            )
        except TTSError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        return FileResponse(
            out_path,
            media_type="audio/wav",
            filename="preview.wav",
            headers={"X-TTS-Backend": backend.name},
        )

    return app


app = create_app()
