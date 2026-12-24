"""Background job manager: queue, worker threads, cancellation, shared TTS backend."""

from __future__ import annotations

import logging
import queue
import threading
import traceback
from pathlib import Path
from typing import Callable

from .config import Settings
from .pipeline.runner import JobCanceled, JobContext, run_job
from .pipeline.tts import TTSBackend, build_backend, resolve_backend_name
from .schemas import JobSpec
from .store import JobRecord, JobStore

log = logging.getLogger("voxtube.jobs")


class JobManager:
    def __init__(self, settings: Settings, store: JobStore):
        self.settings = settings
        self.store = store
        self.queue: "queue.Queue[str]" = queue.Queue()
        self._cancel_events: dict[str, threading.Event] = {}
        self._lock = threading.Lock()
        self._backends: dict[str, TTSBackend] = {}
        self._threads: list[threading.Thread] = []
        self._stopping = threading.Event()

    # --- lifecycle -------------------------------------------------------
    def start(self) -> None:
        orphans = self.store.mark_orphans_failed()
        if orphans:
            log.warning("marked %s interrupted job(s) as failed", orphans)
        for index in range(self.settings.max_jobs):
            thread = threading.Thread(target=self._worker, name=f"voxtube-worker-{index}", daemon=True)
            thread.start()
            self._threads.append(thread)
        log.info("job manager started with %s worker(s)", len(self._threads))

    def shutdown(self) -> None:
        self._stopping.set()
        for event in self._cancel_events.values():
            event.set()
        for backend in self._backends.values():
            try:
                backend.close()
            except Exception:
                pass
        self._backends.clear()

    # --- public API ------------------------------------------------------
    def submit(self, spec: JobSpec) -> JobRecord:
        record = self.store.create(spec.model_dump())
        self._cancel_events[record.id] = threading.Event()
        self.queue.put(record.id)
        self.store.append_log(record.id, f"job queued: {spec.source} -> {spec.target_lang}")
        return record

    def cancel(self, job_id: str) -> bool:
        event = self._cancel_events.get(job_id)
        record = self.store.get(job_id)
        if record is None:
            return False
        if event is not None:
            event.set()
        if record.status == "queued":
            self.store.update(job_id, status="canceled", stage="canceled", error="canceled before start")
        self.store.append_log(job_id, "cancel requested", level="warning")
        return True

    def get_backend(self, name: str | None = None) -> TTSBackend:
        key = (name or resolve_backend_name(self.settings)).lower()
        with self._lock:
            backend = self._backends.get(key)
            if backend is None:
                backend = build_backend(self.settings, log=lambda m: log.info(m), name=key)
                self._backends[key] = backend
            return backend

    def is_running(self, job_id: str) -> bool:
        return job_id in self._cancel_events

    # --- worker ----------------------------------------------------------
    def _worker(self) -> None:
        while not self._stopping.is_set():
            try:
                job_id = self.queue.get(timeout=0.5)
            except queue.Empty:
                continue
            try:
                self._run(job_id)
            except Exception:  # pragma: no cover - defensive
                log.exception("worker crashed on job %s", job_id)
            finally:
                self.queue.task_done()
                self._cancel_events.pop(job_id, None)

    def _run(self, job_id: str) -> None:
        record = self.store.get(job_id)
        if record is None:
            return
        if record.status in {"canceled", "failed", "done"}:
            return

        spec = JobSpec.model_validate(record.spec)
        cancel_event = self._cancel_events.setdefault(job_id, threading.Event())
        workdir = Path(self.settings.job_dir(job_id))

        settings = self.settings
        if spec.options.max_duration:
            import dataclasses

            settings = dataclasses.replace(settings, max_duration=spec.options.max_duration)

        backend: TTSBackend | None = None
        if spec.options.tts_backend != "demo":
            try:
                backend = self.get_backend(spec.options.tts_backend)
            except Exception as exc:
                self.store.append_log(job_id, f"could not prepare TTS backend: {exc}", level="error")

        ctx = JobContext(
            job_id=job_id,
            workdir=workdir,
            settings=settings,
            store=self.store,
            cancel_event=cancel_event,
            backend=backend,
        )
        self.store.update(job_id, status="running", stage="ingest", progress=0.0, error=None)
        self.store.claim(job_id)
        try:
            result = run_job(ctx, spec)
            if cancel_event.is_set():
                raise JobCanceled("job canceled by user")
            self.store.update(job_id, status="done", stage="done", progress=1.0, result=result)
            self.store.append_log(job_id, "job completed")
        except JobCanceled:
            self.store.update(job_id, status="canceled", stage="canceled", error="canceled by user")
            self.store.append_log(job_id, "job canceled", level="warning")
        except Exception as exc:
            message = str(exc) or exc.__class__.__name__
            log.exception("job %s failed", job_id)
            self.store.update(job_id, status="failed", stage="failed", error=message)
            self.store.append_log(job_id, f"job failed: {message}", level="error")
            if log.isEnabledFor(logging.DEBUG):
                self.store.append_log(job_id, traceback.format_exc(), level="debug")
