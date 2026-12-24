import time

from fastapi.testclient import TestClient


def _client():
    from app.main import create_app

    return TestClient(create_app())


def test_health_and_capabilities(settings):
    with _client() as client:
        assert client.get("/api/health").json() == {"status": "ok"}
        caps = client.get("/api/capabilities").json()
        assert caps["ffmpeg"] is True
        assert caps["tts_backend"] == "demo"
        assert len(caps["languages"]) == 30
        assert "clone" in caps["voice_modes"]


def test_index_page_served(settings):
    with _client() as client:
        response = client.get("/")
        assert response.status_code == 200
        assert "VoxTube" in response.text


def test_upload_rejects_bad_type(settings):
    with _client() as client:
        response = client.post(
            "/api/uploads",
            files={"file": ("nope.exe", b"data", "application/octet-stream")},
            data={"kind": "media"},
        )
        assert response.status_code == 400


def test_full_job_through_api(settings, sample_media):
    with _client() as client:
        media = client.post(
            "/api/uploads",
            files={"file": ("sample.mp4", sample_media.read_bytes(), "video/mp4")},
            data={"kind": "media"},
        ).json()
        subtitle_path = sample_media.with_suffix(".srt")
        client.post(
            "/api/uploads",
            files={"file": ("sample.srt", subtitle_path.read_bytes(), "text/plain")},
            data={"kind": "subtitle", "group": media["id"]},
        )

        created = client.post(
            "/api/jobs",
            json={
                "source": media["id"],
                "source_lang": "en",
                "target_lang": "id",
                "options": {"voice_mode": "clone"},
            },
        )
        assert created.status_code == 202
        job_id = created.json()["id"]

        deadline = time.time() + 180
        job = {}
        while time.time() < deadline:
            job = client.get(f"/api/jobs/{job_id}").json()
            if job["status"] in {"done", "failed", "canceled"}:
                break
            time.sleep(1)

        assert job["status"] == "done", job.get("error")
        assert job["progress"] == 1.0
        assert job["result"]["stats"]["segments"] == 4
        assert job["logs"]

        files = {item["name"] for item in job["result"]["artifacts"]}
        assert "dubbed.mp4" in files

        download = client.get(f"/api/jobs/{job_id}/files/dubbed.mp4")
        assert download.status_code == 200
        assert len(download.content) > 10_000

        traversal = client.get(f"/api/jobs/{job_id}/files/..%2F..%2Fetc%2Fpasswd")
        assert traversal.status_code == 404

        listing = client.get("/api/jobs").json()
        assert any(item["id"] == job_id for item in listing)


def test_translate_preview_uses_identity(settings):
    with _client() as client:
        response = client.post(
            "/api/preview/translate",
            json={"text": "Good morning", "source_lang": "en", "target_lang": "id"},
        )
        assert response.status_code == 200
        assert response.json()["translated"] == "Good morning"
        assert response.json()["provider"] == "identity"


def test_tts_preview_returns_audio(settings):
    with _client() as client:
        response = client.post(
            "/api/preview/tts",
            json={"text": "Halo dunia", "language": "id", "voice_mode": "design"},
        )
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("audio/wav")
        assert len(response.content) > 1000


def test_job_validation_errors(settings):
    with _client() as client:
        bad_lang = client.post(
            "/api/jobs",
            json={"source": "x", "target_lang": "klingon"},
        )
        assert bad_lang.status_code == 422
        missing = client.get("/api/jobs/doesnotexist")
        assert missing.status_code == 404


def test_local_path_rejected_when_disabled(settings, monkeypatch, sample_media):
    monkeypatch.setenv("VOXTUBE_ALLOW_LOCAL_SOURCES", "0")
    from app.config import reset_settings_cache

    reset_settings_cache()
    with _client() as client:
        response = client.post("/api/jobs", json={"source": str(sample_media), "target_lang": "id"})
        assert response.status_code == 400
        assert "local paths" in response.json()["detail"]


def test_voice_presets_and_preview(settings, sample_media):
    with _client() as client:
        presets = client.get("/api/voice-presets").json()["presets"]
        assert {item["id"] for item in presets} >= {"neutral", "deep", "female"}

        response = client.post(
            "/api/preview/voice-change",
            files={"file": ("sample.mp4", sample_media.read_bytes(), "video/mp4")},
            data={"preset": "female", "pitch_semitones": "3"},
        )
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("audio/wav")
        assert len(response.content) > 10_000


def test_revoice_requires_finished_job(settings, sample_media):
    with _client() as client:
        assert client.post("/api/jobs/missing/revoice", json={"preset": "deep"}).status_code == 404

        created = client.post(
            "/api/jobs",
            json={"source": str(sample_media), "source_lang": "en", "target_lang": "id"},
        ).json()
        neutral = client.post(f"/api/jobs/{created['id']}/revoice", json={"preset": "neutral"})
        assert neutral.status_code in {400, 409}


def test_revoice_produces_new_outputs(settings, sample_media):
    with _client() as client:
        created = client.post(
            "/api/jobs",
            json={"source": str(sample_media), "source_lang": "en", "target_lang": "id"},
        ).json()

        def wait(job_id):
            deadline = time.time() + 180
            while time.time() < deadline:
                job = client.get(f"/api/jobs/{job_id}").json()
                if job["status"] in {"done", "failed", "canceled"}:
                    return job
                time.sleep(1)
            raise AssertionError("job did not finish in time")

        base = wait(created["id"])
        assert base["status"] == "done", base.get("error")

        response = client.post(
            f"/api/jobs/{created['id']}/revoice",
            json={"preset": "deep", "pitch_semitones": -4},
        )
        assert response.status_code == 202
        revoiced = wait(response.json()["id"])

        assert revoiced["status"] == "done", revoiced.get("error")
        assert revoiced["spec"]["options"]["revoice_from"] == created["id"]
        stats = revoiced["result"]["stats"]
        assert stats["revoice_of"] == created["id"]
        assert "deep" in stats["voice_change"]
        assert len(revoiced["result"]["segments"]) == len(base["result"]["segments"])

        names = {item["name"] for item in revoiced["result"]["artifacts"]}
        assert {"dubbed.mp4", "dubbed.wav", "subtitles.bilingual.srt"} <= names
        audio = client.get(f"/api/jobs/{revoiced['id']}/files/dubbed.wav")
        assert audio.status_code == 200 and len(audio.content) > 10_000

        preview = client.post(
            f"/api/jobs/{created['id']}/voice-preview", json={"preset": "female"}
        )
        assert preview.status_code == 200
        assert preview.headers["content-type"].startswith("audio/wav")
        assert len(preview.content) > 10_000
