import pytest

from app import uploads


def test_save_and_read_upload(settings):
    meta = uploads.save_upload(settings, filename="clip.mp4", data=b"1234", kind="media")
    assert meta["id"]
    assert uploads.get_upload(settings, meta["id"])["filename"] == "clip.mp4"
    assert uploads.upload_file(settings, meta["id"]).read_bytes() == b"1234"


def test_rejects_unknown_extension(settings):
    with pytest.raises(uploads.UploadError):
        uploads.save_upload(settings, filename="evil.exe", data=b"x", kind="media")


def test_grouped_uploads_share_a_directory(settings):
    media = uploads.save_upload(settings, filename="clip.mp4", data=b"video", kind="media")
    subtitle = uploads.save_upload(
        settings, filename="clip.srt", data=b"1\n", kind="subtitle", group=media["id"]
    )
    assert subtitle["id"] == media["id"]
    directory = settings.uploads_dir / media["id"]
    assert {path.name for path in directory.iterdir()} == {"clip.mp4", "clip.srt", "meta.json"}


def test_clean_filename_blocks_traversal(settings):
    meta = uploads.save_upload(settings, filename="../../etc/passwd.mp4", data=b"x", kind="media")
    assert meta["filename"] == "passwd.mp4"
