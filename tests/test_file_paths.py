import os
import pytest
from fastapi import HTTPException

from backend.utils.file_paths import (
    sanitize_filename,
    get_workspace_upload_dir,
    get_workspace_frames_dir,
    allocate_workspace_upload_path,
    resolve_within_directory,
    parse_storage_request_path,
)


def test_sanitize_filename_strips_dirs_and_control_chars():
    assert sanitize_filename("../../etc/passwd") == "passwd"
    assert sanitize_filename("..\\..\\secret.pdf") == "secret.pdf"
    assert sanitize_filename("my\x00report'\"<>.pdf") == "myreport.pdf"
    assert sanitize_filename("...") == "file"
    assert sanitize_filename("") == "file"
    assert sanitize_filename(".", fallback="doc") == "doc"
    assert sanitize_filename("..", fallback="doc") == "doc"
    # Long filename is truncated to <= 180 chars while preserving extension
    long_name = ("a" * 220) + ".pdf"
    sanitized_long = sanitize_filename(long_name)
    assert len(sanitized_long) <= 180
    assert sanitized_long.endswith(".pdf")


def test_allocate_workspace_upload_path_isolates_workspace_and_preserves_basename(tmp_path, monkeypatch):
    from backend.config.settings import settings

    monkeypatch.setattr(settings, "UPLOAD_DIR", str(tmp_path))
    name1, path1 = allocate_workspace_upload_path(1, "../report.pdf")
    name2, path2 = allocate_workspace_upload_path(2, "report.pdf")
    name3, path3 = allocate_workspace_upload_path(1, "report.pdf")
    assert name1 == name2 == name3 == "report.pdf"
    assert f"{os.sep}ws_1{os.sep}" in path1
    assert f"{os.sep}ws_2{os.sep}" in path2
    assert path1 != path3  # distinct uuid8 subdir prevents same-workspace overwrite
    assert os.path.isdir(os.path.dirname(path1))

    # create_dir=False does not create slot directory
    name4, path4 = allocate_workspace_upload_path(3, "notes.txt", create_dir=False)
    assert name4 == "notes.txt"
    assert f"{os.sep}ws_3{os.sep}" in path4
    assert not os.path.exists(os.path.dirname(path4))


def test_workspace_dirs_validate_positive_id_and_resolve(tmp_path, monkeypatch):
    from backend.config.settings import settings

    monkeypatch.setattr(settings, "UPLOAD_DIR", str(tmp_path / "uploads"))
    monkeypatch.setattr(settings, "STORAGE_DIR", str(tmp_path))

    assert get_workspace_upload_dir(42) == os.path.join(str(tmp_path / "uploads"), "ws_42")
    assert get_workspace_frames_dir(42) == os.path.join(str(tmp_path), "extracted_frames", "ws_42")

    for bad_id in [0, -1, True, False, "1; rm -rf /", None]:
        with pytest.raises((ValueError, TypeError, HTTPException)):
            get_workspace_upload_dir(bad_id)  # type: ignore[arg-type]
        with pytest.raises((ValueError, TypeError, HTTPException)):
            get_workspace_frames_dir(bad_id)  # type: ignore[arg-type]


def test_resolve_within_directory_blocks_traversal_and_symlink(tmp_path):
    base = tmp_path / "uploads"
    base.mkdir()
    nested = base / "ws_1" / "abc12345"
    nested.mkdir(parents=True)
    good_file = nested / "doc.pdf"
    good_file.write_text("ok")

    outside = tmp_path / "secret.db"
    outside.write_text("secret")
    link = base / "evil.pdf"
    link.symlink_to(outside)

    resolved = resolve_within_directory(str(base), "ws_1/abc12345/doc.pdf")
    assert resolved == os.path.realpath(str(good_file))

    with pytest.raises(HTTPException) as exc:
        resolve_within_directory(str(base), "../secret.db")
    assert exc.value.status_code == 403

    with pytest.raises(HTTPException) as exc:
        resolve_within_directory(str(base), str(link))
    assert exc.value.status_code == 403

    for bad_rel in ["", ".", "a\x00b.pdf", "ws_1\\doc.pdf", str(base)]:
        with pytest.raises(HTTPException) as exc:
            resolve_within_directory(str(base), bad_rel)
        assert exc.value.status_code == 403


def test_parse_storage_request_path_blocks_double_encoding_and_db_dirs():
    for bad in [
        "",
        "local_db/documents.db",
        "vector_db/chroma.sqlite3",
        "temp/audio.wav",
        "../main.py",
        "%2e%2e/main.py",
        "%252e%252e/main.py",
        "uploads\\..\\local_db\\documents.db",
        "uploads%5c..%5clocal_db%5cdocuments.db",
        "uploads/a\x00.pdf",
        "uploads/a%00.pdf",
        "uploads/a%2500.pdf",
        "/etc/passwd",
        "%2fetc%2fpasswd",
        "uploads/",
        "uploads/..",
        "uploads/ws_1/../secret.pdf",
    ]:
        with pytest.raises(HTTPException) as exc:
            parse_storage_request_path(bad)
        assert exc.value.status_code == 403

    assert parse_storage_request_path("uploads/ws_1/abc12345/doc.pdf") == ("uploads", "ws_1/abc12345/doc.pdf")
    assert parse_storage_request_path("extracted_frames/ws_1/frame_001.jpg") == ("extracted_frames", "ws_1/frame_001.jpg")
    assert parse_storage_request_path("photo.jpg") == ("", "photo.jpg")
