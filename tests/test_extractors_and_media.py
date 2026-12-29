import importlib
import os
import re
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest


# ---------------------------------------------------------------------------
# 1. github_extractor.parse_github_repo
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "url,expected_owner,expected_repo",
    [
        ("https://github.com/tiangolo/fastapi", "tiangolo", "fastapi"),
        ("https://github.com/tiangolo/fastapi.git", "tiangolo", "fastapi"),
        ("https://github.com/tiangolo/fastapi/", "tiangolo", "fastapi"),
        ("https://github.com/pytest-dev/pytest", "pytest-dev", "pytest"),
        ("https://github.com/git/git", "git", "git"),
    ],
)
def test_parse_github_repo_preserves_trailing_chars(url, expected_owner, expected_repo):
    from backend.services.extractors.github_extractor import parse_github_repo

    assert parse_github_repo(url) == (expected_owner, expected_repo)


# ---------------------------------------------------------------------------
# 2. web_extractor HTML table -> Markdown conversion
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_web_extractor_converts_table_without_duplicating_cells(tmp_path, monkeypatch):
    from backend.services.extractors import web_extractor

    html = """
    <html>
      <head><title>Pricing Guide</title></head>
      <body>
        <article>
          <h1>Comparison Table</h1>
          <p>Overview paragraph explaining the plans below.</p>
          <table>
            <thead>
              <tr><th>Plan | Tier</th><th>Details</th></tr>
            </thead>
            <tbody>
              <tr>
                <td><p>Starter Alpha</p></td>
                <td><ul><li>Fast\n  sync</li><li>A | B mode</li></ul></td>
              </tr>
              <tr>
                <td>Pro Beta</td>
                <td><p>Unlimited\trows</p></td>
              </tr>
            </tbody>
          </table>
          <p>Closing paragraph after the table.</p>
        </article>
      </body>
    </html>
    """

    monkeypatch.setattr(
        web_extractor,
        "fetch_html_safely",
        AsyncMock(return_value=("https://example.com/pricing", html)),
    )
    monkeypatch.setattr(web_extractor.settings, "UPLOAD_DIR", str(tmp_path))

    _, out_path = await web_extractor.extract_web_article("https://example.com/pricing")
    with open(out_path, encoding="utf-8") as f:
        content = f.read()

    assert r"| Plan \| Tier | Details |" in content
    assert "| --- | --- |" in content
    assert r"| Starter Alpha | Fast sync A \| B mode |" in content
    assert "| Pro Beta | Unlimited rows |" in content

    # Cell inner <p> / <li> contents must not be duplicated outside the Markdown table.
    assert content.count("Starter Alpha") == 1
    assert content.count("Unlimited rows") == 1
    assert content.count("Fast sync") == 1
    assert content.count("Closing paragraph after the table.") == 1


@pytest.mark.asyncio
async def test_web_extractor_preserves_article_inside_layout_table(tmp_path, monkeypatch):
    from backend.services.extractors import web_extractor

    html = """
    <html>
      <head><title>Legacy Layout Page</title></head>
      <body>
        <table class="layout-shell">
          <tr>
            <td>
              <article>
                <p>Lead paragraph inside a layout table wrapper.</p>
                <table>
                  <thead>
                    <tr><th>Metric</th><th>Value</th></tr>
                  </thead>
                  <tbody>
                    <tr><td><p>Latency</p></td><td><p>42 ms</p></td></tr>
                  </tbody>
                </table>
              </article>
            </td>
          </tr>
        </table>
      </body>
    </html>
    """

    monkeypatch.setattr(
        web_extractor,
        "fetch_html_safely",
        AsyncMock(return_value=("https://example.com/legacy", html)),
    )
    monkeypatch.setattr(web_extractor.settings, "UPLOAD_DIR", str(tmp_path))

    _, out_path = await web_extractor.extract_web_article("https://example.com/legacy")
    with open(out_path, encoding="utf-8") as f:
        content = f.read()

    assert "Lead paragraph inside a layout table wrapper." in content
    assert "| Metric | Value |" in content
    assert "| --- | --- |" in content
    assert "| Latency | 42 ms |" in content
    assert content.count("Latency") == 1
    assert content.count("42 ms") == 1


# ---------------------------------------------------------------------------
# 3. youtube_extractor offloads blocking work off the event-loop thread
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_youtube_extractor_runs_blocking_calls_off_event_loop(tmp_path, monkeypatch):
    from backend.services.extractors import youtube_extractor

    main_thread = threading.get_ident()
    observed_threads = {}
    created_audio = tmp_path / "yt_audio_dQw4w9WgXcQ_dQw4w9WgXcQ.m4a"

    monkeypatch.setattr(
        youtube_extractor,
        "fetch_youtube_metadata",
        AsyncMock(return_value={"title": "Async Test", "author": "Tester"}),
    )
    monkeypatch.setattr(youtube_extractor.settings, "UPLOAD_DIR", str(tmp_path))

    class FakeTranscriptApi:
        def fetch(self, video_id):
            observed_threads["captions"] = threading.get_ident()
            raise RuntimeError("No captions")

        def list(self, video_id):
            raise RuntimeError("No caption tracks")

    class FakeYoutubeDL:
        def __init__(self, opts):
            self.opts = opts

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def extract_info(self, url, download=True):
            observed_threads["yt_dlp"] = threading.get_ident()
            created_audio.write_bytes(b"fake-m4a")
            return {"id": "dQw4w9WgXcQ", "ext": "m4a"}

        def prepare_filename(self, info):
            return str(created_audio)

    def fake_process_audio(path):
        observed_threads["whisper"] = threading.get_ident()
        assert os.path.exists(path)
        return [
            {
                "content": "Audio Transcription (file.m4a) at [00:00]:\n\"Hello from fallback transcript.\"",
                "metadata": {"source": path, "filename": os.path.basename(path)},
            }
        ]

    fake_yt_api_mod = SimpleNamespace(YouTubeTranscriptApi=FakeTranscriptApi)
    fake_yt_dlp_mod = SimpleNamespace(YoutubeDL=FakeYoutubeDL)
    fake_audio_mod = SimpleNamespace(process_audio_file=fake_process_audio)

    with patch.dict(
        "sys.modules",
        {
            "youtube_transcript_api": fake_yt_api_mod,
            "yt_dlp": fake_yt_dlp_mod,
            "backend.services.multimodal.audio_processor": fake_audio_mod,
        },
    ):
        _, out_path = await youtube_extractor.extract_youtube_transcript(
            "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
        )

    assert observed_threads["captions"] != main_thread
    assert observed_threads["yt_dlp"] != main_thread
    assert observed_threads["whisper"] != main_thread
    assert not created_audio.exists(), "Downloaded temp audio file must be deleted in finally"
    with open(out_path, encoding="utf-8") as f:
        assert "Hello from fallback transcript." in f.read()


@pytest.mark.asyncio
async def test_youtube_extractor_cleans_temp_audio_on_transcribe_error(tmp_path, monkeypatch):
    from fastapi import HTTPException
    from backend.services.extractors import youtube_extractor

    created_audio = tmp_path / "yt_audio_dQw4w9WgXcQ_fail.m4a"
    monkeypatch.setattr(
        youtube_extractor,
        "fetch_youtube_metadata",
        AsyncMock(return_value={"title": "Fail Test", "author": "Tester"}),
    )

    class FakeTranscriptApi:
        def fetch(self, video_id):
            raise RuntimeError("No captions")

        def list(self, video_id):
            raise RuntimeError("No caption tracks")

    class FakeYoutubeDL:
        def __init__(self, opts):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def extract_info(self, url, download=True):
            created_audio.write_bytes(b"fake-m4a")
            return {"id": "dQw4w9WgXcQ", "ext": "m4a"}

        def prepare_filename(self, info):
            return str(created_audio)

    def failing_process_audio(path):
        raise RuntimeError("Whisper boom")

    with patch.dict(
        "sys.modules",
        {
            "youtube_transcript_api": SimpleNamespace(YouTubeTranscriptApi=FakeTranscriptApi),
            "yt_dlp": SimpleNamespace(YoutubeDL=FakeYoutubeDL),
            "backend.services.multimodal.audio_processor": SimpleNamespace(
                process_audio_file=failing_process_audio
            ),
        },
    ):
        with pytest.raises(HTTPException) as exc_info:
            await youtube_extractor.extract_youtube_transcript(
                "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
            )

    assert exc_info.value.status_code == 400
    assert not created_audio.exists()


# ---------------------------------------------------------------------------
# 4. video_processor portable ffmpeg + unique temp audio path
# ---------------------------------------------------------------------------


def test_video_processor_get_ffmpeg_path_found_and_missing(monkeypatch):
    from backend.services.multimodal import video_processor

    monkeypatch.setattr(video_processor.shutil, "which", lambda name: "/usr/bin/ffmpeg" if name == "ffmpeg" else None)
    assert video_processor.get_ffmpeg_path() == "/usr/bin/ffmpeg"

    monkeypatch.setattr(video_processor.shutil, "which", lambda name: None)
    with pytest.raises(RuntimeError, match="ffmpeg binary not found on PATH"):
        video_processor.get_ffmpeg_path()


def test_video_processor_raises_when_ffmpeg_missing(tmp_path, monkeypatch):
    from backend.services.multimodal import video_processor

    video_file = tmp_path / "clip.mp4"
    video_file.write_bytes(b"video")
    monkeypatch.setattr(video_processor.settings, "STORAGE_DIR", str(tmp_path / "storage"))
    monkeypatch.setattr(video_processor.shutil, "which", lambda name: None)

    with pytest.raises(RuntimeError, match="ffmpeg binary not found on PATH"):
        video_processor.process_video_file(str(video_file))


def test_video_processor_uses_unique_temp_audio_paths_concurrently(tmp_path, monkeypatch):
    from backend.services.multimodal import video_processor

    storage_dir = tmp_path / "storage"
    dir_a = tmp_path / "a"
    dir_b = tmp_path / "b"
    dir_a.mkdir()
    dir_b.mkdir()
    vid_a = dir_a / "meeting.mp4"
    vid_b = dir_b / "meeting.mp4"
    vid_a.write_bytes(b"a")
    vid_b.write_bytes(b"b")

    monkeypatch.setattr(video_processor.settings, "STORAGE_DIR", str(storage_dir))
    monkeypatch.setattr(video_processor.shutil, "which", lambda name: "/custom/bin/ffmpeg")

    recorded_cmds = []
    temp_audio_paths = []
    lock = threading.Lock()
    barrier = threading.Barrier(2)

    def fake_run(cmd, **kwargs):
        with lock:
            recorded_cmds.append(cmd)
        if "-vn" in cmd:
            out_wav = cmd[-1]
            with open(out_wav, "wb") as f:
                f.write(b"wav")
            with lock:
                temp_audio_paths.append(out_wav)
            # Synchronize both workers while their temp audio files exist
            barrier.wait(timeout=5)
        return MagicMock(returncode=0)

    def fake_audio(path):
        assert os.path.exists(path)
        name = os.path.basename(path)
        return [
            {
                "content": f'Audio Transcription ({name}) at [00:00]:\n"spoken words"',
                "metadata": {"source": path, "filename": name, "media_type": "audio"},
            }
        ]

    monkeypatch.setattr(video_processor.subprocess, "run", fake_run)
    monkeypatch.setattr(video_processor, "process_audio_file", fake_audio)

    results = []
    errors = []

    def worker(vpath):
        try:
            results.append(video_processor.process_video_file(str(vpath)))
        except Exception as e:
            errors.append(e)

    t1 = threading.Thread(target=worker, args=(vid_a,))
    t2 = threading.Thread(target=worker, args=(vid_b,))
    t1.start()
    t2.start()
    t1.join(timeout=10)
    t2.join(timeout=10)

    assert not errors
    assert len(temp_audio_paths) == 2
    assert temp_audio_paths[0] != temp_audio_paths[1]
    for p in temp_audio_paths:
        assert re.match(r"meeting_[0-9a-f]{8}_mono\.wav$", os.path.basename(p))
        assert not os.path.exists(p)

    # All ffmpeg invocations used portable get_ffmpeg_path()
    assert all(cmd[0] == "/custom/bin/ffmpeg" for cmd in recorded_cmds)

    # Rewritten transcription header references the original video filename
    for chunks in results:
        assert chunks[0]["metadata"]["filename"] == "meeting.mp4"
        assert chunks[0]["metadata"]["media_type"] == "video"
        assert "Video Transcription (meeting.mp4)" in chunks[0]["content"]


# ---------------------------------------------------------------------------
# 5. audio_processor lazy key, httpx, loud failure, and >25MB splitting
# ---------------------------------------------------------------------------


def test_audio_processor_reads_groq_api_key_lazily(tmp_path, monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setattr("dotenv.load_dotenv", lambda *args, **kwargs: False)
    import backend.services.multimodal.audio_processor as audio_processor

    audio_processor = importlib.reload(audio_processor)
    assert not hasattr(audio_processor, "api_key")

    def fail_if_called(*args, **kwargs):
        raise AssertionError("httpx.post must not be called when GROQ_API_KEY is missing")

    monkeypatch.setattr(audio_processor.httpx, "post", fail_if_called)

    audio_file = tmp_path / "sample.mp3"
    audio_file.write_bytes(b"small-audio")

    # Missing key raises RuntimeError
    with pytest.raises(RuntimeError, match="GROQ_API_KEY is not configured"):
        audio_processor.process_audio_file(str(audio_file))

    # Setting env var AFTER import works without reloading
    monkeypatch.setenv("GROQ_API_KEY", "gsk_late_test_key")
    captured = {}

    def fake_post(url, headers=None, files=None, data=None, timeout=None):
        captured["auth"] = headers["Authorization"]
        captured["timeout"] = timeout
        resp = MagicMock(status_code=200)
        resp.json.return_value = {
            "duration": 5.0,
            "segments": [{"start": 0.0, "text": "Hello lazy key."}],
        }
        return resp

    monkeypatch.setattr(audio_processor.httpx, "post", fake_post)
    chunks = audio_processor.process_audio_file(str(audio_file))

    assert captured["auth"] == "Bearer gsk_late_test_key"
    assert captured["timeout"] == 60
    assert len(chunks) == 1
    assert "Hello lazy key." in chunks[0]["content"]


def test_audio_processor_raises_on_non_200_instead_of_placeholder(tmp_path, monkeypatch):
    from backend.services.multimodal import audio_processor

    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_key")
    audio_file = tmp_path / "broken.wav"
    audio_file.write_bytes(b"small-audio")

    def fake_post(*args, **kwargs):
        resp = MagicMock(status_code=500, text="Internal Server Error")
        return resp

    monkeypatch.setattr(audio_processor.httpx, "post", fake_post)

    with pytest.raises(RuntimeError, match="Groq Whisper transcription failed"):
        audio_processor.process_audio_file(str(audio_file))


def test_audio_processor_splits_large_files_and_offsets_timestamps(tmp_path, monkeypatch):
    from backend.services.multimodal import audio_processor, video_processor

    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_key")
    monkeypatch.setattr(video_processor.shutil, "which", lambda name: "/usr/local/bin/ffmpeg")

    large_file = tmp_path / "long_podcast.wav"
    with open(large_file, "wb") as f:
        f.truncate(audio_processor.MAX_WHISPER_BYTES + 1024)

    captured = {"ffmpeg_cmd": None, "tmp_dir": None, "uploaded": []}

    def fake_run(cmd, **kwargs):
        captured["ffmpeg_cmd"] = cmd
        seg_pattern = cmd[-1]
        seg_dir = os.path.dirname(seg_pattern)
        captured["tmp_dir"] = seg_dir
        os.makedirs(seg_dir, exist_ok=True)
        for idx in range(2):
            with open(os.path.join(seg_dir, f"segment_{idx:03d}.mp3"), "wb") as sf:
                sf.write(b"mp3-segment-data")
        return MagicMock(returncode=0)

    responses = [
        {
            "duration": 598.5,
            "segments": [{"start": 10.0, "text": "Opening remarks in segment one."}],
        },
        {
            "duration": 120.0,
            "segments": [{"start": 5.5, "text": "Follow-up remarks in segment two."}],
        },
    ]

    def fake_post(url, headers=None, files=None, data=None, timeout=None):
        uploaded_name = files["file"][0]
        captured["uploaded"].append(uploaded_name)
        idx = len(captured["uploaded"]) - 1
        resp = MagicMock(status_code=200)
        resp.json.return_value = responses[idx]
        return resp

    monkeypatch.setattr(audio_processor.subprocess, "run", fake_run)
    monkeypatch.setattr(audio_processor.httpx, "post", fake_post)

    chunks = audio_processor.process_audio_file(str(large_file))

    cmd = captured["ffmpeg_cmd"]
    assert cmd is not None
    assert cmd[0] == "/usr/local/bin/ffmpeg"
    assert "-ac" in cmd and cmd[cmd.index("-ac") + 1] == "1"
    assert "-ar" in cmd and cmd[cmd.index("-ar") + 1] == "16000"
    assert "-b:a" in cmd and cmd[cmd.index("-b:a") + 1] == "32k"
    assert "-f" in cmd and cmd[cmd.index("-f") + 1] == "segment"
    assert "-segment_time" in cmd and cmd[cmd.index("-segment_time") + 1] == "600"

    assert captured["uploaded"] == ["segment_000.mp3", "segment_001.mp3"]
    assert len(chunks) == 2

    assert chunks[0]["metadata"]["source"] == str(large_file)
    assert chunks[0]["metadata"]["filename"] == "long_podcast.wav"
    assert chunks[0]["metadata"]["start_seconds"] == pytest.approx(10.0)
    assert chunks[0]["metadata"]["timestamp"] == "00:10"

    # Segment 2 start = 598.5 + 5.5 = 604.0 -> 10:04
    assert chunks[1]["metadata"]["source"] == str(large_file)
    assert chunks[1]["metadata"]["filename"] == "long_podcast.wav"
    assert chunks[1]["metadata"]["start_seconds"] == pytest.approx(604.0)
    assert chunks[1]["metadata"]["timestamp"] == "10:04"
    assert "Audio Transcription (long_podcast.wav) at [10:04]:" in chunks[1]["content"]

    assert captured["tmp_dir"] is not None
    assert not os.path.exists(captured["tmp_dir"]), "Temporary segment directory must be cleaned up"


def test_audio_processor_split_falls_back_to_600s_when_duration_missing(tmp_path, monkeypatch):
    from backend.services.multimodal import audio_processor, video_processor

    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_key")
    monkeypatch.setattr(video_processor.shutil, "which", lambda name: "/usr/local/bin/ffmpeg")

    large_file = tmp_path / "no_duration.mp3"
    with open(large_file, "wb") as f:
        f.truncate(audio_processor.MAX_WHISPER_BYTES + 1)

    def fake_run(cmd, **kwargs):
        seg_dir = os.path.dirname(cmd[-1])
        for idx in range(2):
            with open(os.path.join(seg_dir, f"segment_{idx:03d}.mp3"), "wb") as sf:
                sf.write(b"data")
        return MagicMock(returncode=0)

    call_count = {"n": 0}

    def fake_post(url, headers=None, files=None, data=None, timeout=None):
        idx = call_count["n"]
        call_count["n"] += 1
        resp = MagicMock(status_code=200)
        resp.json.return_value = {
            "segments": [{"start": 2.0, "text": f"Part {idx}"}],
        }
        return resp

    monkeypatch.setattr(audio_processor.subprocess, "run", fake_run)
    monkeypatch.setattr(audio_processor.httpx, "post", fake_post)

    chunks = audio_processor.process_audio_file(str(large_file))
    assert chunks[0]["metadata"]["start_seconds"] == pytest.approx(2.0)
    assert chunks[1]["metadata"]["start_seconds"] == pytest.approx(602.0)
    assert chunks[1]["metadata"]["timestamp"] == "10:02"


def test_audio_processor_raises_value_error_if_segment_exceeds_limit(tmp_path, monkeypatch):
    from backend.services.multimodal import audio_processor, video_processor

    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_key")
    monkeypatch.setattr(video_processor.shutil, "which", lambda name: "/usr/local/bin/ffmpeg")

    large_file = tmp_path / "huge.wav"
    with open(large_file, "wb") as f:
        f.truncate(audio_processor.MAX_WHISPER_BYTES + 10)

    def fake_run(cmd, **kwargs):
        seg_dir = os.path.dirname(cmd[-1])
        with open(os.path.join(seg_dir, "segment_000.mp3"), "wb") as sf:
            sf.truncate(audio_processor.MAX_WHISPER_BYTES + 1)
        return MagicMock(returncode=0)

    monkeypatch.setattr(audio_processor.subprocess, "run", fake_run)

    with pytest.raises(ValueError, match="25 MB"):
        audio_processor.process_audio_file(str(large_file))


def test_audio_processor_handles_null_segment_start(tmp_path, monkeypatch):
    from backend.services.multimodal import audio_processor

    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_key")
    audio_file = tmp_path / "null_start.mp3"
    audio_file.write_bytes(b"small-audio")

    def fake_post(*args, **kwargs):
        resp = MagicMock(status_code=200)
        resp.json.return_value = {
            "duration": 5.0,
            "segments": [{"start": None, "text": "Null start segment."}],
        }
        return resp

    monkeypatch.setattr(audio_processor.httpx, "post", fake_post)
    chunks = audio_processor.process_audio_file(str(audio_file))

    assert len(chunks) == 1
    assert chunks[0]["metadata"]["start_seconds"] == pytest.approx(0.0)
    assert chunks[0]["metadata"]["timestamp"] == "00:00"


def test_audio_processor_ffmpeg_failure_surfaces_bounded_stderr(tmp_path, monkeypatch):
    import subprocess
    from backend.services.multimodal import audio_processor, video_processor

    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_key")
    monkeypatch.setattr(video_processor.shutil, "which", lambda name: "/usr/local/bin/ffmpeg")

    large_file = tmp_path / "bad_split.wav"
    with open(large_file, "wb") as f:
        f.truncate(audio_processor.MAX_WHISPER_BYTES + 10)

    captured_kwargs = {}
    long_stderr = "X" * 400 + "TAIL_ERROR_MARKER"

    def fake_run(cmd, **kwargs):
        captured_kwargs.update(kwargs)
        raise subprocess.CalledProcessError(returncode=1, cmd=cmd, stderr=long_stderr)

    monkeypatch.setattr(audio_processor.subprocess, "run", fake_run)

    with pytest.raises(RuntimeError, match="TAIL_ERROR_MARKER") as exc_info:
        audio_processor.process_audio_file(str(large_file))

    assert captured_kwargs.get("capture_output") is True
    assert captured_kwargs.get("text") is True
    assert "TAIL_ERROR_MARKER" in str(exc_info.value)
    assert "X" * 301 not in str(exc_info.value)
