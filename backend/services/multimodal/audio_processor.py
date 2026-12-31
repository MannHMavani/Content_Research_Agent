import logging
import math
import os
import subprocess
import tempfile
import httpx
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

MAX_WHISPER_BYTES = 25 * 1024 * 1024
SEGMENT_SECONDS = 600
FFMPEG_TIMEOUT_SECONDS = 300
GROQ_TRANSCRIPTIONS_URL = "https://api.groq.com/openai/v1/audio/transcriptions"


def _get_groq_api_key() -> str:
    """Lazily reads GROQ_API_KEY from the environment."""
    key = (os.getenv("GROQ_API_KEY") or "").strip()
    if not key:
        raise RuntimeError("GROQ_API_KEY is not configured.")
    return key


def format_timestamp(seconds: float) -> str:
    """Formats seconds float into MM:SS format."""
    mins = int(seconds // 60)
    secs = int(seconds % 60)
    return f"{mins:02d}:{secs:02d}"


def _transcribe_single_file(
    file_path: str,
    display_filename: str,
    mime_type: str,
    api_key: str,
) -> dict:
    """Uploads a single audio file (<= 25 MB) to Groq Whisper and returns verbose_json."""
    headers = {"Authorization": f"Bearer {api_key}"}
    with open(file_path, "rb") as f:
        files = {"file": (display_filename, f, mime_type)}
        data = {
            "model": "whisper-large-v3-turbo",
            "response_format": "verbose_json",
        }
        print(f"Sending {display_filename} to Groq Whisper for transcription...")
        res = httpx.post(
            GROQ_TRANSCRIPTIONS_URL,
            headers=headers,
            files=files,
            data=data,
            timeout=60,
        )

    if res.status_code != 200:
        raise RuntimeError(
            f"Groq Whisper transcription failed (HTTP {res.status_code}): {res.text}"
        )

    return res.json()


def _chunks_from_whisper_result(
    result_json: dict,
    source_path: str,
    filename: str,
    file_size_kb: float,
    time_offset: float = 0.0,
) -> list:
    """Groups Whisper verbose_json segments into timestamped chunks with an optional offset."""
    chunks = []
    segments = result_json.get("segments", [])

    if not segments:
        full_text = str(result_json.get("text") or "").strip()
        if full_text:
            timestamp_str = format_timestamp(time_offset)
            header = (
                f"Audio Transcription ({filename}) at [{timestamp_str}]:\n{full_text}"
                if time_offset > 0
                else f"Audio Transcription ({filename}):\n{full_text}"
            )
            chunks.append({
                "content": header,
                "metadata": {
                    "source": source_path,
                    "filename": filename,
                    "media_type": "audio",
                    "timestamp": timestamp_str,
                    "start_seconds": float(time_offset),
                    "file_size_kb": file_size_kb,
                },
            })
        return chunks

    current_chunk_text = []
    current_start_seconds = None

    for seg in segments:
        text = str(seg.get("text") or "").strip()
        if not text:
            continue

        start = float(seg.get("start") or 0.0) + time_offset

        if current_start_seconds is None:
            current_start_seconds = start

        current_chunk_text.append(text)

        joined_text = " ".join(current_chunk_text)
        if len(current_chunk_text) >= 3 or len(joined_text) >= 400:
            timestamp_str = format_timestamp(current_start_seconds)
            content_text = (
                f"Audio Transcription ({filename}) at [{timestamp_str}]:\n\"{joined_text}\""
            )
            chunks.append({
                "content": content_text,
                "metadata": {
                    "source": source_path,
                    "filename": filename,
                    "media_type": "audio",
                    "timestamp": timestamp_str,
                    "start_seconds": current_start_seconds,
                    "file_size_kb": file_size_kb,
                },
            })
            current_chunk_text = []
            current_start_seconds = None

    if current_chunk_text:
        joined_text = " ".join(current_chunk_text)
        start_val = current_start_seconds if current_start_seconds is not None else float(time_offset)
        timestamp_str = format_timestamp(start_val)
        content_text = (
            f"Audio Transcription ({filename}) at [{timestamp_str}]:\n\"{joined_text}\""
        )
        chunks.append({
            "content": content_text,
            "metadata": {
                "source": source_path,
                "filename": filename,
                "media_type": "audio",
                "timestamp": timestamp_str,
                "start_seconds": start_val,
                "file_size_kb": file_size_kb,
            },
        })

    return chunks


def _mime_type_for_path(file_path: str) -> str:
    ext = os.path.splitext(file_path)[1].lower()
    if ext == ".wav":
        return "audio/wav"
    if ext == ".m4a":
        return "audio/mp4"
    return "audio/mpeg"


def process_audio_file(file_path: str) -> list:
    """
    Ingests an audio file, transcribes it using Groq's Whisper API (splitting files
    larger than 25 MB via FFmpeg into 10-minute mono 16 kHz MP3 segments), chunks the
    resulting transcription with timestamp mappings, and returns a list of chunk dicts
    ready for indexing.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Audio file not found: {file_path}")

    api_key = _get_groq_api_key()
    filename = os.path.basename(file_path)
    file_size_bytes = os.path.getsize(file_path)
    file_size_kb = round(file_size_bytes / 1024, 2)

    if file_size_bytes <= MAX_WHISPER_BYTES:
        result_json = _transcribe_single_file(
            file_path=file_path,
            display_filename=filename,
            mime_type=_mime_type_for_path(file_path),
            api_key=api_key,
        )
        return _chunks_from_whisper_result(
            result_json=result_json,
            source_path=file_path,
            filename=filename,
            file_size_kb=file_size_kb,
            time_offset=0.0,
        )

    # Lazy import avoids circular dependency with video_processor.py.
    from backend.services.multimodal.video_processor import get_ffmpeg_path

    ffmpeg_path = get_ffmpeg_path()
    chunks = []
    time_offset = 0.0

    with tempfile.TemporaryDirectory() as tmp_dir:
        segment_pattern = os.path.join(tmp_dir, "segment_%03d.mp3")
        cmd = [
            ffmpeg_path, "-y",
            "-i", file_path,
            "-vn",
            "-ac", "1",
            "-ar", "16000",
            "-b:a", "32k",
            "-f", "segment",
            "-segment_time", str(SEGMENT_SECONDS),
            segment_pattern,
        ]
        try:
            subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                check=True,
                timeout=FFMPEG_TIMEOUT_SECONDS,
            )
        except subprocess.CalledProcessError as exc:
            stderr_snippet = (exc.stderr or "").strip()[-300:]
            logger.error(
                "FFmpeg failed splitting %s (exit %s): %s",
                filename,
                exc.returncode,
                stderr_snippet or "<no stderr>",
            )
            detail = f": {stderr_snippet}" if stderr_snippet else ""
            raise RuntimeError(
                f"FFmpeg failed to split audio file {filename} (exit {exc.returncode}){detail}"
            ) from exc

        segment_paths = sorted(
            os.path.join(tmp_dir, name)
            for name in os.listdir(tmp_dir)
            if name.startswith("segment_") and name.endswith(".mp3")
        )
        if not segment_paths:
            raise RuntimeError(f"FFmpeg produced no audio segments for {filename}.")

        for seg_path in segment_paths:
            if os.path.getsize(seg_path) > MAX_WHISPER_BYTES:
                raise ValueError(
                    f"Audio segment {os.path.basename(seg_path)} exceeds Groq Whisper's 25 MB limit."
                )

            result_json = _transcribe_single_file(
                file_path=seg_path,
                display_filename=os.path.basename(seg_path),
                mime_type="audio/mpeg",
                api_key=api_key,
            )
            chunks.extend(
                _chunks_from_whisper_result(
                    result_json=result_json,
                    source_path=file_path,
                    filename=filename,
                    file_size_kb=file_size_kb,
                    time_offset=time_offset,
                )
            )
            raw_duration = result_json.get("duration")
            if (
                isinstance(raw_duration, (int, float))
                and not isinstance(raw_duration, bool)
                and math.isfinite(raw_duration)
                and raw_duration > 0
            ):
                time_offset += float(raw_duration)
            else:
                time_offset += float(SEGMENT_SECONDS)

    return chunks
