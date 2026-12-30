import asyncio
import os
import re
import time
import tempfile
import httpx
from fastapi import HTTPException
from backend.config.settings import settings
from backend.utils.file_paths import allocate_workspace_upload_path, sanitize_filename

from urllib.parse import parse_qs, urlparse


def extract_youtube_video_id(url: str) -> str:
    """Extracts 11-character video ID strictly from official YouTube URL formats (or raw ID)."""
    raw = (url or "").strip()
    if re.fullmatch(r'[0-9A-Za-z_-]{11}', raw):
        return raw

    try:
        parsed = urlparse(raw)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid YouTube URL. Please provide a valid YouTube watch, shorts, or share link.")
    host = (parsed.hostname or "").lower()
    path = parsed.path or ""

    if host == "youtu.be" or host.endswith(".youtu.be"):
        candidate = path.strip("/").split("/")[0] if path.strip("/") else ""
        if re.fullmatch(r'[0-9A-Za-z_-]{11}', candidate):
            return candidate
    elif host == "youtube.com" or host.endswith(".youtube.com"):
        if path.startswith(("/shorts/", "/embed/", "/live/", "/v/")):
            parts = [p for p in path.split("/") if p]
            if len(parts) >= 2 and re.fullmatch(r'[0-9A-Za-z_-]{11}', parts[1]):
                return parts[1]
        v_vals = parse_qs(parsed.query).get("v") or []
        if v_vals and re.fullmatch(r'[0-9A-Za-z_-]{11}', v_vals[0]):
            return v_vals[0]

    raise HTTPException(status_code=400, detail="Invalid YouTube URL. Please provide a valid YouTube watch, shorts, or share link.")

def format_timestamp(seconds: float) -> str:
    """Formats float seconds into HH:MM:SS or MM:SS format."""
    total_secs = int(seconds)
    hours = total_secs // 3600
    mins = (total_secs % 3600) // 60
    secs = total_secs % 60
    if hours > 0:
        return f"{hours:02d}:{mins:02d}:{secs:02d}"
    return f"{mins:02d}:{secs:02d}"

async def fetch_youtube_metadata(video_id: str) -> dict:
    """Fetches video title and channel name via YouTube's public oEmbed API."""
    oembed_url = f"https://www.youtube.com/oembed?url=https://www.youtube.com/watch?v={video_id}&format=json"
    try:
        async with httpx.AsyncClient(timeout=8.0) as client:
            resp = await client.get(oembed_url)
            if resp.status_code == 200:
                data = resp.json()
                return {
                    "title": data.get("title", f"YouTube Video ({video_id})"),
                    "author": data.get("author_name", "YouTube Creator")
                }
    except Exception:
        pass
    return {"title": f"YouTube Video ({video_id})", "author": "Unknown Creator"}

def _fetch_youtube_captions_sync(video_id: str) -> str | None:
    """Blocking helper that fetches and formats official YouTube captions."""
    try:
        from youtube_transcript_api import YouTubeTranscriptApi
        api = YouTubeTranscriptApi()

        snippets = None
        try:
            # First try direct fetch
            snippets = list(api.fetch(video_id))
        except Exception:
            # Fall back to list inspection for alternative language tracks
            try:
                transcript_list = api.list(video_id)
                # Try finding English or auto-generated
                try:
                    t = transcript_list.find_transcript(['en', 'en-US', 'en-GB'])
                    snippets = list(t.fetch())
                except Exception:
                    # Pick first available transcript
                    for t in transcript_list:
                        snippets = list(t.fetch())
                        break
            except Exception:
                snippets = None

        if not snippets:
            return None

        formatted_chunks = []
        current_chunk = []
        current_start = 0.0

        for s in snippets:
            text = getattr(s, 'text', '') if hasattr(s, 'text') else str(s.get('text', ''))
            start = getattr(s, 'start', 0.0) if hasattr(s, 'start') else float(s.get('start', 0.0))

            text = text.replace('\n', ' ').strip()
            if not text:
                continue

            if not current_chunk:
                current_start = start

            current_chunk.append(text)

            # Group into paragraphs roughly every 25 seconds or 45 words
            if (start - current_start >= 25.0) or len(' '.join(current_chunk).split()) >= 45:
                timestamp_str = format_timestamp(current_start)
                formatted_chunks.append(f"**[{timestamp_str}]** {' '.join(current_chunk)}")
                current_chunk = []

        if current_chunk:
            timestamp_str = format_timestamp(current_start)
            formatted_chunks.append(f"**[{timestamp_str}]** {' '.join(current_chunk)}")

        return "\n\n".join(formatted_chunks)
    except Exception as e:
        print(f"Subtitle extraction failed for {video_id}: {e}")
        return None


def _download_and_transcribe_youtube_audio_sync(video_id: str) -> str | None:
    """Blocking helper that downloads YouTube audio via yt-dlp in an isolated temp dir and transcribes via Whisper."""
    with tempfile.TemporaryDirectory(prefix=f"yt_{video_id}_") as temp_dir:
        temp_audio_template = os.path.join(temp_dir, "audio_%(id)s.%(ext)s")
        downloaded_audio_path = None
        try:
            import yt_dlp
            ydl_opts = {
                'format': 'm4a/bestaudio/best',
                'outtmpl': temp_audio_template,
                'max_filesize': 25 * 1024 * 1024,  # Max 25 MB
                'socket_timeout': 30,
                'quiet': True,
                'no_warnings': True,
                'noplaylist': True
            }

            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(f"https://www.youtube.com/watch?v={video_id}", download=True)
                downloaded_audio_path = ydl.prepare_filename(info)

            if downloaded_audio_path and os.path.exists(downloaded_audio_path):
                from backend.services.multimodal.audio_processor import process_audio_file
                audio_chunks = process_audio_file(downloaded_audio_path)
                if audio_chunks:
                    return "\n\n".join(c["content"] for c in audio_chunks)
            return None
        except Exception as e:
            print(f"Audio fallback failed for {video_id}: {e}")
            return None
        finally:
            if downloaded_audio_path and os.path.exists(downloaded_audio_path):
                try:
                    os.remove(downloaded_audio_path)
                except OSError:
                    pass


async def extract_youtube_transcript(url: str, workspace_id: int | None = None) -> tuple[str, str]:
    """
    Extracts transcript from a YouTube video URL using official captions or audio transcription fallback.
    Returns: (clean_filename, file_path)
    """
    video_id = extract_youtube_video_id(url)
    meta = await fetch_youtube_metadata(video_id)
    title = meta["title"]
    author = meta["author"]

    extraction_method = "Official Captions"

    # 1. Attempt Instant Subtitle Extraction via youtube-transcript-api off the event loop
    transcript_text = await asyncio.to_thread(_fetch_youtube_captions_sync, video_id)

    # 2. Fallback: Download audio track with yt-dlp & transcribe with Whisper off the event loop
    if not transcript_text:
        extraction_method = "Groq Whisper Audio AI"
        transcript_text = await asyncio.to_thread(_download_and_transcribe_youtube_audio_sync, video_id)

    if not transcript_text or len(transcript_text.strip()) < 20:
        raise HTTPException(
            status_code=400,
            detail="Unable to extract video transcript. The video may not have subtitles or public audio tracks available."
        )

    # 3. Assemble Markdown Document
    clean_title = title.replace('\n', ' ').strip()
    clean_author = author.replace('\n', ' ').strip()
    canonical_url = f"https://www.youtube.com/watch?v={video_id}"

    markdown_doc = f"""# {clean_title}

> **Platform**: YouTube
> **Channel**: `{clean_author}`
> **Source URL**: [{canonical_url}]({canonical_url})
> **Video ID**: `{video_id}`
> **Ingestion Method**: {extraction_method}
> **Ingested At**: {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}

---

## Video Transcript

{transcript_text}
"""

    # 4. Save to Upload Directory
    safe_slug = re.sub(r'[^a-zA-Z0-9_\-]', '_', clean_title)[:40].strip('_').lower()
    timestamp = int(time.time())
    clean_filename = f"youtube_{video_id}_{safe_slug}_{timestamp}.md"

    if workspace_id is not None:
        clean_filename, file_path = allocate_workspace_upload_path(workspace_id, clean_filename)
    else:
        clean_filename = sanitize_filename(clean_filename)
        os.makedirs(settings.UPLOAD_DIR, exist_ok=True)
        file_path = os.path.join(settings.UPLOAD_DIR, clean_filename)

    with open(file_path, "w", encoding="utf-8") as f:
        f.write(markdown_doc)

    return clean_filename, file_path

