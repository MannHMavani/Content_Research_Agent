import os
import shutil
import subprocess
import glob
import uuid
import logging
from backend.config.settings import settings
from backend.services.multimodal.audio_processor import process_audio_file, format_timestamp
from backend.services.multimodal.image_processor import caption_image_with_vision
from backend.utils.file_paths import get_workspace_frames_dir

logger = logging.getLogger(__name__)
FFMPEG_TIMEOUT_SECONDS = 300


def get_ffmpeg_path() -> str:
    """Returns the ffmpeg binary path from PATH, or raises RuntimeError if missing."""
    ffmpeg_path = shutil.which("ffmpeg")
    if not ffmpeg_path:
        raise RuntimeError(
            "ffmpeg binary not found on PATH. Install ffmpeg to process video files."
        )
    return ffmpeg_path

def process_video_file(file_path: str, workspace_id: int | None = None) -> list:
    """
    Ingests a video file, extracts mono audio and transcribes it via Whisper,
    extracts visual keyframes every 10 seconds and captions them via local BLIP,
    and returns a combined list of search-indexable chunk dicts.
    
    Returns:
        List of dicts, each with 'content' (str) and 'metadata' (dict).
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Video file not found: {file_path}")
        
    filename = os.path.basename(file_path)
    file_size_kb = round(os.path.getsize(file_path) / 1024, 2)
    
    # 1. Setup paths inside the persistent storage
    temp_dir = os.path.join(settings.STORAGE_DIR, "temp")
    if workspace_id is not None:
        frames_dir = get_workspace_frames_dir(workspace_id)
        ws_segment = f"{os.path.basename(frames_dir)}/"
    else:
        frames_dir = os.path.join(settings.STORAGE_DIR, "extracted_frames")
        ws_segment = ""
    os.makedirs(temp_dir, exist_ok=True)
    os.makedirs(frames_dir, exist_ok=True)
    
    base_name_no_ext = os.path.splitext(filename)[0]
    temp_audio_filename = f"{base_name_no_ext}_{uuid.uuid4().hex[:8]}_mono.wav"
    temp_audio_path = os.path.join(temp_dir, temp_audio_filename)
    ffmpeg_path = get_ffmpeg_path()
    
    chunks = []
    
    # 2. Extract audio track using FFmpeg (Mono 16kHz WAV is fast and perfect for Whisper)
    try:
        print(f"Extracting audio from video: {filename}...")
        ffmpeg_audio_cmd = [
            ffmpeg_path, "-y",
            "-i", file_path,
            "-vn",
            "-ar", "16000",
            "-ac", "1",
            temp_audio_path
        ]
        subprocess.run(
            ffmpeg_audio_cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
            timeout=FFMPEG_TIMEOUT_SECONDS,
        )
        
        # Transcribe using our audio processor
        audio_chunks = process_audio_file(temp_audio_path)
        
        # Rewrite the metadata to reference the original video
        for chunk in audio_chunks:
            chunk["metadata"]["source"] = file_path
            chunk["metadata"]["filename"] = filename
            chunk["metadata"]["media_type"] = "video"
            chunk["content"] = chunk["content"].replace(
                f"Audio Transcription ({temp_audio_filename})",
                f"Video Transcription ({filename})",
            )
        
        chunks.extend(audio_chunks)
            
    except Exception as e:
        print(f"Failed to extract/transcribe audio track for video {filename}: {e}")
        
    # Cleanup temp audio file
    if os.path.exists(temp_audio_path):
        try:
            os.remove(temp_audio_path)
        except Exception:
            pass

    # 3. Extract up to 3 visual keyframes (1 every 10s) into a unique slot directory
    slot_id = uuid.uuid4().hex[:8]
    slot_dir = os.path.join(frames_dir, slot_id) if workspace_id is not None else frames_dir
    frame_ws_segment = f"{ws_segment}{slot_id}/" if workspace_id is not None else ws_segment
    os.makedirs(slot_dir, exist_ok=True)
    # Escape '%' in filename so FFmpeg never interprets user filenames as strftime/format specifiers
    safe_frame_base = base_name_no_ext.replace("%", "%%")
    try:
        logger.info("Extracting visual keyframes from video: %s", filename)
        frame_pattern = os.path.join(slot_dir, f"{safe_frame_base}_frame_%03d.jpg")

        ffmpeg_frame_cmd = [
            ffmpeg_path, "-y",
            "-i", file_path,
            "-vf", "fps=1/10",  # Extract 1 frame every 10 seconds
            "-frames:v", "3",   # Cap output at 3 keyframes so extra JPEGs never leak on disk
            "-q:v", "2",        # High quality JPG
            frame_pattern
        ]
        subprocess.run(
            ffmpeg_frame_cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
            timeout=FFMPEG_TIMEOUT_SECONDS,
        )

        # 4. Describe extracted keyframes concurrently (escape glob metacharacters in filename)
        escaped_base = glob.escape(base_name_no_ext)
        extracted_frames = sorted(glob.glob(os.path.join(slot_dir, f"{escaped_base}_frame_*.jpg")))[:3]
        
        import concurrent.futures
        from urllib.parse import quote

        def process_single_frame(frame_data):
            idx, frame_path = frame_data
            seconds = idx * 10
            timestamp_str = format_timestamp(seconds)
            
            try:
                logger.info("Captioning frame %s (%s)...", idx + 1, timestamp_str)
                caption = caption_image_with_vision(frame_path)
            except Exception as e:
                logger.warning("Vision API fallback on frame %s (%s). Using OCR...", frame_path, e)
                from backend.services.multimodal.image_processor import extract_text_via_local_ocr
                caption = extract_text_via_local_ocr(frame_path)
                
            relative_frame_url = f"/storage/extracted_frames/{frame_ws_segment}{quote(os.path.basename(frame_path))}"
            content_text = (
                f"Video Visual Frame ({filename}) at [{timestamp_str}]:\n"
                f"Frame Image URL: {relative_frame_url}\n"
                f"Visual Scene Description: \"{caption}\""
            )
            
            return {
                "content": content_text,
                "metadata": {
                    "source": file_path,
                    "filename": filename,
                    "media_type": "video",
                    "timestamp": timestamp_str,
                    "start_seconds": float(seconds),
                    "frame_idx": idx + 1,
                    "frame_path": frame_path,
                    "frame_url": relative_frame_url,
                    "caption": caption
                }
            }

        if extracted_frames:
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(extracted_frames)) as executor:
                frame_chunks = list(executor.map(process_single_frame, enumerate(extracted_frames)))
                chunks.extend(frame_chunks)
        elif workspace_id is not None and os.path.isdir(slot_dir) and not os.listdir(slot_dir):
            os.rmdir(slot_dir)
            
    except Exception as e:
        logger.warning("Failed to extract/caption visual keyframes for video %s: %s", filename, e)
        if workspace_id is not None and os.path.isdir(slot_dir) and not os.listdir(slot_dir):
            try:
                os.rmdir(slot_dir)
            except OSError:
                pass
        
    # If both failed, ensure at least a base document index is created
    if not chunks:
        chunks.append({
            "content": f"Video File: {filename}\nIngestion complete. Transcripts and keyframes unavailable.",
            "metadata": {
                "source": file_path,
                "filename": filename,
                "media_type": "video",
                "timestamp": "00:00",
                "start_seconds": 0.0,
                "file_size_kb": file_size_kb
            }
        })
        
    print(f"Video {filename} processed into {len(chunks)} multimodal chunks.")
    return chunks
