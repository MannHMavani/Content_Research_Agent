import logging
import os
import shutil
import asyncio
from fastapi import HTTPException
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores.utils import filter_complex_metadata
from backend.database.database import add_documents, add_triplets, delete_documents_by_ids
from backend.config.settings import settings
from backend.utils.file_paths import (
    get_workspace_frames_dir,
    get_workspace_upload_dir,
    resolve_within_directory,
)

logger = logging.getLogger(__name__)

def get_loader_for_file(file_path: str):
    ext = os.path.splitext(file_path)[1].lower()
    from langchain_community.document_loaders import (
        PyPDFLoader, Docx2txtLoader, TextLoader, UnstructuredExcelLoader, UnstructuredPowerPointLoader, UnstructuredMarkdownLoader, CSVLoader
    )
    if ext == ".pdf": return PyPDFLoader(file_path)
    elif ext == ".docx": return Docx2txtLoader(file_path)
    elif ext in [".txt", ".md"]: return TextLoader(file_path, encoding="utf-8")
    elif ext == ".csv": return CSVLoader(file_path)
    elif ext in [".xlsx", ".xls"]: return UnstructuredExcelLoader(file_path, mode="elements")
    elif ext == ".pptx": return UnstructuredPowerPointLoader(file_path, mode="elements")
    else: raise ValueError(f"Unsupported file type: {ext}")

async def async_extract_triplets_from_text(text: str) -> list:
    from backend.services.llm import get_llm
    from langchain_core.prompts import PromptTemplate
    import re
    import json

    llm = get_llm(streaming=False)
    prompt = PromptTemplate.from_template(
        """Extract relationships from text in the form of triplets: (Subject, Predicate, Object).
Output ONLY a JSON list:
[
  {{"subject": "Entity A", "predicate": "relationship", "object": "Entity B"}}
]

Text: {text}
"""
    )
    chain = prompt | llm
    try:
        # Limit token count to prevent rate limits
        response = await chain.ainvoke({"text": text[:500]})
        response_text = getattr(response, "content", str(response))
        
        # 1. Strip reasoning / thinking tags if present
        response_text = re.sub(r'<think>.*?</think>', '', response_text, flags=re.DOTALL).strip()
        
        # 2. Extract JSON code block if wrapped in markdown
        json_match = re.search(r'```(?:json)?\s*(\[.*?\]|\{.*?\})\s*```', response_text, re.DOTALL)
        if json_match:
            raw_json = json_match.group(1).strip()
        else:
            array_match = re.search(r'(\[\s*\{.*?\}\s*\])', response_text, re.DOTALL)
            if array_match:
                raw_json = array_match.group(1).strip()
            else:
                obj_match = re.search(r'(\{.*?\})', response_text, re.DOTALL)
                raw_json = obj_match.group(1).strip() if obj_match else response_text

        try:
            data = json.loads(raw_json)
        except Exception:
            individual_objs = re.findall(r'\{\s*"subject"\s*:\s*".*?"\s*,\s*"predicate"\s*:\s*".*?"\s*,\s*"object"\s*:\s*".*?"\s*\}', response_text, re.DOTALL)
            if individual_objs:
                data = [json.loads(o) for o in individual_objs]
            else:
                data = []

        results = data if isinstance(data, list) else [data]
        
        triplets = []
        for item in results:
            if isinstance(item, dict):
                s = item.get("subject")
                p = item.get("predicate")
                o = item.get("object")
                if s and p and o:
                    triplets.append((str(s).strip(), str(p).strip(), str(o).strip()))
        return triplets
    except Exception as e:
        if "429" not in str(e):
            print(f"Failed to extract triplets: {e}")
        return []


def extract_triplets_from_text(text: str) -> list:
    import asyncio
    try:
        loop = asyncio.get_event_loop()
    except RuntimeError:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
    if loop.is_running():
        import concurrent.futures
        with concurrent.futures.ThreadPoolExecutor() as pool:
            return pool.submit(lambda: asyncio.run(async_extract_triplets_from_text(text))).result()
    else:
        return loop.run_until_complete(async_extract_triplets_from_text(text))



def extract_and_caption_pdf_images(file_path: str) -> list:
    import fitz
    from langchain_core.documents import Document
    from backend.services.multimodal.image_processor import caption_image_with_vision
    import tempfile
    import concurrent.futures
    import uuid
    
    doc_chunks = []
    doc = None
    extracted_image_tasks = []
    try:
        doc = fitz.open(file_path)
        filename = os.path.basename(file_path)
        temp_dir = tempfile.gettempdir()
        
        seen_xrefs = set()
        image_count = 0
        
        for page_num in range(len(doc)):
            page = doc[page_num]
            image_list = page.get_images(full=True)
            
            for img_idx, img_info in enumerate(image_list):
                xref = img_info[0]
                # Avoid processing the same image object (e.g. repeated logo/header) multiple times
                if xref in seen_xrefs:
                    continue
                seen_xrefs.add(xref)

                base_image = doc.extract_image(xref)
                # Skip tiny icons, bullets, or decorative spacers (< 50x50 px)
                width = base_image.get("width", 0)
                height = base_image.get("height", 0)
                if width < 50 or height < 50:
                    continue

                image_bytes = base_image["image"]
                image_ext = base_image["ext"]
                
                # Use a unique UUID to prevent file name collisions and worker deletion race conditions
                unique_suffix = uuid.uuid4().hex[:8]
                temp_image_path = os.path.join(temp_dir, f"extracted_pdf_img_{unique_suffix}_{xref}.{image_ext}")
                with open(temp_image_path, "wb") as f:
                    f.write(image_bytes)
                
                extracted_image_tasks.append((page_num + 1, xref, temp_image_path))
                image_count += 1
                if image_count >= 8:  # Process up to 8 primary images for fast ingestion
                    break
            
            if image_count >= 8:
                break

        def process_pdf_image(item):
            page_no, xref, img_path = item
            try:
                print(f"Captioning PDF page {page_no} image {xref} in parallel...")
                caption = caption_image_with_vision(img_path)
                content_text = (
                    f"PDF Document Visual Component (from {filename}, Page {page_no}):\n"
                    f"Visual Scene Description: \"{caption}\""
                )
                return Document(
                    page_content=content_text,
                    metadata={
                        "source": file_path,
                        "filename": filename,
                        "media_type": "image",
                        "page": page_no,
                        "caption": caption
                    }
                )
            except Exception as e:
                print(f"Error captioning extracted PDF image {xref}: {e}")
                return None
            finally:
                if os.path.exists(img_path):
                    try:
                        os.remove(img_path)
                    except OSError:
                        pass

        if extracted_image_tasks:
            with concurrent.futures.ThreadPoolExecutor(max_workers=min(4, len(extracted_image_tasks))) as executor:
                results = list(executor.map(process_pdf_image, extracted_image_tasks))
                doc_chunks = [doc for doc in results if doc is not None]
                
    except Exception as e:
        logger.warning("Failed to extract images from PDF %s: %s", file_path, e)
    finally:
        if doc is not None:
            try:
                doc.close()
            except Exception:
                pass
        # Clean up any temp image files not already removed by worker threads
        for _, _, img_path in extracted_image_tasks:
            if os.path.exists(img_path):
                try:
                    os.remove(img_path)
                except OSError:
                    pass
        
    return doc_chunks

from backend.services.progress_manager import progress_manager
from backend.services.deduplication import compute_file_sha256

async def process_document(
    file_path: str,
    workspace_id: int,
    conversation_id: int = None,
    task_id: int = None,
    extra_metadata: dict | None = None,
) -> int:
    ext = os.path.splitext(file_path)[1].lower()
    filename = os.path.basename(file_path)
    file_hash = await asyncio.to_thread(compute_file_sha256, file_path) if os.path.exists(file_path) else None
    from langchain_core.documents import Document
    
    if task_id:
        await progress_manager.publish(
            task_id, 
            stage="EXTRACTING", 
            progress=20, 
            message=f"Extracting content from {filename}...", 
            status="PROCESSING"
        )
    
    # 1. Multimodal File Ingestion Routing
    if ext in [".jpg", ".jpeg", ".png", ".webp"]:
        from backend.services.multimodal.image_processor import process_image_file
        chunks = await asyncio.to_thread(process_image_file, file_path)
        splits = [Document(page_content=c["content"], metadata=c["metadata"]) for c in chunks]
        print(f"Processed image {file_path} into {len(splits)} chunks")
        
    elif ext in [".mp3", ".wav", ".m4a"]:
        from backend.services.multimodal.audio_processor import process_audio_file
        chunks = await asyncio.to_thread(process_audio_file, file_path)
        splits = [Document(page_content=c["content"], metadata=c["metadata"]) for c in chunks]
        print(f"Processed audio {file_path} into {len(splits)} chunks")
        
    elif ext in [".mp4", ".mov", ".mkv"]:
        from backend.services.multimodal.video_processor import process_video_file
        chunks = await asyncio.to_thread(process_video_file, file_path, workspace_id=workspace_id)
        splits = [Document(page_content=c["content"], metadata=c["metadata"]) for c in chunks]
        print(f"Processed video {file_path} into {len(splits)} chunks")
        
    else:
        # 2. Standard Text Ingestion Pipeline
        loader = get_loader_for_file(file_path)
        docs = await asyncio.to_thread(loader.load)
        print(f"Loaded {len(docs)} documents of type {type(docs)}")
        
        documents = filter_complex_metadata(docs)
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        splits = text_splitter.split_documents(documents)
        print(f"Split text into {len(splits)} chunks")

        # If it's a PDF, also run the visual image extraction pass
        if ext == ".pdf":
            try:
                print("Running PDF image extraction pass...")
                if task_id:
                    await progress_manager.publish(
                        task_id, 
                        stage="EXTRACTING", 
                        progress=35, 
                        message="Processing PDF diagrams and visual elements...", 
                        status="PROCESSING"
                    )
                visual_splits = await asyncio.to_thread(extract_and_caption_pdf_images, file_path)
                if visual_splits:
                    print(f"Adding {len(visual_splits)} visual chunks to PDF document splits")
                    splits.extend(visual_splits)
            except Exception as e:
                print(f"Error extracting visual chunks from PDF: {e}")
    
    if task_id:
        await progress_manager.publish(
            task_id, 
            stage="CHUNKING", 
            progress=45, 
            message=f"Created {len(splits)} semantic chunks", 
            status="PROCESSING",
            chunk_count=len(splits)
        )

    # Inject conversation_id, content_hash, and optional channel metadata (canonical_url, url_hash, text_hash) into all splits
    for split in splits:
        if conversation_id is not None:
            split.metadata["conversation_id"] = conversation_id
        if file_hash:
            split.metadata["content_hash"] = file_hash
        if extra_metadata:
            for k, v in extra_metadata.items():
                if v is not None:
                    split.metadata[k] = v

    # 3. Store in Postgres
    if task_id:
        await progress_manager.publish(
            task_id, 
            stage="STORING_DOCS", 
            progress=60, 
            message=f"Indexing {len(splits)} chunks in full-text search", 
            status="PROCESSING"
        )
    inserted_ids = await add_documents(splits, workspace_id, conversation_id=conversation_id)
    print(f"Added {len(splits)} chunks to local Postgres documents table")
    
    # 4. Store in Chroma Vector Store
    if task_id:
        await progress_manager.publish(
            task_id, 
            stage="VECTORIZING", 
            progress=80, 
            message="Generating vector embeddings in ChromaDB...", 
            status="PROCESSING"
        )
    try:
        from backend.database.vector_db import add_documents_to_vector_store
        await asyncio.to_thread(add_documents_to_vector_store, splits, workspace_id)
        print("Indexed chunks into vector store")
    except Exception:
        logger.exception("Failed to save to vector store for workspace %s; rolling back Postgres records", workspace_id)
        if inserted_ids:
            try:
                await delete_documents_by_ids(inserted_ids, workspace_id)
            except Exception:
                logger.exception("Failed to roll back Postgres documents %s for workspace %s", inserted_ids, workspace_id)
        # Clean up uploaded file and any extracted video frames so rollback leaves no orphans on disk
        for split in splits:
            fp = (split.metadata or {}).get("frame_path")
            if isinstance(fp, str) and fp and os.path.exists(fp):
                try:
                    os.remove(fp)
                except OSError:
                    pass
        if file_path and os.path.exists(file_path):
            try:
                os.remove(file_path)
            except OSError:
                pass
        raise
        
    # 5. Extract and Store Knowledge Graph triplets (GraphRAG)
    if conversation_id is not None:
        if task_id:
            await progress_manager.publish(
                task_id, 
                stage="GRAPH_RAG", 
                progress=92, 
                message="Extracting Knowledge Graph relationships...", 
                status="PROCESSING"
            )
        print("Extracting knowledge graph triplets in parallel...")
        # Process key chunks to stay well within model rate limits
        target_splits = splits[:4]
        sem = asyncio.Semaphore(2)

        async def process_triplets_for_chunk(idx, split):
            chunk_id = inserted_ids[idx] if idx < len(inserted_ids) else None
            async with sem:
                triplets = await async_extract_triplets_from_text(split.page_content)
                if triplets:
                    await add_triplets(triplets, conversation_id, chunk_id)

        await asyncio.gather(*(process_triplets_for_chunk(i, s) for i, s in enumerate(target_splits)))
        print(f"Graph extraction completed.")

    return len(splits)

def _safe_remove_workspace_dir(ws_dir: str, parent_dir: str) -> None:
    """Remove `ws_dir` only if it is a real directory directly inside `parent_dir`."""
    if not os.path.lexists(ws_dir) or os.path.islink(ws_dir):
        return
    folder_name = os.path.basename(ws_dir)
    real_parent = os.path.realpath(parent_dir)
    expected_path = os.path.join(real_parent, folder_name)
    try:
        resolved = resolve_within_directory(parent_dir, folder_name)
    except HTTPException:
        logger.warning("Refused to remove unsafe workspace directory path")
        return
    if resolved != expected_path or not os.path.isdir(resolved):
        return
    shutil.rmtree(resolved)


async def reset_database(workspace_id: int, conversation_id: int | None = None):
    logger.info("Resetting workspace %s data (conversation_id=%s)", workspace_id, conversation_id)
    from backend.database.database import (
        _resolve_workspace_deletable_path,
        delete_all_documents,
        delete_conversation_documents_only,
        get_document_paths_for_workspace,
        is_storage_path_referenced_by_other_workspace,
    )

    if conversation_id is not None:
        _orphaned_sources, orphaned_file_targets = await delete_conversation_documents_only(
            conversation_id=conversation_id,
            workspace_id=workspace_id,
        )
        # delete_conversation_documents_only already deleted orphaned Chroma vectors BEFORE committing Postgres!
        for raw_path in orphaned_file_targets:
            resolved_info = _resolve_workspace_deletable_path(raw_path, workspace_id)
            if resolved_info is None:
                continue
            resolved_path, is_scoped = resolved_info
            if not is_scoped and await is_storage_path_referenced_by_other_workspace(
                raw_path,
                exclude_workspace_id=workspace_id,
            ):
                continue
            try:
                os.remove(resolved_path)
                if is_scoped:
                    for ws_root in (get_workspace_upload_dir(workspace_id), get_workspace_frames_dir(workspace_id)):
                        real_ws_dir = os.path.realpath(ws_root)
                        slot_dir = os.path.realpath(os.path.dirname(resolved_path))
                        if (
                            os.path.commonpath([real_ws_dir, slot_dir]) == real_ws_dir
                            and slot_dir != real_ws_dir
                            and os.path.isdir(slot_dir)
                            and not os.listdir(slot_dir)
                        ):
                            os.rmdir(slot_dir)
                            break
            except FileNotFoundError:
                pass
            except OSError:
                logger.exception("Failed to remove unreferenced file during conversation reset")
        logger.info("Conversation %s reset complete for workspace %s", conversation_id, workspace_id)
        return

    ws_upload_dir = get_workspace_upload_dir(workspace_id)
    ws_frames_dir = get_workspace_frames_dir(workspace_id)
    frames_root = os.path.join(settings.STORAGE_DIR, "extracted_frames")

    # Collect workspace paths before deleting DB rows so legacy flat files can be checked.
    workspace_paths = await get_document_paths_for_workspace(workspace_id)

    # Physical cleanup scoped strictly to the target workspace directories (off event loop).
    await asyncio.to_thread(_safe_remove_workspace_dir, ws_upload_dir, settings.UPLOAD_DIR)
    await asyncio.to_thread(_safe_remove_workspace_dir, ws_frames_dir, frames_root)
    os.makedirs(settings.UPLOAD_DIR, exist_ok=True)

    # Database cleanup (includes DocumentTask rows)
    await delete_all_documents(workspace_id)
    logger.info("Cleared documents and tasks tables for workspace %s", workspace_id)

    # Vector store cleanup (off event loop, propagate failure instead of false 200)
    from backend.database.vector_db import delete_all_vector_store_documents
    await asyncio.to_thread(delete_all_vector_store_documents, workspace_id)
    logger.info("Cleared vector store for workspace %s", workspace_id)

    # Delete legacy flat files outside ws_{workspace_id}/ only when unreferenced by other workspaces.
    for raw_path in workspace_paths:
        resolved_info = _resolve_workspace_deletable_path(raw_path, workspace_id)
        if resolved_info is None:
            continue
        resolved_path, is_scoped = resolved_info
        if is_scoped:
            continue
        if not await is_storage_path_referenced_by_other_workspace(
            raw_path,
            exclude_workspace_id=workspace_id,
        ):
            try:
                os.remove(resolved_path)
            except FileNotFoundError:
                pass
            except OSError:
                logger.exception("Failed to remove unshared legacy file during reset for workspace %s", workspace_id)

    logger.info("Database reset complete for workspace %s", workspace_id)


async def process_document_background(
    task_id: int,
    file_path: str,
    workspace_id: int,
    conversation_id: int = None,
    extra_metadata: dict | None = None,
    on_complete=None,
):
    """
    Background worker function that updates task status while executing document ingestion.
    """
    from backend.database.database import update_document_task_status
    try:
        await update_document_task_status(task_id, status="PROCESSING")
        await progress_manager.publish(
            task_id, 
            stage="QUEUED", 
            progress=5, 
            message="Task started in background worker...", 
            status="PROCESSING"
        )
        num_chunks = await process_document(
            file_path,
            workspace_id,
            conversation_id=conversation_id,
            task_id=task_id,
            extra_metadata=extra_metadata,
        )
        await update_document_task_status(task_id, status="COMPLETED", chunks_processed=num_chunks)
        await progress_manager.publish(
            task_id, 
            stage="COMPLETED", 
            progress=100, 
            message=f"Successfully indexed {num_chunks} chunks", 
            status="COMPLETED",
            chunks_processed=num_chunks
        )
        logger.info("Background task %s completed successfully with %s chunks.", task_id, num_chunks)
    except Exception:
        logger.exception("Background task %s failed", task_id)
        safe_error = "Document processing failed."
        try:
            await update_document_task_status(task_id, status="FAILED", error_message=safe_error)
        except Exception:
            logger.exception("Failed to update FAILED status for task %s", task_id)
        await progress_manager.publish(
            task_id,
            stage="FAILED",
            progress=100,
            message=safe_error,
            status="FAILED",
            error_message=safe_error,
        )
    finally:
        if on_complete is not None:
            try:
                res = on_complete()
                if asyncio.iscoroutine(res):
                    await res
            except Exception:
                logger.exception("on_complete callback failed for task %s", task_id)