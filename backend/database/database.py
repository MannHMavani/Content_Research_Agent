import asyncio
import json
import logging
import re
import os
from urllib.parse import unquote
from fastapi import HTTPException
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker, AsyncSession
from sqlalchemy import select, insert, update, delete, func, text, or_, exists, not_
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import aliased, selectinload

from backend.config.settings import settings
from backend.database.models import (
    User,
    Workspace,
    Conversation,
    Message,
    Document,
    ConversationDocument,
    KnowledgeGraph,
    DocumentTask,
)
from backend.utils.file_paths import (
    get_workspace_frames_dir,
    get_workspace_upload_dir,
    resolve_within_directory,
)

logger = logging.getLogger(__name__)

engine = create_async_engine(settings.POSTGRES_URL, echo=False)
AsyncSessionLocal = async_sessionmaker(bind=engine, expire_on_commit=False, class_=AsyncSession)

async def init_db():
    pass # Handled by Alembic

async def get_or_create_user(workos_id: str, email: str, first_name: str, last_name: str) -> User:
    async with AsyncSessionLocal() as session:
        result = await session.execute(select(User).where(User.workos_id == workos_id))
        user = result.scalar_one_or_none()

        if not user:
            try:
                user = User(workos_id=workos_id, email=email, first_name=first_name, last_name=last_name)
                session.add(user)
                await session.flush()

                # Create personal workspace in the SAME transaction to avoid bricked users
                workspace = Workspace(name="Personal Workspace", owner_id=user.id)
                session.add(workspace)
                await session.commit()
                await session.refresh(user)
                return user
            except IntegrityError:
                await session.rollback()
                result = await session.execute(
                    select(User).where(or_(User.workos_id == workos_id, User.email == email))
                )
                user = result.scalars().first()
                if not user:
                    raise

        # Repair existing user if a prior partial commit left them without a workspace (with advisory lock)
        try:
            await session.execute(text("SELECT pg_advisory_xact_lock(:k)"), {"k": int(user.id) + 9_000_000})
        except Exception:
            pass
        ws_res = await session.execute(
            select(Workspace.id).where(Workspace.owner_id == user.id).limit(1)
        )
        if ws_res.scalar_one_or_none() is None:
            session.add(Workspace(name="Personal Workspace", owner_id=user.id))
            await session.commit()

        return user

async def get_user_workspace(user_id: int) -> Workspace:
    async with AsyncSessionLocal() as session:
        result = await session.execute(select(Workspace).where(Workspace.owner_id == user_id).order_by(Workspace.id.asc()))
        return result.scalars().first()

async def create_conversation(workspace_id: int, title: str = "New Chat") -> dict:
    async with AsyncSessionLocal() as session:
        conv = Conversation(workspace_id=workspace_id, title=title)
        session.add(conv)
        await session.commit()
        await session.refresh(conv)
        return {"id": conv.id, "title": conv.title, "workspace_id": conv.workspace_id}

async def get_conversations(workspace_id: int) -> list:
    async with AsyncSessionLocal() as session:
        result = await session.execute(
            select(Conversation).where(Conversation.workspace_id == workspace_id).order_by(Conversation.updated_at.desc())
        )
        convs = result.scalars().all()
        return [{"id": c.id, "title": c.title, "workspace_id": c.workspace_id, "created_at": c.created_at, "updated_at": c.updated_at} for c in convs]

_PG_INT32_MAX = 2_147_483_647


async def get_conversation(conversation_id: int) -> dict | None:
    if (
        isinstance(conversation_id, bool)
        or not isinstance(conversation_id, int)
        or conversation_id <= 0
        or conversation_id > _PG_INT32_MAX
    ):
        return None
    async with AsyncSessionLocal() as session:
        result = await session.execute(select(Conversation).where(Conversation.id == conversation_id))
        conv = result.scalar_one_or_none()
        if conv:
            return {"id": conv.id, "title": conv.title, "workspace_id": conv.workspace_id, "created_at": conv.created_at, "updated_at": conv.updated_at}
        return None

async def verify_conversation_owner(conversation_id: int, workspace_id: int) -> bool:
    conv = await get_conversation(conversation_id)
    if not conv:
        return False
    return conv["workspace_id"] == workspace_id

async def delete_conversation(conversation_id: int, workspace_id: int):
    files_to_delete: list[str] = []
    orphaned_sources: list[str] = []
    async with AsyncSessionLocal() as session:
        # 1. Query all documents in this workspace and their conversation links
        stmt = select(Document).where(Document.workspace_id == workspace_id)
        result = await session.execute(stmt)
        docs = result.scalars().all()

        all_doc_ids = [doc.id for doc in docs]
        links_by_doc: dict[int, set[int]] = {}
        if all_doc_ids:
            links_res = await session.execute(
                select(ConversationDocument.conversation_id, ConversationDocument.document_id).where(
                    ConversationDocument.document_id.in_(all_doc_ids)
                )
            )
            for link_conv_id, link_doc_id in links_res.all():
                links_by_doc.setdefault(link_doc_id, set()).add(link_conv_id)

        doc_ids_to_unlink = []
        doc_ids_to_delete = []
        kg_reassign_by_target: dict[int, list[int]] = {}
        files_to_check = set()
        sources_to_check = set()

        for doc in docs:
            meta = doc.metadata_json or {}
            doc_links = links_by_doc.get(doc.id)
            if doc_links is not None:
                if conversation_id not in doc_links:
                    continue
                doc_ids_to_unlink.append(doc.id)
                remaining_links = doc_links - {conversation_id}
                if remaining_links:
                    # Preserve KG triplets for this shared document by reassigning ownership
                    target_conv_id = min(remaining_links)
                    kg_reassign_by_target.setdefault(target_conv_id, []).append(doc.id)
                    continue
            elif _coerce_conversation_id(meta.get("conversation_id")) != conversation_id:
                continue

            doc_ids_to_delete.append(doc.id)
            src = meta.get("source")
            if isinstance(src, str) and src:
                sources_to_check.add(src)
            for key in ("source", "frame_path"):
                val = meta.get(key, "")
                if isinstance(val, str) and val:
                    files_to_check.add(val)

        # 2. Check if files and Chroma sources are used by other conversations (exact path match, no basename collision)
        if files_to_check or sources_to_check:
            doc_ids_to_delete_set = set(doc_ids_to_delete)
            other_docs = [d for d in docs if d.id not in doc_ids_to_delete_set]
            other_exact_files = set()
            other_exact_sources = set()
            for od in other_docs:
                m = od.metadata_json or {}
                src = m.get("source")
                if isinstance(src, str) and src:
                    other_exact_sources.add(src)
                for key in ("source", "frame_path"):
                    s = m.get(key, "")
                    if isinstance(s, str) and s:
                        other_exact_files.add(s)

            for file_target in files_to_check:
                if file_target not in other_exact_files:
                    files_to_delete.append(file_target)

            orphaned_sources = sorted(s for s in sources_to_check if s not in other_exact_sources)

        # 3. Reassign shared-doc KG triplets BEFORE deleting conversation (prevents ON DELETE CASCADE wipe)
        for target_conv_id, shared_chunk_ids in kg_reassign_by_target.items():
            await session.execute(
                update(KnowledgeGraph)
                .where(
                    KnowledgeGraph.conversation_id == conversation_id,
                    KnowledgeGraph.chunk_id.in_(shared_chunk_ids),
                )
                .values(conversation_id=target_conv_id)
            )
        if doc_ids_to_unlink:
            await session.execute(
                delete(ConversationDocument).where(
                    ConversationDocument.conversation_id == conversation_id,
                    ConversationDocument.document_id.in_(doc_ids_to_unlink),
                )
            )
        if doc_ids_to_delete:
            await session.execute(delete(KnowledgeGraph).where(KnowledgeGraph.chunk_id.in_(doc_ids_to_delete)))
            await session.execute(delete(Document).where(Document.id.in_(doc_ids_to_delete)))

        # 4. Delete the conversation itself (cascades to messages & unshared conversation knowledge graph)
        await session.execute(
            delete(Conversation).where(Conversation.id == conversation_id, Conversation.workspace_id == workspace_id)
        )
        await session.commit()

    # 5. Safely delete unreferenced physical files strictly inside allowed storage paths
    for file_target in files_to_delete:
        resolved_info = _resolve_workspace_deletable_path(file_target, workspace_id)
        if resolved_info is None:
            continue
        resolved_path, is_scoped = resolved_info
        if not is_scoped and await is_storage_path_referenced_by_other_workspace(
            file_target,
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
            logger.exception("Failed to remove physical file for conversation %s", conversation_id)

    # 6. Clean up Chroma vector store entries only for orphaned document sources (off event loop)
    if orphaned_sources:
        try:
            from backend.database.vector_db import delete_vector_store_sources
            await asyncio.to_thread(delete_vector_store_sources, orphaned_sources, workspace_id=workspace_id)
        except Exception:
            logger.exception("Failed to delete vector store records for conversation %s", conversation_id)


async def rename_conversation(conversation_id: int, new_title: str, workspace_id: int):
    async with AsyncSessionLocal() as session:
        await session.execute(
            update(Conversation).where(Conversation.id == conversation_id, Conversation.workspace_id == workspace_id).values(title=new_title)
        )
        await session.commit()

async def add_message(conversation_id: int, role: str, content: str):
    async with AsyncSessionLocal() as session:
        msg = Message(conversation_id=conversation_id, role=role, content=content)
        session.add(msg)
        await session.execute(update(Conversation).where(Conversation.id == conversation_id).values(updated_at=func.now()))
        await session.commit()

async def get_messages(conversation_id: int, workspace_id: int) -> list:
    is_owner = await verify_conversation_owner(conversation_id, workspace_id)
    if not is_owner:
        return []
    async with AsyncSessionLocal() as session:
        result = await session.execute(
            select(Message).where(Message.conversation_id == conversation_id).order_by(Message.id.asc())
        )
        messages = result.scalars().all()
        return [{"id": m.id, "role": m.role, "content": m.content, "timestamp": m.timestamp} for m in messages]

def _coerce_conversation_id(value) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value if value > 0 else None
    if isinstance(value, str) and value.isdigit():
        parsed = int(value)
        return parsed if parsed > 0 else None
    return None


async def add_documents(documents, workspace_id: int, conversation_id: int = None) -> list:
    inserted_ids = []
    explicit_conv_id = _coerce_conversation_id(conversation_id)
    async with AsyncSessionLocal() as session:
        for doc in documents:
            content = doc.page_content
            metadata_json = doc.metadata
            db_doc = Document(workspace_id=workspace_id, content=content, metadata_json=metadata_json)
            db_doc.search_vector = func.to_tsvector('english', content)
            session.add(db_doc)
            await session.flush()
            inserted_ids.append(db_doc.id)

            link_conv_id = explicit_conv_id
            if link_conv_id is None and isinstance(metadata_json, dict):
                link_conv_id = _coerce_conversation_id(metadata_json.get("conversation_id"))
            if link_conv_id is not None:
                session.add(ConversationDocument(conversation_id=link_conv_id, document_id=db_doc.id))
        await session.commit()
    return inserted_ids


async def delete_documents_by_ids(doc_ids: list[int], workspace_id: int) -> int:
    if not doc_ids:
        return 0
    async with AsyncSessionLocal() as session:
        res = await session.execute(
            select(Document.id).where(
                Document.workspace_id == workspace_id,
                Document.id.in_(doc_ids),
            )
        )
        owned_ids = list(res.scalars().all())
        if not owned_ids:
            return 0
        await session.execute(delete(KnowledgeGraph).where(KnowledgeGraph.chunk_id.in_(owned_ids)))
        await session.execute(
            delete(Document).where(
                Document.workspace_id == workspace_id,
                Document.id.in_(owned_ids),
            )
        )
        await session.commit()
        return len(owned_ids)


async def link_document_to_conversation(
    workspace_id: int,
    content_hash: str = None,
    canonical_url: str = None,
    filename: str = None,
    target_conversation_id: int = None,
) -> dict | None:
    """Link existing workspace document chunks matching hash/url/filename into target_conversation_id."""
    conv_id = _coerce_conversation_id(target_conversation_id)
    if conv_id is None or not (content_hash or canonical_url or filename):
        return None

    async with AsyncSessionLocal() as session:
        owner_res = await session.execute(
            select(Conversation.id).where(
                Conversation.id == conv_id,
                Conversation.workspace_id == workspace_id,
            )
        )
        if owner_res.scalar_one_or_none() is None:
            return None

        res = await session.execute(
            select(Document.id, Document.metadata_json).where(Document.workspace_id == workspace_id)
        )
        rows = [
            (doc_id, metadata)
            for doc_id, metadata in res.all()
            if isinstance(metadata, dict)
        ]

        def _safe_basename(meta: dict) -> str:
            source = meta.get("source")
            return os.path.basename(source) if isinstance(source, str) else ""

        matched_rows: list[tuple[int, dict]] = []
        if content_hash:
            matched_rows = [
                (doc_id, meta) for doc_id, meta in rows
                if content_hash in (
                    meta.get("content_hash"),
                    meta.get("text_hash"),
                    meta.get("url_hash"),
                )
            ]
        if not matched_rows and canonical_url:
            matched_rows = [
                (doc_id, meta) for doc_id, meta in rows
                if meta.get("canonical_url") == canonical_url
            ]
        if not matched_rows and filename:
            matched_rows = [
                (doc_id, meta) for doc_id, meta in rows
                if _safe_basename(meta) == filename
                and not (content_hash and meta.get("content_hash") not in (None, content_hash))
                and not (canonical_url and meta.get("canonical_url") not in (None, canonical_url))
            ]

        if not matched_rows:
            return None

        matching_doc_ids = [doc_id for doc_id, _ in matched_rows]
        matching_source = (
            next((b for _, meta in matched_rows if (b := _safe_basename(meta))), None)
            or filename
        )

        existing_res = await session.execute(
            select(ConversationDocument.document_id).where(
                ConversationDocument.conversation_id == conv_id,
                ConversationDocument.document_id.in_(matching_doc_ids),
            )
        )
        existing_ids = set(existing_res.scalars().all())
        missing_ids = [doc_id for doc_id in matching_doc_ids if doc_id not in existing_ids]

        newly_linked = 0
        if missing_ids:
            insert_stmt = (
                pg_insert(ConversationDocument)
                .values([
                    {"conversation_id": conv_id, "document_id": doc_id}
                    for doc_id in missing_ids
                ])
                .on_conflict_do_nothing(index_elements=["conversation_id", "document_id"])
            )
            insert_res = await session.execute(insert_stmt)
            await session.commit()
            rowcount = getattr(insert_res, "rowcount", None)
            newly_linked = rowcount if isinstance(rowcount, int) and rowcount >= 0 else len(missing_ids)

        return {
            "linked": True,
            "filename": matching_source or filename or "document",
            "chunks_count": len(matching_doc_ids),
            "newly_linked": newly_linked,
        }


async def get_conversation_document_sources(workspace_id: int, conversation_id: int) -> list[str]:
    """Return distinct metadata source values linked to conversation_id in workspace_id."""
    conv_id = _coerce_conversation_id(conversation_id)
    if conv_id is None:
        return []

    async with AsyncSessionLocal() as session:
        stmt = (
            select(Document.metadata_json)
            .join(ConversationDocument, ConversationDocument.document_id == Document.id)
            .where(
                Document.workspace_id == workspace_id,
                ConversationDocument.conversation_id == conv_id,
            )
        )
        res = await session.execute(stmt)
        sources: list[str] = []
        seen: set[str] = set()
        for meta in res.scalars():
            if isinstance(meta, dict):
                source = meta.get("source")
                if isinstance(source, str) and source and source not in seen:
                    seen.add(source)
                    sources.append(source)

        if sources:
            return sources

        # Fallback only for legacy rows that have not been backfilled into conversation_documents yet
        fallback_stmt = (
            select(Document.metadata_json)
            .outerjoin(ConversationDocument, ConversationDocument.document_id == Document.id)
            .where(
                Document.workspace_id == workspace_id,
                ConversationDocument.id.is_(None),
            )
        )
        fallback_res = await session.execute(fallback_stmt)
        for meta in fallback_res.scalars():
            if isinstance(meta, dict) and _coerce_conversation_id(meta.get("conversation_id")) == conv_id:
                source = meta.get("source")
                if isinstance(source, str) and source and source not in seen:
                    seen.add(source)
                    sources.append(source)

        return sources

async def add_triplets(triplets: list, conversation_id: int, chunk_id: int = None):
    async with AsyncSessionLocal() as session:
        for s, p, o in triplets:
            kg = KnowledgeGraph(subject=s, predicate=p, object_=o, chunk_id=chunk_id, conversation_id=conversation_id)
            session.add(kg)
        await session.commit()

async def search_knowledge_graph(query: str, conversation_id: int = None, workspace_id: int = None, limit: int = 15) -> list:
    tokens = re.findall(r'\b\w{3,}\b', query.lower())
    if not tokens:
        return []
    
    async with AsyncSessionLocal() as session:
        conditions = []
        for token in tokens:
            conditions.append(KnowledgeGraph.subject.ilike(f"%{token}%"))
            conditions.append(KnowledgeGraph.object_.ilike(f"%{token}%"))
        
        stmt = (
            select(KnowledgeGraph)
            .join(Conversation, KnowledgeGraph.conversation_id == Conversation.id)
            .where(or_(*conditions))
        )
        if workspace_id is not None:
            stmt = stmt.where(Conversation.workspace_id == workspace_id)
        if conversation_id is not None:
            linked_chunks = select(ConversationDocument.document_id).where(
                ConversationDocument.conversation_id == conversation_id
            )
            stmt = stmt.where(
                or_(
                    KnowledgeGraph.conversation_id == conversation_id,
                    KnowledgeGraph.chunk_id.in_(linked_chunks),
                )
            )
        
        stmt = stmt.distinct().limit(limit)
        result = await session.execute(stmt)
        rows = result.scalars().all()
        return [f"({row.subject} --[{row.predicate}]--> {row.object_})" for row in rows]

async def search_documents(query: str, workspace_id: int, limit: int = 5, conversation_id: int = None):
    tokens = re.findall(r'\b\w+\b', query or "")
    if not tokens:
        return []
    ts_query = " | ".join(tokens)

    async with AsyncSessionLocal() as session:
        stmt = (
            select(Document, func.ts_rank_cd(Document.search_vector, func.to_tsquery('english', ts_query)).label('rank'))
            .where(Document.workspace_id == workspace_id)
            .where(Document.search_vector.op('@@')(func.to_tsquery('english', ts_query)))
        )
        if conversation_id is not None:
            cd_any = aliased(ConversationDocument)
            has_any_link = exists(
                select(1).where(cd_any.document_id == Document.id)
            )
            stmt = (
                stmt.outerjoin(
                    ConversationDocument,
                    (ConversationDocument.document_id == Document.id)
                    & (ConversationDocument.conversation_id == conversation_id),
                )
                .where(
                    or_(
                        ConversationDocument.conversation_id == conversation_id,
                        (
                            not_(has_any_link)
                            & (Document.metadata_json["conversation_id"].as_string() == str(conversation_id))
                        ),
                    )
                )
            )
        stmt = stmt.order_by(text('rank DESC')).limit(limit)

        results = []
        try:
            res = await session.execute(stmt)
            for row in res:
                results.append((row.Document.content, row.Document.metadata_json))
        except Exception as e:
            logger.warning("TSQuery error: %s", e)
            return []

        return results

async def delete_document_chunks(filename: str, workspace_id: int, conversation_id: int = None) -> int:
    async with AsyncSessionLocal() as session:
        if conversation_id is not None:
            cd_any = aliased(ConversationDocument)
            has_any_link = exists(select(1).where(cd_any.document_id == Document.id))
            stmt = (
                select(Document)
                .outerjoin(
                    ConversationDocument,
                    (ConversationDocument.document_id == Document.id)
                    & (ConversationDocument.conversation_id == conversation_id),
                )
                .where(
                    Document.workspace_id == workspace_id,
                    or_(
                        ConversationDocument.conversation_id == conversation_id,
                        (
                            not_(has_any_link)
                            & (Document.metadata_json["conversation_id"].as_string() == str(conversation_id))
                        ),
                    ),
                )
            )
            result = await session.execute(stmt)
            docs = result.scalars().all()

            matched_ids = []
            for doc in docs:
                meta = doc.metadata_json or {}
                source = meta.get("source", "")
                if isinstance(source, str) and (os.path.basename(source) == filename or source == filename):
                    matched_ids.append(doc.id)

            if not matched_ids:
                return 0

            await session.execute(
                delete(ConversationDocument).where(
                    ConversationDocument.conversation_id == conversation_id,
                    ConversationDocument.document_id.in_(matched_ids),
                )
            )
            remaining_res = await session.execute(
                select(ConversationDocument.document_id).where(
                    ConversationDocument.document_id.in_(matched_ids),
                    ConversationDocument.conversation_id != conversation_id,
                )
            )
            still_linked_ids = set(remaining_res.scalars().all())
            orphan_ids = [doc_id for doc_id in matched_ids if doc_id not in still_linked_ids]
            if orphan_ids:
                await session.execute(delete(KnowledgeGraph).where(KnowledgeGraph.chunk_id.in_(orphan_ids)))
                await session.execute(delete(Document).where(Document.id.in_(orphan_ids)))
            await session.commit()
            return len(matched_ids)

        stmt = select(Document).where(Document.workspace_id == workspace_id)
        result = await session.execute(stmt)
        docs = result.scalars().all()

        ids_to_delete = []
        for doc in docs:
            meta = doc.metadata_json or {}
            source = meta.get("source", "")
            if isinstance(source, str) and (os.path.basename(source) == filename or source == filename):
                ids_to_delete.append(doc.id)

        if ids_to_delete:
            await session.execute(delete(KnowledgeGraph).where(KnowledgeGraph.chunk_id.in_(ids_to_delete)))
            await session.execute(delete(Document).where(Document.id.in_(ids_to_delete)))
            await session.commit()
            return len(ids_to_delete)
        return 0

async def delete_all_documents(workspace_id: int):
    async with AsyncSessionLocal() as session:
        stmt = select(Conversation.id).where(Conversation.workspace_id == workspace_id)
        res = await session.execute(stmt)
        conv_ids = res.scalars().all()
        if conv_ids:
            await session.execute(delete(KnowledgeGraph).where(KnowledgeGraph.conversation_id.in_(conv_ids)))
        
        await session.execute(delete(Document).where(Document.workspace_id == workspace_id))
        await session.execute(delete(DocumentTask).where(DocumentTask.workspace_id == workspace_id))
        await session.commit()


async def delete_conversation_documents_only(conversation_id: int, workspace_id: int) -> tuple[list[str], list[str]]:
    """
    Unlinks/removes all documents & KG triplets belonging to `conversation_id` while
    preserving the conversation itself and any documents still shared by other conversations.
    Returns `(orphaned_sources, orphaned_file_targets)`.
    """
    orphaned_sources: list[str] = []
    orphaned_file_targets: list[str] = []
    async with AsyncSessionLocal() as session:
        docs_res = await session.execute(
            select(Document).where(Document.workspace_id == workspace_id)
        )
        docs = docs_res.scalars().all()
        all_doc_ids = [d.id for d in docs]
        links_by_doc: dict[int, set[int]] = {}
        if all_doc_ids:
            links_res = await session.execute(
                select(ConversationDocument.conversation_id, ConversationDocument.document_id).where(
                    ConversationDocument.document_id.in_(all_doc_ids)
                )
            )
            for l_conv_id, l_doc_id in links_res.all():
                links_by_doc.setdefault(l_doc_id, set()).add(l_conv_id)

        doc_ids_to_unlink = []
        doc_ids_to_delete = []
        kg_reassign_by_target: dict[int, list[int]] = {}
        shared_kg_chunk_ids: set[int] = set()
        sources_to_check = set()
        files_to_check = set()

        for doc in docs:
            meta = doc.metadata_json or {}
            doc_links = links_by_doc.get(doc.id)
            if doc_links is not None:
                if conversation_id not in doc_links:
                    continue
                doc_ids_to_unlink.append(doc.id)
                remaining_links = doc_links - {conversation_id}
                if remaining_links:
                    target_conv_id = min(remaining_links)
                    kg_reassign_by_target.setdefault(target_conv_id, []).append(doc.id)
                    shared_kg_chunk_ids.add(doc.id)
                    continue
            elif _coerce_conversation_id(meta.get("conversation_id")) != conversation_id:
                continue

            doc_ids_to_delete.append(doc.id)
            src = meta.get("source")
            if isinstance(src, str) and src:
                sources_to_check.add(src)
            for key in ("source", "frame_path"):
                val = meta.get(key)
                if isinstance(val, str) and val:
                    files_to_check.add(val)

        if files_to_check or sources_to_check:
            del_set = set(doc_ids_to_delete)
            other_exact_sources = set()
            other_exact_files = set()
            for od in docs:
                if od.id in del_set:
                    continue
                m = od.metadata_json or {}
                s = m.get("source")
                if isinstance(s, str) and s:
                    other_exact_sources.add(s)
                for key in ("source", "frame_path"):
                    v = m.get(key)
                    if isinstance(v, str) and v:
                        other_exact_files.add(v)
            orphaned_sources = sorted(s for s in sources_to_check if s not in other_exact_sources)
            orphaned_file_targets = sorted(f for f in files_to_check if f not in other_exact_files)

        # Reassign shared-doc KG triplets BEFORE deleting remaining conversation KG triplets
        for target_conv_id, shared_chunk_ids in kg_reassign_by_target.items():
            await session.execute(
                update(KnowledgeGraph)
                .where(
                    KnowledgeGraph.conversation_id == conversation_id,
                    KnowledgeGraph.chunk_id.in_(shared_chunk_ids),
                )
                .values(conversation_id=target_conv_id)
            )
        if doc_ids_to_unlink:
            await session.execute(
                delete(ConversationDocument).where(
                    ConversationDocument.conversation_id == conversation_id,
                    ConversationDocument.document_id.in_(doc_ids_to_unlink),
                )
            )
        if doc_ids_to_delete:
            await session.execute(delete(KnowledgeGraph).where(KnowledgeGraph.chunk_id.in_(doc_ids_to_delete)))
            await session.execute(delete(Document).where(Document.id.in_(doc_ids_to_delete)))
        await session.execute(
            delete(KnowledgeGraph).where(KnowledgeGraph.conversation_id == conversation_id)
        )
        await session.execute(
            delete(DocumentTask).where(
                DocumentTask.workspace_id == workspace_id,
                DocumentTask.conversation_id == conversation_id,
            )
        )
        # Flush, delete Chroma vectors BEFORE committing Postgres so a Chroma failure rolls back cleanly!
        await session.flush()
        if orphaned_sources:
            from backend.database.vector_db import delete_vector_store_sources
            await asyncio.to_thread(delete_vector_store_sources, orphaned_sources, workspace_id=workspace_id)
        await session.commit()

    return [], orphaned_file_targets


async def get_files_for_workspace(workspace_id: int, conversation_id: int = None) -> list:
    async with AsyncSessionLocal() as session:
        if conversation_id is not None:
            cd_any = aliased(ConversationDocument)
            has_any_link = exists(
                select(1).where(cd_any.document_id == Document.id)
            )
            stmt = (
                select(Document.metadata_json)
                .outerjoin(
                    ConversationDocument,
                    (ConversationDocument.document_id == Document.id)
                    & (ConversationDocument.conversation_id == conversation_id),
                )
                .where(
                    Document.workspace_id == workspace_id,
                    or_(
                        ConversationDocument.conversation_id == conversation_id,
                        (
                            not_(has_any_link)
                            & (Document.metadata_json["conversation_id"].as_string() == str(conversation_id))
                        ),
                    ),
                )
            )
        else:
            stmt = select(Document.metadata_json).where(Document.workspace_id == workspace_id)
        res = await session.execute(stmt)
        files = set()
        for metadata_json in res.scalars():
            if metadata_json:
                source = metadata_json.get("source", "")
                if isinstance(source, str) and source:
                    files.add(os.path.basename(source))
        return list(files)

async def get_files_for_conversation(workspace_id: int, conversation_id: int) -> list:
    return await get_files_for_workspace(workspace_id, conversation_id=conversation_id)


_WS_SEGMENT_RE = re.compile(r"(?:^|/)ws_\d+(?:/|$)")


def _is_legacy_flat_ref(
    raw_value: str,
    base_dir: str,
    category: str,
    filename: str,
    is_url: bool = False,
) -> bool:
    """Return True only when `raw_value` refers to a legacy flat file directly inside `base_dir`."""
    if not isinstance(raw_value, str) or not raw_value:
        return False
    value = unquote(unquote(raw_value)) if is_url else raw_value
    if "\x00" in value or "\\" in value or value.endswith("/"):
        return False
    if _WS_SEGMENT_RE.search(value):
        return False
    parts = [p for p in value.split("/") if p]
    if not parts or any(p in (".", "..") for p in parts):
        return False
    if parts[-1] != filename:
        return False
    if len(parts) == 1 and not value.startswith("/"):
        return True
    if is_url:
        return parts in ([category, filename], ["storage", category, filename])
    if os.path.isabs(value):
        return os.path.realpath(os.path.dirname(value)) == os.path.realpath(base_dir)
    return parts in ([category, filename], ["storage", category, filename])


async def get_document_paths_for_file(
    filename: str,
    workspace_id: int,
    conversation_id: int | None = None,
) -> list[str]:
    """Return unique `source` and `frame_path` metadata strings for a file in a workspace."""
    if not filename:
        return []
    paths: list[str] = []
    seen: set[str] = set()
    async with AsyncSessionLocal() as session:
        if conversation_id is not None:
            cd_any = aliased(ConversationDocument)
            has_any_link = exists(select(1).where(cd_any.document_id == Document.id))
            stmt = (
                select(Document.metadata_json)
                .outerjoin(
                    ConversationDocument,
                    (ConversationDocument.document_id == Document.id)
                    & (ConversationDocument.conversation_id == conversation_id),
                )
                .where(
                    Document.workspace_id == workspace_id,
                    or_(
                        ConversationDocument.conversation_id == conversation_id,
                        (
                            not_(has_any_link)
                            & (Document.metadata_json["conversation_id"].as_string() == str(conversation_id))
                        ),
                    ),
                )
            )
        else:
            stmt = select(Document.metadata_json).where(Document.workspace_id == workspace_id)
        res = await session.execute(stmt)
        for meta in res.scalars():
            if not isinstance(meta, dict):
                continue
            source = meta.get("source", "")
            if not isinstance(source, str):
                source = ""
            if os.path.basename(source) == filename or source == filename:
                for key in ("source", "frame_path"):
                    val = meta.get(key)
                    if isinstance(val, str) and val and val not in seen:
                        seen.add(val)
                        paths.append(val)
    return paths


async def get_document_paths_for_workspace(workspace_id: int) -> list[str]:
    """Return unique `source` and `frame_path` metadata strings across a workspace."""
    paths: list[str] = []
    seen: set[str] = set()
    async with AsyncSessionLocal() as session:
        stmt = select(Document.metadata_json).where(Document.workspace_id == workspace_id)
        res = await session.execute(stmt)
        for meta in res.scalars():
            if not isinstance(meta, dict):
                continue
            for key in ("source", "frame_path"):
                val = meta.get(key)
                if isinstance(val, str) and val and val not in seen:
                    seen.add(val)
                    paths.append(val)
    return paths


def _legacy_ref_target(raw_path: str) -> tuple[str, str, str] | None:
    """If `raw_path` refers to a legacy flat upload or frame, return `(base_dir, category, filename)`."""
    if not isinstance(raw_path, str) or not raw_path or "\x00" in raw_path or "\\" in raw_path:
        return None
    if _WS_SEGMENT_RE.search(raw_path):
        return None
    parts = [p for p in raw_path.split("/") if p]
    if not parts or any(p in (".", "..") for p in parts):
        return None
    fname = parts[-1]
    frames_dir = os.path.join(settings.STORAGE_DIR, "extracted_frames")
    if os.path.isabs(raw_path):
        real_dir = os.path.realpath(os.path.dirname(raw_path))
        if real_dir == os.path.realpath(settings.UPLOAD_DIR):
            return (settings.UPLOAD_DIR, "uploads", fname)
        if real_dir == os.path.realpath(frames_dir):
            return (frames_dir, "extracted_frames", fname)
        return None
    if len(parts) == 1:
        return (settings.UPLOAD_DIR, "uploads", fname)
    if parts in (["uploads", fname], ["storage", "uploads", fname]):
        return (settings.UPLOAD_DIR, "uploads", fname)
    if parts in (["extracted_frames", fname], ["storage", "extracted_frames", fname]):
        return (frames_dir, "extracted_frames", fname)
    return None


def _resolve_workspace_deletable_path(raw_path: str, workspace_id: int) -> tuple[str, bool] | None:
    """
    Resolve a metadata path into a physically deletable file path for `workspace_id`.

    Returns `(resolved_path, is_workspace_scoped)` when pointing to:
    - a regular file strictly inside `uploads/ws_{workspace_id}/` or `extracted_frames/ws_{workspace_id}/` (`True`), or
    - a legacy flat regular file directly inside `uploads/` or `extracted_frames/` without any `ws_<id>/` segment (`False`).

    Returns `None` for traversal attempts, symlinks, other workspaces, or disallowed directories.
    """
    if not raw_path or not isinstance(raw_path, str) or "\x00" in raw_path or "\\" in raw_path:
        return None

    frames_dir = os.path.join(settings.STORAGE_DIR, "extracted_frames")
    real_uploads = os.path.realpath(settings.UPLOAD_DIR)
    real_frames = os.path.realpath(frames_dir)
    ws_folder = os.path.basename(get_workspace_upload_dir(workspace_id))
    expected_ws_uploads = os.path.join(real_uploads, ws_folder)
    expected_ws_frames = os.path.join(real_frames, ws_folder)

    parts = [p for p in raw_path.split("/") if p]
    if not parts or any(p in (".", "..") for p in parts):
        return None

    if os.path.isabs(raw_path):
        raw_joined = raw_path
    elif len(parts) == 1:
        raw_joined = os.path.join(settings.UPLOAD_DIR, parts[0])
    elif parts[0] == "storage" and len(parts) >= 2 and parts[1] in ("uploads", "extracted_frames"):
        raw_joined = os.path.join(settings.STORAGE_DIR, *parts[1:])
    elif parts[0] in ("uploads", "extracted_frames") and len(parts) >= 2:
        raw_joined = os.path.join(settings.STORAGE_DIR, *parts)
    else:
        return None

    if os.path.islink(raw_joined):
        return None

    try:
        resolved = resolve_within_directory(settings.STORAGE_DIR, raw_joined)
    except HTTPException:
        return None

    if not os.path.isfile(resolved):
        return None

    for ws_base in (expected_ws_uploads, expected_ws_frames):
        try:
            if os.path.commonpath([ws_base, resolved]) == ws_base and resolved != ws_base:
                return (resolved, True)
        except ValueError:
            continue

    if _WS_SEGMENT_RE.search(raw_path):
        return None

    if os.path.dirname(resolved) in (real_uploads, real_frames):
        return (resolved, False)

    return None


async def is_storage_path_referenced_by_other_workspace(
    path: str,
    exclude_workspace_id: int,
) -> bool:
    """Return True if any document chunk outside `exclude_workspace_id` references `path`."""
    if not path or not isinstance(path, str):
        return False

    legacy_target = _legacy_ref_target(path)
    target_real: str | None = None
    if "\x00" not in path and "\\" not in path:
        try:
            if os.path.isabs(path):
                target_real = resolve_within_directory(settings.STORAGE_DIR, path)
            elif legacy_target is not None:
                target_real = resolve_within_directory(legacy_target[0], legacy_target[2])
        except HTTPException:
            target_real = None

    async with AsyncSessionLocal() as session:
        stmt = select(Document.metadata_json).where(Document.workspace_id != exclude_workspace_id)
        res = await session.execute(stmt)
        for meta in res.scalars():
            if not isinstance(meta, dict):
                continue
            for key in ("source", "frame_path"):
                val = meta.get(key)
                if not isinstance(val, str) or not val:
                    continue
                if val == path:
                    return True
                if legacy_target is not None:
                    base_dir, cat, fname = legacy_target
                    expected_key = "frame_path" if cat == "extracted_frames" else "source"
                    if key == expected_key and _is_legacy_flat_ref(val, base_dir, cat, fname, is_url=False):
                        return True
                if target_real is not None and "\x00" not in val and "\\" not in val and os.path.isabs(val):
                    try:
                        if resolve_within_directory(settings.STORAGE_DIR, val) == target_real:
                            return True
                    except HTTPException:
                        pass
            if legacy_target is not None and legacy_target[1] == "extracted_frames":
                base_dir, cat, fname = legacy_target
                if _is_legacy_flat_ref(meta.get("frame_url"), base_dir, cat, fname, is_url=True):
                    return True
    return False


async def workspace_owns_storage_file(
    workspace_id: int,
    filename: str,
    category: str = "uploads",
) -> bool:
    """Return True if any legacy flat document chunk in `workspace_id` references `filename`."""
    if not filename:
        return False
    if category == "extracted_frames":
        base_dir = os.path.join(settings.STORAGE_DIR, "extracted_frames")
        normalized_category = "extracted_frames"
    else:
        base_dir = settings.UPLOAD_DIR
        normalized_category = "uploads"

    async with AsyncSessionLocal() as session:
        stmt = select(Document.metadata_json).where(Document.workspace_id == workspace_id)
        res = await session.execute(stmt)
        for meta in res.scalars():
            if not isinstance(meta, dict):
                continue
            if normalized_category == "extracted_frames":
                if _is_legacy_flat_ref(meta.get("frame_url"), base_dir, normalized_category, filename, is_url=True):
                    return True
                if _is_legacy_flat_ref(meta.get("frame_path"), base_dir, normalized_category, filename, is_url=False):
                    return True
            else:
                if _is_legacy_flat_ref(meta.get("source"), base_dir, normalized_category, filename, is_url=False):
                    return True
    return False

async def check_content_duplicate(
    workspace_id: int, 
    content_hash: str = None, 
    canonical_url: str = None, 
    filename: str = None,
    conversation_id: int = None
) -> dict | None:
    """
    Checks if a document with the identical SHA-256 content_hash, canonical_url,
    or filename already exists in this workspace (and optionally in this conversation).
    Zero database schema alterations: inspects Document.metadata_json JSONB field.
    """
    async with AsyncSessionLocal() as session:
        stmt = select(Document.metadata_json).where(Document.workspace_id == workspace_id)
        res = await session.execute(stmt)
        rows = [metadata for metadata in res.scalars() if isinstance(metadata, dict)]

        def _safe_basename(meta: dict) -> str:
            source = meta.get("source")
            return os.path.basename(source) if isinstance(source, str) else ""

        matched_rows: list[dict] = []
        if content_hash:
            matched_rows = [
                meta for meta in rows
                if content_hash in (
                    meta.get("content_hash"),
                    meta.get("text_hash"),
                    meta.get("url_hash"),
                )
            ]
        if not matched_rows and canonical_url:
            matched_rows = [
                meta for meta in rows
                if meta.get("canonical_url") == canonical_url
            ]
        if not matched_rows and filename:
            matched_rows = [
                meta for meta in rows
                if _safe_basename(meta) == filename
                and (conversation_id is None or _coerce_conversation_id(meta.get("conversation_id")) == _coerce_conversation_id(conversation_id))
                and not (content_hash and meta.get("content_hash") not in (None, content_hash))
                and not (canonical_url and meta.get("canonical_url") not in (None, canonical_url))
            ]

        if matched_rows:
            matching_source = (
                next((b for meta in matched_rows if (b := _safe_basename(meta))), None)
                or filename
            )
            matching_conv_id = matched_rows[0].get("conversation_id")
            return {
                "duplicate": True,
                "filename": matching_source or filename or "document",
                "chunks_count": len(matched_rows),
                "conversation_id": matching_conv_id
            }

        return None


async def create_document_task(workspace_id: int, filename: str, conversation_id: int = None) -> int:
    async with AsyncSessionLocal() as session:
        task = DocumentTask(
            workspace_id=workspace_id,
            conversation_id=conversation_id,
            filename=filename,
            status="PENDING",
            chunks_processed=0
        )
        session.add(task)
        await session.commit()
        await session.refresh(task)
        return task.id


async def update_document_task_status(task_id: int, status: str, chunks_processed: int = 0, error_message: str = None):
    async with AsyncSessionLocal() as session:
        values = {"status": status, "updated_at": func.now()}
        if chunks_processed:
            values["chunks_processed"] = chunks_processed
        if error_message is not None:
            values["error_message"] = error_message
        await session.execute(
            update(DocumentTask).where(DocumentTask.id == task_id).values(**values)
        )
        await session.commit()


async def get_document_task(task_id: int, workspace_id: int = None) -> dict | None:
    async with AsyncSessionLocal() as session:
        stmt = select(DocumentTask).where(DocumentTask.id == task_id)
        if workspace_id is not None:
            stmt = stmt.where(DocumentTask.workspace_id == workspace_id)
        result = await session.execute(stmt)
        task = result.scalar_one_or_none()
        if not task:
            return None
        return {
            "id": task.id,
            "workspace_id": task.workspace_id,
            "conversation_id": task.conversation_id,
            "filename": task.filename,
            "status": task.status,
            "error_message": task.error_message,
            "chunks_processed": task.chunks_processed,
            "created_at": task.created_at,
            "updated_at": task.updated_at
        }


async def get_knowledge_graph_data(workspace_id: int, conversation_id: int = None) -> dict:
    """Fetches nodes, edges, and relationship metadata for visualization (read-only)."""
    async with AsyncSessionLocal() as session:
        stmt = (
            select(
                KnowledgeGraph.id,
                KnowledgeGraph.conversation_id,
                KnowledgeGraph.subject,
                KnowledgeGraph.predicate,
                KnowledgeGraph.object_,
                KnowledgeGraph.chunk_id,
                Document.metadata_json,
                Document.content
            )
            .join(Conversation, KnowledgeGraph.conversation_id == Conversation.id)
            .outerjoin(Document, KnowledgeGraph.chunk_id == Document.id)
            .where(Conversation.workspace_id == workspace_id)
        )
        if conversation_id is not None:
            linked_chunks = select(ConversationDocument.document_id).where(
                ConversationDocument.conversation_id == conversation_id
            )
            stmt = stmt.where(
                or_(
                    KnowledgeGraph.conversation_id == conversation_id,
                    KnowledgeGraph.chunk_id.in_(linked_chunks),
                )
            )

        result = await session.execute(stmt)
        rows = result.all()

        nodes_dict = {}
        edges = []
        predicates = set()
        seen_kg_ids = set()

        for r in rows:
            kg_id, conv_id, s, p, o, chunk_id, meta, content = r
            if kg_id in seen_kg_ids:
                continue
            seen_kg_ids.add(kg_id)
            s = (s or "").strip()
            o = (o or "").strip()
            p = (p or "").strip()
            if not s or not o:
                continue

            source_file = None
            if meta and isinstance(meta, dict) and isinstance(meta.get("source"), str) and meta["source"]:
                source_file = os.path.basename(meta["source"])

            predicates.add(p)

            # Register subject node
            if s not in nodes_dict:
                nodes_dict[s] = {
                    "id": s,
                    "label": s,
                    "in_degree": 0,
                    "out_degree": 0,
                    "degree": 0,
                    "sources": set()
                }
            nodes_dict[s]["out_degree"] += 1
            nodes_dict[s]["degree"] += 1
            if source_file:
                nodes_dict[s]["sources"].add(source_file)

            # Register object node
            if o not in nodes_dict:
                nodes_dict[o] = {
                    "id": o,
                    "label": o,
                    "in_degree": 0,
                    "out_degree": 0,
                    "degree": 0,
                    "sources": set()
                }
            nodes_dict[o]["in_degree"] += 1
            nodes_dict[o]["degree"] += 1
            if source_file:
                nodes_dict[o]["sources"].add(source_file)

            # Register edge
            snippet = (content[:240] + "...") if content and len(content) > 240 else (content or "")
            edges.append({
                "id": f"e_{kg_id}",
                "from": s,
                "to": o,
                "label": p,
                "predicate": p,
                "conversation_id": conv_id,
                "chunk_id": chunk_id,
                "source_doc": source_file,
                "snippet": snippet
            })

        # Calculate node groups and sizes based on connectivity
        nodes = []
        for node_id, data in nodes_dict.items():
            deg = data["degree"]
            if deg >= 4:
                group = "core"
                color = "#6366f1"
                size = 28
            elif data["out_degree"] > 0 and data["in_degree"] == 0:
                group = "source"
                color = "#3b82f6"
                size = 20
            elif data["in_degree"] > 0 and data["out_degree"] == 0:
                group = "leaf"
                color = "#10b981"
                size = 18
            else:
                group = "intermediate"
                color = "#8b5cf6"
                size = 22

            nodes.append({
                "id": node_id,
                "label": node_id,
                "degree": deg,
                "in_degree": data["in_degree"],
                "out_degree": data["out_degree"],
                "group": group,
                "color": color,
                "size": size,
                "sources": sorted(list(data["sources"]))
            })

        return {
            "nodes": nodes,
            "edges": edges,
            "stats": {
                "total_nodes": len(nodes),
                "total_edges": len(edges),
                "predicates": sorted(list(predicates))
            }
        }



