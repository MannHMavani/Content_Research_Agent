import logging
import os
import threading
import chromadb
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from backend.config.settings import settings

logger = logging.getLogger(__name__)
_CHROMA_NOT_FOUND_ERROR = getattr(getattr(chromadb, "errors", None), "NotFoundError", None)
_embeddings_lock = threading.Lock()
_chroma_client_lock = threading.Lock()


def _is_missing_collection_error(exc: Exception) -> bool:
    if _CHROMA_NOT_FOUND_ERROR is not None and isinstance(exc, _CHROMA_NOT_FOUND_ERROR):
        return True
    msg = str(exc).lower()
    return "does not exist" in msg or "not found" in msg

_embeddings = None

def get_embeddings():
    global _embeddings
    if _embeddings is None:
        with _embeddings_lock:
            if _embeddings is None:
                # Load local sentence transformers model once across concurrent threads
                _embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    return _embeddings

# Place Chroma DB in storage directory alongside sqlite db
PERSIST_DIRECTORY = os.path.join(settings.LOCAL_DB_DIR, "chroma_db")

_chroma_client = None

def get_raw_chroma_client():
    global _chroma_client
    if _chroma_client is None:
        with _chroma_client_lock:
            if _chroma_client is None:
                os.makedirs(PERSIST_DIRECTORY, exist_ok=True)
                _chroma_client = chromadb.PersistentClient(path=PERSIST_DIRECTORY)
    return _chroma_client

def get_vector_store(workspace_id: int = None) -> Chroma:
    """
    Returns an instance of ChromaDB vector store reusing the locked singleton client.
    Uses collection namespaces per workspace.
    """
    embeddings = get_embeddings()
    client = get_raw_chroma_client()
    collection_name = f"workspace_{workspace_id}" if workspace_id is not None else "global_docs"
    return Chroma(
        client=client,
        embedding_function=embeddings,
        collection_name=collection_name
    )

def add_documents_to_vector_store(documents, workspace_id: int = None):
    """
    Indexes document chunks into the Chroma vector store.
    """
    db = get_vector_store(workspace_id)
    db.add_documents(documents)

def search_vector_store(
    query: str,
    workspace_id: int = None,
    k: int = 5,
    conversation_id: int = None,
    allowed_sources: list[str] | None = None,
):
    """
    Performs semantic search queries against ChromaDB, optionally scoped to allowed sources or a conversation.
    """
    search_filter = None
    if allowed_sources is not None:
        if len(allowed_sources) == 0:
            return []
        if len(allowed_sources) == 1:
            search_filter = {"source": allowed_sources[0]}
        else:
            search_filter = {"source": {"$in": allowed_sources}}
    elif conversation_id is not None:
        search_filter = {"conversation_id": conversation_id}

    db = get_vector_store(workspace_id)
    if search_filter is not None:
        return db.similarity_search(query, k=k, filter=search_filter)
    return db.similarity_search(query, k=k)

def delete_vector_store_documents(filename: str, workspace_id: int = None, conversation_id: int = None):
    """
    Deletes all vector store records associated with a specific filename and optional conversation using direct client.
    """
    try:
        client = get_raw_chroma_client()
        collection_name = f"workspace_{workspace_id}" if workspace_id is not None else "global_docs"
        try:
            collection = client.get_collection(collection_name)
        except Exception as e:
            if _is_missing_collection_error(e):
                return
            raise

        # Filter at Chroma layer when conversation_id is provided instead of scanning the entire collection
        get_kwargs = {"include": ["metadatas"]}
        if conversation_id is not None:
            get_kwargs["where"] = {"conversation_id": conversation_id}
        results = collection.get(**get_kwargs)
        ids_to_delete = []

        for i, meta in enumerate(results.get("metadatas") or []):
            if not isinstance(meta, dict):
                continue
            source = meta.get("source")
            if isinstance(source, str) and (os.path.basename(source) == filename or source == filename):
                ids_to_delete.append(results["ids"][i])

        if ids_to_delete:
            collection.delete(ids=ids_to_delete)
    except Exception:
        logger.exception("Error deleting vector store documents for workspace %s", workspace_id)
        raise

def delete_vector_store_conversation(conversation_id: int, workspace_id: int = None):
    """
    Ultra-fast direct deletion of all vector store records for a conversation without loading PyTorch.
    """
    try:
        client = get_raw_chroma_client()
        collection_name = f"workspace_{workspace_id}" if workspace_id is not None else "global_docs"
        try:
            collection = client.get_collection(collection_name)
        except Exception as e:
            if _is_missing_collection_error(e):
                return
            raise
        collection.delete(where={"conversation_id": conversation_id})
    except Exception:
        logger.exception("Error deleting vector store conversation %s for workspace %s", conversation_id, workspace_id)
        raise


def delete_vector_store_sources(sources: list[str], workspace_id: int = None):
    """
    Deletes vector store records matching exact metadata `source` strings without loading PyTorch.
    """
    unique_sources = list(dict.fromkeys(s for s in sources if isinstance(s, str) and s))
    if not unique_sources:
        return
    try:
        client = get_raw_chroma_client()
        collection_name = f"workspace_{workspace_id}" if workspace_id is not None else "global_docs"
        try:
            collection = client.get_collection(collection_name)
        except Exception as e:
            if _is_missing_collection_error(e):
                return
            raise
        for source in unique_sources:
            collection.delete(where={"source": source})
    except Exception:
        logger.exception("Error deleting vector store sources for workspace %s", workspace_id)
        raise

def delete_all_vector_store_documents(workspace_id: int = None):
    """
    Clears all documents from the vector store collection.
    """
    try:
        client = get_raw_chroma_client()
        collection_name = f"workspace_{workspace_id}" if workspace_id is not None else "global_docs"
        try:
            client.delete_collection(collection_name)
        except Exception as e:
            if _is_missing_collection_error(e):
                return
            raise
    except Exception:
        logger.exception("Error clearing vector store for workspace %s", workspace_id)
        raise


