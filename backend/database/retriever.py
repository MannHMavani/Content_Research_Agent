import asyncio
from typing import List
from langchain_core.retrievers import BaseRetriever
from langchain_core.callbacks import CallbackManagerForRetrieverRun, AsyncCallbackManagerForRetrieverRun
from langchain_core.documents import Document
from pydantic import Field

from backend.database.database import (
    get_conversation_document_sources,
    search_documents,
    search_knowledge_graph,
)
from backend.database.vector_db import search_vector_store

def _rrf_doc_key(doc: Document) -> tuple:
    meta = doc.metadata or {}
    return (
        meta.get("source", ""),
        meta.get("page", ""),
        meta.get("start_seconds", ""),
        doc.page_content,
    )


def reciprocal_rank_fusion(results_vector: List[Document], results_keyword: List[Document], k: int = 60, top_n: int = 5) -> List[Document]:
    """
    Applies Reciprocal Rank Fusion (RRF) on two retrieved lists of Documents.
    Deduplicates within each list and keys by source/page/timestamp/content so distinct
    identical short chunks do not collapse and duplicate hits do not double-count.
    """
    fused_scores = {}
    doc_map = {}

    seen_vec = set()
    for rank, doc in enumerate(results_vector):
        key = _rrf_doc_key(doc)
        if key in seen_vec:
            continue
        seen_vec.add(key)
        doc_map.setdefault(key, doc)
        fused_scores[key] = fused_scores.get(key, 0.0) + 1.0 / (k + rank + 1)

    seen_kw = set()
    for rank, doc in enumerate(results_keyword):
        key = _rrf_doc_key(doc)
        if key in seen_kw:
            continue
        seen_kw.add(key)
        doc_map.setdefault(key, doc)
        fused_scores[key] = fused_scores.get(key, 0.0) + 1.0 / (k + rank + 1)

    sorted_keys = sorted(fused_scores.keys(), key=lambda x: fused_scores[x], reverse=True)
    return [doc_map[key] for key in sorted_keys[:top_n]]

class HybridRetriever(BaseRetriever):
    """
    A Langchain-compatible retriever that performs Hybrid Search (ChromaDB + PostgreSQL TSVECTOR)
    and merges it with local Knowledge Graph context (GraphRAG).
    """
    k: int = Field(default=5)
    conversation_id: int = Field(default=None)
    workspace_id: int = Field(default=None)

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> List[Document]:
        """
        Fallback sync implementation.
        """
        import asyncio
        try:
            loop = asyncio.get_event_loop()
        except RuntimeError:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
        
        if loop.is_running():
            # Run in executor to avoid event loop conflicts
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor() as pool:
                return pool.submit(
                    lambda: asyncio.run(self._aget_relevant_documents(query))
                ).result()
        else:
            return loop.run_until_complete(self._aget_relevant_documents(query))

    async def _aget_relevant_documents(
        self, query: str, *, run_manager: AsyncCallbackManagerForRetrieverRun = None
    ) -> List[Document]:
        """
        Retrieves hybrid relevance-fused documents and appends Knowledge Graph context asynchronously.
        """
        conv_id = self.conversation_id if self.conversation_id else None
        allowed_sources = None
        sources_lookup_failed = False

        if conv_id is not None:
            try:
                allowed_sources = await get_conversation_document_sources(self.workspace_id, conv_id)
            except Exception as e:
                print(f"Failed to resolve conversation document sources: {e}")
                sources_lookup_failed = True

        # 1. Semantic Vector Search (ChromaDB)
        if sources_lookup_failed:
            vector_docs = []
        else:
            try:
                vector_docs = await asyncio.to_thread(
                    search_vector_store,
                    query,
                    workspace_id=self.workspace_id,
                    k=self.k,
                    conversation_id=conv_id,
                    allowed_sources=allowed_sources,
                )
            except Exception as e:
                print(f"ChromaDB search failed: {e}")
                vector_docs = []

        # 2. Keyword Search (PostgreSQL TSVECTOR)
        try:
            keyword_results = await search_documents(
                query,
                workspace_id=self.workspace_id,
                limit=self.k,
                conversation_id=conv_id,
            )
            keyword_docs = [Document(page_content=content, metadata=meta) for content, meta in keyword_results]
        except Exception as e:
            print(f"PostgreSQL FTS search failed: {e}")
            keyword_docs = []

        # 3. Merge results using Reciprocal Rank Fusion
        fused_docs = reciprocal_rank_fusion(vector_docs, keyword_docs, top_n=self.k)

        # 4. Inject Knowledge Graph context (GraphRAG)
        if conv_id or self.workspace_id:
            try:
                triplets = await search_knowledge_graph(
                    query,
                    conversation_id=conv_id,
                    workspace_id=self.workspace_id,
                    limit=10,
                )
                if triplets:
                    kg_content = "Knowledge Graph Context (Extracted Relationships):\n" + "\n".join(f"- {t}" for t in triplets)
                    kg_doc = Document(
                        page_content=kg_content,
                        metadata={"source": "Knowledge Graph", "media_type": "text"}
                    )
                    fused_docs.insert(0, kg_doc)
            except Exception as e:
                print(f"Knowledge Graph search failed: {e}")

        return fused_docs

def get_retriever(conversation_id: int = None, workspace_id: int = None) -> HybridRetriever:
    """
    Returns an instance of the HybridRetriever.
    """
    return HybridRetriever(k=5, conversation_id=conversation_id, workspace_id=workspace_id)
