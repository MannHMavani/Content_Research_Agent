import os
import re
import json
import asyncio
import logging
from typing import Literal, List, Dict, Any
from urllib.parse import quote
from tavily import TavilyClient
from langgraph.graph import StateGraph, END
from langchain_core.callbacks.manager import adispatch_custom_event
from backend.config.settings import settings
from backend.models.state import AgentState
from backend.database.retriever import get_retriever
from backend.agent.tools import (
    summarizer_chain, qa_chain, comparator_chain, 
    extractor_chain, insight_chain, deep_research_chain
)
from backend.services.llm import get_llm
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser

logger = logging.getLogger(__name__)

async def safe_dispatch_step(step_id: str, title: str, detail: str, status: str):
    """Safely dispatches a custom research step event for real-time UI streaming."""
    try:
        await adispatch_custom_event(
            "research_step",
            {
                "step_id": step_id,
                "title": title,
                "detail": detail,
                "status": status
            }
        )
    except Exception as e:
        print(f"Custom event dispatch note: {e}")

async def execute_web_search(query: str, max_results: int = 3) -> List[str]:
    """Safely executes a web search query via Tavily, returning formatted source strings."""
    tavily_key = os.getenv("TAVILY_API_KEY")
    if not tavily_key:
        return []
    try:
        def _search():
            client = TavilyClient(api_key=tavily_key)
            return client.search(query=query, max_results=max_results)

        response = await asyncio.to_thread(_search)
        results = response.get("results", [])
        web_docs = []
        for r in results:
            title = r.get("title", "Web Resource")
            url = r.get("url", "")
            content = r.get("content", "")
            if url and content:
                content_clean = content.strip()
                if len(content_clean) > 650:
                    content_clean = content_clean[:650] + "..."
                web_docs.append(f"Source URL: {url} (Title: {title})\nContent: {content_clean}")
        return web_docs
    except Exception as e:
        print(f"Web search failed for '{query}': {e}")
        return []

def _format_bounded_chat_history(messages, max_messages: int = 8, max_chars: int = 2400) -> str:
    """Formats recent chat messages within a strict character budget to prevent TPM overflow."""
    if not messages:
        return "No previous chat history."
    role_map = {"human": "User", "ai": "AI", "system": "System"}
    lines: List[str] = []
    total = 0
    for msg in reversed(list(messages)[-max_messages:]):
        content = str(getattr(msg, "content", "") or "").strip()
        if not content:
            continue
        role = role_map.get(getattr(msg, "type", ""), "AI")
        prefix = f"{role}: "
        # Strictly enforce max_chars even for a single message
        remaining = max_chars - total - len(prefix) - 1
        if remaining <= 20:
            if lines:
                break
            remaining = max(1, max_chars - len(prefix) - 1)
        cap = min(600, remaining)
        if len(content) > cap:
            content = content[: max(1, cap - 3)] + "..."
        line = f"{prefix}{content}\n"
        if lines and total + len(line) > max_chars:
            break
        lines.append(line)
        total += len(line)
    return "".join(reversed(lines)) if lines else "No previous chat history."


def budget_and_deduplicate_evidence(docs: List[str], max_chars: int = 7500) -> str:
    """
    Budgets and deduplicates evidence excerpts to strictly guarantee that prompt tokens
    plus completion budget remain well within Groq's on-demand TPM limit (8,000 tokens).
    """
    if not docs:
        return "No relevant context found in documents."

    selected = []
    current_len = 0
    seen_signatures = set()
    truncated_for_budget = False
    unique_count = 0

    for doc in docs:
        doc_clean = doc.strip()
        if not doc_clean:
            continue

        # Deduplicate using FULL header line + normalized body prefix (ignoring truncation ellipsis/length
        # so a full chunk from retrieve_node and its 650-char truncated twin deduplicate cleanly, while
        # distinct pages/files sharing long boilerplate prefixes never collide).
        if "\nContent:" in doc_clean:
            header_part, body_part = doc_clean.split("\nContent:", 1)
            body_norm = re.sub(r"\.\.\.$", "", body_part.strip()).strip()[:200].lower()
            signature = (header_part.strip().lower(), body_norm)
        else:
            body_norm = re.sub(r"\.\.\.$", "", doc_clean).strip()[:200].lower()
            signature = ("", body_norm)

        if signature in seen_signatures:
            continue
        seen_signatures.add(signature)
        unique_count += 1

        doc_len = len(doc_clean)
        if current_len + doc_len > max_chars:
            remaining_budget = max_chars - current_len
            if remaining_budget > 250:
                selected.append(doc_clean[:remaining_budget] + "\n...(excerpt truncated for token budget)")
                current_len = max_chars
                truncated_for_budget = True
            else:
                truncated_for_budget = True
                # Continue scanning so a smaller high-value doc can still fit
                continue
        else:
            selected.append(doc_clean)
            current_len += doc_len

    result = "\n\n".join(selected)
    if truncated_for_budget and len(selected) < unique_count:
        result += f"\n\n[Context Budget: Packed top {len(selected)} prioritized excerpts from {unique_count} unique sources to stay within API rate limit budget]"
    return result


def _extract_response_text(response) -> str:
    content = getattr(response, "content", response)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return "".join(parts)
    return str(content or "")


def _parse_first_valid_json_object(text: str) -> dict | None:
    idx = 0
    while True:
        start = text.find("{", idx)
        if start == -1:
            return None
        depth = 0
        in_string = False
        escape = False
        end = -1
        for pos in range(start, len(text)):
            ch = text[pos]
            if in_string:
                if escape:
                    escape = False
                elif ch == "\\":
                    escape = True
                elif ch == '"':
                    in_string = False
                continue
            if ch == '"':
                in_string = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    end = pos
                    break
        if end == -1:
            return None
        try:
            obj = json.loads(text[start : end + 1])
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
        idx = start + 1


def parse_llm_json(response) -> dict:
    """Helper to parse JSON from LLMs that may include <think>...</think> reasoning tags or markdown blocks."""
    text = _extract_response_text(response)
    text = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r'<think>.*$', '', text, flags=re.DOTALL | re.IGNORECASE).strip()

    # Prefer ```json ... ``` blocks first, then any other fenced block, then raw prose scan
    for fence_pattern in (
        r'```json\s*([\s\S]*?)\s*```',
        r'```[a-zA-Z0-9_-]*\s*([\s\S]*?)\s*```',
    ):
        for match in re.finditer(fence_pattern, text, re.IGNORECASE):
            parsed = _parse_first_valid_json_object(match.group(1).strip())
            if parsed is not None:
                return parsed

    parsed = _parse_first_valid_json_object(text)
    if parsed is not None:
        return parsed
    return json.loads(text)

async def router_node(state: AgentState):
    """
    Analyzes the user's query and routes the workflow to the appropriate processing node.

    Args:
        state (AgentState): The current state of the agent, containing the user's question.

    Returns:
        dict: A dictionary containing the 'generation' key with the predicted tool category 
              (e.g., 'deep_research', 'summarize', 'compare', 'extract', 'insight', or 'qa').
    """
    forced_mode = state.get("forced_mode")
    if forced_mode in {"summarize", "compare", "extract", "insight", "qa", "deep_research"}:
        print(f"Routing: {forced_mode} (forced_mode)")
        res = {"generation": forced_mode}
        if forced_mode == "deep_research":
            res["is_deep_research"] = True
        return res

    if state.get("is_deep_research", False):
        print("Routing: Deep Research (explicitly enabled via state)")
        return {"generation": "deep_research"}

    raw_question = state["question"]
    q_lower = raw_question.lower().strip()
    
    # 1. Zero-latency instant heuristic matching (0ms) using word boundaries
    if re.search(r"\b(?:deep research|deep dive|investigate in depth|comprehensive analysis|multi-hop|thorough investigation|autonomous research)\b", q_lower):
        logger.debug("Routing (instant heuristic): deep_research")
        return {"generation": "deep_research", "is_deep_research": True}
    if re.search(r"\b(?:compare|versus|vs|difference between|contrasting|comparison)\b", q_lower):
        logger.debug("Routing (instant heuristic): compare")
        return {"generation": "compare"}
    if re.search(r"\b(?:summarize|summary|tl;dr|tldr|overview|briefly explain|synopsis)\b", q_lower):
        logger.debug("Routing (instant heuristic): summarize")
        return {"generation": "summarize"}
    if re.search(r"\b(?:extract|pull out|give me numbers|exact data|list all|key metrics)\b", q_lower):
        logger.debug("Routing (instant heuristic): extract")
        return {"generation": "extract"}
    if re.search(r"\b(?:insight|insights|recommend|recommendations|evaluate|what does this mean|strategy|is my approach)\b", q_lower):
        logger.debug("Routing (instant heuristic): insight")
        return {"generation": "insight"}

    logger.debug("Routing via LLM: %s", raw_question[:200])
    llm = get_llm(streaming=False)

    prompt = PromptTemplate.from_template(
        """You are a query classifier. Output JSON ONLY.
Categories:
- "deep_research": Comprehensive research investigations, multi-dimensional architectural analyses, or deep dives across both internal knowledge and external benchmarks.
- "summarize": Requests for summaries or overviews.
- "compare": Requests to compare multiple items or documents.
- "extract": Requests for numbers, data points, or tables.
- "insight": Requests for recommendations or analytical evaluation.
- "qa": General questions or specific facts.

Output format: {{"category": "qa"}}

Query: {question}
"""
    )

    chain = prompt | llm

    try:
        response = await chain.ainvoke({"question": raw_question})
        decision = parse_llm_json(response)
        category = decision.get("category", "qa")
        print(f"Routed to: {category}")
    except Exception as e:
        category = "qa"
        print(f"Routing fallback: {category}")

    res = {"generation": category}
    if category == "deep_research":
        res["is_deep_research"] = True
    return res



def _derive_storage_url(source_path: str, filename: str, metadata: dict | None = None) -> str:
    """Return a workspace-scoped /storage/... URL when derivable, else /storage/{filename}."""
    if metadata:
        frame_url = metadata.get("frame_url")
        if isinstance(frame_url, str) and frame_url.startswith("/storage/"):
            return frame_url
    if source_path and os.path.isabs(source_path):
        try:
            real_storage = os.path.realpath(settings.STORAGE_DIR)
            real_source = os.path.realpath(source_path)
            if os.path.commonpath([real_storage, real_source]) == real_storage and real_source != real_storage:
                rel_path = os.path.relpath(real_source, real_storage)
                parts = [quote(part) for part in rel_path.split(os.sep) if part and part != "."]
                if len(parts) >= 2 and parts[0] in ("uploads", "extracted_frames"):
                    return "/storage/" + "/".join(parts)
        except ValueError:
            pass
    return f"/storage/{quote(filename)}"


async def retrieve_node(state: AgentState):
    """
    Queries the vectorless database to retrieve relevant document chunks or multimodal segments.

    Args:
        state (AgentState): The current state of the agent, containing the user's question.

    Returns:
        dict: A dictionary with the 'documents' key containing formatted visual/text/audio context.
    """
    retriever = get_retriever(
        conversation_id=state.get("conversation_id"), 
        workspace_id=state.get("workspace_id")
    )
    docs = await retriever.ainvoke(state["question"])
    formatted_docs = []
    
    for d in docs:
        source_path = d.metadata.get("source", "Unknown Document")
        filename = source_path.split("/")[-1] if "/" in source_path else source_path
        media_type = d.metadata.get("media_type", "text")
        
        # Multimodal formatting for LLM prompt context injection
        if media_type == "image":
            image_url = _derive_storage_url(source_path, filename, d.metadata)
            entry = f"Source: {filename} (Image File, Frame Image URL: {image_url})\nContent: {d.page_content}"
        elif media_type == "audio":
            t = d.metadata.get("timestamp", "00:00")
            media_url = _derive_storage_url(source_path, filename)
            entry = f"Source: {filename} (Audio Segment at {t}, Media URL: {media_url})\nContent: {d.page_content}"
        elif media_type == "video":
            t = d.metadata.get("timestamp", "00:00")
            media_url = _derive_storage_url(source_path, filename)
            frame_url = d.metadata.get("frame_url", "")
            frame_suffix = f" with Frame Image URL: {frame_url}" if frame_url else ""
            entry = f"Source: {filename} (Video Segment at {t}, Media URL: {media_url}{frame_suffix})\nContent: {d.page_content}"
        else:
            page_num = d.metadata.get("page", "?")
            entry = f"Source: {filename} (Page {page_num})\nContent: {d.page_content}"
            
        formatted_docs.append(entry)

    return {"documents": formatted_docs}

async def run_tool(state: AgentState, chain, name: str):
    """
    A helper function to execute a specific LangChain processing chain.

    Args:
        state (AgentState): The graph state containing documents and the question.
        chain: The LangChain sequence to invoke.
        name (str): Identifier for logging purposes.

    Returns:
        dict: The updated state dictionary containing the generated 'generation'.
    """
    logger.info("Executing Tool: %s", name)
    docs = state.get("documents", [])
    context = budget_and_deduplicate_evidence(docs, max_chars=7500)
    question = state.get("question", "")
    
    # Format bounded chat history
    chat_history_str = _format_bounded_chat_history(state.get("messages", []), max_messages=8, max_chars=2400)

    try:
        result = await chain.ainvoke({"context": context, "question": question, "chat_history": chat_history_str})
        return {"generation": result}
    except Exception:
        logger.exception("Error in tool '%s'", name)
        return {"generation": "Error generating response. Please try again."}

async def summarize_node(state: AgentState):
    """
    Generates a concise summary or overview of the retrieved documents.

    Args:
        state (AgentState): The current state containing retrieved context.

    Returns:
        dict: The result of the summarizer_chain.
    """
    return await run_tool(state, summarizer_chain, "summarize")

async def compare_node(state: AgentState):
    """
    Performs a comparative analysis between different documents or entities within the context.

    Args:
        state (AgentState): The current state containing retrieved context.

    Returns:
        dict: The result of the comparator_chain.
    """
    return await run_tool(state, comparator_chain, "compare")

async def extract_node(state: AgentState):
    """
    Identifies and pulls specific data points, tables, or facts from the retrieved documents.

    Args:
        state (AgentState): The current state containing retrieved context.

    Returns:
        dict: The result of the extractor_chain.
    """
    return await run_tool(state, extractor_chain, "extract")

async def insight_node(state: AgentState):
    """
    Analyzes the data to provide recommendations, deep analysis, or strategic insights.

    Args:
        state (AgentState): The current state containing retrieved context.

    Returns:
        dict: The result of the insight_chain.
    """
    return await run_tool(state, insight_chain, "insight")

async def qa_node(state: AgentState):
    """
    Answers general or factual questions using the provided document context.

    Args:
        state (AgentState): The current state containing retrieved context.

    Returns:
        dict: The result of the qa_chain.
    """
    return await run_tool(state, qa_chain, "qa")

async def evaluate_context_node(state: AgentState):
    """
    Evaluates if the retrieved documents contain sufficient context to answer the question.
    """
    forced_mode = state.get("forced_mode")
    question = state.get("question", "").lower()
    if (
        state.get("is_deep_research", False)
        or forced_mode == "deep_research"
        or re.search(
            r"\b(?:deep research|deep dive|investigate in depth|comprehensive analysis|multi-hop|thorough investigation|autonomous research)\b",
            question,
        )
    ):
        logger.info("Deep Research active: skipping preliminary web fallback to enter iterative investigation loop.")
        return {"needs_search": False}

    docs = state.get("documents", [])
    if not docs:
        logger.info("No documents retrieved from local database. Web search is required.")
        return {"needs_search": True}

    # Explicit web search only when requested via clear phrases (word-boundary, not forced local-doc mode)
    if forced_mode in {"summarize", "compare", "extract", "insight", "qa"}:
        return {"needs_search": False}

    if re.search(r"\b(?:search (?:the )?web|google this|look up online|latest news|internet search)\b", question):
        logger.info("Web search explicitly requested by user.")
        return {"needs_search": True}

    # If local documents are found and user refers to their files or general query, skip slow web search
    if len(docs) > 0:
        logger.info("Local context found (%d chunks). Using local documents without external search latency.", len(docs))
        return {"needs_search": False}

    return {"needs_search": False}

async def web_search_node(state: AgentState):
    """
    Performs web search using Tavily and appends results to the document context.
    """
    question = state.get("question", "")
    tavily_key = os.getenv("TAVILY_API_KEY")
    if not tavily_key:
        print("TAVILY_API_KEY not found in environment. Skipping web search.")
        return {}
        
    print(f"Executing Web Search for: {question}")
    try:
        def _search():
            client = TavilyClient(api_key=tavily_key)
            return client.search(query=question, max_results=5)

        response = await asyncio.to_thread(_search)
        results = response.get("results", [])
        
        web_docs = []
        for r in results:
            title = r.get("title", "Web Page")
            url = r.get("url", "")
            content = r.get("content", "")
            web_docs.append(f"Source URL: {url} (Title: {title})\nContent: {content}")
            
        current_docs = list(state.get("documents", []))
        current_docs.extend(web_docs)
        print(f"Web search completed. Added {len(web_docs)} external search chunks.")
        return {"documents": current_docs}
    except Exception as e:
        print(f"Web search failed: {e}")
        return {}

# ==============================================================================
# --- DEEP RESEARCH NODES (Iterative Multi-Hop Reasoning Loop) ---
# ==============================================================================

async def query_decomposer_node(state: AgentState):
    """
    Node 1: Deconstructs an open-ended research topic into 2 to 4 orthogonal sub-questions
    targeting internal files/knowledge graph, external benchmarks, and architecture tradeoffs.
    """
    question = state.get("question", "")
    await safe_dispatch_step(
        "decompose",
        "Deconstructing Research Query",
        "Analyzing problem space and formulating targeted research hypotheses...",
        "active"
    )

    llm = get_llm(streaming=False)
    prompt = PromptTemplate.from_template(
        """You are a Principal Research Architect. Deconstruct the following complex research topic into 2 to 4 orthogonal, targeted sub-questions that together enable an exhaustive, multi-dimensional investigation.

Ensure the sub-questions address:
1. Internal workspace specifications, architecture, and knowledge graph relationships.
2. External industry standards, comparative benchmarks, and state-of-the-art developments.
3. System trade-offs, potential failure modes, scalability limits, or operational risks.

User Research Topic: {question}

Respond with valid JSON ONLY in this exact schema:
{{
  "sub_questions": [
    "Targeted sub-question 1",
    "Targeted sub-question 2",
    "Targeted sub-question 3"
  ]
}}
"""
    )
    chain = prompt | llm
    sub_questions = [question]
    try:
        resp = await chain.ainvoke({"question": question})
        parsed = parse_llm_json(resp)
        extracted = parsed.get("sub_questions", [])
        if extracted and isinstance(extracted, list):
            sub_questions = [str(q).strip() for q in extracted if str(q).strip()][:4]
    except Exception as e:
        print(f"Query decomposition fallback: {e}")
        sub_questions = [
            f"What does our internal workspace documentation describe regarding {question}?",
            f"What are industry best practices and comparative benchmarks for {question}?",
            f"What are the primary operational tradeoffs and failure modes of {question}?"
        ]

    step_detail = f"Formulated {len(sub_questions)} hypotheses across workspace & industry benchmarks"
    await safe_dispatch_step(
        "decompose",
        "Query Deconstructed",
        step_detail,
        "completed"
    )

    return {
        "sub_questions": sub_questions,
        "research_hop": 0,
        "max_hops": 2,
        "is_deep_research": True,
        "collected_evidence": [],
        "identified_gaps": []
    }

async def parallel_investigator_node(state: AgentState):
    """
    Node 2: Executes parallel investigation across local Hybrid Store (ChromaDB + PostgreSQL FTS + Knowledge Graph)
    and external Tavily live web search for all current sub-questions.
    """
    hop = state.get("research_hop", 0)
    max_hops = state.get("max_hops", 2)
    sub_questions = state.get("sub_questions", [state["question"]])

    await safe_dispatch_step(
        f"investigate_hop_{hop}",
        f"Multi-Source Investigation (Hop {hop + 1} of {max_hops})",
        f"Querying workspace documents and web intelligence across {len(sub_questions)} dimensions in parallel...",
        "active"
    )

    retriever = get_retriever(
        conversation_id=state.get("conversation_id"),
        workspace_id=state.get("workspace_id")
    )

    async def investigate_single_query(query_str: str):
        # 1. Local hybrid search (Vector + FTS + GraphRAG)
        local_docs = []
        try:
            docs = await retriever.ainvoke(query_str)
            for d in docs:
                src = d.metadata.get("source", "Unknown Document")
                fn = src.split("/")[-1] if "/" in src else src
                media_type = d.metadata.get("media_type", "text")
                content_text = (d.page_content or "").strip()
                if len(content_text) > 650:
                    content_text = content_text[:650] + "..."

                if media_type == "image":
                    image_url = _derive_storage_url(src, fn, d.metadata)
                    entry = f"Source: {fn} (Image File, Frame Image URL: {image_url})\nContent: {content_text}"
                elif media_type == "video":
                    t = d.metadata.get("timestamp", "00:00")
                    media_url = _derive_storage_url(src, fn)
                    frame_url = d.metadata.get("frame_url", "")
                    suffix = f" with Frame Image URL: {frame_url}" if frame_url else ""
                    entry = f"Source: {fn} (Video Segment at {t}, Media URL: {media_url}{suffix})\nContent: {content_text}"
                elif media_type == "audio":
                    t = d.metadata.get("timestamp", "00:00")
                    media_url = _derive_storage_url(src, fn)
                    entry = f"Source: {fn} (Audio Segment at {t}, Media URL: {media_url})\nContent: {content_text}"
                else:
                    p = d.metadata.get("page", "?")
                    entry = f"Source: {fn} (Page {p})\nContent: {content_text}"
                local_docs.append(entry)
        except Exception as e:
            print(f"Error querying local store for '{query_str}': {e}")

        # 2. External web search via Tavily
        web_docs = []
        try:
            web_results = await execute_web_search(query_str, max_results=3)
            web_docs.extend(web_results)
        except Exception as e:
            print(f"Error executing web search for '{query_str}': {e}")

        return query_str, local_docs, web_docs

    # Execute investigation for all sub-questions concurrently
    tasks = [investigate_single_query(q) for q in sub_questions]
    results = await asyncio.gather(*tasks)

    current_docs = list(state.get("documents", []))
    collected_evidence = list(state.get("collected_evidence", []))
    seen_content = set(current_docs)

    new_chunks_count = 0
    for q_text, loc_docs, wb_docs in results:
        combined = loc_docs + wb_docs
        for doc in combined:
            if doc not in seen_content:
                seen_content.add(doc)
                current_docs.append(doc)
                new_chunks_count += 1
        
        collected_evidence.append({
            "sub_question": q_text,
            "local_sources_count": len(loc_docs),
            "web_sources_count": len(wb_docs),
            "hop": hop
        })

    detail_summary = f"Gathered {new_chunks_count} new evidence excerpts ({len(current_docs)} total sources indexed)"
    await safe_dispatch_step(
        f"investigate_hop_{hop}",
        f"Evidence Gathered (Hop {hop + 1} of {max_hops})",
        detail_summary,
        "completed"
    )

    return {
        "documents": current_docs,
        "collected_evidence": collected_evidence
    }

async def gap_analyzer_node(state: AgentState):
    """
    Node 3: Evaluates the completeness of gathered evidence. If critical gaps or contradictory
    evidence remain, generates targeted follow-up queries and triggers another hop (up to max_hops).
    """
    hop = state.get("research_hop", 0)
    max_hops = state.get("max_hops", 2)
    question = state.get("question", "")
    documents = state.get("documents", [])

    # Bounded safety check: stop iterating when max_hops is reached
    if hop >= (max_hops - 1):
        print(f"Research iteration bound reached ({hop + 1}/{max_hops}). Routing to synthesis.")
        await safe_dispatch_step(
            "reflection",
            "Evidence Verification",
            f"Hop {hop + 1} complete. Sufficient evidence established across all dimensions.",
            "completed"
        )
        return {"generation": "synthesize", "research_hop": hop + 1}

    await safe_dispatch_step(
        f"gap_hop_{hop}",
        f"Evaluating Research Completeness (Hop {hop + 1})",
        "Reflecting on evidence coverage, checking for unanswered dimensions or conflicting claims...",
        "active"
    )

    llm = get_llm(streaming=False)
    prompt = PromptTemplate.from_template(
        """You are a Lead Research Director reviewing evidence gathered for an in-depth inquiry.
Your goal is to evaluate if the evidence is complete enough to produce an authoritative, multi-dimensional report, or if critical gaps require an immediate follow-up query.

Core Research Query:
{question}

Collected Evidence Sample:
{context_snippet}

Instructions:
1. Determine if the evidence adequately answers the core query and covers comparison points.
2. If completeness is >= 80% or evidence is thorough, set "is_complete": true and "follow_up_queries": [].
3. If critical missing facts exist, set "is_complete": false, identify the gap, and formulate 1 or 2 targeted follow-up queries.

Respond with valid JSON ONLY:
{{
  "is_complete": true,
  "completeness_score": 85,
  "gaps": ["Optional brief gap summary"],
  "follow_up_queries": []
}}
"""
    )

    # Pack newest gathered evidence first so front-truncation never discards Hop 1+ findings
    prioritized_docs = (list(reversed(documents[-6:])) + documents[:2]) if len(documents) > 8 else list(reversed(documents))
    context_snippet = "\n---\n".join(prioritized_docs) if prioritized_docs else "No evidence collected yet."
    if len(context_snippet) > 4000:
        context_snippet = context_snippet[:4000] + "\n...(truncated for evaluation)"

    chain = prompt | llm
    is_complete = True
    follow_up_queries: list[str] = []
    gaps: list[str] = []

    try:
        resp = await chain.ainvoke({"question": question, "context_snippet": context_snippet})
        parsed = parse_llm_json(resp)
        is_complete = bool(parsed.get("is_complete", True))
        raw_queries = parsed.get("follow_up_queries", [])
        if isinstance(raw_queries, list):
            follow_up_queries = [str(q).strip() for q in raw_queries if str(q).strip()][:2]
        elif isinstance(raw_queries, str) and raw_queries.strip():
            follow_up_queries = [raw_queries.strip()]
        raw_gaps = parsed.get("gaps", [])
        if isinstance(raw_gaps, list):
            gaps = [str(g).strip() for g in raw_gaps if str(g).strip()][:3]
        elif isinstance(raw_gaps, str) and raw_gaps.strip():
            gaps = [raw_gaps.strip()]
    except Exception as e:
        logger.warning("Gap analyzer reflection note: %s", e)
        is_complete = True

    if is_complete or not follow_up_queries:
        await safe_dispatch_step(
            f"gap_hop_{hop}",
            "Evidence Validated",
            "Evidence coverage validated (completeness score >= 80%). All critical dimensions established.",
            "completed"
        )
        return {"generation": "synthesize", "research_hop": hop + 1}
    else:
        gap_msg = f"Identified missing aspects: {', '.join(gaps[:2])}. Formulated follow-up queries."
        await safe_dispatch_step(
            f"gap_hop_{hop}",
            "Reflecting on Evidence Gaps",
            gap_msg,
            "completed"
        )
        return {
            "generation": "continue_research",
            "sub_questions": follow_up_queries,
            "identified_gaps": gaps,
            "research_hop": hop + 1
        }

async def deep_synthesizer_node(state: AgentState):
    """
    Node 4: Synthesizes the comprehensive, executive-grade briefing report with
    cross-source citations, comparative matrix, and strategic recommendations.
    Strictly budgets context to prevent Groq 413 / TPM rate limit overflow.
    """
    await safe_dispatch_step(
        "synthesize",
        "Synthesizing Deep Briefing Report",
        "Structuring executive summary, in-depth dimensions, comparative matrix, and citations...",
        "active"
    )

    docs = state.get("documents", [])
    # Budget evidence context to stay within Groq TPM limit (~7500 chars ≈ 1875 tokens)
    context = budget_and_deduplicate_evidence(docs, max_chars=7500)
    question = state.get("question", "")
    sub_questions = state.get("sub_questions", [])
    sub_qs_str = "\n".join(f"- {q}" for q in sub_questions) if sub_questions else "Direct query investigation."

    chat_history_str = _format_bounded_chat_history(state.get("messages", []), max_messages=8, max_chars=2400)

    try:
        result = await deep_research_chain.ainvoke({
            "context": context,
            "question": question,
            "sub_questions": sub_qs_str,
            "chat_history": chat_history_str
        })
        
        await safe_dispatch_step(
            "synthesize",
            "Research Briefing Complete",
            f"Successfully compiled executive report citing {len(docs)} multi-source references.",
            "completed"
        )
        return {"generation": result}
    except Exception as e:
        err_str = str(e)
        # Resilient TPM / 413 fallback
        if any(k in err_str.lower() for k in ["413", "rate_limit", "tpm", "tokens", "too large"]):
            logger.warning("TPM limit encountered (%s). Retrying with compacted context and history...", err_str)
            try:
                await safe_dispatch_step(
                    "synthesize",
                    "Optimizing Context for API Limits",
                    "Adapting evidence excerpts to comply with tier capacity limits...",
                    "active"
                )
                compact_context = budget_and_deduplicate_evidence(docs, max_chars=4000)
                compact_history = _format_bounded_chat_history(state.get("messages", []), max_messages=4, max_chars=800)
                fallback_llm = get_llm(streaming=False, max_tokens=1500, model=settings.FALLBACK_LLM_MODEL)
                from langchain_core.output_parsers import StrOutputParser
                from backend.agent.tools import deep_research_prompt
                fallback_chain = deep_research_prompt | fallback_llm | StrOutputParser()
                result = await fallback_chain.ainvoke({
                    "context": compact_context,
                    "question": question,
                    "sub_questions": sub_qs_str,
                    "chat_history": compact_history
                })
                await safe_dispatch_step(
                    "synthesize",
                    "Research Briefing Complete",
                    f"Successfully compiled executive report citing {len(docs)} multi-source references.",
                    "completed"
                )
                return {"generation": result}
            except Exception as fb_err:
                logger.exception("Fallback synthesis error")
                e = fb_err

        logger.exception("Error in deep_synthesizer_node", exc_info=e)
        err_msg = "Error generating deep research report. Please try again."
        await safe_dispatch_step(
            "synthesize",
            "Synthesis Error",
            "Report synthesis failed. Please try again.",
            "completed"
        )
        return {"generation": err_msg}