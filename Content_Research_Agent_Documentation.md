# Content Research Agent

### Multimodal Hybrid GraphRAG & Autonomous Deep Research Platform

---

> **One Platform. Any Source. Cited, Multi-Hop Answers.**
> Ingest files, raw text, web articles, YouTube videos, and GitHub repositories into workspace-scoped Hybrid GraphRAG memory — then run specialized analytical tools or autonomous multi-hop Deep Research with live streaming progress and verifiable citations.

---

## Executive Summary

The **Content Research Agent** (`v1.0.0`) is a self-hosted, full-stack AI research platform built with **FastAPI**, **LangGraph**, **PostgreSQL**, **ChromaDB**, and **Groq**. Instead of relying on a single generic prompt or single retrieval method, it combines:

1. **Multi-channel & multimodal ingestion** across 18 file extensions plus Web URLs, YouTube transcripts, and GitHub repositories — backed by SHA-256 deduplication and real-time Server-Sent Events (SSE) progress streaming.
2. **Hybrid GraphRAG retrieval** fusing ChromaDB semantic vectors (`all-MiniLM-L6-v2`), PostgreSQL `TSVECTOR` keyword ranking, and extracted Knowledge Graph triplets via Reciprocal Rank Fusion (RRF).
3. **A 13-node LangGraph workflow** that evaluates context adequacy, falls back to Tavily web search when needed, routes queries into 5 specialized single-turn tools (`summarize`, `compare`, `extract`, `insight`, `qa`), or executes an iterative multi-hop **Deep Research** reflection loop.
4. **Workspace isolation & enterprise auth** via WorkOS AuthKit SSO and HS256 JWT sessions.

### Target Use Cases

| Audience | Use Case |
| --- | --- |
| **Engineering & Product Teams** | Ingest GitHub repos, docs, and architecture diagrams for cross-referenced technical research |
| **Legal & Compliance Teams** | Analyze contracts, extract clauses, and compare agreements in side-by-side tables |
| **Research Analysts** | Combine whitepapers, web articles, and benchmarks via multi-hop Deep Research |
| **Media & Content Teams** | Transcribe audio/video via Groq Whisper, caption keyframes, and jump directly to cited timestamps |
| **Operations & Finance** | Extract metrics and structured tables from Excel spreadsheets, CSVs, and earnings reports |

---

## Core Capabilities

### 1. Multi-Channel Ingestion Pipeline

All ingestion endpoints enqueue asynchronous FastAPI `BackgroundTasks` tracked in the PostgreSQL `document_tasks` table and stream real-time stage updates over SSE (`GET /ingestion/stream/{task_id}`).

| Channel | Endpoint | Behavior |
| --- | --- | --- |
| **File Upload** | `POST /ingestion/upload` | Extension allowlist, 100 MB max size (pre- and post-write check), 18 supported extensions |
| **Paste Text** | `POST /ingestion/paste` | Saves raw text as a timestamped `.txt` file and indexes it |
| **Web Articles** | `POST /ingestion/url` | SSRF-guarded `httpx` fetch + BeautifulSoup cleanup to structured Markdown (strips scripts, nav, footer, forms, ads) |
| **YouTube Videos** | `POST /ingestion/youtube` | Fetches metadata via oEmbed; extracts timestamped captions via `youtube-transcript-api` (grouped ~25s / 45 words), falling back to `yt-dlp` audio download (max 25 MB) + Groq Whisper |
| **GitHub Repos** | `POST /ingestion/github` | Pulls repo metadata (stars, forks, language, topics), `README.md`, recursive file tree preview (up to 40 key paths), and up to 4 extra `.md` docs (capped at 10,000 chars each) |

#### Supported Upload Formats (18 Extensions)

| Category | Extensions | Loader / Processor |
| --- | --- | --- |
| **Documents** | `.pdf`, `.docx`, `.txt`, `.md` | `PyPDFLoader`, `Docx2txtLoader`, `TextLoader` (+ PyMuPDF image pass for PDFs) |
| **Spreadsheets** | `.csv`, `.xlsx`, `.xls` | `CSVLoader`, `UnstructuredExcelLoader` |
| **Presentations** | `.pptx` | `UnstructuredPowerPointLoader` |
| **Images** | `.jpg`, `.jpeg`, `.png`, `.webp` | Multi-tier Vision pipeline (`image_processor.py`) |
| **Audio** | `.mp3`, `.wav`, `.m4a` | Groq Whisper Large V3 Turbo (`audio_processor.py`) |
| **Video** | `.mp4`, `.mov`, `.mkv` | FFmpeg dual-stream audio + keyframes (`video_processor.py`) |

#### Chunking, Deduplication & Live SSE Stages

- **Text Splitting**: `RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)` after `filter_complex_metadata`.
- **SHA-256 Deduplication** (`backend/services/deduplication.py`): Checks `Document.metadata_json` in the workspace before enqueueing (zero schema change):
  - Files: streamed 64 KB chunk SHA-256.
  - Pasted text: whitespace-normalized UTF-8 SHA-256.
  - URLs: canonicalized (`youtu.be` / `/shorts/` → `youtube.com/watch?v=...`; GitHub strips `.git` and trailing slashes; standard URLs strip tracking params such as `utm_*`, `fbclid`, `gclid`, `gbraid`, `wbraid`, `msclkid`, `ref`, `si`, `ab_channel`, and sort remaining params) before SHA-256 hashing.
  - Matching uploads short-circuit immediately with `already_indexed: true` and 0 tokens consumed.
- **SSE Progress Hub** (`backend/services/progress_manager.py`): In-memory `asyncio.Queue` pub/sub manager with 15-second keepalive heartbeats and automatic TTL pruning (15 min when > 100 cached tasks).
  - Stages: `QUEUED` (5%) → `EXTRACTING` (20–35%) → `CHUNKING` (45%) → `STORING_DOCS` (60%) → `VECTORIZING` (80%) → `GRAPH_RAG` (92%) → `COMPLETED` (100%) / `FAILED`.
- **Knowledge Graph Extraction**: Runs asynchronously on the first 4 splits of a document (`text[:500]`, `asyncio.Semaphore(2)`) to extract `(Subject, Predicate, Object)` triplets linked to `chunk_id` and `conversation_id`.

---

### 2. Multimodal Intelligence

- **Images (`backend/services/multimodal/image_processor.py`)**
  - **Tier 1 (Primary)**: Google Gemini Vision via the `google-genai` SDK, trying `gemini-3.7-flash` → `gemini-2.5-flash-lite` → `gemini-3.6-flash` with streaming collection at `temperature=0.1`.
  - **Tier 2 (Offline Fallback)**: Native Apple Vision OCR (`ocrmac`, filtering `confidence > 0.35`) when `GEMINI_API_KEY` is absent or unavailable — zero API cost.
  - **Legacy Compatibility**: `get_vision_llm()` / `get_captioner()` retain Groq Vision (`VISION_MODEL`, default `llama-3.2-90b-vision-preview`) support.
- **PDF Visual Extraction (`backend/services/ingestion.py`)**
  - Uses PyMuPDF (`fitz`) to extract up to 8 deduplicated embedded images (≥ 50×50 px, skipping repeated xrefs/icons) per PDF and captions them in parallel (`ThreadPoolExecutor(max_workers=min(4, count))`).
- **Audio (`backend/services/multimodal/audio_processor.py`)**
  - Calls Groq's `/openai/v1/audio/transcriptions` endpoint using `whisper-large-v3-turbo` with `response_format=verbose_json`.
  - Groups segments into semantic chunks (~3 segments or ≥ 400 chars) tagged with `MM:SS` timestamps and `start_seconds`.
- **Video (`backend/services/multimodal/video_processor.py`)**
  - Extracts mono 16 kHz WAV audio with FFmpeg (`/opt/homebrew/bin/ffmpeg`) and transcribes it via `process_audio_file`.
  - Extracts keyframes at `fps=1/10` (1 frame every 10 seconds) into `backend/storage/extracted_frames/` and captions up to 3 keyframes concurrently via the multi-tier vision pipeline, storing URLs like `/storage/extracted_frames/<filename>`.

---

### 3. Hybrid GraphRAG Memory & Retrieval

Implemented in `backend/database/retriever.py` (`HybridRetriever`), `backend/database/vector_db.py`, and `backend/database/database.py`:

1. **Semantic Vector Search (ChromaDB)**: Local HuggingFace `all-MiniLM-L6-v2` embeddings persisted in `backend/storage/local_db/chroma_db`, isolated per workspace collection (`workspace_{id}`). Retrieves top `k=5`.
2. **Keyword Full-Text Search (PostgreSQL `TSVECTOR`)**: Documents store `func.to_tsvector('english', content)` and are queried using `ts_rank_cd` with OR-joined tokens (`|`). Falls back to the most recent workspace documents if no keyword match is found.
3. **Reciprocal Rank Fusion (RRF)**: Combines vector and keyword lists using `score += 1.0 / (60 + rank + 1)` and returns the top `k=5` unique chunks.
4. **GraphRAG Context Injection**: Matches query tokens (`len >= 3`) via `ILIKE` against `knowledge_graph.subject` and `knowledge_graph.object` (up to 10 triplets per retrieval) and prepends them as a synthetic `"Knowledge Graph"` document.

---

### 4. 13-Node LangGraph Agentic Workflow

Defined in `backend/agent/workflow.py` and implemented in `backend/agent/nodes.py` + `backend/agent/tools.py`.

```text
                       ┌──────────────────┐
                       │     retrieve     │  ← HybridRetriever (Chroma + Postgres FTS + RRF + GraphRAG)
                       └────────┬─────────┘
                                │
                       ┌────────▼─────────┐
                       │ evaluate_context │  ← Local docs present? Web search requested? Deep Research?
                       └────────┬─────────┘
                   needs_search │ otherwise
                  ┌─────────────┴─────────────┐
                  ▼                           │
         ┌─────────────────┐                  │
         │   web_search    │ (Tavily, max 5)  │
         └────────┬────────┘                  │
                  └─────────────┬─────────────┘
                                ▼
                       ┌──────────────────┐
                       │      router      │  ← 0ms keyword heuristics + LLM JSON fallback
                       └────────┬─────────┘
      ┌─────────┬─────────┬─────┴───┬─────────┬────────────────────────┐
      ▼         ▼         ▼         ▼         ▼                        ▼
┌───────────┐┌───────┐┌───────┐┌─────────┐┌───────┐          ┌───────────────────┐
│ summarize ││compare││extract││ insight ││  qa   │          │ query_decomposer  │
└─────┬─────┘└───┬───┘└───┬───┘└────┬────┘└───┬───┘          └─────────┬─────────┘
      │          │        │         │         │                        │
      │          │        │         │         │                        ▼
      │          │        │         │         │              ┌───────────────────────┐
      │          │        │         │         │        ┌────►│ parallel_investigator │
      │          │        │         │         │        │     │ (Hybrid + Tavily)     │
      │          │        │         │         │        │     └───────────┬───────────┘
      │          │        │         │         │        │                 │
      │          │        │         │         │   continue               ▼
      │          │        │         │         │  (max 2 hops)   ┌────────────────┐
      │          │        │         │         │        └────────┤  gap_analyzer  │
      │          │        │         │         │                 └────────┬───────┘
      │          │        │         │         │                          │ complete
      │          │        │         │         │                          ▼
      │          │        │         │         │                 ┌──────────────────┐
      │          │        │         │         │                 │ deep_synthesizer │
      │          │        │         │         │                 └────────┬─────────┘
      └──────────┴────────┴────┬────┴─────────┴──────────────────────────┘
                               ▼
                              END
```

#### Single-Turn Specialized Tools

| Tool | Purpose | Special Formatting |
| --- | --- | --- |
| **Summarizer** | Digests large text/media collections | Page numbers, `[Play segment](media://filename#t=seconds)`, exact keyframe URLs |
| **Comparator** | Cross-document side-by-side analysis | Balanced Markdown tables with consistent `• ` bullets and `(KG: Subject → Object)` |
| **Extractor** | Targeted data points, metrics, tables | Strict extraction without conversational filler |
| **Insight Generator** | Strategic analysis and recommendations | Respects explicit length constraints & document filters |
| **Q&A (RAG)** | Grounded factual answers | Verbatim quotes, citations, concise replies to greetings |

#### Autonomous Deep Research Loop

- **`query_decomposer`**: Splits an open-ended topic into 2–4 orthogonal sub-questions spanning internal docs/KG, external benchmarks, and trade-offs/risks.
- **`parallel_investigator`**: Runs `asyncio.gather` across all sub-questions, querying local Hybrid GraphRAG and Tavily (`max_results=3` per sub-question) in parallel and deduplicating evidence.
- **`gap_analyzer`**: Checks evidence completeness (≥ 80% stops; otherwise generates 1–2 follow-up queries). Hard-capped at `max_hops=2`.
- **`deep_synthesizer`**: Produces a 5-section executive briefing report (Executive Summary, In-Depth Analysis, Comparative Trade-Off Matrix, Source Evidence, Strategic Recommendations). Uses `budget_and_deduplicate_evidence` (`max_chars=7500`) to stay under Groq TPM limits, and automatically retries with `max_chars=4000`, `max_tokens=1500`, and `openai/gpt-oss-20b` on HTTP 413 / rate-limit errors.
- **Live Step Events**: Each node dispatches custom `research_step` events streamed over `WS /tools/ws/chat` (with `on_chain_start` fallback titles).

#### LLM Factory & Auto-Titling

- **`backend/services/llm.py`**: `ChatGroq` factory defaulting to `LLM_MODEL` (`openai/gpt-oss-120b`), `temperature=0`, `max_retries=2`, `max_tokens=2048`. Automatically sets `reasoning_format="hidden"` for Qwen/DeepSeek model names, and `parse_llm_json` strips `<think>...</think>` blocks.
- **`backend/services/auto_titling.py`**: Generates crisp 3–5 word Title Case conversation names on the first exchange using `openai/gpt-oss-20b` (`max_tokens=250`, 2.5s timeout, deterministic word-extraction fallback).

---

### 5. System Architecture

```text
┌──────────────────────────────────────────────────────────────────────┐
│                            CLIENT LAYER                              │
│   Built-in Single-Page UI (frontend/index.html + frontend/script.js) │
│   TailwindCSS • Marked.js • Vis-Network • Motion • SweetAlert2       │
└──────────────────┬──────────────────────────┬────────────────────────┘
                   │ REST + SSE               │ WebSocket (/tools/ws/chat)
┌──────────────────▼──────────────────────────▼────────────────────────┐
│                       FASTAPI APPLICATION LAYER                      │
│  ┌──────────────┐  ┌────────────────────┐  ┌──────────────────────┐  │
│  │ auth_router  │  │  ingestion_router  │  │     chat_router      │  │
│  │   (/auth/*)  │  │   (/ingestion/*)   │  │      (/tools/*)      │  │
│  └──────┬───────┘  └─────────┬──────────┘  └──────────┬───────────┘  │
│         │                    │                        │              │
│  WorkOS AuthKit      Background Worker       13-Node LangGraph       │
│  + HS256 JWT         + SHA-256 Dedup         + HybridRetriever       │
│                      + SSE Progress Hub      + Auto-Titling          │
│                      + Web/YT/GH Extractors  + KG Read API           │
│                      + Multimodal Pipeline                           │
└─────────┬────────────────────┬────────────────────────┬──────────────┘
          │                    │                        │
┌─────────▼────────────────────▼────────────────────────▼──────────────┐
│                             DATA LAYER                               │
│  PostgreSQL (asyncpg + Alembic)       ChromaDB (persistent)          │
│  • users, workspaces                  • workspace_{id} collections   │
│  • conversations, messages            • all-MiniLM-L6-v2 embeddings  │
│  • documents (JSON + TSVECTOR)                                       │
│  • knowledge_graph (triplets)         Local File Storage (/storage)  │
│  • document_tasks (status tracking)   • uploads/, extracted_frames/  │
└──────────────────────────────┬───────────────────────────────────────┘
                               │
┌──────────────────────────────▼───────────────────────────────────────┐
│                   EXTERNAL & LOCAL AI SERVICES                       │
│  • Groq API: openai/gpt-oss-120b, openai/gpt-oss-20b,                │
│              whisper-large-v3-turbo (+ legacy Vision helper)         │
│  • Google Gemini Vision: gemini-3.7-flash → 2.5-flash-lite → 3.6     │
│  • Offline Local OCR: Native Apple Vision (ocrmac)                   │
│  • Tavily Search API: Live web fallback & Deep Research              │
│  • WorkOS AuthKit: Enterprise SSO & session revocation               │
└──────────────────────────────────────────────────────────────────────┘
```

---

## Database Schema (PostgreSQL + Alembic)

Managed via Alembic migrations in `alembic/versions/`:
- `df42c8ff7c6f_initial_schema.py` — core tables
- `e8c91a72b3d4_add_document_tasks.py` — async ingestion tracking

| Table | Key Columns | Purpose |
| --- | --- | --- |
| `users` | `id`, `workos_id` (unique), `email` (unique), `first_name`, `last_name`, `created_at` | Authenticated user accounts synced from WorkOS |
| `workspaces` | `id`, `name`, `owner_id` (FK `users`) | Tenant isolation boundary (personal workspace auto-created on first login) |
| `conversations` | `id`, `workspace_id` (FK), `title`, `created_at`, `updated_at` | Research sessions (auto-titled after first query) |
| `messages` | `id`, `conversation_id` (FK), `role`, `content`, `timestamp` | Persistent user/bot message history |
| `documents` | `id`, `workspace_id` (FK), `content`, `metadata_json` (JSON), `search_vector` (`TSVECTOR`) | Indexed text/multimodal chunks + SHA-256 hash & media metadata |
| `knowledge_graph` | `id`, `conversation_id` (FK), `subject`, `predicate`, `object`, `chunk_id` (FK `documents`, `SET NULL`) | GraphRAG triplets linked back to source chunks |
| `document_tasks` | `id`, `workspace_id` (FK), `conversation_id` (FK, `SET NULL`), `filename`, `status`, `error_message`, `chunks_processed` | Background ingestion task status (`PENDING`, `PROCESSING`, `COMPLETED`, `FAILED`) |

ChromaDB persists separately at `backend/storage/local_db/chroma_db` with one collection per workspace (`workspace_{id}`).

---

## API Reference

All endpoints except `/auth/*`, `/`, `/static/*`, `/favicon.ico`, and `/storage/*` require a valid JWT session. `get_current_user` checks, in order: `session_token` HttpOnly cookie, `Authorization: Bearer <token>` header, and `?token=` query param (for SSE `EventSource`). WebSocket authentication (`get_current_user_ws`) validates the `session_token` cookie.

### Authentication (`/auth`)

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/auth/login` | Redirects to WorkOS AuthKit SSO login |
| `GET` | `/auth/callback` | Exchanges auth code, syncs user/workspace, sets 24h HttpOnly `session_token` cookie |
| `GET` | `/auth/me` | Returns authenticated user claims (excluding internal `workos_session_id`) |
| `GET` | `/auth/logout` | Revokes WorkOS session server-side, clears cookie, redirects to `/` |

### Ingestion & Progress (`/ingestion`)

| Method | Endpoint | Description |
| --- | --- | --- |
| `POST` | `/ingestion/upload` | Upload a supported file (multipart form: `file`, optional `conversation_id`) |
| `POST` | `/ingestion/paste` | Index raw text (`PasteRequest`: `text`, `filename`, optional `conversation_id`) |
| `POST` | `/ingestion/url` | Scrape & index a public web article (`UrlIngestRequest`) |
| `POST` | `/ingestion/youtube` | Extract & index a YouTube transcript (`YouTubeIngestRequest`) |
| `POST` | `/ingestion/github` | Ingest a public GitHub repo's README, tree & docs (`GitHubIngestRequest`) |
| `GET` | `/ingestion/status/{task_id}` | Poll background task status from PostgreSQL |
| `GET` | `/ingestion/stream/{task_id}` | Stream live SSE progress (`progress`, `complete`, `error`, `: keepalive`) |
| `GET` | `/ingestion/files/{conversation_id}` | List active filenames in a conversation |
| `DELETE` | `/ingestion/file` | Remove file from disk, PostgreSQL, Knowledge Graph & ChromaDB (`filename`, optional `conversation_id`) |
| `POST` | `/ingestion/reset` | Clear uploaded files, PostgreSQL docs/KG & ChromaDB collection for workspace |

### Research Tools, Conversations & Knowledge Graph (`/tools`)

| Method | Endpoint | Description |
| --- | --- | --- |
| `WS` | `/tools/ws/chat` | Real-time streaming chat & Deep Research (`start`, `research_step`, `chunk`, `title_updated`, `end`, `error`) |
| `POST` | `/tools/chat` | Auto-routed research query (`ChatRequest`: `message`, optional `conversation_id`, optional `mode`) |
| `POST` | `/tools/deep-research` | Force autonomous multi-hop Deep Research (`max_hops=2`) |
| `POST` | `/tools/summarize` | Force Summarizer tool |
| `POST` | `/tools/compare` | Force Comparator tool |
| `POST` | `/tools/extract` | Force Extractor tool |
| `POST` | `/tools/insight` | Force Insight Generator tool |
| `POST` | `/tools/conversations` | Create a new conversation |
| `GET` | `/tools/conversations` | List workspace conversations (ordered by `updated_at DESC`) |
| `GET` | `/tools/conversations/{conv_id}` | Fetch conversation message history |
| `PUT` | `/tools/conversations/{conv_id}` | Rename a conversation |
| `DELETE` | `/tools/conversations/{conv_id}` | Delete conversation, messages, KG triplets, Chroma records & unreferenced uploads |
| `GET` | `/tools/graph` | Read-only Knowledge Graph payload (`nodes`, `edges`, `stats`), optional `?conversation_id=` |

### Media Serving & Docs

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/` | Serves `frontend/index.html` |
| `GET` | `/static/*` | Serves static frontend assets |
| `GET` | `/storage/{path:path}` | Serves uploaded media & extracted keyframes with path traversal guard and normalized fuzzy-match fallback |
| `GET` | `/docs` | Interactive OpenAPI / Swagger UI |

---

## Frontend Highlights

- **Apple Minimalist Glassmorphic UI** (`frontend/index.html`, `frontend/script.js`): Dark/light mode toggle, drag-and-drop upload overlay, responsive sidebar, Markdown rendering (`marked`), animations (`motion`), and dialogs (`sweetalert2`).
- **Multi-Channel Ingestion Panels**: Tabbed switcher for `File`, `Web`, `YouTube`, and `GitHub` plus raw text paste box.
- **Active Ingestions Tray**: Live SSE-driven pipeline stepper with progress shimmer, elapsed timer, and completion/duplicate notices.
- **Interactive Knowledge Graph Modal** (`vis-network`): Toggle between `Chat` and `Workspace` scopes, search entities, filter by predicate, freeze/unfreeze physics, inspect node connectivity and source snippets in a slide-over drawer, and trigger an "Ask AI" query directly on any entity.
- **Multimodal Playback**: Inline `media://` timestamp links jump audio/video playback; clicking keyframe images opens a full-screen modal.
- **Deep Research Stepper**: Renders live `research_step` events received over WebSocket as the graph decomposes, investigates, reflects, and synthesizes.

---

## Typical Research & Deep Research Flow

```mermaid
sequenceDiagram
    participant User
    participant UI as Frontend (JS)
    participant API as FastAPI
    participant Worker as Ingestion Worker
    participant DB as PostgreSQL + ChromaDB
    participant Agent as LangGraph Agent

    User->>UI: Uploads file / pastes URL / YT / GitHub
    UI->>API: POST /ingestion/*
    API->>DB: SHA-256 duplicate check
    API->>DB: Create document_tasks row (PENDING)
    API-->>UI: { task_id, status: "PENDING" }
    UI->>API: GET /ingestion/stream/{task_id} (SSE)
    API-->>Worker: Run background ingestion
    Worker->>DB: Store chunks (TSVECTOR) + Chroma vectors + KG triplets
    Worker-->>UI: SSE events (EXTRACTING → ... → GRAPH_RAG → COMPLETED)

    User->>UI: Sends Deep Research query
    UI->>API: WS /tools/ws/chat { mode: "deep_research" }
    API->>Agent: astream_events(research_agent)
    Agent->>Agent: query_decomposer (2-4 sub-questions)
    Agent->>DB: parallel_investigator (Hybrid RRF + GraphRAG + Tavily)
    Agent->>Agent: gap_analyzer (loops up to 2 hops if needed)
    Agent-->>UI: research_step + streamed chunk tokens + title_updated
    UI-->>User: Cited briefing report + interactive KG + inline media
```

---

## Security & Operational Notes

- **Authentication**: WorkOS AuthKit SSO + HS256 JWT in `HttpOnly`, `SameSite=Lax` cookie (24h TTL) with server-side WorkOS session revocation on logout.
- **Startup Secret Guard**: `settings.validate_secrets()` halts startup with `RuntimeError` if `JWT_SECRET_KEY` is unset, equals the sentinel placeholder, or is shorter than 32 characters.
- **Tenant Isolation**: Every workspace/conversation query and deletion verifies `workspace_id` ownership against the JWT payload.
- **SSRF Guard** (`backend/utils/ssrf_guard.py`): Rejects non-HTTP(S) schemes, blocked metadata/internal hostnames (`localhost`, `169.254.169.254`, `metadata.google.internal`, `100.100.100.200`, `.local`, `.internal`), and DNS-resolved private, loopback, link-local, multicast, reserved, or unspecified IPs.
- **Path Traversal Guard**: `serve_storage_file` validates canonical paths stay inside `settings.STORAGE_DIR` (returning HTTP 403 otherwise).
- **Upload Limits**: Extension allowlist + 100 MB limit checked both pre-write and post-write.
- **Known Configuration Caveats**:
  - `main.py` currently configures CORS with `allow_origins=["*"]` rather than reading `ALLOWED_ORIGINS` from `.env` — tighten this before production exposure.
  - `backend/services/multimodal/video_processor.py` invokes FFmpeg via `/opt/homebrew/bin/ffmpeg` (macOS Homebrew path); adjust for Linux/container deployments.
  - `GET /storage/{path:path}` does not enforce JWT cookie auth so inline media/keyframes load seamlessly; keep that in mind if serving sensitive files in multi-tenant production.

---

## Quick Start

```bash
# 1. Clone and activate virtual environment
git clone https://github.com/MannHMavani/Content_Research_Agent.git
cd Content_Research_Agent
python -m venv .venv && source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure environment
cp .env.example .env
# Populate GROQ_API_KEY, DB_URL, WORKOS_CLIENT_ID, WORKOS_API_KEY,
# JWT_SECRET_KEY (openssl rand -hex 32), plus optional GEMINI_API_KEY / TAVILY_API_KEY

# 4. Apply PostgreSQL migrations
alembic upgrade head

# 5. Run the server
uvicorn main:app --reload
```

Open `http://localhost:8000` for the UI or `http://localhost:8000/docs` for interactive API docs.

---

## Version

**v1.0.0** — Multimodal Hybrid GraphRAG platform with multi-channel ingestion, real-time SSE progress streaming, SHA-256 deduplication, smart auto-titling, interactive Knowledge Graph visualization, WorkOS AuthKit SSO, and autonomous multi-hop Deep Research.
