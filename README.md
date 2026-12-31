# Content Research Agent

A multimodal **Hybrid GraphRAG** and **autonomous Deep Research** platform built with **FastAPI**, **LangGraph**, **PostgreSQL**, **ChromaDB**, and **Groq**. Ingest files, pasted text, web articles, YouTube videos, and GitHub repositories — then ask questions over WebSocket or REST with cited answers, inline media playback, an interactive Knowledge Graph, and live progress streaming.

---

## Features

- **Multi-Channel Ingestion**
  - **18 File Extensions** (up to 100 MB): PDF, DOCX, TXT, MD, CSV, XLSX, XLS, PPTX, JPG, JPEG, PNG, WebP, MP3, WAV, M4A, MP4, MOV, MKV.
  - **Direct Text Paste** (`/ingestion/paste`).
  - **Web Articles** (`/ingestion/url`): Scrapes and converts main article content to clean Markdown with SSRF protection.
  - **YouTube Videos** (`/ingestion/youtube`): Extracts timestamped captions via `youtube-transcript-api`, falling back to `yt-dlp` audio download (max 25 MB) + Groq Whisper transcription.
  - **GitHub Repositories** (`/ingestion/github`): Indexes repository metadata, `README.md`, recursive file tree highlights, and up to 4 extra Markdown docs (capped at 10,000 chars each).
  - **SHA-256 Deduplication**: Skips re-indexing identical files, normalized text, and canonicalized URLs (strips `utm_*`, `fbclid`, `gclid`, `si`, etc.; normalizes `youtu.be`/shorts and `.git`) — zero extra tokens spent.
  - **Background Processing + Live SSE Progress**: Asynchronous `BackgroundTasks` tracked in PostgreSQL (`document_tasks`) with real-time stage streaming over `GET /ingestion/stream/{task_id}`.

- **Multimodal Intelligence**
  - **Images & Embedded PDF Diagrams**: Multi-tier vision pipeline powered by **Google Gemini Vision** (`gemini-3.7-flash` → `gemini-2.5-flash-lite` → `gemini-3.6-flash`) with offline **Native Apple Vision OCR** (`ocrmac`) fallback. PDF ingestion also extracts and captions up to 8 embedded diagrams (≥ 50×50 px) in parallel via PyMuPDF.
  - **Audio**: Transcribed via **Groq Whisper Large V3 Turbo** (`whisper-large-v3-turbo`) into timestamped semantic chunks.
  - **Video**: Dual-stream FFmpeg pipeline extracting mono 16 kHz audio for Whisper transcription plus keyframes every 10 seconds (up to 3 captioned in parallel) served under `/storage/extracted_frames/...`.

- **Hybrid GraphRAG Retrieval**
  - **ChromaDB** semantic vector search using local `sentence-transformers` embeddings (`all-MiniLM-L6-v2`), isolated per workspace collection (`workspace_{id}`).
  - **PostgreSQL `TSVECTOR`** keyword full-text search ranked with `ts_rank_cd`.
  - **Reciprocal Rank Fusion (RRF)** (`k=60`, `top_n=5`) combining vector and keyword results.
  - **Knowledge Graph (GraphRAG)**: Automatically extracts `(Subject, Predicate, Object)` triplets into PostgreSQL (up to 4 chunks per document) and injects matching relationships directly into retrieval context.

- **13-Node LangGraph Agentic Workflow**
  - **Adaptive Context Evaluation**: Retrieves local context, optionally triggers **Tavily** live web search when local context is empty or online info is explicitly requested.
  - **Hybrid Router**: Zero-latency keyword heuristics with LLM JSON classification fallback into 5 specialized tools or Deep Research:
    - `summarize` — Cited overviews across text and media.
    - `compare` — Structured side-by-side Markdown comparison tables.
    - `extract` — Precision metrics, facts, and tables.
    - `insight` — Strategic analysis and actionable recommendations.
    - `qa` — Grounded factual Q&A with exact quotes and media timestamps.
  - **Deep Research Multi-Hop Loop**: `query_decomposer` (2–4 sub-questions) → `parallel_investigator` (parallel local Hybrid GraphRAG + Tavily web search) → `gap_analyzer` (reflects on completeness ≥ 80%, triggers up to 2 hops) → `deep_synthesizer` (executive briefing with 7,500-char token budgeting and automatic fallback to 4,000 chars + `openai/gpt-oss-20b` on TPM/413 limits).
  - **Real-Time Streaming**: `WS /tools/ws/chat` streams tokens alongside live `research_step` events and `title_updated` notifications.

- **Workspaces, Auth & Security**
  - **WorkOS AuthKit SSO** + HS256 JWT in HttpOnly cookies (24h expiry, server-side WorkOS session revocation on logout).
  - Startup guard enforcing a `JWT_SECRET_KEY` of at least 32 characters.
  - Per-workspace and per-conversation ownership verification across REST and WebSocket endpoints.
  - SSRF protection blocking private, loopback, link-local, multicast, reserved, and cloud-metadata IP targets.
  - Path traversal protection on `/storage/{path:path}`.

- **Built-In Frontend**
  - Self-hosted glassmorphic UI served directly by FastAPI (dark/light mode, TailwindCSS).
  - Multi-channel ingestion tabs (`File`, `Web`, `YouTube`, `GitHub`), paste panel, and live SSE pipeline stepper with timer.
  - Interactive **Knowledge Graph** modal (`vis-network`) with Chat/Workspace scope toggle, entity search, predicate filter, physics freeze/unfreeze, node inspector drawer, and "Ask AI" action.
  - **Smart Auto-Titling**: Names new sessions in 3–5 words using `openai/gpt-oss-20b` (2.5s timeout with fallback).
  - Inline audio/video citation links (`media://filename#t=seconds`) and full-screen keyframe modal.

---

## Tech Stack

| Layer | Technologies |
| --- | --- |
| **Backend** | Python 3.12+, FastAPI (`0.128.0`), Uvicorn (`0.40.0`), Pydantic v2 |
| **Agent & LLM** | LangGraph (`1.0.7`), LangChain, Groq (`openai/gpt-oss-120b` default, `openai/gpt-oss-20b` fallback & auto-titling), Tavily Search |
| **Multimodal** | Google Gemini Vision (`google-genai`), Native Apple Vision OCR (`ocrmac`), Groq Whisper (`whisper-large-v3-turbo`), PyMuPDF, FFmpeg |
| **Databases** | PostgreSQL (`SQLAlchemy 2.0` async + `asyncpg` + `TSVECTOR` + Alembic), ChromaDB (`1.5.9`) + `all-MiniLM-L6-v2` |
| **Extractors** | BeautifulSoup4, `httpx`, `youtube-transcript-api`, `yt-dlp`, GitHub REST API |
| **Auth** | WorkOS AuthKit (`workos>=5.0.0`), `PyJWT` |
| **Frontend** | HTML, TailwindCSS (CDN), Vanilla JS, Marked.js, Vis-Network, Motion, SweetAlert2 |

---

## Project Structure

```text
Content_Research_Agent/
├── main.py                                # FastAPI app entry point, middleware, static & /storage serving
├── requirements.txt                       # Python dependencies
├── alembic.ini                            # Alembic migration config
├── alembic/
│   └── versions/                          # Initial schema & document_tasks migrations
├── .env.example                           # Environment variables template
├── backend/
│   ├── agent/
│   │   ├── workflow.py                    # 13-node LangGraph state machine
│   │   ├── nodes.py                       # Retrieval, routing, web search, tools & Deep Research nodes
│   │   └── tools.py                       # Prompt chains (summarize, compare, extract, insight, qa, deep_research)
│   ├── config/
│   │   └── settings.py                    # Central settings, directory setup & JWT startup guard
│   ├── database/
│   │   ├── models.py                      # SQLAlchemy ORM models (User, Workspace, Conversation, Message, Document, KnowledgeGraph, DocumentTask)
│   │   ├── database.py                    # Async PostgreSQL CRUD, FTS, KG queries & deduplication checks
│   │   ├── vector_db.py                   # ChromaDB persistent client & workspace-scoped embeddings
│   │   └── retriever.py                   # HybridRetriever (RRF fusion + GraphRAG injection)
│   ├── models/
│   │   └── state.py                       # LangGraph AgentState TypedDict
│   ├── routers/
│   │   ├── auth_router.py                 # WorkOS AuthKit SSO & JWT session endpoints
│   │   ├── ingestion_router.py            # File/paste/URL/YouTube/GitHub ingestion, SSE & task endpoints
│   │   └── chat_router.py                 # REST tool endpoints, conversations, /graph & /ws/chat
│   ├── schemas/
│   │   └── api_models.py                  # Pydantic request/response schemas
│   ├── services/
│   │   ├── ingestion.py                   # Ingestion orchestration, PDF image pass, KG extraction & worker
│   │   ├── llm.py                         # ChatGroq LLM factory (reasoning-tag handling, token cap)
│   │   ├── auto_titling.py                # Fast 3–5 word conversation auto-titling
│   │   ├── deduplication.py               # SHA-256 hashing & canonical URL normalization
│   │   ├── progress_manager.py            # In-memory SSE pub/sub hub with keepalive heartbeats
│   │   ├── extractors/                    # web_extractor.py, youtube_extractor.py, github_extractor.py
│   │   └── multimodal/                    # image_processor.py, audio_processor.py, video_processor.py
│   ├── utils/
│   │   ├── dependencies.py                # JWT auth dependencies (cookie, Bearer, query param, WS)
│   │   ├── exceptions.py                  # Global exception handlers
│   │   ├── responses.py                   # Standardized API response helper
│   │   └── ssrf_guard.py                  # DNS/IP validation against SSRF targets
│   └── storage/                           # Runtime storage (uploads, local_db/chroma_db, extracted_frames, temp)
├── frontend/
│   ├── favicon.svg
│   ├── index.html                         # Single-page glassmorphic UI & Knowledge Graph modal
│   └── script.js                          # WebSocket, SSE stepper, media playback & Graph UI logic
└── Content_Research_Agent_Documentation.md
```

---

## Setup & Installation

### Prerequisites
- **Python 3.12+**
- **PostgreSQL** database running and accessible via `DB_URL`
- **FFmpeg** (required for video processing; currently invoked at `/opt/homebrew/bin/ffmpeg` in `backend/services/multimodal/video_processor.py`)
- API credentials: **Groq** (`GROQ_API_KEY`), **WorkOS** (`WORKOS_CLIENT_ID`, `WORKOS_API_KEY`), and optionally **Google Gemini** (`GEMINI_API_KEY`) and **Tavily** (`TAVILY_API_KEY`)

### 1. Clone & Create Virtual Environment
```bash
git clone https://github.com/mannmavani1/Content_Research_Agent.git
cd Content_Research_Agent
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
# Or with uv:
uv pip install -r requirements.txt
```

### 3. Configure Environment Variables
```bash
cp .env.example .env
openssl rand -hex 32  # Paste output into JWT_SECRET_KEY in .env
```

Required and optional keys (see `.env.example`):

| Variable | Required | Default / Notes |
| --- | --- | --- |
| `GROQ_API_KEY` | Yes | Groq API key for LLM & Whisper transcription |
| `LLM_MODEL` | No | `openai/gpt-oss-120b` |
| `DB_URL` | Yes | `postgresql+asyncpg://localhost:5432/content_agent` |
| `WORKOS_CLIENT_ID` | Yes | WorkOS AuthKit client ID |
| `WORKOS_API_KEY` | Yes | WorkOS API key |
| `WORKOS_REDIRECT_URI` | No | `http://localhost:8000/auth/callback` |
| `JWT_SECRET_KEY` | Yes | Must be ≥ 32 chars (app refuses to start otherwise) |
| `GEMINI_API_KEY` | Optional | Enables Gemini Vision pipeline (otherwise uses Apple Vision OCR fallback) |
| `VISION_MODEL` | Optional | `llama-3.2-90b-vision-preview` (legacy helper compatibility) |
| `TAVILY_API_KEY` | Optional | Enables web search fallback and external Deep Research queries |

### 4. Run Database Migrations
```bash
alembic upgrade head
```

### 5. Start the Server
```bash
uvicorn main:app --reload
```

- **Web UI**: `http://localhost:8000`
- **Swagger API Docs**: `http://localhost:8000/docs`

> **Production Note**: `main.py` currently sets CORS `allow_origins=["*"]`. Before deploying publicly, update it to read `ALLOWED_ORIGINS` from your environment.

---

## Documentation

For the full architecture diagram, database schema, complete REST & WebSocket API reference, LangGraph flow, ingestion pipeline details, and security overview, see [Content_Research_Agent_Documentation.md](Content_Research_Agent_Documentation.md).
