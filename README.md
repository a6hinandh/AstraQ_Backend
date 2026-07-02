# Astra-Q Backend

AI-powered question-answering backend for India's [MOSDAC](https://mosdac.gov.in) (Meteorological and Oceanographic Satellite Data Archival Centre). Ask natural language questions about Indian satellite data products and receive accurate, context-aware answers.

## Overview

Astra-Q ingests documentation from MOSDAC — including satellite product pages, PDFs, and DOCX files — and builds a retrieval layer that lets users ask free-form questions about satellites, products, parameters, and regions. The system combines vector-based retrieval (RAG) with a Neo4j knowledge graph, routing each question to the most effective path automatically. Greetings and in-conversation memory are handled without calling the LLM, keeping latency and token usage low.

## Key Features

- **Hybrid retrieval** — RAG (FAISS + Gemini) for document-based answers, Knowledge Graph (Neo4j) for structured satellite/product/parameter queries, and a fusion mode that combines both
- **Automatic mode routing** — regex-based intent detection routes greetings to a deterministic path, listing questions to the KG, explanation questions to RAG, and mixed queries to fusion
- **In-conversation memory** — users can store and recall values without LLM calls
- **Glossary lookups** — deterministic answers for common MOSDAC acronyms (INSAT, SST, UTH, AMV, etc.) without calling Gemini
- **Greeting detection** — handles repeated-letter normalization ("heyy" → "hey"), standalone greetings, and mixed greeting + domain queries
- **Session persistence** — per-user, per-thread message history stored in Firebase Firestore
- **Firebase Authentication** — server-side token verification with optional auth enforcement
- **Answer caching** — in-memory TTL cache reduces redundant Gemini calls for repeated questions
- **Rate limiting** — per-user sliding-window limiter (in-memory, single-instance)
- **Security headers** — `X-Content-Type-Options`, `X-Frame-Options`, `Referrer-Policy`, `Permissions-Policy`
- **Data ingestion pipeline** — crawlers, PDF/DOCX parsers, normalizer, and FAISS index builder for the RAG knowledge base
- **AWS Lambda handler** — Playwright-based scraper entry point for serverless deployment

## Architecture

```
User → FastAPI (backend/main.py)
         │
         ├── /api/chat  (backend/api/routes/chat.py)
         │     │
         │     ├── decide_mode()     — routing logic (router_logic.py)
         │     ├── Glossary lookup   — deterministic (glossary.py)
         │     ├── Memory write/recall — deterministic (router_logic.py)
         │     ├── Greeting handler  — deterministic (router_logic.py)
         │     ├── KG query          — Neo4j via LangChain (kg_pipeline/)
         │     ├── RAG query         — FAISS + Gemini (rag_pipeline/)
         │     └── Fusion            — KG + RAG combined answer
         │
         ├── Firebase Auth   — token verification (auth/)
         ├── Firestore       — session persistence (session/)
         ├── Rate limiter    — in-memory sliding window (rate_limit.py)
         └── Answer cache    — in-memory TTL cache (answer_cache.py)
```

## Tech Stack

| Component | Technology |
|---|---|
| Language | Python 3.10+ |
| Web Framework | FastAPI |
| LLM | Google Gemini (configurable model list with automatic fallback) |
| Orchestration | LangChain |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` |
| Vector Store | FAISS |
| Knowledge Graph | Neo4j (LangChain Neo4j integration) |
| NLP | spaCy (`en_core_web_sm`) |
| Auth | Firebase Authentication (Admin SDK) |
| Persistence | Firebase Firestore |
| Scraper | Playwright (for MOSDAC static pages and dynamic content) |

## Repository Structure

```
├── backend/                     # FastAPI server
│   ├── main.py                  # App entry, CORS, security headers, Firebase init
│   ├── auth/
│   │   └── firebase_auth.py     # Firebase token verification, user ID resolution
│   ├── api/
│   │   ├── routes/chat.py       # /api/chat, /api/thread, /api/threads endpoints
│   │   ├── router_logic.py      # Mode routing, greeting/memory/entity detection
│   │   └── glossary.py          # Deterministic glossary answers
│   ├── session/
│   │   └── firebase_session.py  # Firestore message append, history retrieval, thread CRUD
│   ├── rate_limit.py            # In-memory sliding-window rate limiter
│   └── answer_cache.py          # In-memory TTL answer cache
├── rag_pipeline/                # RAG pipeline
│   ├── build_vector_index.py    # FAISS index builder from parsed docs
│   ├── retrieve.py              # Retrieval + Gemini answer generation
│   └── faiss_store/             # Pre-built FAISS index (gitignored, must be built)
├── kg_pipeline/                 # Knowledge Graph pipeline (optional)
│   ├── kg_nl_demo.py            # Schema-tolerant KG query pipeline + LLM chain
│   ├── populate_kg.py           # Neo4j graph builder from metadata_report.txt
│   ├── queries.py               # Cypher query templates
│   ├── metadata_report.txt      # Scraped product metadata for KG population
│   └── requirements.txt         # KG-specific dependencies
├── static_pipeline/             # Data ingestion pipeline
│   ├── crawlers/
│   │   ├── crawl_static.py      # HTML page crawler
│   │   ├── download_docs.py     # PDF/DOCX downloader
│   │   └── url_list.txt         # Seed URLs for crawling
│   ├── parsers/
│   │   ├── parse_pdfs.py        # PDF text extraction
│   │   ├── parse_docx.py        # DOCX text extraction
│   │   └── normalize.py         # Parsed document normalizer
│   └── schema/                  # Data schemas
├── mosdac-scraper/              # Dedicated MOSDAC scrapers (Playwright)
│   ├── scripts/
│   │   ├── mosdac_card_crawler.py
│   │   ├── mosdac_crawler.py
│   │   ├── mosdac_full_extractor.py
│   │   └── mosdac_scraper.py
│   └── data/                    # Scraped data output (gitignored)
├── scripts/
│   ├── test_memory_and_routing.py  # Regression tests for routing, memory, greetings
│   ├── test_firebase_session.py    # Firestore persistence verification
│   └── inspect_kg_schema.py        # KG schema inspector (safe, no secrets printed)
├── docs/                        # Project documentation (PDFs)
├── main.py                      # CLI for running pipeline steps (crawl → parse → normalize)
├── lambda_function.py           # AWS Lambda handler (Playwright scraper)
├── lambda_deployment.zip        # Lambda deployment artifact (gitignored)
├── requirements.txt             # Python dependencies
├── .env.example                 # Environment variable template
└── LICENSE                      # CC BY-NC 4.0
```

## Environment Variables

Copy `.env.example` to `.env` and fill in your credentials.

| Variable | Required | Purpose |
|---|---|---|
| `GEMINI_API_KEY` | Yes | Google Gemini API key |
| `GEMINI_MODELS` | No | Comma-separated Gemini model names, tried in order (default: `gemini-2.5-flash-lite,gemini-2.5-flash`) |
| `GOOGLE_APPLICATION_CREDENTIALS` | Yes (local) | Absolute path to Firebase Admin SDK service account JSON |
| `FIREBASE_SERVICE_ACCOUNT_B64` | Yes (deploy) | Base64-encoded Firebase service account JSON |
| `FIREBASE_SERVICE_ACCOUNT_JSON` | Alt (deploy) | Raw JSON string of Firebase service account |
| `AUTH_REQUIRED` | No | `true` to require Firebase Bearer token on all requests (default: `true`) |
| `ENABLE_KG` | No | `false` to disable Neo4j/KG and use RAG for all queries (default: `true`) |
| `NEO4J_URI` | Only if KG enabled | Neo4j AuraDB connection URI |
| `NEO4J_USERNAME` | Only if KG enabled | Neo4j username |
| `NEO4J_PASSWORD` | Only if KG enabled | Neo4j password |
| `FRONTEND_ORIGINS` | No | Comma-separated allowed frontend origins (default: localhost) |
| `CHAT_RATE_LIMIT_PER_MINUTE` | No | Max chat requests per minute per user (default: `20`) |
| `ENABLE_ANSWER_CACHE` | No | `true` to enable in-memory answer cache (default: `true`) |
| `ANSWER_CACHE_TTL_SECONDS` | No | Cache TTL in seconds (default: `86400`) |
| `RAG_TOP_K` | No | Number of retrieved documents sent to Gemini (default: `3`) |
| `RAG_HISTORY_MESSAGES` | No | Chat history messages included in prompt (default: `4`) |
| `RAG_SOURCE_PREVIEW_CHARS` | No | Max characters per source preview (default: `800`) |
| `KG_FACTS_MAX` | No | Max KG facts in prompt context (default: `5`) |
| `MAX_OUTPUT_TOKENS` | No | Max output tokens for Gemini response (default: `700`) |

**Important:** Never commit `.env` or `serviceAccountKey.json`. Both are gitignored.

## Local Setup

### Prerequisites

- Python 3.10+
- Google Gemini API key
- Firebase project with Admin SDK enabled
- Neo4j AuraDB (only if `ENABLE_KG=true`)

### Installation

```bash
pip install -r requirements.txt
```

### Environment Setup

```bash
cp .env.example .env
# Edit .env with your credentials
```

### Firebase Credentials

The backend supports three credential sources (checked in order):

| Priority | Variable | Best For |
|---|---|---|
| 1 | `FIREBASE_SERVICE_ACCOUNT_B64` | Deployment (Render, Railway, Fly.io, etc.) |
| 2 | `FIREBASE_SERVICE_ACCOUNT_JSON` | Deployment (alternative) |
| 3 | `GOOGLE_APPLICATION_CREDENTIALS` | Local development |

**Local development** — set `GOOGLE_APPLICATION_CREDENTIALS` to your JSON file path.

**Deployment** — use `FIREBASE_SERVICE_ACCOUNT_B64`. Generate the base64 value:

**Windows PowerShell:**
```powershell
[Convert]::ToBase64String([System.Text.Encoding]::UTF8.GetBytes((Get-Content "C:\path\to\serviceAccountKey.json" -Raw))) | Set-Clipboard
```

**macOS/Linux:**
```bash
base64 -w 0 serviceAccountKey.json
```

### FAISS Index

The pre-built FAISS index is gitignored. To build it from parsed documents:

```bash
python rag_pipeline/build_vector_index.py
```

### Knowledge Graph 

Set `ENABLE_KG=true` in `.env`. To populate the Neo4j knowledge graph:

```bash
python kg_pipeline/populate_kg.py
```

### Start the Server

```bash
uvicorn backend.main:app --reload
```

## Authentication and Security Model

### Authentication

When `AUTH_REQUIRED=true` (default), all API requests must include a valid Firebase ID token:

```
Authorization: Bearer <firebase_id_token>
```

- Tokens are verified server-side using Firebase Admin SDK
- Revoked tokens are rejected (`check_revoked=True`)
- The decoded Firebase UID is used as the user identity for Firestore
- Client-supplied `user_id` in the request body is ignored in auth mode

When `AUTH_REQUIRED=false` (development only), the backend falls back to the client-supplied `user_id` or `"anonymous"`.

### Input Validation

- `message`: non-empty, max 4000 characters
- `thread_id`: max 100 characters, must match `[a-zA-Z0-9_-]+`
- Unknown request fields rejected (`extra="forbid"`)

### Rate Limiting

- In-memory sliding-window limiter per Firebase UID (or per IP in dev mode)
- Default: 20 requests/minute, configurable via `CHAT_RATE_LIMIT_PER_MINUTE`
- Returns HTTP 429 when exceeded
- Single-instance only. For multi-instance production, replace with Redis-backed limiting.

### Security Headers

- `X-Content-Type-Options: nosniff`
- `X-Frame-Options: DENY`
- `Referrer-Policy: no-referrer`
- `Permissions-Policy: camera=(), microphone=(), geolocation=()`

### CORS

- Configurable via `FRONTEND_ORIGINS` (comma-separated)
- Defaults to localhost for development
- Wildcard `*` blocked with credentials

### Request ID

Every response includes an `X-Request-ID` header (UUID) for tracing.

## API Endpoints

### `GET /health`

Health check endpoint.

**Response:** `{"status": "ok"}`

### `POST /api/chat`

Send a message and receive an AI-generated answer.

**Headers:**
```
Authorization: Bearer <firebase_id_token>
Content-Type: application/json
```

**Request body:**
```json
{
  "message": "Explain INSAT-3D SST data",
  "thread_id": "thread_123"
}
```

**Response:**
```json
{
  "answer": "INSAT-3D provides sea surface temperature data...",
  "sources": [
    {
      "source": "ATBD_INSAT-3D_SST_REV_V1.1.pdf",
      "content_preview": "...",
      "page": null
    }
  ],
  "mode": "rag",
  "gemini_used": true,
  "error": null,
  "kg_status": "ok",
  "kg_records_count": 0,
  "kg_filtered_count": 0
}
```

The `mode` field indicates which pipeline answered: `"chat"` (greeting/memory), `"rag"`, `"kg"`, or `"both"`.

The `error` field is non-null when Gemini quota is exhausted or an API error occurs.

### `GET /api/thread/{thread_id}`

Retrieve all messages for a given thread.

**Response:**
```json
[
  {
    "role": "user",
    "content": "Explain INSAT-3D SST data",
    "timestamp": "2026-06-30T10:00:00Z"
  }
]
```

### `GET /api/threads`

List all threads for the authenticated user, ordered by most recent.

**Response:**
```json
[
  {
    "thread_id": "thread_123",
    "title": "Explain INSAT-3D SST data",
    "created_at": "2026-06-30T10:00:00Z",
    "updated_at": "2026-06-30T10:05:00Z",
    "last_message": "Can you also tell me about Oceansat-3?",
    "message_count": 4
  }
]
```

## Core Pipeline / Domain Behavior

### Mode Routing (`router_logic.py`)

The `decide_mode()` function classifies each question into one of four modes:

| Mode | Trigger | LLM Call |
|---|---|---|
| `CHAT` | Greetings, memory write/recall | No |
| `KG` | Pure listing queries ("which products...") | No (unless KG fails) |
| `RAG` | Explanation queries ("how does...") | Yes |
| `BOTH` | Entity-specific explanations ("explain INSAT-3D SST...") | Yes (KG + RAG fused) |

Combined listing + explanation queries (e.g., "what products are connected to INSAT-3D and how is SST generated?") route to `BOTH` mode automatically.

### RAG Pipeline (`rag_pipeline/retrieve.py`)

1. Query expansion for short acronyms (e.g., "sst" → adds "Sea Surface Temperature", "brightness temperature", etc.)
2. FAISS vector retrieval using `sentence-transformers/all-MiniLM-L6-v2` embeddings
3. Source deduplication and reranking by query relevance
4. Gemini generates answer from retrieved context, with automatic model fallback
5. Deterministic fallback if all Gemini models are exhausted (returns raw source snippets)

### Knowledge Graph Pipeline (`kg_pipeline/kg_nl_demo.py`)

1. Schema-tolerant direct Cypher queries for common patterns (product listings, satellite queries)
2. Falls back to LangChain `GraphCypherQAChain` with Gemini for complex questions
3. Fact filtering and ranking by satellite/product relevance
4. Metadata node exclusion (Introduction, Objectives, References, etc.)
5. Clean answer formatting without raw Cypher or Neo4j references

### Data Ingestion Pipeline

```
Crawl static HTML → Download PDFs/DOCXs → Parse documents → Normalize → Build FAISS index
```

Run via CLI: `python main.py` (interactive menu for each pipeline step).

## Testing and Verification

### Regression Tests

```bash
python scripts/test_memory_and_routing.py
```

Covers: memory recall/write detection, mode routing, greeting detection, source reranking, KG caveat filtering, and memory recall with history.

### Firebase Session Test

```bash
python scripts/test_firebase_session.py
```

Verifies Firestore message append and history retrieval (requires valid Firebase credentials).

### KG Schema Inspector

```bash
python scripts/inspect_kg_schema.py
```

Safely inspects Neo4j graph structure — prints labels, counts, relationship types, and sample nodes without exposing secrets.

### Manual Verification

| Test | Command | Expected |
|---|---|---|
| No token | `POST /api/chat` without Authorization | 401 |
| Fake token | `Authorization: Bearer fake-token` | 401 |
| Invalid thread_id | `"thread_id":"../../evil"` | 422 |
| Empty message | `"message":"   "` | 422 |
| Huge message | `> 4000 chars` | 422 |
| Extra fields | `"unknown_field":"x"` in body | 422 |
| Rate limit | > 20 requests/minute | 429 |
| Health check | `GET /health` | `{"status":"ok"}` |

## Deployment Notes

- **Firebase credentials**: Use `FIREBASE_SERVICE_ACCOUNT_B64` in production. Never commit the service account JSON.
- **CORS**: Set `FRONTEND_ORIGINS` to your exact frontend domain(s).
- **KG**: Set `ENABLE_KG=false` if your network blocks Neo4j Bolt port 7687 or if you don't need the knowledge graph. The backend falls back to RAG automatically.
- **Rate limiting**: In-memory limiter is single-instance only. For multi-instance deployments, replace with Redis-backed limiting.
- **Answer cache**: In-memory cache is single-instance only. For multi-instance deployments, replace with Redis-backed caching.
- **FAISS index**: Must be built before deployment. The `faiss_store/` directory is gitignored.
- **Lambda**: `lambda_function.py` provides a Playwright-based scraper handler for AWS Lambda. `lambda_deployment.zip` is the deployment artifact (gitignored).

## Generated Artifacts and Git Hygiene

The following should not be committed:

- `.env` — environment variables with secrets
- `serviceAccountKey.json` — Firebase credentials
- `rag_pipeline/faiss_store/` — generated FAISS index
- `static_pipeline/output/` — parsed document output
- `mosdac-scraper/data/` — scraped data
- `mosdac-scraper/logs/` — scraper logs
- `package/` — Lambda packaging artifacts
- `lambda_deployment.zip` — Lambda deployment zip
- `*.log` — log files
- `*-firebase-adminsdk-*.json` — Firebase service account variants
- `secrets/`, `credentials/` — credential folders

## License
CC BY-NC 4.0 — see [LICENSE](LICENSE) for details.
