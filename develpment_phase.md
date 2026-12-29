# ParamGPT — Development Phases Roadmap

> **Goal:** Build a production-grade, Streamlit-based Agentic AI Chatbot inspired by **BuppyGPT** — **step by step, one phase at a time**, while learning real-world Python software engineering practices with `uv`, modular architecture, testing, linting, and type checking.

---

## How to Use This Roadmap

1. **Do NOT jump ahead or copy-paste everything at once.** Complete one phase, run it, verify it, and check it off before moving to the next.
2. When you are ready to start a phase, ask for that phase (for example: *"Start Phase 0 tutorial"* or *"Mujhe Phase 2 ka complete tutorial do"*).
3. Each phase follows the same **real-world developer loop**:
   - Learn the concept & *why* we design it this way
   - Add **only** the dependencies needed for that phase (`uv add ...`)
   - Write clean code following separation of concerns
   - Write & run tests (`uv run pytest`)
   - Run quality checks (`uv run ruff check .`, `uv run ruff format .`, `uv run ty check`)
   - Run & manually verify the app (`uv run streamlit run main.py`)
   - Commit the working milestone

---

## Current Project Setup (Already Completed)

- [x] Python **3.12** project initialized with `uv` (`pyproject.toml`, `.python-version`, `uv.lock`)
- [x] Virtual environment created (`.venv/`) and `paramgpt` installed in editable mode
- [x] Dev tools installed in `[dependency-groups]`: `pytest`, `ruff`, `ty`
- [x] Folder structure created (`src/paramgpt/`, `tests/`, `data/`, `uploads/`, `chroma_db/`, `.streamlit/`)
- [x] Base `.gitignore` and empty `requirements.txt` (for optional `uv export`) exist

---

## Golden Rule of Architecture

Keep **`src/paramgpt/core/` completely independent of Streamlit**.

```text
Streamlit UI (main.py -> app.py -> components/)
            │
            ▼
Core Backend (src/paramgpt/core/: agent, tools, rag, database)
            │
            ▼
Config & Storage (config.py, SQLite, ChromaDB, External APIs)
```

> **Why?** If tomorrow you replace Streamlit with FastAPI, a CLI, or a mobile API, you won't have to rewrite your AI agent, RAG pipeline, tools, or database logic. It also makes unit testing fast and easy.

## Coding Style Rule (Beginner / Fresher-Friendly)

- Write **simple, clean, easy-to-explain Python** — just like `BuppyGPT-main` (no over-engineering or overly clever abstractions).
- Every line should be something **you** understand and can explain in an interview.
- Use simple patterns (`if _vectorstore is None:`, normal functions, straightforward SQLAlchemy & LangGraph code) instead of advanced tricks.
- Keep `src/paramgpt/core/` free of `import streamlit`.
- Keep tests simple and practical (`pytest` for core logic first; advanced UI tests are optional).

---

## Phases Overview

| Phase | Title | Dependencies Added (`uv add`) | Status |
| :--- | :--- | :--- | :--- |
| **Phase 0** | Foundation, `.gitignore`, Environment & `config.py` | `python-dotenv`, `certifi` | `[x]` Done |
| **Phase 1** | Minimal Runnable Streamlit Shell & Theme | `streamlit` | `[ ]` Pending |
| **Phase 2** | Database Layer (`core/database.py`) | `sqlalchemy` | `[ ]` Pending |
| **Phase 3** | Persistent Chat UI & Sidebar (Connect Phase 1 + 2) | *(none)* | `[ ]` Pending |
| **Phase 4** | Core Gemini Agent & Live Streaming (`core/agent.py`) | `langchain`, `langchain-core`, `langchain-google-genai`, `langgraph`, `langgraph-checkpoint-sqlite` | `[ ]` Pending |
| **Phase 5** | Local Tools — Safe Calculator & Memory (`core/tools.py`) | *(none)* | `[ ]` Pending |
| **Phase 6** | Live Web Search Tool (Tavily) | `langchain-tavily`, `tavily-python` | `[ ]` Pending |
| **Phase 7** | RAG Pipeline — Uploads, Chunking & ChromaDB (`core/rag.py`) | `langchain-text-splitters`, `langchain-chroma`, `chromadb`, `pypdf`, `docx2txt` | `[ ]` Pending |
| **Phase 8** | Production UI Polish, Welcome Cards & Real Tool Status | *(none)* | `[ ]` Pending |
| **Phase 9** | Full Test Suite, Type Checks, Docker & Release Prep | *(optional `uv export`)* | `[ ]` Pending |

*(Reference versions used in `BuppyGPT-main` will be checked for compatibility with Python 3.12 during each phase. With `uv`, we run `uv add <pkg>` so `uv.lock` pins exact resolved versions automatically.)*

---

## Key Upgrades Over `BuppyGPT-main`

As we build `ParamGPT`, we will intentionally fix real-world issues found in the reference repo:

| Issue in `BuppyGPT-main` | Better Practice in `ParamGPT` | Phase |
| :--- | :--- | :--- |
| Env variable mismatch (`GOOGLE_MODEL` vs `GEMINI_MODEL`) | Single source of truth in `config.py` & `.env.example` | Phase 0 |
| Missing `data/`, `uploads/`, `chroma_db/` ignores | Updated `.gitignore` so secrets/DB/uploads never get committed | Phase 0 |
| Relative file paths (`"data/..."`, `"chroma_db"`) | Absolute `Path` constants derived from `BASE_DIR` | Phase 0 |
| Deprecated `datetime.utcnow()` | Timezone-aware `datetime.now(timezone.utc)` | Phase 2 |
| `search_memory(thread_id, query)` ignores `query` | Simple `if query` keyword match with recent-memory fallback | Phase 2 |
| Global `CURRENT_THREAD_ID` (multi-tab race condition) | Simple `config: RunnableConfig` parameter in tools | Phase 5 |
| Raw `eval()` in calculator (security risk) | Simple safe math function (no raw `eval()`) | Phase 5 |
| Import-time initialization of Tavily / Chroma / Embeddings | Simple lazy `if x is None:` initialization | Phases 6–7 |
| Fake regex tool progress indicator in UI | Real tool status from LangGraph stream (`st.status`) | Phases 4–5, 8 |
| Hardcoded FastAPI/SSE boilerplate | Direct Python streaming with `st.write_stream()` | Phase 4 |
| `certifi` imported without listing as direct dependency | Explicitly declared via `uv add certifi` | Phase 0 |

---

## Detailed Phase Breakdown

---

### Phase 0: Foundation, `.gitignore`, Environment & `config.py`
**Status:** `[x]` Done

- **Goal:** Establish a clean, predictable configuration layer before writing any app logic.
- **What You'll Learn (Production Concepts):**
  - Managing secrets safely with `.env` vs `.env.example`
  - Keeping generated runtime files (`data/`, `uploads/`, `chroma_db/`, `.ruff_cache/`) out of Git
  - Centralizing paths, constants, and settings in one `config.py` (no magic strings scattered across files)
  - Simple `load_dotenv(override=False)` + explicit `ensure_directories()` / `configure_ssl()`
  - Basic `logging` awareness vs `print()` debugging
- **Dependencies:**
  ```bash
  uv add python-dotenv certifi
  ```
- **Files Created / Updated:**
  - `.gitignore` *(add `data/`, `uploads/`, `chroma_db/`, `.ruff_cache/`, `*.egg-info/`)*
  - `.env.example`
  - `.env` *(your local secret API keys — never commit!)*
  - `src/paramgpt/config.py`
  - `tests/__init__.py`
  - `tests/test_config.py` *(optional quick check)*
- **Definition of Done:**
  - Importing `paramgpt.config` loads settings without crashing or creating files unexpectedly
  - `ensure_directories()` creates `data/`, `uploads/`, and `chroma_db/` using absolute `Path`s
  - `uv run ruff check .` and `uv run ty check` pass
  - `uv run pytest` passes

---

### Phase 1: Minimal Runnable Streamlit Shell & Theme
**Status:** `[ ]` Pending

- **Goal:** Get your first vertical slice running in the browser as fast as possible — a clean dark-themed chat UI that echoes your messages.
- **What You'll Learn (Production Concepts):**
  - How Streamlit's execution model works (entire script reruns on every user interaction!)
  - Managing temporary UI state with `st.session_state`
  - Configuring theme & upload limits via `.streamlit/config.toml`
  - Structuring `main.py` as a thin entry point into `src/paramgpt/app.py`
- **Dependencies:**
  ```bash
  uv add streamlit
  ```
- **Files Created / Updated:**
  - `.streamlit/config.toml`
  - `src/paramgpt/app.py`
  - `main.py`
- **Definition of Done:**
  - `uv run streamlit run main.py` opens cleanly with dark theme
  - Sending a message renders both user & echo assistant bubbles
  - Multiple turns display in order within the current session
  - Quality checks (`ruff`, `ty`) pass

---

### Phase 2: Database Layer (`core/database.py`)
**Status:** `[ ]` Pending

- **Goal:** Build a clean, testable SQLite persistence layer for conversations, chat messages, and long-term user memories (completely independent of Streamlit).
- **What You'll Learn (Production Concepts):**
  - Relational modeling with SQLAlchemy ORM (`Conversation`, `ChatMessage`, `LongTermMemory`)
  - Safe session cleanup using simple `try / finally: db.close()` (same as `BuppyGPT-main`)
  - Dependency-injectable database URLs for isolated unit testing (`tmp_path` SQLite DBs)
  - Timezone-aware UTC timestamps (`datetime.now(timezone.utc)`)
  - Writing real `pytest` fixtures in `conftest.py` and verifying edge cases (thread isolation, title truncation, empty results)
- **Dependencies:**
  ```bash
  uv add sqlalchemy
  ```
- **Files Created / Updated:**
  - `src/paramgpt/core/__init__.py`
  - `src/paramgpt/core/database.py`
  - `tests/conftest.py`
  - `tests/core/__init__.py`
  - `tests/core/test_database.py`
- **Definition of Done:**
  - All CRUD helpers work (`init_db`, `create_or_update_conversation`, `list_conversations`, `save_chat_message`, `get_chat_history`, `save_memory`, `search_memory`)
  - `search_memory()` filters by `query` and falls back to recent memories when no match exists
  - `uv run pytest tests/core/test_database.py -v` passes with zero warnings/leaks
  - `ruff` and `ty` pass

---

### Phase 3: Persistent Chat UI & Sidebar (Connect Phase 1 + Phase 2)
**Status:** `[ ]` Pending

- **Goal:** Replace temporary in-memory echo history with real SQLite-backed conversations that survive browser refreshes, plus a working sidebar to create and switch chats.
- **What You'll Learn (Production Concepts):**
  - Keeping the database as the **single source of truth** (avoiding out-of-sync copies in `st.session_state`)
  - Building reusable UI components (`components/sidebar.py`)
  - Caching one-time startup work with `@st.cache_resource`
  - Preserving active chat across refreshes using `st.query_params`
  - Controlling Streamlit reruns (`st.rerun()`) cleanly without infinite loops
- **Dependencies:** *(none — reuses `streamlit` and `sqlalchemy`)*
- **Files Created / Updated:**
  - `src/paramgpt/components/__init__.py`
  - `src/paramgpt/components/sidebar.py`
  - `src/paramgpt/app.py` *(integrated with `database.py` & `sidebar.py`)*
- **Definition of Done:**
  - You can create multiple chats with `+ New chat`
  - Switching chats in the sidebar loads that chat's exact message history
  - Refreshing the browser tab restores the same conversation and full history
  - `ruff`, `ty`, and `pytest` pass

---

### Phase 4: Core Gemini Agent & Live Streaming (`core/agent.py`)
**Status:** `[ ]` Pending

- **Goal:** Replace echo replies with a real LangGraph + Google Gemini agent featuring token-by-token streaming and persistent LangGraph conversation checkpoints (no tools yet — isolate and verify the LLM loop first!).
- **What You'll Learn (Production Concepts):**
  - LangGraph fundamentals: `StateGraph`, `MessagesState`, nodes, edges, and `SqliteSaver` checkpointer
  - Difference between **UI history DB** (`chatbot_memory.db`) vs **agent state checkpoint DB** (`langgraph_checkpoints.sqlite`)
  - Validating user-selected model names against an allowlist (`normalize_model_name`)
  - Simple streaming helper matching `BuppyGPT`'s `should_stream_chunk` & `extract_text_from_chunk`
  - Extracting text safely from streaming Gemini chunks (`AIMessageChunk` content can be `str` or `list[dict]`)
  - Smoke-testing an AI layer from the CLI before hooking it into the UI
  - Writing unit tests with **mocked LLMs** (fast, deterministic, free!)
- **Dependencies:**
  ```bash
  uv add langchain langchain-core langchain-google-genai langgraph langgraph-checkpoint-sqlite
  ```
- **Files Created / Updated:**
  - `src/paramgpt/core/agent.py`
  - `src/paramgpt/components/sidebar.py` *(add model selector dropdown)*
  - `src/paramgpt/app.py` *(wire `st.write_stream()` + model selector)*
  - `tests/core/test_agent.py`
- **Definition of Done:**
  - Multi-turn memory works (tell the agent your name, ask in the next turn, even after browser refresh)
  - Tokens stream smoothly in real time into the UI
  - Switching models in the sidebar works and validates against `ALLOWED_MODELS`
  - Graceful error message shown if API key is invalid/missing or rate-limited
  - `uv run pytest`, `uv run ruff check .`, `uv run ty check` pass

---

### Phase 5: Local Tools — Safe Calculator & Long-Term Memory (`core/tools.py`)
**Status:** `[ ]` Pending

- **Goal:** Upgrade the agent from a plain chatbot to a true **ReAct tool-calling agent** using safe local tools before adding external APIs.
- **What You'll Learn (Production Concepts):**
  - How LLM tool calling works in LangGraph (`llm.bind_tools`, `ToolNode`, `tools_condition`, cycle `tools -> chatbot`)
  - Avoiding global mutable state bugs (`CURRENT_THREAD_ID`) using LangGraph `RunnableConfig` injection
  - Security mindset: why `eval()` is dangerous and how to build a safe `ast` math evaluator
  - Filtering out `ToolMessage` and `tool_calls` chunks so raw JSON never leaks into the chat UI
  - Emitting real `tool_start` / `tool_end` events for honest UI feedback
- **Dependencies:** *(none — uses `langchain-core` + Python stdlib + `core/database.py`)*
- **Files Created / Updated:**
  - `src/paramgpt/core/tools.py`
  - `src/paramgpt/core/agent.py` *(attach `ToolNode`, conditional edges, tool events)*
  - `src/paramgpt/app.py` *(display live `st.status(...)` during tool execution)*
  - `tests/core/test_tools.py`
  - `tests/core/test_agent.py` *(add tool-chunk filtering tests)*
- **Definition of Done:**
  - Calculator solves math (`125 * 48 / 6`, `math.sqrt(16)`) and safely rejects malicious inputs
  - `remember_this` and `recall_memory` save/recall facts scoped strictly to `thread_id`
  - No raw JSON or `ToolMessage` leaks into assistant replies
  - Live `st.status` shows real tool names being executed
  - `pytest`, `ruff`, `ty` pass

---

### Phase 6: Live Web Search Tool (Tavily)
**Status:** `[ ]` Pending

- **Goal:** Give `ParamGPT` access to up-to-date internet information using Tavily Search.
- **What You'll Learn (Production Concepts):**
  - Simple lazy initialization (`if _web_search is None:`) for external API clients
  - Clear message if `TAVILY_API_KEY` is missing
  - Writing clear system prompt rules so the agent knows *when* to search the web vs answer directly
  - Handling network errors cleanly with `try/except`
- **Dependencies:**
  ```bash
  uv add langchain-tavily tavily-python
  ```
- **Files Created / Updated:**
  - `.env` *(add `TAVILY_API_KEY`)*
  - `src/paramgpt/core/tools.py` *(add lazy Tavily tool)*
  - `src/paramgpt/core/agent.py` *(update prompt guidance if needed)*
  - `tests/core/test_tools.py` *(mock Tavily behavior + missing-key test)*
- **Definition of Done:**
  - Asking for current events triggers Tavily Search and shows real tool status in the UI
  - Normal/timeless questions still answer directly without wasting search calls
  - Missing `TAVILY_API_KEY` produces a clear, user-friendly error/fallback instead of an import crash
  - `pytest`, `ruff`, `ty` pass

---

### Phase 7: RAG Pipeline — Document Upload, Chunking & ChromaDB
**Status:** `[ ]` Pending

- **Goal:** Allow users to upload documents (`.pdf`, `.docx`, `.txt`, `.md`, `.py`, `.csv`), index them per conversation thread in ChromaDB, and ask grounded questions with source citations.
- **What You'll Learn (Production Concepts):**
  - Complete RAG ingestion flow: Extract -> Validate -> Chunk (`RecursiveCharacterTextSplitter`) -> Embed (`gemini-embedding-001`) -> Store (`Chroma`)
  - Thread-scoped retrieval using metadata filtering (`filter={"thread_id": thread_id}`)
  - Preventing **path traversal** & ugly filenames (`Path(name).name` + UUID on disk, clean `source` in metadata)
  - Handling **Streamlit's biggest file-upload bug**: deduplicating `st.file_uploader` so reruns don't re-index the same file on every chat message!
  - Lazy vectorstore/embeddings initialization so tests run without calling Google APIs
- **Dependencies:**
  ```bash
  uv add langchain-text-splitters langchain-chroma chromadb pypdf docx2txt
  ```
- **Files Created / Updated:**
  - `src/paramgpt/core/rag.py`
  - `src/paramgpt/core/tools.py` *(add `search_uploaded_documents` tool)*
  - `src/paramgpt/components/file_upload.py`
  - `src/paramgpt/components/sidebar.py` *(mount file uploader)*
  - `tests/core/test_rag.py`
- **Definition of Done:**
  - Uploading a PDF/DOCX/TXT/MD/PY/CSV saves safely, extracts text, chunks it, and stores it in ChromaDB
  - Sending follow-up chat messages does **not** re-ingest/duplicate the same uploaded file
  - Questions about the document retrieve relevant chunks with clean source citations
  - A different conversation thread cannot retrieve documents uploaded in another thread
  - `pytest`, `ruff`, `ty` pass

---

### Phase 8: Production UI Polish, Welcome Cards & Component Refactor
**Status:** `[ ]` Pending

- **Goal:** Refactor `app.py` into a clean, thin orchestrator matching `README.md`, with great first-run UX, empty states, clear error feedback, and polished streaming behavior.
- **What You'll Learn (Production Concepts):**
  - Keeping entry/orchestrator files short, readable, and declarative
  - Designing UI states that matter: empty/welcome state, loading/tool-running state, error state, active conversation highlight
  - Handling Streamlit button callbacks and starter prompt cards cleanly
  - Logging errors for developers while showing friendly messages to users (never leak raw stack traces!)
- **Dependencies:** *(none)*
- **Files Created / Updated:**
  - `src/paramgpt/components/chat.py` *(welcome screen, 4 starter prompt cards, message renderer, streaming response handler)*
  - `src/paramgpt/components/sidebar.py` *(polished layout & active state)*
  - `src/paramgpt/app.py` *(thin orchestrator)*
- **Definition of Done:**
  - New chat displays welcome header + 4 clickable starter prompt cards (Web Search, RAG Summary, Memory Save, Calculator)
  - `app.py` contains no raw LangChain/SQLAlchemy/Chroma logic
  - Errors show clean, actionable notices in UI and detailed logs in terminal
  - Full manual walkthrough works smoothly across all 4 capabilities + multi-chat switching + page refresh

---

### Phase 9: Full Test Suite, Static Checks, Docker & Release Prep
**Status:** `[ ]` Pending

- **Goal:** Harden the application so anyone (including your future self or a recruiter/teammate) can clone, test, check, and run it reliably in Docker or locally.
- **What You'll Learn (Production Concepts):**
  - Simple `pytest` checks for core modules (UI `AppTest` is optional!)
  - Running `pytest`, `ruff check`, and `ty check` before finishing
  - Generating `requirements.txt` from `uv.lock` via `uv export`
  - Writing a simple `Dockerfile` (note: Streamlit uses port **`8501`**, not FastAPI's `8080`)
  - Documenting setup, architecture, and run steps in `README.md`
- **Dependencies:** *(none — optionally `uv export` for Docker/pip compatibility)*
  ```bash
  uv export --format requirements.txt --output-file requirements.txt
  ```
- **Files Created / Updated:**
  - `tests/components/__init__.py`
  - `tests/components/test_sidebar.py`
  - `tests/components/test_chat.py`
  - `tests/components/test_file_upload.py`
  - `tests/test_app.py`
  - `Dockerfile`
  - `.dockerignore`
  - `requirements.txt` *(exported from `uv.lock`)*
  - `README.md` *(final run, test, and Docker instructions)*
- **Definition of Done:**
  - `uv run pytest -v` passes all core, component, and app tests
  - `uv run ruff check .` and `uv run ruff format --check .` pass
  - `uv run ty check` passes
  - *(Optional)* Docker image builds and serves `ParamGPT` on `http://localhost:8501`
  - `uv.lock` and `pyproject.toml` are cleanly committed (with **no** `.env`, `data/`, `uploads/`, or `chroma_db/` in Git)

---

## Optional Post-MVP Ideas (Phase 10+ — After Core App Is Done)

Pick only what you want to explore once Phases 0–9 are rock-solid:

- Delete / rename conversations in the sidebar
- Voice input using Streamlit's native `st.audio_input` + Gemini transcription (Streamlit replacement for BuppyGPT's Web Speech API mic button)
- Show uploaded file list per thread and allow removing a document from ChromaDB
- Enable LangSmith tracing via `.env` to inspect agent runs & latency
- Structured logging (`logging` / `loguru`) + rotating log file
- GitHub Actions CI workflow (auto-run `pytest`, `ruff`, `ty` on every push)
- Dedicated standalone Git repository (`git init` inside `ParamGPT/` if you plan to deploy or publish it separately)

---

## Quick Command Cheat Sheet (`uv`)

```bash
# Add a runtime dependency
uv add <package>

# Run the Streamlit app
uv run streamlit run main.py

# Run tests & code quality checks
uv run pytest -v
uv run ruff check .
uv run ruff format .
uv run ty check

# Sync environment from lockfile
uv sync

# Export pip-compatible requirements.txt (when needed for Docker/deployment)
uv export --format requirements.txt --output-file requirements.txt
```
