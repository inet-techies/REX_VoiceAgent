# REX_VoiceAgent Architecture

REX_VoiceAgent is organized as a **3-service monorepo** (`frontend/`, `backend/`, `ai-service/`) governed by a **single root `.env` configuration switch**. Swapping models, changing quantization/context settings, or moving inference from local CPU to Ollama, an OpenAI-compatible server, or Google Colab requires changing `.env` only — **zero code edits**.

---

## 1. Repository Structure

```text
REX_VoiceAgent/
├── .env                         # Active single-switch configuration (git-ignored)
├── .env.example                 # Template documenting every switch preset
├── .gitignore
├── README.md                    # Quickstart and operations guide
├── docs/
│   └── ARCHITECTURE.md          # System architecture & request flow (this file)
├── scripts/
│   ├── download-model.py        # Atomic GGUF downloader targeting D:\REX_VoiceAgent\ai-service\models
│   └── start-all.ps1            # One-command 3-service launcher reading root .env
├── frontend/                    # Service 1: React + Vite voice UI (default :5173)
│   ├── vite.config.js           # Loads root .env for FRONTEND_PORT & /api proxy target
│   └── src/
│       ├── services/api.js      # HTTP client targeting /api (/health, /chat)
│       └── pages/SettingsPage.jsx
├── backend/                     # Service 2: FastAPI multilingual RAG gateway (default :8001)
│   ├── main.py                  # FastAPI lifespan (preloads KB), /health, /chat
│   ├── ai_engine.py             # Validation, 4-language detection, prompts, response guard
│   ├── providers.py             # Universal .env adapter (local_ai, openai_compat, ollama, colab, mock)
│   ├── knowledge_base.py        # In-RAM cross-lingual TF-IDF + keyword retriever
│   ├── knowledge_base/
│   │   └── inet_knowledge.md    # Domain knowledge base loaded once at startup
│   └── tests/
│       └── test_knowledge_base.py
└── ai-service/                  # Service 3: Dedicated llama-cpp-python inference server (default :8000)
    ├── main.py                  # Loads GGUF from AI_MODEL_DIR/AI_MODEL; serves /health, /v1/chat/completions, /chat
    ├── requirements.txt
    └── models/                  # Local GGUF weights on D: (git-ignored except .gitkeep)
```

---

## 2. End-to-End Request Flow

```text
[Browser Microphone / Text Input]
   │  Web Speech API (STT) + Barge-in controller
   ▼
[frontend/]  http://localhost:5173
   │  POST /api/chat  { customer_message, language? }
   │  Vite dev proxy strips /api -> http://127.0.0.1:8001/chat
   ▼
[backend/]   http://127.0.0.1:8001  (FastAPI Gateway)
   ├─ 1. Validate message (non-blank, <= 2000 chars) & optional language hint
   ├─ 2. Detect dominant language (english | tamil | tanglish | hindi)
   ├─ 3. Retrieve top-k KB chunks from RAM (InMemoryKnowledgeRetriever, 0 disk I/O)
   ├─ 4. Build language-strict system prompt + retrieved context
   └─ 5. Dispatch via backend/providers.py Adapter Registry based on root .env AI_PROVIDER (or ACTIVE_AI_ADAPTER flag):
          │
          ├── AI_PROVIDER=local_qwen    ──► LocalQwenAdapter -> http://127.0.0.1:8000/v1/chat/completions
          ├── AI_PROVIDER=colab         ──► ColabAdapter     -> <COLAB_API_URL>/chat (or /v1/chat/completions)
          ├── AI_PROVIDER=kaggle        ──► KaggleAdapter    -> <KAGGLE_API_URL>/chat (or /v1/chat/completions)
          ├── AI_PROVIDER=ollama        ──► OllamaAdapter    -> <OLLAMA_BASE_URL>/api/chat
          ├── AI_PROVIDER=openai_compat ──► OpenAICompatAdapter -> <OPENAI_BASE_URL>/v1/chat/completions
          └── AI_PROVIDER=mock          ──► MockAdapter      -> Deterministic offline response
   ▼
[backend/] verifies detected_language matches reply script -> returns ChatResponse
   │  { ai_response, detected_language, success }
   ▼
[frontend/] renders reply, updates language badge, speaks reply via speechSynthesis
```

---

## 3. Adapter Pattern & Single-Flag Switching

Every adapter inherits from `BaseAIAdapter` in [`backend/providers.py`](file:///d:/REX_VoiceAgent/backend/providers.py). You can switch adapters via **one single flag**:
- **Root `.env` flag (hot-reloaded dynamically)**: set `AI_PROVIDER=local_qwen`, `colab`, `kaggle`, `ollama`, `openai_compat`, or `mock` in [`.env`](file:///d:/REX_VoiceAgent/.env).
- **Code flag**: set `ACTIVE_AI_ADAPTER` at the top of [`backend/providers.py`](file:///d:/REX_VoiceAgent/backend/providers.py) (`None` follows `.env`).

| `AI_PROVIDER` | Adapter Class | URL / Token Env Vars | Endpoints |
| --- | --- | --- | --- |
| `local_qwen` | `LocalQwenAdapter` | `LOCAL_AI_URL`, `LOCAL_AI_MODEL` | `GET /health`, `POST /v1/chat/completions` |
| `colab` | `ColabAdapter` | `COLAB_API_URL`, `COLAB_API_TOKEN`, `COLAB_API_FORMAT` | `GET /health`, `POST /chat` or `/v1/chat/completions` |
| `kaggle` | `KaggleAdapter` | `KAGGLE_API_URL`, `KAGGLE_API_TOKEN`, `KAGGLE_API_FORMAT` | `GET /health`, `POST /chat` or `/v1/chat/completions` |
| `ollama` | `OllamaAdapter` | `OLLAMA_BASE_URL`, `OLLAMA_MODEL` | `GET /api/tags`, `POST /api/chat` |
| `openai_compat` | `OpenAICompatAdapter` | `OPENAI_BASE_URL`, `OPENAI_API_KEY`, `OPENAI_MODEL` | `GET /v1/models`, `POST /v1/chat/completions` |
| `mock` | `MockAdapter` | None | In-process deterministic testing |

Legacy `local_ai`, `REX_AI_MODE`, `GEMMA_API_URL`, `GEMMA_MODEL`, and `GEMMA_API_TOKEN` names remain supported as fallbacks, while `gemini` is explicitly rejected cleanly with a configuration error.

---

## 4. In-RAM Knowledge Base Retrieval

At FastAPI startup (`lifespan` in [`backend/main.py`](file:///d:/REX_VoiceAgent/backend/main.py)), `kb_retriever.load_once()` reads [`backend/knowledge_base/inet_knowledge.md`](file:///d:/REX_VoiceAgent/backend/knowledge_base/inet_knowledge.md), splits sections into chunks, expands multilingual aliases (English, Tamil Unicode, Romanized Tanglish, and Hindi Devanagari), and caches normalized sparse TF-IDF vectors in memory.

- **Zero per-request disk I/O**: `/chat` reads strictly from RAM.
- **Greeting fast-path**: Casual greetings (`hi`, `vanakkam`, `namaste`, etc.) skip KB injection so prompts stay short and responsive on CPU.

---

## 5. Local 16 GB RAM Sizing & CPU Performance Profile

Default `ai-service` parameters in root `.env` are tuned for a **16 GB RAM CPU-only workstation**:

- **Model**: `qwen2.5-1.5b-instruct-q4_k_m.gguf` (`1065.6 MiB` on disk, fits in free RAM without pagefile thrashing when IDE/browsers are open).
- **`AI_N_CTX=512`**, **`AI_N_THREADS=4`**, **`AI_N_BATCH=512`**, **`AI_N_GPU_LAYERS=0`**, **`AI_USE_MMAP=true`**, **`AI_WARMUP=true`**: minimizes KV cache footprint, keeps commit pressure low, and pre-warms model pages at startup.
- **`AI_MAX_TOKENS=60`**, **`KB_TOP_K=1`**, **`KB_MAX_CHARS=550`**, and **`AI_TIMEOUT_SECONDS=120`**: keeps voice replies concise and avoids pagefile bottlenecks.
- **`llama-cpp-python==0.2.90`**: pinned CPU wheel avoids MSVC 17.10 `std::mutex` access violations on machines with `msvcp140.dll < 14.40`.
- **Disk placement**: `AI_MODEL_DIR` stores GGUF weights inside `D:\REX_VoiceAgent\ai-service\models` so the OS `C:` drive stays free.

