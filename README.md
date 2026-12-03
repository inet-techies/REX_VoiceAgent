# REX_VoiceAgent

Multilingual voice-first AI customer assistant supporting **English**, **Tamil (`தமிழ்`)**, **Tanglish**, and **Hindi (`हिन्दी`)** with real-time browser speech recognition, voice barge-in, in-RAM knowledge base RAG, and a **3-service monorepo** controlled from a single root `.env` file.

---

## Architecture Overview

1. **`frontend/`** (`:5173`) — React + Vite UI with browser Web Speech STT/TTS, voice barge-in, response-language badges, and `/api` proxy configured directly from root `.env`.
2. **`backend/`** (`:8001`) — FastAPI multilingual gateway that validates inputs, detects dominant language across all 4 languages, retrieves context from an in-RAM TF-IDF knowledge base, and dispatches requests through `backend/providers.py`.
3. **`ai-service/`** (`:8000`) — Local `llama-cpp-python` FastAPI inference service serving GGUF models (default `qwen2.5-3b-instruct-q4_k_m.gguf`) in 16 GB RAM without external APIs.

See [`docs/ARCHITECTURE.md`](file:///d:/REX_VoiceAgent/docs/ARCHITECTURE.md) for detailed request flow diagrams and memory sizing notes.

---

## Quick Start (Local CPU / 16 GB RAM)

### 1. Create Environment & Install Dependencies

```powershell
cd D:\REX_VoiceAgent

# Activate existing venv (or create with: python -m venv venv)
.\venv\Scripts\Activate.ps1

# Install backend + ai-service dependencies (CPU wheel for llama-cpp-python)
pip install -r backend\requirements.txt
pip install --only-binary=llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu llama-cpp-python==0.2.90
pip install -r ai-service\requirements.txt

# Install frontend dependencies
Set-Location frontend
npm install
Set-Location ..
```

### 2. Configure Root `.env`

Copy `.env.example` to `.env` if `.env` does not exist yet. All three services read the single root `.env`:

```env
AI_PROVIDER=local_ai
AI_BASE_URL=http://127.0.0.1:8000
AI_MODEL=qwen2.5-1.5b-instruct-q4_k_m.gguf
AI_MODEL_DIR=D:\REX_VoiceAgent\ai-service\models
```

### 3. Download the Default GGUF Model (onto `D:`)

```powershell
.\venv\Scripts\python.exe scripts\download-model.py
```

This streams `qwen2.5-1.5b-instruct-q4_k_m.gguf` into `D:\REX_VoiceAgent\ai-service\models\` using an atomic `.part` download (or pass `--repo` / `--file` to fetch any other GGUF such as `Qwen/Qwen2.5-3B-Instruct-GGUF` or `Qwen/Qwen2.5-0.5B-Instruct-GGUF`).

### 4. Start All Three Services

One-command launcher (opens three dedicated PowerShell windows reading root `.env`):

```powershell
powershell -ExecutionPolicy Bypass -File scripts\start-all.ps1
```

Or start each service manually in separate terminals:

```powershell
# Terminal 1 — AI Inference Service (:8000)
cd D:\REX_VoiceAgent\ai-service
..\venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000

# Terminal 2 — Backend Gateway (:8001)
cd D:\REX_VoiceAgent
.\venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8001

# Terminal 3 — Frontend UI (:5173)
cd D:\REX_VoiceAgent\frontend
npm run dev -- --port 5173
```

Open `http://localhost:5173` in Chrome or Edge for full Web Speech API support.

---

## Switching Adapters (Local Qwen, Google Colab, Kaggle, Ollama)

All inference backends are implemented behind adapters in [`backend/providers.py`](file:///d:/REX_VoiceAgent/backend/providers.py) (`LocalQwenAdapter`, `ColabAdapter`, `KaggleAdapter`, `OllamaAdapter`, `OpenAICompatAdapter`, `MockAdapter`). Once your adapter URLs/tokens are stored in root [`.env`](file:///d:/REX_VoiceAgent/.env), flip **only `AI_PROVIDER`** (or set `ACTIVE_AI_ADAPTER` in `backend/providers.py`):

- **Local Qwen (`AI_PROVIDER=local_qwen`)**: Uses `LOCAL_AI_URL` (`http://127.0.0.1:8000`) & `LOCAL_AI_MODEL` (`qwen2.5-1.5b-instruct-q4_k_m.gguf`). To swap GGUF files, download via `scripts\download-model.py --repo <hf-repo> --file <gguf-file>` and set `AI_MODEL` / `LOCAL_AI_MODEL`.
- **Google Colab (`AI_PROVIDER=colab`)**: Set `COLAB_API_URL`, `COLAB_MODEL`, `COLAB_API_TOKEN`, and `COLAB_API_FORMAT=chat` (or `openai`).
- **Kaggle Notebook (`AI_PROVIDER=kaggle`)**: Set `KAGGLE_API_URL`, `KAGGLE_MODEL`, `KAGGLE_API_TOKEN`, and `KAGGLE_API_FORMAT=chat` (FastAPI `/chat`) or `openai` (`/v1/chat/completions`).
- **Ollama (`AI_PROVIDER=ollama`)**: Set `OLLAMA_BASE_URL` and `OLLAMA_MODEL`.
- **OpenAI / vLLM / LM Studio / Groq (`AI_PROVIDER=openai_compat`)**: Set `OPENAI_BASE_URL`, `OPENAI_MODEL`, and `OPENAI_API_KEY`.
- **Instant offline UI testing (`AI_PROVIDER=mock`)**: Deterministic 4-language replies with zero model weights.

---

## Running Verification Tests

```powershell
# Backend & AI-service unit/integration suite
.\venv\Scripts\python.exe -m unittest discover -s backend\tests -v

# Frontend production build
cd frontend
npm run build
```
