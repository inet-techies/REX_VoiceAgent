# REX_VoiceAgent — Ubuntu UAT Deployment Guide

**Target Server:** `UAT-server` (Ubuntu 22.04.5 LTS, `192.168.50.52`)  
**Compose Project:** `rex-voice-uat`  
**Access URL:** `http://192.168.50.52:3104`

---

## 1. Isolation & Port Allocation (Zero Conflicts)

To avoid conflicting with existing UAT containers (`inet-uat` `:3101`, `rag-ai` `:3102`/`:8002`, `inet-mygpt-uat` `:3103`/`:8000`, `rec-uat` `:8085`, `dozzle` `:8888`), **REX_VoiceAgent** runs in its own isolated Compose project (`rex-voice-uat`) and bridge network (`rex-voice-uat-network`), publishing **only port `3104`**:

| Container | Role | Host Port | Internal Port |
| --- | --- | --- | --- |
| `rex-voice-uat-frontend-1` | Nginx + React static build + `/api/` reverse proxy | **`3104`** | `80` |
| `rex-voice-uat-backend-1` | FastAPI gateway (RAG, language guard, `edge-tts`) | *Internal only* | `8001` |
| `rex-voice-uat-ai-service-1` | `llama-cpp-python` GGUF inference server | *Internal only* | `8000` |

> **Why `8000` and `8001` are not published:** `inet-mygpt-uat-backend-1` already uses host port `8000`. Keeping `ai-service` and `backend` internal on `rex-voice-uat-network` prevents port collisions and eliminates browser CORS issues because Nginx routes `/api/*` directly to `http://backend:8001/`.

---

## 2. Server Folder Layout

Place the repository under `/home/uat/rex-voice/` to match the existing `/home/uat/<app>/` convention:

```text
/home/uat/rex-voice/
├── ai-service/
│   ├── main.py
│   ├── requirements.txt
│   └── models/
│       └── qwen2.5-1.5b-instruct-q4_k_m.gguf   # Mounted read-only into container
├── backend/
│   └── ...                                     # knowledge_base/ mounted read-only
├── frontend/
│   └── ...
├── docker/
│   ├── ai-service/Dockerfile
│   ├── backend/Dockerfile
│   └── frontend/
│       ├── Dockerfile
│       └── nginx.conf
├── docker-compose.yml
├── .dockerignore
├── .env.uat.example
└── .env                                        # Active UAT config (not committed to Git)
```

---

## 3. Initial Deployment Steps (Ubuntu Terminal)

### Step 1 — Check port `3104` is free

```bash
ss -tulpn | grep 3104 || echo "Port 3104 is free"
```

### Step 2 — Upload or clone the project to `/home/uat/rex-voice`

```bash
mkdir -p /home/uat/rex-voice
cd /home/uat/rex-voice
# Copy files via WinSCP or git clone <repo-url> .
```

Ensure at least one `.gguf` model file (matching `AI_MODEL` in `.env`, e.g. `qwen2.5-1.5b-instruct-q4_k_m.gguf`) is present in `/home/uat/rex-voice/ai-service/models/`.

### Step 3 — Create `.env` from `.env.uat.example`

```bash
cd /home/uat/rex-voice
cp .env.uat.example .env
nano .env   # Adjust AI_MODEL, AI_N_THREADS, or AI_PROVIDER if needed
```

### Step 4 — Build and start all three services

```bash
cd /home/uat/rex-voice
docker compose up -d --build
```

### Step 5 — Verify containers and health

```bash
docker ps --filter "name=rex-voice-uat"
curl -s http://192.168.50.52:3104/api/health
```

Expected:
- All 3 containers (`rex-voice-uat-frontend-1`, `rex-voice-uat-backend-1`, `rex-voice-uat-ai-service-1`) show `Up` / `healthy`.
- `/api/health` returns JSON with `"status": "ok"`, `"kb_loaded": true`, and `"ai_service_reachable": true`.
- UI is accessible at **`http://192.168.50.52:3104`**.
- Logs for all 3 containers appear automatically in **Dozzle** at `http://192.168.50.52:8888`.

---

## 4. Common Operations & Updates

- **View logs:**
  ```bash
  cd /home/uat/rex-voice
  docker compose logs -f --tail=100
  ```
- **Update Knowledge Base only** (after editing `backend/knowledge_base/inet_knowledge.md`):
  ```bash
  cd /home/uat/rex-voice
  docker compose restart backend
  ```
- **Update code** (after `git pull` or WinSCP upload):
  ```bash
  cd /home/uat/rex-voice
  docker compose up -d --build
  ```
- **Stop only this app** (does not affect other UAT apps):
  ```bash
  cd /home/uat/rex-voice
  docker compose down
  ```

---

## 5. Browser Microphone (Web Speech API) Note on LAN HTTP

- Text chat and **Edge neural TTS audio playback** (`/api/tts`) work over `http://192.168.50.52:3104`.
- Chrome/Edge block **microphone Speech-to-Text (`SpeechRecognition`)** on plain `http://` LAN IPs (only `https://` or `localhost` are treated as secure origins).
- For UAT microphone testing over LAN HTTP, either:
  1. Put HTTPS in front of `192.168.50.52:3104` (recommended for production), **or**
  2. In Chrome/Edge on the test PC, open `chrome://flags/#unsafely-treat-insecure-origin-as-secure`, add `http://192.168.50.52:3104`, and relaunch the browser.

