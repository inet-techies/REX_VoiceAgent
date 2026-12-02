# REX_VoiceAgent

**REX_VoiceAgent** is an AI-powered multilingual customer support voice-agent platform prototype designed to understand and respond to customers in **English**, **Tamil**, and **Tanglish** (Tamil written using English letters).

The FastAPI backend integrates with **Google Gemini** (`google-genai`) via cloud inference, while preserving an offline `mock` mode for local testing without API calls.

---

## Project Folder Structure

```text
REX_VoiceAgent/
├── backend/
│   ├── main.py             # FastAPI app, REST endpoints, validation & error handlers
│   ├── ai_engine.py        # Gemini cloud AI integration, language detection & mock fallback
│   └── requirements.txt    # Python backend dependencies
├── database/               # Reserved for SQLite schema & database files (next milestone)
├── frontend/               # Reserved for React UI (next milestone)
├── .env                    # Local secret configuration (ignored by Git)
├── .env.example            # Safe template showing required environment variables
├── .gitignore              # Prevents committing .env, venv, and cache files
└── README.md               # Windows setup, Gemini configuration & Swagger testing guide
```

---

## Prerequisites (Windows)

- **Windows 10 or Windows 11**
- **Python 3.10 or higher** (tested on Python 3.12.10)
- A free **Google AI Studio Gemini API Key**

---

## Step 1: Get Your Free Google Gemini API Key

1. Open **[https://aistudio.google.com/apikey](https://aistudio.google.com/apikey)** and sign in with your Google account.
2. Click **Create API key**.
3. Select or create a Google Cloud project if prompted (no credit card is required for the free tier).
4. Copy the generated API key.

> **Free-tier notes:**
> - Free tier requires no billing card, but Google enforces Requests Per Minute (RPM), Tokens Per Minute (TPM), and Requests Per Day (RPD) limits.
> - On the free tier, prompts/responses may be used by Google to improve products—never paste real customer PII/secrets while on the free tier.
> - If you hit rate limits (`HTTP 429`), wait briefly before retrying or check your project's quotas in Google AI Studio.

---

## Step 2: Configure `.env` Securely

1. Open `D:\REX_VoiceAgent\.env` in VS Code.
2. Replace `your_gemini_api_key_here` with your real API key:

```env
REX_AI_MODE=gemini
GEMINI_API_KEY=PASTE_YOUR_REAL_KEY_HERE
GEMINI_MODEL=gemini-3.8-flash
GEMINI_TIMEOUT_SECONDS=20
```

> **Security rules:**
> - Never commit `.env` to Git (`.gitignore` already ignores it).
> - Never put your API key directly inside `.py` or frontend `.js`/`.tsx` files.
> - To switch back to offline mock mode anytime, set `REX_AI_MODE=mock`.

---

## Step 3: Run the Backend on Windows (PowerShell)

Open **PowerShell** in `D:\REX_VoiceAgent`:

```powershell
cd D:\REX_VoiceAgent
.\venv\Scripts\Activate.ps1
pip install -r backend\requirements.txt
uvicorn backend.main:app --reload --port 8001
```

*(If you ever create a fresh environment from scratch, run `python -m venv venv` before activating.)*

---

## Step 4: Test Endpoints with Swagger UI (`/docs`)

Open **[http://127.0.0.1:8001/docs](http://127.0.0.1:8001/docs)** in your browser:

### 1. Check `GET /health`
Verify `ai_mode` is `"gemini"` and `ai_configured` is `true`:

```json
{
  "status": "healthy",
  "service": "REX_VoiceAgent Backend",
  "version": "0.2.0",
  "ai_mode": "gemini",
  "ai_model": "gemini-3.8-flash",
  "ai_configured": true,
  "supported_languages": [
    "english",
    "tamil",
    "tanglish"
  ]
}
```

### 2. Test `POST /chat` (All 3 Languages)

- **English (auto-detect):**
  ```json
  {
    "customer_message": "Where is my order? It has not been delivered yet."
  }
  ```

- **Tamil (auto-detect):**
  ```json
  {
    "customer_message": "என்னுடைய ஆர்டர் இன்னும் டெலிவரி ஆகவில்லை. என்ன செய்வது?"
  }
  ```

- **Tanglish (auto-detect or explicit):**
  ```json
  {
    "customer_message": "En order innum delivery aagala. Enna panrathu?",
    "language": "tanglish"
  }
  ```

Each request returns:
```json
{
  "ai_response": "...",
  "detected_language": "tanglish",
  "success": true
}
```
