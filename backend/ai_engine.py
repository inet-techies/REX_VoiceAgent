"""
ai_engine.py - AI Service Module for REX_VoiceAgent

This module handles:
1. Secure environment loading from the project root `.env` file.
2. Input validation and language normalization for:
   - English
   - Tamil (Tamil script)
   - Tanglish (Tamil written in English/Latin letters)
   - Hindi (Devanagari script)
3. Asynchronous HTTP inference with `httpx` against Google Colab-hosted
   Gemma 3 4B Instruct (`google/gemma-3-4b-it`) via `GEMMA_API_URL`.
4. Explicit offline mock mode (`REX_AI_MODE=mock`) for local development tests
   without ever silently falling back to mock when Gemma mode is active.
"""

from __future__ import annotations

import logging
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
from urllib.parse import urlparse

import httpx
from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# Environment Setup (Loads D:\REX_VoiceAgent\.env without overriding OS vars)
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_FILE_PATH = PROJECT_ROOT / ".env"
load_dotenv(dotenv_path=ENV_FILE_PATH, override=False)

logger = logging.getLogger("rex_voice_agent.ai_engine")

# ---------------------------------------------------------------------------
# Constants & Supported Languages
# ---------------------------------------------------------------------------

SUPPORTED_LANGUAGES: Tuple[str, ...] = ("english", "tamil", "tanglish", "hindi")
SUPPORTED_AI_MODES: Tuple[str, ...] = ("gemma", "mock")

DEFAULT_AI_MODE = "gemma"
DEFAULT_GEMMA_MODEL = "google/gemma-3-4b-it"
DEFAULT_TIMEOUT_SECONDS = 30.0

_PLACEHOLDER_URLS = {
    "",
    "your_gemma_api_url_here",
    "https://your-colab-tunnel-url.ngrok-free.app",
}

_PLACEHOLDER_TOKENS = {
    "",
    "your_gemma_api_token_here",
    "your_token_here",
}

# Maps common user-supplied language codes/aliases to canonical names.
LANGUAGE_ALIASES: Dict[str, str] = {
    "en": "english",
    "eng": "english",
    "english": "english",
    "ta": "tamil",
    "tam": "tamil",
    "tamil": "tamil",
    "tanglish": "tanglish",
    "ta-en": "tanglish",
    "ta_en": "tanglish",
    "tamil-english": "tanglish",
    "hi": "hindi",
    "hin": "hindi",
    "hindi": "hindi",
}

# Unicode block ranges for script detection.
_TAMIL_CHAR_PATTERN = re.compile(r"[\u0B80-\u0BFF]")
_HINDI_CHAR_PATTERN = re.compile(r"[\u0900-\u097F]")

# Tokenizes Latin words so we can inspect words independently of punctuation.
_LATIN_WORD_PATTERN = re.compile(r"[a-zA-Z]+")

# Unambiguous conversational Tanglish keywords (Tamil written in English letters).
# Pure English words (e.g., "order", "help", "cancel", "delivery") are excluded
# so ordinary English queries are not misclassified as Tanglish.
_TANGLISH_KEYWORDS = {
    "vanakkam",
    "vanakam",
    "nandri",
    "nanri",
    "mannikavum",
    "mannichidunga",
    "dhayavu",
    "enna",
    "epdi",
    "eppadi",
    "eppo",
    "eppothu",
    "epdiyo",
    "enga",
    "enge",
    "inga",
    "inge",
    "anga",
    "ange",
    "yaar",
    "yaaru",
    "yaaruku",
    "yaarukku",
    "ethu",
    "edhu",
    "ethuku",
    "ethukku",
    "edhuku",
    "edukku",
    "idhu",
    "ithu",
    "ithuku",
    "idhuku",
    "adhu",
    "athu",
    "athuku",
    "adhuku",
    "naan",
    "nee",
    "neenga",
    "namma",
    "naanga",
    "avanga",
    "ivanga",
    "enaku",
    "enakku",
    "ungaluku",
    "ungalukku",
    "ennoda",
    "enoda",
    "ungaloda",
    "unga",
    "illa",
    "illai",
    "aama",
    "ama",
    "sari",
    "seri",
    "sariya",
    "seriya",
    "romba",
    "konjam",
    "kooda",
    "kuda",
    "mattum",
    "matum",
    "ellaam",
    "ellam",
    "nalla",
    "paravailla",
    "paravala",
    "pothum",
    "podhum",
    "venum",
    "vendum",
    "vendaam",
    "vendam",
    "venuma",
    "iruku",
    "irukku",
    "iruka",
    "irukka",
    "irukinga",
    "irukkinga",
    "irukeenga",
    "irukunga",
    "irukkaanga",
    "irunthuchu",
    "irundhuchu",
    "varala",
    "varla",
    "varum",
    "varuma",
    "varave",
    "varuvanga",
    "vanthuchu",
    "vandhuchu",
    "vanthuruchu",
    "vandhuruchu",
    "vanthucha",
    "vandhucha",
    "pannu",
    "pannunga",
    "panunga",
    "pannungalen",
    "panniten",
    "pannitten",
    "pannala",
    "pannama",
    "pannen",
    "pannanum",
    "pannave",
    "panrom",
    "pannuvom",
    "pannuvanga",
    "panren",
    "panrathu",
    "pandrathu",
    "sollu",
    "sollunga",
    "solunga",
    "sollungalen",
    "sollala",
    "solren",
    "sonnanga",
    "sonnen",
    "kudunga",
    "kodunga",
    "kuduthuten",
    "kudupanga",
    "kodupanga",
    "thanga",
    "thaanga",
    "tharen",
    "tharuvinga",
    "paaru",
    "paarunga",
    "parunga",
    "paakalam",
    "pakalam",
    "paathen",
    "paathom",
    "paakuren",
    "pakuren",
    "pesu",
    "pesunga",
    "pesalam",
    "pesanuma",
    "pesanum",
    "mudiyum",
    "mudiyuma",
    "mudiyala",
    "mudiyaathu",
    "mudiyathu",
    "theriyum",
    "theriyuma",
    "theriyala",
    "theriyathu",
    "therinjukanum",
    "kedaikum",
    "kedaikuma",
    "kedaikala",
    "kidaikala",
    "kedachiducha",
    "kidaichiducha",
    "aachu",
    "aaguthu",
    "aagiduchu",
    "aayiduchu",
    "aagala",
    "aagalla",
    "pochu",
    "poyiduchu",
    "poiduchu",
    "anuppu",
    "anuppunga",
    "anupunga",
    "anuppinen",
    "anupichiten",
    "anupiyachu",
    "vaangi",
    "vangi",
    "vaanginen",
    "vanginen",
    "kekka",
    "keten",
    "ketten",
    "seekiram",
    "seekram",
    "thappu",
    "pirachinai",
    "prachanai",
    "kavalai",
    "sandhegam",
    "panam",
    "kaasu",
    "velai",
    "neram",
    "innum",
    "ippo",
    "ippove",
    "appo",
    "apram",
    "apparam",
    "appram",
    "kitta",
    "keezha",
    "veliya",
    "munnadi",
    "pinnadi",
    "mosam",
    "pathi",
    "pathina",
    "pannanga",
    "irukaanga",
    "tharuvanga",
    "tharuvaanga",
    "irukum",
    "irukkuma",
    "irukuma",
    "evlo",
    "evvalavu",
    "ethana",
    "ethanai",
    "yethana",
    "entha",
    "endha",
    "ennathu",
    "irukaa",
    "irukkunga",
    "solringa",
    "soldringa",
    "kudukuringa",
    "kudukkuringa",
    "pannalama",
    "panlam",
    "vaanga",
    "ponga",
    "nanba",
    "than",
    "thaan",
    "dhaan",
    "dhan",
    "aana",
    "aanal",
    "yen",
    "aen",
    "yaen",
    "namakku",
    "namba",
    "thevai",
    "teriyum",
    "teriyuma",
    "teriyala",
    "mukkiyam",
    "parkalam",
    "paarkalam",
    "tharinga",
    "tharuvingala",
}

# Proper nouns, brand names, and neutral domain/city tokens shared across
# English, Tamil, Tanglish, and Hindi speech (should not tilt dominance toward English).
_NEUTRAL_DOMAIN_TOKENS = {
    "i",
    "net",
    "inet",
    "rex",
    "ceo",
    "md",
    "vp",
    "ai",
    "ml",
    "ui",
    "ux",
    "iso",
    "hq",
    "corpzee",
    "inetcsc",
    "cctv",
    "sd",
    "wan",
    "iot",
    "api",
    "csc",
    "sbi",
    "npci",
    "uidai",
    "eci",
    "vms",
    "vts",
    "evm",
    "frs",
    "sdc",
    "pds",
    "pan",
    "aadhaar",
    "upi",
    "noc",
    "soc",
    "tiam",
    "umagine",
    "ignite",
    "chennai",
    "bangalore",
    "trichy",
    "kannur",
    "sultanpur",
    "chitrakoot",
    "arumbakkam",
    "tamil",
    "tamilnadu",
    "india",
    "kerala",
    "maharashtra",
    "gajapathy",
    "chakaravarthy",
    "prabakar",
    "natarajan",
    "haritha",
    "dinakaran",
    "jayakumar",
    "sankara",
    "narayanan",
    "biju",
    "preethy",
    "ok",
    "okay",
    "hi",
    "hello",
}

# Multi-word Tanglish cues for words like "en" or "panna", plus Tamil case suffixes.
_TANGLISH_PHRASE_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\ben\s+(?:order|parcel|package|refund|panam|kaasu|product|item|delivery|status)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:order|cancel|help|track|check|return|refund|delivery)\s+panna\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:late|delay|damage)\s+(?:aaguthu|aagala|aachu|aayiduchu|irukku|iruku)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bunga\s+(?:order|service|support|team|delivery|office|company)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?!(?:a|de|o)-la\b)[a-z]{3,}-(?:la|ku|oda|nu|kitta)\b",
        re.IGNORECASE,
    ),
)

# Maximum message length accepted by the AI engine to keep requests safe.
MAX_MESSAGE_LENGTH = 2000

# Compact voice-first system prompt aligned with Gemma 3 4B on Colab.
GEMMA_SYSTEM_PROMPT = """
You are REX_VoiceAgent, the multilingual AI voice assistant for I-NET Secure Labs Pvt. Ltd. (i-NET).

CRITICAL LANGUAGE RULE:
- Always reply STRICTLY in the exact Customer language instructed below (english, tamil, tanglish, or hindi).
- Never switch to another language or add bilingual English translations.
- Keep responses brief (1 to 3 short spoken-friendly sentences).

CONTENT RULES:
- Casual greetings/thanks (hi, hello, vanakkam, namaste): reply warmly in 1 short sentence in the Customer language without disclaimers.
- Company questions: use ONLY the provided Knowledge Base context; never invent facts, prices, or salaries. If missing, politely refer to info@inetcsc.com or 044 6644 0666 in the Customer language.
- General order/support inquiries: help politely in the Customer language and ask for an Order ID when needed without inventing live status.
""".strip()


def build_language_instruction(target_language: str, is_mixed: bool = False) -> str:
    """Return strict model instructions anchoring the output to target_language."""
    instructions = {
        "tamil": (
            "Respond STRICTLY in natural Tamil script (தமிழ்) ONLY. Translate company facts cleanly "
            "into Tamil; keep only proper names, emails, URLs, and phone numbers in Latin/digits."
        ),
        "tanglish": (
            "Respond STRICTLY in natural Tanglish ONLY (Tamil written using English/Latin letters, "
            "e.g., 'Vanakkam! I-NET office Chennai-la iruku...'). Do NOT use Tamil script and do NOT write plain formal English sentences."
        ),
        "hindi": (
            "Respond STRICTLY in natural Hindi Devanagari script (हिंदी) ONLY. Translate company facts cleanly "
            "into Hindi; keep only proper names, emails, URLs, and phone numbers in Latin/digits."
        ),
        "english": (
            "Respond STRICTLY in natural, clear English ONLY."
        ),
    }
    base = instructions.get(target_language, instructions["english"])
    if is_mixed:
        return f"{base} The customer used mixed-language speech; match their dominant language and style naturally."
    return base


# ---------------------------------------------------------------------------
# Custom Exceptions (Preserved for main.py exception handlers)
# ---------------------------------------------------------------------------

class AIEngineError(Exception):
    """Base exception for errors raised inside the AI engine module."""


class InvalidInputError(AIEngineError):
    """Raised when customer_message or language fails validation."""


class AIConfigurationError(AIEngineError):
    """Raised when required AI settings (such as GEMMA_API_URL) are invalid or missing."""


class AIRateLimitError(AIEngineError):
    """Raised when the upstream AI provider rate limit or quota is exceeded."""


class AITimeoutError(AIEngineError):
    """Raised when the upstream AI provider request times out."""


class AIServiceUnavailableError(AIEngineError):
    """Raised when the upstream AI service fails or cannot be reached."""


# ---------------------------------------------------------------------------
# Configuration Helpers (Never log or expose secret tokens/URLs)
# ---------------------------------------------------------------------------

def get_gemma_api_url() -> Optional[str]:
    """
    Return the configured Colab Gemma server URL from `GEMMA_API_URL`,
    or None if missing, placeholder, or invalid.
    """
    raw_url = os.getenv("GEMMA_API_URL", "").strip().rstrip("/")
    if not raw_url or raw_url.lower() in _PLACEHOLDER_URLS:
        return None

    parsed = urlparse(raw_url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return None

    return raw_url


def _get_gemma_api_token() -> Optional[str]:
    """Return optional bearer token for the Colab inference tunnel."""
    raw_token = os.getenv("GEMMA_API_TOKEN", "").strip()
    if not raw_token or raw_token.lower() in _PLACEHOLDER_TOKENS:
        return None
    return raw_token


def is_gemma_configured() -> bool:
    """Return True when a valid GEMMA_API_URL is configured."""
    return get_gemma_api_url() is not None


def get_ai_mode() -> str:
    """
    Return the active AI inference mode ('gemma' or 'mock').

    Defaults to 'gemma' as the primary provider. Rejects legacy 'gemini' mode
    explicitly so Gemini is never used silently as a fallback.
    """
    mode = os.getenv("REX_AI_MODE", DEFAULT_AI_MODE).strip().lower() or DEFAULT_AI_MODE
    if mode == "gemini":
        raise AIConfigurationError(
            "Gemini is disabled as the primary AI provider. Set REX_AI_MODE=gemma "
            "and GEMMA_API_URL in D:\\REX_VoiceAgent\\.env (or REX_AI_MODE=mock for offline testing)."
        )
    if mode not in SUPPORTED_AI_MODES:
        raise AIConfigurationError(
            f"Unsupported REX_AI_MODE '{mode}'. Valid options are: gemma, mock."
        )
    return mode


def get_gemma_model() -> str:
    """Return the configured Gemma model identifier."""
    return os.getenv("GEMMA_MODEL", DEFAULT_GEMMA_MODEL).strip() or DEFAULT_GEMMA_MODEL


def get_active_model_name() -> Optional[str]:
    """Return the active Gemma model name when in 'gemma' mode, else None."""
    try:
        if get_ai_mode() == "gemma":
            return get_gemma_model()
    except AIConfigurationError:
        return None
    return None


def get_gemma_timeout_seconds() -> float:
    """Return HTTP request timeout in seconds for Colab inference (clamped 5s–120s)."""
    raw_value = os.getenv("GEMMA_TIMEOUT_SECONDS", str(DEFAULT_TIMEOUT_SECONDS)).strip()
    try:
        seconds = float(raw_value)
    except ValueError:
        seconds = DEFAULT_TIMEOUT_SECONDS
    return max(5.0, min(seconds, 120.0))


def is_ai_configured() -> bool:
    """Return True when the active AI mode is ready to process requests."""
    try:
        mode = get_ai_mode()
    except AIConfigurationError:
        return False
    if mode == "mock":
        return True
    return is_gemma_configured()


# ---------------------------------------------------------------------------
# Validation & Language Detection Helpers
# ---------------------------------------------------------------------------

def validate_customer_message(customer_message: str) -> str:
    """
    Validate and sanitize the incoming customer message.

    Ensures the message is a non-empty string within MAX_MESSAGE_LENGTH.
    Returns the stripped message.
    """
    if not isinstance(customer_message, str):
        raise InvalidInputError("customer_message must be a string.")

    cleaned = customer_message.strip()
    if not cleaned:
        raise InvalidInputError("customer_message cannot be empty or whitespace only.")

    if len(cleaned) > MAX_MESSAGE_LENGTH:
        raise InvalidInputError(
            f"customer_message exceeds maximum allowed length of {MAX_MESSAGE_LENGTH} characters."
        )

    return cleaned


def normalize_language(language: Optional[str]) -> Optional[str]:
    """
    Normalize an optional user-provided language hint.

    Returns:
        - 'english', 'tamil', 'tanglish', or 'hindi' for valid hints.
        - None when language is omitted, blank, or set to 'auto'.

    Raises:
        InvalidInputError: If an unsupported language value is provided.
    """
    if language is None:
        return None

    if not isinstance(language, str):
        raise InvalidInputError("language must be a string when provided.")

    cleaned = language.strip().lower()
    if not cleaned or cleaned in {"auto", "auto-detect", "detect"}:
        return None

    normalized = LANGUAGE_ALIASES.get(cleaned)
    if normalized is None:
        supported = ", ".join(SUPPORTED_LANGUAGES)
        raise InvalidInputError(
            f"Unsupported language '{language}'. Supported languages are: {supported} (or 'auto')."
        )

    return normalized


_TAMIL_WORD_PATTERN = re.compile(r"[\u0B80-\u0BFF]+")
_HINDI_WORD_PATTERN = re.compile(r"[\u0900-\u097F]+")


def analyze_language(message: str) -> Tuple[str, bool]:
    """
    Analyze a message to determine (dominant_language, is_mixed) across
    Tamil, Hindi, Tanglish, and English without relying on browser UI locale.
    """
    tamil_words = _TAMIL_WORD_PATTERN.findall(message)
    hindi_words = _HINDI_WORD_PATTERN.findall(message)
    latin_words = [word.lower() for word in _LATIN_WORD_PATTERN.findall(message)]

    tanglish_word_hits = sum(1 for w in latin_words if w in _TANGLISH_KEYWORDS)
    tanglish_phrase_hits = sum(
        1 for pattern in _TANGLISH_PHRASE_PATTERNS if pattern.search(message)
    )
    tanglish_hits = tanglish_word_hits + tanglish_phrase_hits

    english_prose_hits = sum(
        1
        for w in latin_words
        if len(w) > 1
        and w not in _TANGLISH_KEYWORDS
        and w not in _NEUTRAL_DOMAIN_TOKENS
    )

    ta_count = len(tamil_words)
    hi_count = len(hindi_words)
    active_scripts = int(ta_count > 0) + int(hi_count > 0) + int(
        (tanglish_hits + english_prose_hits) > 0
    )

    if ta_count > 0 or hi_count > 0:
        if ta_count >= hi_count and ta_count > 0:
            # Pure English sentence with a minor trailing/single Tamil word -> English dominates
            if (ta_count == 1 and english_prose_hits >= 4) or (
                english_prose_hits >= ta_count * 4 and english_prose_hits >= 6
            ):
                return "english", True
            is_mixed = english_prose_hits > 0 or hi_count > 0 or tanglish_hits > 0
            return "tamil", is_mixed

        # Hindi dominates over Tamil
        if (hi_count == 1 and english_prose_hits >= 4) or (
            english_prose_hits >= hi_count * 4 and english_prose_hits >= 6
        ):
            return "english", True
        is_mixed = english_prose_hits > 0 or ta_count > 0 or tanglish_hits > 0
        return "hindi", is_mixed

    if tanglish_hits >= 2 or (tanglish_hits == 1 and english_prose_hits <= 5):
        return "tanglish", english_prose_hits >= 2

    is_mixed = tanglish_hits > 0 and english_prose_hits > 0
    return "english", is_mixed


def detect_language(message: str) -> str:
    """
    Detect dominant customer language ('tamil', 'hindi', 'tanglish', or 'english')
    from the actual transcribed message.
    """
    detected, _ = analyze_language(message)
    return detected


def detect_response_language(response_text: str, fallback_language: str) -> str:
    """
    Determine the actual language present in an AI reply so UI badges and TTS
    always reflect the real output language rather than assuming compliance.
    """
    cleaned = (response_text or "").strip()
    if not cleaned:
        return fallback_language

    tamil_words = _TAMIL_WORD_PATTERN.findall(cleaned)
    hindi_words = _HINDI_WORD_PATTERN.findall(cleaned)
    latin_words = [w.lower() for w in _LATIN_WORD_PATTERN.findall(cleaned)]
    english_prose_hits = sum(
        1
        for w in latin_words
        if len(w) > 1
        and w not in _TANGLISH_KEYWORDS
        and w not in _NEUTRAL_DOMAIN_TOKENS
    )
    tanglish_hits = sum(1 for w in latin_words if w in _TANGLISH_KEYWORDS) + sum(
        1 for pattern in _TANGLISH_PHRASE_PATTERNS if pattern.search(cleaned)
    )

    if len(tamil_words) > len(hindi_words) and len(tamil_words) >= 1:
        if len(tamil_words) == 1 and english_prose_hits >= 4:
            return "english"
        return "tamil"

    if len(hindi_words) > 0:
        if len(hindi_words) == 1 and english_prose_hits >= 4:
            return "english"
        return "hindi"

    if tanglish_hits >= 1:
        if tanglish_hits == 1 and english_prose_hits >= 8:
            return "english"
        return "tanglish"

    if english_prose_hits >= 2:
        return "english"

    return fallback_language if fallback_language in SUPPORTED_LANGUAGES else "english"


# ---------------------------------------------------------------------------
# Asynchronous Colab Gemma HTTP Inference (httpx)
# ---------------------------------------------------------------------------

def _build_colab_endpoint(base_or_chat_url: str, endpoint: str) -> str:
    """
    Build the target Colab URL cleanly whether GEMMA_API_URL is given as
    a base tunnel URL (`https://xxx.ngrok-free.app`) or full `/chat` URL.
    """
    cleaned = base_or_chat_url.rstrip("/")
    suffix = f"/{endpoint.lstrip('/')}"
    if cleaned.endswith("/chat"):
        if suffix == "/chat":
            return cleaned
        return f"{cleaned[:-5]}{suffix}"
    return f"{cleaned}{suffix}"


def _build_colab_headers() -> Dict[str, str]:
    """Construct HTTP headers for Colab tunnel requests without exposing secrets in logs."""
    headers: Dict[str, str] = {
        "Content-Type": "application/json",
        "ngrok-skip-browser-warning": "true",
    }
    token = _get_gemma_api_token()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def _create_async_http_client(timeout_seconds: float) -> httpx.AsyncClient:
    """Create an async httpx client (isolated helper for testability)."""
    return httpx.AsyncClient(timeout=httpx.Timeout(timeout_seconds))


def _parse_colab_response(data: Any, expected_language: str) -> Tuple[str, str]:
    """
    Validate and extract (detected_language, ai_response) from Colab JSON.
    """
    if not isinstance(data, dict):
        raise AIServiceUnavailableError(
            "Colab Gemma server returned an invalid response structure."
        )

    if data.get("success") is False:
        reason = data.get("detail") or data.get("error") or "Colab Gemma inference failed."
        raise AIServiceUnavailableError(str(reason))

    raw_reply = (
        data.get("ai_response")
        or data.get("response")
        or data.get("reply")
        or ""
    )
    ai_reply = str(raw_reply).strip() if isinstance(raw_reply, str) else ""
    if not ai_reply:
        raise AIServiceUnavailableError(
            "Colab Gemma server returned an empty AI response."
        )

    raw_lang = data.get("detected_language")
    fallback_lang = expected_language
    if isinstance(raw_lang, str) and raw_lang.strip():
        try:
            normalized = normalize_language(raw_lang)
            if normalized in SUPPORTED_LANGUAGES:
                fallback_lang = normalized
        except InvalidInputError:
            fallback_lang = expected_language

    final_language = detect_response_language(ai_reply, fallback_lang)
    return final_language, ai_reply


def _raise_for_colab_status(status_code: int) -> None:
    """Map HTTP error codes from Colab/tunnel to clean user-facing exceptions."""
    logger.error("Colab Gemma API returned HTTP status_code=%d", status_code)

    if status_code == 429:
        raise AIRateLimitError(
            "Colab Gemma server rate limit reached. Please wait a moment and try again."
        )
    if status_code in {401, 403}:
        raise AIServiceUnavailableError(
            "Authentication failed when contacting the Colab Gemma server. Check GEMMA_API_TOKEN."
        )
    if status_code == 404:
        raise AIServiceUnavailableError(
            "Colab Gemma /chat endpoint was not found. Verify GEMMA_API_URL in .env."
        )
    if status_code in {408, 504}:
        raise AITimeoutError(
            "Colab Gemma inference timed out. Please try again."
        )
    if status_code in {502, 503}:
        raise AIServiceUnavailableError(
            "Colab Gemma server or tunnel is temporarily unavailable. Ensure the Colab notebook is running."
        )
    if status_code in {400, 422}:
        raise AIServiceUnavailableError(
            "Colab Gemma server rejected the request payload format."
        )

    raise AIServiceUnavailableError(
        "Colab Gemma service returned an unexpected server error."
    )


# Note: Knowledge base loading and TF-IDF/keyword retrieval now live on the
# Google Colab Gemma server (see colab_server.py) to eliminate per-request
# Windows disk I/O and shrink payloads sent over the Colab tunnel.


async def check_gemma_health(timeout_seconds: float = 2.5) -> Optional[bool]:
    """
    Lightweight non-raising probe for GET /health on the Colab Gemma tunnel.

    Returns:
        - True if Colab /health responded 2xx
        - False if GEMMA_API_URL is configured but unreachable/unhealthy
        - None if GEMMA_API_URL is not configured
    """
    base_url = get_gemma_api_url()
    if not base_url:
        return None

    health_url = _build_colab_endpoint(base_url, "/health")
    headers = _build_colab_headers()

    try:
        async with _create_async_http_client(timeout_seconds) as client:
            response = await client.get(health_url, headers=headers)
        return 200 <= response.status_code < 300
    except httpx.HTTPError:
        return False


async def generate_gemma_response(
    cleaned_message: str,
    target_language: str,
    conversation_history: Optional[Sequence[Dict[str, str]]] = None,
    is_mixed: bool = False,
) -> Tuple[str, str]:
    """
    Send the customer message asynchronously to the Colab-hosted Gemma 3 4B
    `/chat` endpoint and return (detected_language, ai_response).
    """
    base_url = get_gemma_api_url()
    if not base_url:
        raise AIConfigurationError(
            "GEMMA_API_URL is not configured. Set your Google Colab tunnel URL in "
            "D:\\REX_VoiceAgent\\.env and restart the server."
        )

    chat_url = _build_colab_endpoint(base_url, "/chat")
    timeout_seconds = get_gemma_timeout_seconds()
    headers = _build_colab_headers()

    # Keep conversation_history parameter in signature for compatibility;
    # the Colab /chat contract accepts only `message` and `max_new_tokens`.
    # Knowledge base loading and retrieval now execute in RAM on the Colab server.
    _ = conversation_history
    _, detected_mixed = analyze_language(cleaned_message)
    language_instruction = build_language_instruction(
        target_language,
        is_mixed=is_mixed or detected_mixed,
    )
    payload: Dict[str, Any] = {
        "message": (
            f"{GEMMA_SYSTEM_PROMPT}\n\n"
            f"Customer language: {target_language}\n"
            f"Language instruction: {language_instruction}\n"
            f"Customer message: {cleaned_message}"
        ),
        "max_new_tokens": 150,
    }

    parsed_host = urlparse(chat_url).netloc
    logger.info(
        "Sending /chat request to Colab Gemma host=%s (language=%s, timeout=%.1fs)",
        parsed_host,
        target_language,
        timeout_seconds,
    )

    round_trip_start = time.perf_counter()
    try:
        async with _create_async_http_client(timeout_seconds) as client:
            response = await client.post(chat_url, json=payload, headers=headers)
    except httpx.TimeoutException as exc:
        logger.warning("Colab Gemma request timed out after %.1fs (host=%s)", timeout_seconds, parsed_host)
        raise AITimeoutError(
            "Gemma AI took too long to respond from Google Colab. Please try again."
        ) from exc
    except httpx.HTTPError as exc:
        logger.error(
            "Network error contacting Colab Gemma (%s, host=%s)",
            type(exc).__name__,
            parsed_host,
        )
        raise AIServiceUnavailableError(
            "Unable to connect to the Colab Gemma server. Check that your Colab runtime and tunnel are active."
        ) from exc

    if response.status_code >= 400:
        _raise_for_colab_status(response.status_code)

    try:
        data = response.json()
    except ValueError as exc:
        logger.error("Non-JSON response received from Colab Gemma (status=%d)", response.status_code)
        raise AIServiceUnavailableError(
            "Colab Gemma returned non-JSON content (the tunnel may have disconnected or shown an HTML page)."
        ) from exc

    round_trip_elapsed = time.perf_counter() - round_trip_start
    colab_server_time = data.get("response_time") if isinstance(data, dict) else None
    logger.info(
        "Colab Gemma /chat completed | host=%s | language=%s | round_trip=%.3fs | colab_response_time=%s",
        parsed_host,
        target_language,
        round_trip_elapsed,
        colab_server_time,
    )

    return _parse_colab_response(data=data, expected_language=target_language)


# ---------------------------------------------------------------------------
# Offline Mock Intent Detection & Multilingual Replies (Explicit `REX_AI_MODE=mock` only)
# ---------------------------------------------------------------------------

def _contains_term(text: str, terms: Tuple[str, ...]) -> bool:
    """
    Match ASCII/Latin terms on whole word boundaries and non-ASCII (Tamil/Hindi)
    terms as substrings so short words like 'hi' never match 'this' or 'shipping'.
    """
    for term in terms:
        if term.isascii():
            if re.search(rf"\b{re.escape(term)}\b", text):
                return True
        elif term in text:
            return True
    return False


def _classify_intent(message: str) -> str:
    """
    Identify a high-level customer support intent from keywords for explicit mock mode.
    """
    lowered = message.lower()

    transfer_terms = (
        "agent",
        "human",
        "representative",
        "manager",
        "person",
        "transfer",
        "someone",
        "pesunga",
        "pesanum",
        "pesanuma",
        "மனித",
        "ஏஜென்ட்",
        "பேசணும்",
        "பேச வேண்டும்",
        "एजेंट",
        "इंसान",
        "बात करनी",
    )
    if _contains_term(lowered, transfer_terms):
        return "human_transfer"

    refund_terms = (
        "cancel",
        "refund",
        "return",
        "money back",
        "panam",
        "kaasu",
        "ரத்து",
        "பணம்",
        "திருப்பி",
        "रद्द",
        "रिफंड",
        "पैसे",
        "वापस",
    )
    if _contains_term(lowered, refund_terms):
        return "refund_or_cancel"

    order_terms = (
        "order",
        "track",
        "tracking",
        "delivery",
        "deliver",
        "shipping",
        "package",
        "parcel",
        "status",
        "varala",
        "varla",
        "eppo varum",
        "aagala",
        "late",
        "ஆர்டர்",
        "டெலிவரி",
        "எப்போது வரும்",
        "வரவில்லை",
        "ऑर्डर",
        "डिलीवर",
        "डिलीवरी",
        "कब आएगा",
    )
    if _contains_term(lowered, order_terms):
        return "order_tracking"

    thanks_terms = (
        "thank",
        "thanks",
        "thank you",
        "bye",
        "goodbye",
        "nandri",
        "nanri",
        "நன்றி",
        "போயிட்டு",
        "धन्यवाद",
        "शुक्रिया",
    )
    if _contains_term(lowered, thanks_terms):
        return "thanks"

    greeting_terms = (
        "hello",
        "hi",
        "hey",
        "good morning",
        "good afternoon",
        "good evening",
        "vanakkam",
        "vanakam",
        "epdi irukinga",
        "eppadi irukkinga",
        "வணக்கம்",
        "नमस्ते",
        "नमस्कार",
    )
    if _contains_term(lowered, greeting_terms):
        return "greeting"

    return "general_support"


_MOCK_RESPONSES: Dict[str, Dict[str, str]] = {
    "greeting": {
        "english": (
            "Hello! Welcome to REX Customer Support. How can I assist you today "
            "with your order or service inquiry?"
        ),
        "tamil": (
            "வணக்கம்! REX வாடிக்கையாளர் சேவை மையத்திற்கு வரவேற்கிறோம். "
            "உங்கள் ஆர்டர் அல்லது சேவை தொடர்பாக இன்று நான் உங்களுக்கு எவ்வாறு உதவ முடியும்?"
        ),
        "tanglish": (
            "Vanakkam! REX Customer Support-ku varaverkirom. "
            "Unga order allathu service pathi innaiku naan ungalukku epdi help panna mudiyum?"
        ),
        "hindi": (
            "नमस्ते! REX ग्राहक सहायता केंद्र में आपका स्वागत है। "
            "आज मैं आपके ऑर्डर या सेवा से जुड़ी किस मदद में आपका सहयोग कर सकता हूँ?"
        ),
    },
    "order_tracking": {
        "english": (
            "I would be happy to help track your order. Please share your Order ID, "
            "and I will guide you on the next steps."
        ),
        "tamil": (
            "உங்கள் ஆர்டரை கண்காணிக்க நான் மகிழ்ச்சியுடன் உதவுகிறேன். "
            "தயவுசெய்து உங்கள் ஆர்டர் எண்ணை (Order ID) பகிரவும்."
        ),
        "tanglish": (
            "Kandippa unga order track panna help panren. "
            "Dayavu seidhu unga Order ID sollunga."
        ),
        "hindi": (
            "मैं आपके ऑर्डर को ट्रैक करने में खुशी से मदद करूँगा। "
            "कृपया अपना Order ID साझा करें ताकि मैं आगे की जानकारी के लिए सहायता कर सकूँ।"
        ),
    },
    "refund_or_cancel": {
        "english": (
            "I understand you need help with an order cancellation or refund. "
            "Please share your Order ID and reason so I can guide you through the next steps."
        ),
        "tamil": (
            "ஆர்டர் ரத்து அல்லது பணத்தைத் திரும்பப் பெறுவது தொடர்பாக உங்களுக்கு உதவி தேவை என்பதைப் புரிந்துகொண்டேன். "
            "அடுத்தகட்ட நடவடிக்கைகளுக்கு உங்கள் ஆர்டர் எண்ணையும் காரணத்தையும் பகிரவும்."
        ),
        "tanglish": (
            "Unga order cancel allathu refund pathi help venum-nu purinjikitten. "
            "Next steps process panna unga Order ID matrum reason sollunga."
        ),
        "hindi": (
            "मैं समझ गया कि आपको ऑर्डर रद्द करने या रिफंड के लिए मदद चाहिए। "
            "कृपया अपना Order ID और कारण साझा करें ताकि मैं अगले चरणों में आपकी सहायता कर सकूँ।"
        ),
    },
    "human_transfer": {
        "english": (
            "Certainly! I can connect you to a human customer support specialist. "
            "Please hold briefly while I prepare your transfer summary."
        ),
        "tamil": (
            "நிச்சயமாக! நான் உங்களை ஒரு மனித வாடிக்கையாளர் சேவை பிரதிநிதியுடன் இணைக்கிறேன். "
            "தயவுசெய்து சிறிது காத்திருக்கவும்."
        ),
        "tanglish": (
            "Kandippa! Naan ungala oru human support agent kooda connect panren. "
            "Konjam wait pannunga."
        ),
        "hindi": (
            "बिल्कुल! मैं आपको हमारे ग्राहक सहायता विशेषज्ञ से जोड़ रहा हूँ। "
            "कृपया थोड़ा प्रतीक्षा करें।"
        ),
    },
    "thanks": {
        "english": (
            "You are very welcome! Thank you for contacting REX Customer Support. "
            "Please reach out anytime if you need more help."
        ),
        "tamil": (
            "மிக்க நன்றி! REX வாடிக்கையாளர் சேவையைத் தொடர்பு கொண்டதற்கு நன்றி. "
            "மேலும் உதவி தேவைப்பட்டால் எப்போது வேண்டுமானாலும் தொடர்பு கொள்ளுங்கள்."
        ),
        "tanglish": (
            "Romba nandri! REX Customer Support-ai contact pannadhukku nandri. "
            "Vera edhavathu help venumna eppo venumnalum kelunga!"
        ),
        "hindi": (
            "आपका बहुत स्वागत है! REX ग्राहक सहायता से संपर्क करने के लिए धन्यवाद। "
            "यदि आपको आगे किसी मदद की आवश्यकता हो तो कभी भी संपर्क करें।"
        ),
    },
    "general_support": {
        "english": (
            "Thank you for reaching out to REX Customer Support. I received your message "
            "and can help with order tracking, refunds, complaints, or connecting you to an agent."
        ),
        "tamil": (
            "REX வாடிக்கையாளர் சேவையைத் தொடர்பு கொண்டதற்கு நன்றி. உங்கள் செய்தியைப் பெற்றுள்ளேன். "
            "ஆர்டர் கண்காணிப்பு, பணம் திரும்பப் பெறுதல், புகார்கள் அல்லது மனித பிரதிநிதியுடன் இணைக்க நான் உதவ முடியும்."
        ),
        "tanglish": (
            "REX Customer Support-ku message anuppinadhukku nandri. Unga message kedachiduchu. "
            "Order tracking, refund, complaints, allathu human agent transfer-ku naan ungalukku help panren."
        ),
        "hindi": (
            "REX ग्राहक सहायता से संपर्क करने के लिए धन्यवाद। आपका संदेश मिल गया है—मैं ऑर्डर ट्रैकिंग, "
            "रिफंड, शिकायतों या मानव एजेंट से जोड़ने में आपकी मदद कर सकता हूँ।"
        ),
    },
}


def generate_mock_response(customer_message: str, target_language: str) -> str:
    """
    Generate an offline mock AI response in English, Tamil, Tanglish, or Hindi.
    Only used when REX_AI_MODE is explicitly set to 'mock'.
    """
    intent = _classify_intent(customer_message)
    responses_for_intent = _MOCK_RESPONSES.get(intent, _MOCK_RESPONSES["general_support"])
    return responses_for_intent.get(target_language, responses_for_intent["english"])


# ---------------------------------------------------------------------------
# Main Public Async Entry Point
# ---------------------------------------------------------------------------

async def generate_ai_response(
    customer_message: str,
    language: Optional[str] = None,
    conversation_history: Optional[Sequence[Dict[str, str]]] = None,
) -> Dict[str, object]:
    """
    Main entry point used by the FastAPI /chat endpoint.

    Steps:
    1. Validate and sanitize customer_message.
    2. Normalize optional language hint, or auto-detect across English/Tamil/Tanglish/Hindi.
    3. Route to Colab Gemma 3 4B ('gemma') or explicit offline mock ('mock').
    4. Return a structured dictionary with success, detected_language, and ai_response.
    """
    cleaned_message = validate_customer_message(customer_message)
    normalized_language = normalize_language(language)
    detected_language, is_mixed = analyze_language(cleaned_message)
    target_language = normalized_language or detected_language

    ai_mode = get_ai_mode()
    if ai_mode == "gemma":
        final_language, ai_reply = await generate_gemma_response(
            cleaned_message=cleaned_message,
            target_language=target_language,
            conversation_history=conversation_history,
            is_mixed=is_mixed,
        )
    else:
        final_language = target_language
        ai_reply = generate_mock_response(cleaned_message, final_language)

    return {
        "success": True,
        "detected_language": final_language,
        "ai_response": ai_reply,
    }
