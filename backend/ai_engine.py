"""
ai_engine.py - Core Multilingual Voice Orchestration for REX_VoiceAgent

Coordinates:
1. Root .env loading and request validation.
2. Dominant language detection across English, Tamil, Tanglish, and Hindi.
3. In-RAM knowledge base retrieval (via backend/knowledge_base.py).
4. Universal single-switch AI provider dispatch (via backend/providers.py).
5. Response language verification so UI badges and TTS always match reality.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
import re
import time
from typing import Dict, List, Optional, Sequence, Tuple

from dotenv import load_dotenv

try:
    from backend.knowledge_base import is_casual_greeting, kb_retriever
    from backend.providers import (
        ProviderConfigError,
        ProviderError,
        ProviderRateLimitError,
        ProviderSettings,
        ProviderTimeoutError,
        ProviderUnavailableError,
        call_chat_provider,
        check_provider_health,
        get_provider_settings,
        is_provider_configured,
    )
except ImportError:
    from knowledge_base import is_casual_greeting, kb_retriever
    from providers import (
        ProviderConfigError,
        ProviderError,
        ProviderRateLimitError,
        ProviderSettings,
        ProviderTimeoutError,
        ProviderUnavailableError,
        call_chat_provider,
        check_provider_health,
        get_provider_settings,
        is_provider_configured,
    )

ROOT_DIR = Path(__file__).resolve().parent.parent
ENV_FILE_PATH = ROOT_DIR / ".env"
load_dotenv(dotenv_path=ENV_FILE_PATH, override=False)

logger = logging.getLogger("rex_voice_agent.ai_engine")

SUPPORTED_LANGUAGES: Tuple[str, ...] = ("english", "tamil", "tanglish", "hindi")
MAX_MESSAGE_LENGTH = 2000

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

_TAMIL_WORD_PATTERN = re.compile(r"[\u0B80-\u0BFF]+")
_HINDI_WORD_PATTERN = re.compile(r"[\u0900-\u097F]+")
_LATIN_WORD_PATTERN = re.compile(r"[a-zA-Z]+")

_TANGLISH_KEYWORDS = {
    "vanakkam", "vanakam", "nandri", "nanri", "mannikavum", "mannichidunga",
    "dhayavu", "enna", "epdi", "eppadi", "eppo", "eppothu", "epdiyo",
    "enga", "engae", "inga", "inge", "anga", "ange", "yaar", "yaaru",
    "yaaruku", "yaarukku", "ethu", "edhu", "ethuku", "ethukku", "edhuku",
    "edukku", "idhu", "ithu", "ithuku", "idhuku", "adhu", "athu", "athuku",
    "adhuku", "naan", "nee", "neenga", "namma", "naanga", "avanga", "ivanga",
    "enaku", "enakku", "ungaluku", "ungalukku", "ennoda", "enoda", "ungaloda",
    "unga", "illa", "illai", "aama", "ama", "sari", "seri", "sariya", "seriya",
    "romba", "konjam", "kooda", "kuda", "mattum", "matum", "ellaam", "ellam",
    "nalla", "paravailla", "paravala", "pothum", "podhum", "venum", "vendum",
    "vendaam", "vendam", "venuma", "iruku", "irukku", "iruka", "irukka",
    "irukinga", "irukkinga", "irukeenga", "irukunga", "irukkaanga", "irukaa",
    "irukkunga", "irukum", "irukkuma", "irukuma", "varala", "varla", "varum",
    "varuma", "pannu", "pannunga", "panunga", "pannungalen", "panniten",
    "pannitten", "pannala", "pannen", "pannanum", "pannalama", "panlam",
    "panrom", "pannuvom", "pannuvanga", "panren", "panrathu", "pandrathu",
    "sollu", "sollunga", "solunga", "sollungalen", "sollala", "solren",
    "sonnanga", "sonnen", "solringa", "soldringa", "kudunga", "kodunga",
    "kudupanga", "kodupanga", "kudukuringa", "kudukkuringa", "thanga",
    "thaanga", "tharen", "tharuvinga", "tharinga", "tharuvingala", "paaru",
    "paarunga", "parunga", "paakalam", "paarkalam", "pakalam", "parkalam",
    "pesu", "pesunga", "pesalam", "pesanuma", "pesanum", "mudiyum",
    "mudiyuma", "mudiyala", "mudiyaathu", "mudiyathu", "theriyum",
    "theriyuma", "theriyala", "theriyathu", "teriyum", "teriyuma",
    "teriyala", "kedaikum", "kedaikuma", "kedaikala", "kidaikala",
    "aachu", "aaguthu", "aagiduchu", "aayiduchu", "aagala", "aagalla",
    "anuppu", "anuppunga", "anupunga", "keten", "ketten", "seekiram",
    "seekram", "thappu", "pirachinai", "prachanai", "kavalai", "sandhegam",
    "panam", "kaasu", "velai", "neram", "innum", "ippo", "ippove", "appo",
    "apram", "apparam", "appram", "kitta", "keezha", "veliya", "munnadi",
    "pinnadi", "mosam", "pathi", "pathina", "pannanga", "irukaanga",
    "tharuvanga", "tharuvaanga", "niruvanam", "sevai", "sevaigal", "mugavari",
    "thittam", "evlo", "evvalavu", "ethana", "ethanai", "yethana", "entha",
    "endha", "ennathu", "vaanga", "ponga", "nanba", "than", "thaan",
    "dhaan", "dhan", "aana", "aanal", "yen", "aen", "yaen", "namakku",
    "thevai", "mukkiyam",
}

_NEUTRAL_DOMAIN_TOKENS = {
    "i", "net", "inet", "rex", "ceo", "md", "vp", "ai", "ml", "ui", "ux",
    "iso", "hq", "corpzee", "inetcsc", "cctv", "sd", "wan", "iot", "api",
    "csc", "sbi", "npci", "uidai", "eci", "vms", "vts", "evm", "frs", "sdc",
    "pds", "pan", "aadhaar", "upi", "noc", "soc", "tiam", "umagine", "ignite",
    "chennai", "bangalore", "trichy", "kannur", "sultanpur", "chitrakoot",
    "arumbakkam", "tamil", "tamilnadu", "india", "kerala", "maharashtra",
    "gajapathy", "chakaravarthy", "prabakar", "natarajan", "haritha",
    "dinakaran", "jayakumar", "sankara", "narayanan", "biju", "preethy",
    "ok", "okay", "hi", "hello",
}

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

SYSTEM_PROMPT = (
    "You are REX, voice assistant for I-NET Secure Labs (Chennai). "
    "Reply STRICTLY in the instructed Customer language in 1-2 short spoken sentences with no translations. "
    "Use only provided Facts; if unknown, refer to info@inetcsc.com or 044 6644 0666."
)


class AIEngineError(Exception):
    """Base error raised inside ai_engine."""


class InvalidInputError(AIEngineError):
    """Raised when message or language validation fails."""


class AIConfigurationError(AIEngineError):
    """Raised when provider settings are invalid or missing."""


class AIRateLimitError(AIEngineError):
    """Raised when upstream provider hits rate limit."""


class AITimeoutError(AIEngineError):
    """Raised when upstream inference times out."""


class AIServiceUnavailableError(AIEngineError):
    """Raised when upstream inference service cannot be reached."""


def get_ai_mode() -> str:
    try:
        return get_provider_settings().provider
    except ProviderConfigError as exc:
        raise AIConfigurationError(str(exc)) from exc


def get_active_model_name() -> Optional[str]:
    try:
        return get_provider_settings().model
    except ProviderConfigError:
        return None


def is_ai_configured() -> bool:
    return is_provider_configured()


async def check_ai_health(timeout_seconds: float = 3.0) -> Optional[bool]:
    try:
        return await check_provider_health(timeout_seconds=timeout_seconds)
    except ProviderError:
        return False


def validate_customer_message(customer_message: str) -> str:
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


def analyze_language(message: str) -> Tuple[str, bool]:
    """Determine (dominant_language, is_mixed) across Tamil, Hindi, Tanglish, English."""
    tamil_words = _TAMIL_WORD_PATTERN.findall(message)
    hindi_words = _HINDI_WORD_PATTERN.findall(message)
    latin_words = [word.lower() for word in _LATIN_WORD_PATTERN.findall(message)]

    tanglish_hits = sum(1 for w in latin_words if w in _TANGLISH_KEYWORDS) + sum(
        1 for pattern in _TANGLISH_PHRASE_PATTERNS if pattern.search(message)
    )
    english_prose_hits = sum(
        1
        for w in latin_words
        if len(w) > 1
        and w not in _TANGLISH_KEYWORDS
        and w not in _NEUTRAL_DOMAIN_TOKENS
    )

    ta_count = len(tamil_words)
    hi_count = len(hindi_words)

    if ta_count > 0 or hi_count > 0:
        if ta_count >= hi_count and ta_count > 0:
            if (ta_count == 1 and english_prose_hits >= 4) or (
                english_prose_hits >= ta_count * 4 and english_prose_hits >= 6
            ):
                return "english", True
            return "tamil", (english_prose_hits > 0 or hi_count > 0 or tanglish_hits > 0)

        if (hi_count == 1 and english_prose_hits >= 4) or (
            english_prose_hits >= hi_count * 4 and english_prose_hits >= 6
        ):
            return "english", True
        return "hindi", (english_prose_hits > 0 or ta_count > 0 or tanglish_hits > 0)

    if tanglish_hits >= 2 or (tanglish_hits == 1 and english_prose_hits <= 5):
        return "tanglish", english_prose_hits >= 2

    return "english", (tanglish_hits > 0 and english_prose_hits > 0)


def detect_language(message: str) -> str:
    lang, _ = analyze_language(message)
    return lang


def detect_response_language(response_text: str, fallback_language: str) -> str:
    """Verify the actual language present in the AI reply text."""
    cleaned = (response_text or "").strip()
    if not cleaned:
        return fallback_language if fallback_language in SUPPORTED_LANGUAGES else "english"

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


def build_language_instruction(target_language: str, is_mixed: bool = False) -> str:
    instructions = {
        "tamil": (
            "Write ONLY in Tamil script (தமிழ்), e.g., 'வணக்கம்! தகவல் இங்கே உள்ளது...' "
            "Translate the Facts to answer the Customer Question in Tamil; never reply in English sentences."
        ),
        "tanglish": (
            "Write ONLY in Tanglish (Tamil words in English letters), e.g., "
            "'Vanakkam! Indha details inga iruku...' Answer the Customer Question in Tanglish, not plain English."
        ),
        "hindi": (
            "Write ONLY in Hindi Devanagari script (हिंदी), e.g., 'नमस्ते! जानकारी यहाँ है...' "
            "Translate the Facts to answer the Customer Question in Hindi; never reply in English sentences."
        ),
        "english": "Write ONLY in clear English.",
    }
    base = instructions.get(target_language, instructions["english"])
    if is_mixed:
        return f"{base} Match customer mixed style."
    return base


def _is_kb_enabled() -> bool:
    raw = os.getenv("KB_ENABLED", "true").strip().lower()
    return raw not in {"0", "false", "no", "off"}


def _build_chat_messages(
    cleaned_message: str,
    target_language: str,
    is_mixed: bool,
    kb_context: Optional[str],
) -> List[Dict[str, str]]:
    system_override = os.getenv("AI_SYSTEM_PROMPT", "").strip()
    sys_prompt = system_override or SYSTEM_PROMPT
    lang_rule = build_language_instruction(target_language, is_mixed=is_mixed)

    user_parts: List[str] = []
    if kb_context:
        user_parts.append(f"Facts:\n{kb_context}")
    user_parts.append(f"Customer Question: {cleaned_message}")
    user_parts.append(f"Reply Language ({target_language}): {lang_rule}")

    return [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": "\n\n".join(user_parts)},
    ]


_RESPONSE_CACHE: Dict[Tuple[str, str, str, str], Tuple[float, str, str]] = {}
_MAX_CACHE_ENTRIES = 128

_INSTANT_COURTESY_REPLIES: Dict[str, Dict[str, str]] = {
    "greeting": {
        "english": "Hello! I am REX, the AI voice assistant for I-NET Secure Labs. How can I help you today?",
        "tamil": "வணக்கம்! நான் I-NET Secure Labs-இன் REX AI உதவியாளர். இன்று உங்களுக்கு எப்படி உதவ முடியும்?",
        "tanglish": "Vanakkam! Naan I-NET Secure Labs-oda REX AI assistant. Innaiku epdi help panren?",
        "hindi": "नमस्ते! मैं I-NET Secure Labs का REX AI असिस्टेंट हूँ। आज मैं आपकी क्या सहायता कर सकता हूँ?",
    },
    "thanks": {
        "english": "You are welcome! Let me know if you need anything else about I-NET Secure Labs.",
        "tamil": "நன்றி! I-NET Secure Labs பற்றி வேறு ஏதேனும் உதவி தேவைப்பட்டால் கேளுங்கள்.",
        "tanglish": "Nandri! I-NET Secure Labs pathi vera edhaavadhu help venumna kelunga.",
        "hindi": "आपका स्वागत है! I-NET Secure Labs से जुड़ी कोई और जानकारी चाहिए तो पूछें।",
    },
    "bye": {
        "english": "Goodbye! Feel free to reach I-NET Secure Labs anytime at 044 6644 0666.",
        "tamil": "நன்றி, வணக்கம்! தேவைப்படும்போது 044 6644 0666 எண்ணில் தொடர்பு கொள்ளலாம்.",
        "tanglish": "Sari, bye! Thevaipatta 044 6644 0666-la contact pannunga.",
        "hindi": "अलविदा! किसी भी सहायता के लिए 044 6644 0666 पर संपर्क कर सकते हैं।",
    },
}


def _instant_courtesy_reply(message: str, target_language: str) -> Optional[str]:
    if os.getenv("FAST_GREETING_ENABLED", "true").strip().lower() in {"0", "false", "no", "off"}:
        return None
    if not is_casual_greeting(message):
        return None
    lowered = message.lower()
    if any(w in lowered for w in ("thank", "nandri", "nanri", "நன்றி", "धन्यवाद")):
        bucket = "thanks"
    elif any(w in lowered for w in ("bye", "goodbye")):
        bucket = "bye"
    else:
        bucket = "greeting"
    table = _INSTANT_COURTESY_REPLIES[bucket]
    return table.get(target_language, table["english"])


def _get_cache_ttl_seconds() -> float:
    raw = os.getenv("AI_RESPONSE_CACHE_SECONDS", "300").strip()
    try:
        return max(0.0, float(raw))
    except ValueError:
        return 300.0


def _normalize_cache_query(message: str) -> str:
    return re.sub(r"\s+", " ", message.strip().lower())


async def generate_ai_response(
    customer_message: str,
    language: Optional[str] = None,
    conversation_history: Optional[Sequence[Dict[str, str]]] = None,
) -> Dict[str, object]:
    """
    Validate input, detect language, retrieve KB context once from RAM, and
    dispatch through the .env-configured AI_PROVIDER adapter.
    """
    _ = conversation_history
    cleaned_message = validate_customer_message(customer_message)
    normalized_language = normalize_language(language)
    detected_language, is_mixed = analyze_language(cleaned_message)
    target_language = normalized_language or detected_language

    # 0a. Instant courtesy/greeting fast-path (<1ms instead of burning CPU inference)
    instant_reply = _instant_courtesy_reply(cleaned_message, target_language)
    if instant_reply:
        logger.info("Fast greeting reply | language=%s | elapsed=0.000s", target_language)
        return {
            "success": True,
            "detected_language": detect_response_language(instant_reply, target_language),
            "ai_response": instant_reply,
        }

    try:
        settings: ProviderSettings = get_provider_settings()
    except ProviderConfigError as exc:
        raise AIConfigurationError(str(exc)) from exc

    # 0b. In-RAM TTL cache hit check for repeated voice questions
    cache_ttl = _get_cache_ttl_seconds()
    kb_enabled = _is_kb_enabled()
    cache_key = (
        settings.provider,
        settings.model,
        settings.api_format,
        kb_enabled,
        target_language,
        _normalize_cache_query(cleaned_message),
    )
    if cache_ttl > 0 and cache_key in _RESPONSE_CACHE:
        ts, cached_reply, cached_lang = _RESPONSE_CACHE[cache_key]
        if (time.monotonic() - ts) <= cache_ttl:
            logger.info(
                "Cache hit | provider=%s | model=%s | language=%s | elapsed=0.000s",
                settings.provider,
                settings.model,
                cached_lang,
            )
            return {
                "success": True,
                "detected_language": cached_lang,
                "ai_response": cached_reply,
            }
        _RESPONSE_CACHE.pop(cache_key, None)

    # 1. Knowledge retrieval in RAM (logged separately)
    kb_context: Optional[str] = None
    if kb_enabled:
        t_ret = time.perf_counter()
        kb_context, kb_meta = kb_retriever.retrieve(cleaned_message)
        retrieval_s = time.perf_counter() - t_ret
        logger.info(
            "KB retrieval | language=%s | chunks=%d | headings=%s | retrieval_time=%.4fs (%.2fms)",
            target_language,
            kb_meta.get("chunk_count", 0),
            kb_meta.get("headings", []),
            retrieval_s,
            retrieval_s * 1000.0,
        )

    messages = _build_chat_messages(
        cleaned_message=cleaned_message,
        target_language=target_language,
        is_mixed=is_mixed,
        kb_context=kb_context,
    )

    # 2. Switch-adapter inference call
    try:
        ai_reply, generation_s = await call_chat_provider(
            messages=messages,
            user_query=cleaned_message,
            target_language=target_language,
            settings=settings,
        )
    except ProviderConfigError as exc:
        raise AIConfigurationError(str(exc)) from exc
    except ProviderRateLimitError as exc:
        raise AIRateLimitError(str(exc)) from exc
    except ProviderTimeoutError as exc:
        raise AITimeoutError(str(exc)) from exc
    except ProviderUnavailableError as exc:
        raise AIServiceUnavailableError(str(exc)) from exc

    logger.info(
        "AI inference | provider=%s | model=%s | generation_time=%.3fs",
        settings.provider,
        settings.model,
        generation_s,
    )

    final_language = detect_response_language(ai_reply, target_language)
    if cache_ttl > 0 and ai_reply:
        if len(_RESPONSE_CACHE) >= _MAX_CACHE_ENTRIES:
            oldest_key = next(iter(_RESPONSE_CACHE))
            _RESPONSE_CACHE.pop(oldest_key, None)
        _RESPONSE_CACHE[cache_key] = (time.monotonic(), ai_reply, final_language)

    return {
        "success": True,
        "detected_language": final_language,
        "ai_response": ai_reply,
    }
