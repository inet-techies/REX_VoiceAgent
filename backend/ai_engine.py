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
from typing import Any, AsyncIterator, Dict, List, Optional, Sequence, Tuple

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
        stream_chat_provider,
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
        stream_chat_provider,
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
    "thevai", "mukkiyam", "matrum", "illana", "pannirukanga",
    "mudichirukkom", "pannikalam", "pottudunga", "irukke", "vishayam",
    "thayangaama", "ellame", "therinjukanum", "pannirukkom", "solliren",
    "kekkanuma", "kekkuringala", "pannittu", "panlaam", "irukkom",
    "kudukkuraanga", "tharom", "paathukalam", "kelvi", "kelunga", "varradhukku",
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

_ROMAN_HINDI_KEYWORDS = {
    "namaste", "namaskar", "aap", "aapka", "aapki", "aapke", "apka", "apki",
    "apna", "apni", "tumhara", "tumhari", "hamara", "hamari", "hamare",
    "humara", "humari", "mera", "meri", "mere", "tera", "teri",
    "kya", "kaun", "kahan", "kaha", "kahaan", "kidhar", "kaise", "kaisa",
    "kaisi", "kab", "kyu", "kyon", "kyunki", "kitna", "kitne", "kitni",
    "kisko", "kiske", "hai", "hain", "hoon", "nahi", "nahin", "haan",
    "batao", "bataiye", "bataye", "bataen", "naam", "karo", "kijiye",
    "karein", "karna", "karke", "chahiye", "milega", "milti", "milta",
    "sakta", "sakti", "sakte", "samjhao", "samjhaiye", "iska", "iski",
    "iske", "unka", "unki", "unke", "yahan", "wahan", "seva", "sevayein",
    "sevaen", "suvidha", "jankari", "jaankari", "sampark", "pata",
    "karyalaya", "mukhyalay", "naukri", "bharti", "vetan", "shukriya",
    "dhanyavaad", "dhanyawad", "alvida", "madad", "sahayata", "dijiye",
    "boliye", "sunao", "baare", "mein", "aur", "bhi", "pehle", "abhi",
    "bahut", "accha", "achha", "theek", "bilkul", "zaroor",
}

_ROMAN_HINDI_PHRASE_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:aap|aapka|tum|mera|company|office|inet|i-net|iska|unka)\s+"
        r"(?:ka|ki|ke|ko|se|mein|par|baare)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:kya|kaun|kaha|kahan|kidhar|kaise|kitna)\s+(?:hai|hain|ho)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\ba+p+\s+ka+\b", re.IGNORECASE),
)

_IDENTITY_QUESTION_PATTERN = re.compile(
    r"^\s*(?:"
    r"who\s+(?:are|r)\s+(?:you|u)|"
    r"what(?:'s|\s+is)\s+your\s+name|"
    r"may\s+i\s+know\s+your\s+name|"
    r"(?:aap|tum)\s+kaun\s+(?:ho|hai|hain)|"
    r"(?:aap\s*ka|aapka|tumhara|apna|tera)\s+naam\s+(?:kya\s+(?:hai|h)|batao|bataiye)|"
    r"naam\s+kya\s+(?:hai|h)|"
    r"(?:unga|ungal|unnoda)\s+(?:peru|peyar)\s+(?:enna|ennathu)|"
    r"neenga\s+yaar(?:u)?|"
    r"உங்கள்\s+பெயர்\s+என்ன|நீங்கள்\s+யார்|"
    r"आपका\s+नाम\s+क्या\s+है|आप\s+कौन\s+हैं|तुम्हारा\s+नाम\s+क्या\s+है"
    r")\s*[?!.]*\s*$",
    re.IGNORECASE,
)

_HOW_ARE_YOU_PATTERN = re.compile(
    r"^\s*(?:"
    r"how\s+(?:are|r)\s+(?:you|u)(?:\s+doing)?|"
    r"(?:aap\s+)?kaise\s+(?:ho|hai|hain)|"
    r"kya\s+haal\s+(?:hai|hain)|"
    r"sab\s+(?:theek|thik)\s+(?:hai)?|"
    r"(?:neenga\s+)?(?:epdi|eppadi)\s+(?:irukinga|irukkinga|iruka|irukkeenga)|"
    r"nalama|நலமா|எப்படி\s+இருக்கீங்க|"
    r"आप\s+कैसे\s+हैं|कैसे\s+हैं|क्या\s+हाल\s+है"
    r")\s*[?!.]*\s*$",
    re.IGNORECASE,
)

_EXPLICIT_LANGUAGE_SWITCH_PATTERN = re.compile(
    r"(?:^|\b)(?:speak|talk|reply|answer|chat|write)\s+(?:with\s+me\s+|to\s+me\s+)?in\s+(hindi|tamil|tanglish|english)\b|"
    r"(?:^|\b)(hindi|tamil|tanglish)\s+(?:mein|me)\s+(?:baat|bolo|batao|jav?ab|reply)\b|"
    r"(?:^|\b)(hindi|tamil)\s+(?:aati\s+hai|aata\s+hai|pesu|pesunga|pesuviya)\b|"
    r"हिंदी\s+में\s+(?:बात|बोलो|बताओ)|தமிழில்\s+(?:பேசு|சொல்லு)",
    re.IGNORECASE,
)


def _collapse_repeated_letters(text: str) -> str:
    return re.sub(r"([a-z])\1{2,}", r"\1\1", text)


def _matches_cue_word(word: str, cue_set: set[str]) -> bool:
    if word in cue_set:
        return True
    two = re.sub(r"([a-z])\1{2,}", r"\1\1", word)
    one = re.sub(r"([a-z])\1+$", r"\1", word)
    collapsed = re.sub(r"([a-z])\1{2,}", r"\1", word)
    return two in cue_set or one in cue_set or collapsed in cue_set


SYSTEM_PROMPT = (
    "You are Rex at I-NET Secure Labs. Reply like a casual friendly human using contractions "
    "and warm everyday slang ('Oh yeah,', 'Basically,', 'Honestly,') in 1-2 short spoken sentences "
    "using ONLY Facts. No bullets or AI phrases. If unsure, give info@inetcsc.com or 044 6644 0666."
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
    lang_req = _EXPLICIT_LANGUAGE_SWITCH_PATTERN.search(message or "")
    if lang_req:
        matched_lang = next((g.lower() for g in lang_req.groups() if g), None)
        if matched_lang in SUPPORTED_LANGUAGES:
            return matched_lang, False
        if "हिंदी" in message:
            return "hindi", False
        if "தமிழ்" in message or "தமிழில்" in message:
            return "tamil", False

    tamil_words = _TAMIL_WORD_PATTERN.findall(message)
    hindi_words = _HINDI_WORD_PATTERN.findall(message)
    latin_words = [word.lower() for word in _LATIN_WORD_PATTERN.findall(message)]

    tanglish_hits = sum(1 for w in latin_words if _matches_cue_word(w, _TANGLISH_KEYWORDS)) + sum(
        1 for pattern in _TANGLISH_PHRASE_PATTERNS if pattern.search(message)
    )
    hindi_latin_hits = sum(1 for w in latin_words if _matches_cue_word(w, _ROMAN_HINDI_KEYWORDS)) + sum(
        1 for pattern in _ROMAN_HINDI_PHRASE_PATTERNS if pattern.search(message)
    )
    english_prose_hits = sum(
        1
        for w in latin_words
        if len(w) > 1
        and not _matches_cue_word(w, _TANGLISH_KEYWORDS)
        and not _matches_cue_word(w, _ROMAN_HINDI_KEYWORDS)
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

    if hindi_latin_hits > tanglish_hits and (
        hindi_latin_hits >= 2 or (hindi_latin_hits == 1 and english_prose_hits <= 4)
    ):
        return "hindi", english_prose_hits >= 2

    if tanglish_hits >= 2 or (tanglish_hits == 1 and english_prose_hits <= 5):
        return "tanglish", english_prose_hits >= 2

    return "english", ((tanglish_hits > 0 or hindi_latin_hits > 0) and english_prose_hits > 0)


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
        and not _matches_cue_word(w, _TANGLISH_KEYWORDS)
        and not _matches_cue_word(w, _ROMAN_HINDI_KEYWORDS)
        and w not in _NEUTRAL_DOMAIN_TOKENS
    )
    tanglish_hits = sum(1 for w in latin_words if _matches_cue_word(w, _TANGLISH_KEYWORDS)) + sum(
        1 for pattern in _TANGLISH_PHRASE_PATTERNS if pattern.search(cleaned)
    )
    hindi_latin_hits = sum(1 for w in latin_words if _matches_cue_word(w, _ROMAN_HINDI_KEYWORDS)) + sum(
        1 for pattern in _ROMAN_HINDI_PHRASE_PATTERNS if pattern.search(cleaned)
    )

    if len(tamil_words) > len(hindi_words) and len(tamil_words) >= 1:
        if len(tamil_words) == 1 and english_prose_hits >= 4:
            return "english"
        return "tamil"

    if len(hindi_words) > 0:
        if len(hindi_words) == 1 and english_prose_hits >= 4:
            return "english"
        return "hindi"

    if hindi_latin_hits >= 2 and hindi_latin_hits > tanglish_hits and english_prose_hits <= 6:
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
        "tamil": "Reply ONLY in natural everyday spoken Tamil script (பேச்சுத் தமிழ்) like a real friendly human chatting, NOT formal written Tamil.",
        "tanglish": "Reply ONLY in casual Chennai Tanglish (Tamil words in English letters like aama, namma, apram, irukku, pannrom) like a real person talking, NOT formal English.",
        "hindi": "Reply ONLY in natural everyday spoken Hindi (हिंदी Devanagari script) like a real friendly human talking on a call, NOT stiff bookish Hindi.",
        "english": "Reply ONLY in natural casual spoken English with contractions like a friendly human colleague.",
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
    lang_rule = build_language_instruction(target_language, is_mixed=is_mixed)
    sys_prompt = f"{system_override or SYSTEM_PROMPT} {lang_rule}"

    user_parts: List[str] = []
    if kb_context:
        user_parts.append(f"Facts:\n{kb_context}")
    user_parts.append(f"Customer Question: {cleaned_message}")
    user_parts.append(f"Language ({target_language}): {lang_rule}")

    return [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": "\n\n".join(user_parts)},
    ]


_RESPONSE_CACHE: Dict[Tuple[Any, ...], Tuple[float, str, str]] = {}
_MAX_CACHE_ENTRIES = 128

_CACHE_FILLER_PATTERN = re.compile(
    r"\b(?:please|pls|plz|kindly|tell me|can you|could you|sollunga|batao|bataiye)\b",
    re.IGNORECASE,
)
_CACHE_PUNCT_PATTERN = re.compile(r"[^\w\s\u0B80-\u0BFF\u0900-\u097F]+")

_INSTANT_COURTESY_REPLIES: Dict[str, Dict[str, str]] = {
    "greeting": {
        "english": "Hey there! Rex here from I-NET — what's up? How can I help you out today?",
        "tamil": "ஹாய் வணக்கம்! நான் I-NET-ல இருந்து ரெக்ஸ் பேசுறேன் — சொல்லுங்க, இன்னைக்கு என்ன விஷயம்?",
        "tanglish": "Hey vanakkam! Naan I-NET-la irundhu Rex pesuren — sollunga, innaiku enna help panlam?",
        "hindi": "अरे हेलो! मैं I-NET से रेक्स बोल रहा हूँ — बताओ यार, आज क्या हेल्प चाहिए?",
    },
    "thanks": {
        "english": "Anytime, no worries at all! Hit me up again if anything else pops up.",
        "tamil": "அட, பரவாயில்லைங்க! வேற ஏதாச்சும் டவுட் இருந்தா தயங்காம கேளுங்க.",
        "tanglish": "Ayyo, no worries at all! Vera edhavadhu doubt irundha free-ah kelunga.",
        "hindi": "अरे कोई बात नहीं, बिल्कुल! कुछ और पूछना हो तो आराम से बोल देना।",
    },
    "bye": {
        "english": "Catch you later! Take care, and if you ever need anything, just ring 044 6644 0666.",
        "tamil": "சரிங்க, பாய்! எப்ப வேணும்னாலும் 044 6644 0666-க்கு கால் பண்ணுங்க, பார்த்துக்கோங்க.",
        "tanglish": "Okay bye, take care! Eppo venumnaalum 044 6644 0666-ku call pannunga, sariya?",
        "hindi": "चलो ठीक है, ध्यान रखना अपना! कभी भी काम पड़े तो 044 6644 0666 पर कॉल घुमा लेना।",
    },
    "identity": {
        "english": "Oh, I'm Rex! I help folks out over at I-NET Secure Labs — ask me anything you're curious about.",
        "tamil": "என் பேரு ரெக்ஸ்ங்க! நான் I-NET Secure Labs டீம்ல இருந்து பேசுறேன் — சொல்லுங்க, என்ன தெரிஞ்சுக்கணும்?",
        "tanglish": "Naan thaan Rex! I-NET Secure Labs team-la irundhu pesuren — namma company illa jobs pathi enna venumnaalum kelunga.",
        "hindi": "अरे मेरा नाम REX है! मैं I-NET Secure Labs टीम से बात कर रहा हूँ — बताइए, क्या जानना है आपको?",
    },
    "how_are_you": {
        "english": "Doing awesome, thanks for asking! Just chilling here and ready to chat — what's up with you?",
        "tamil": "சூப்பரா இருக்கேங்க! நீங்க எப்படி இருக்கீங்க? சொல்லுங்க, I-NET பத்தி என்ன கேக்கணும்?",
        "tanglish": "Naan super-ah irukken! Neenga epdi irukkeenga? Sollunga, I-NET pathi enna details venum?",
        "hindi": "एकदम बढ़िया हूँ यार, शुक्रिया! तुम बताओ क्या चल रहा है, I-NET के बारे में कुछ पूछना था क्या?",
    },
    "language_confirm": {
        "english": "Oh yeah, for sure! Let's talk in English — go ahead, what's your question?",
        "tamil": "கண்டிப்பாங்க! நாம தமிழ்லயே ஜாலியா பேசலாம் — சொல்லுங்க, என்ன விஷயம்?",
        "tanglish": "Done boss, namma Tanglish-laye pesalam! Sollunga, enna therinjukanum?",
        "hindi": "हाँ हाँ बिल्कुल, हिंदी में ही बात करते हैं! बताओ, क्या जानना है?",
    },
}

_LOCAL_KB_FASTPATH_REPLIES: Tuple[Tuple[str, Dict[str, str]], ...] = (
    (
        "10. Contact Information",
        {
            "english": "Oh, our main office is over in Arumbakkam, Chennai — 914 Poonamallee High Road, 600106. You can shoot an email to info@inetcsc.com or just give us a quick ring on 044 6644 0666.",
            "hindi": "अरे हमारा मेन ऑफिस चेन्नई के अरुंबक्कम में है — 914 पूनमल्ली हाई रोड, 600106। सीधे बात करनी हो तो 044 6644 0666 पर कॉल घुमा लो, या info@inetcsc.com पर मेल डाल दो।",
            "tamil": "நம்ம மெயின் ஆபீஸ் சென்னை அரும்பாக்கத்துல இருக்குங்க — 914 பூந்தமல்லி ஹை ரோடு, 600106. நீங்க 044 6644 0666-க்கு கால் பண்ணலாம், இல்லன்னா info@inetcsc.com-க்கு மெயில் போடலாம்.",
            "tanglish": "Oh, namma main office Arumbakkam, Chennai-la thaan irukku — 914 Poonamallee High Rd, 600106. Neenga 044 6644 0666-ku call pannunga, illana info@inetcsc.com-ku mail pottudunga.",
        },
    ),
    (
        "5. Leadership Team",
        {
            "english": "So yeah, I-NET's led by our Founder and CEO, Gajapathy Chakaravarthy, alongside our Managing Director, Prabakar Natarajan.",
            "hindi": "देखो, I-NET को हमारे फाउंडर और CEO गजपति चक्रवर्ती लीड करते हैं, और प्रभाकर नटराजन हमारे मैनेजिंग डायरेक्टर हैं।",
            "tamil": "ஆமாங்க, நம்ம I-NET கம்பெனியோட Founder அண்ட் CEO கஜபதி சக்கரவர்த்தி சார், அப்புறம் Managing Director-ஆ பிரபாகர் நடராஜன் இருக்காங்க.",
            "tanglish": "Aama, namma I-NET-oda Founder and CEO Gajapathy Chakaravarthy sir thaan, apram Prabakar Natarajan Managing Director-ah irukkaanga.",
        },
    ),
    (
        "1. Company Overview",
        {
            "english": "Yeah, so I-NET kicked off back in 2008 right here in Chennai! We're big into e-governance and AI surveillance — ISO 27001 and 9001 certified, running stuff across 28 states.",
            "hindi": "हाँ, तो I-NET 2008 में चेन्नई से शुरू हुई थी! हम लोग बेसिकली ई-गवर्नेंस और AI सर्विलांस का काम करते हैं — ISO 27001 सर्टिफाइड हैं और 28 राज्यों में 500 से ज़्यादा प्रोजेक्ट्स कर चुके हैं।",
            "tamil": "2008-ல சென்னையில ஸ்டார்ட் பண்ண கம்பெனிங்க இது! நாம மெயினா ஈ-கவர்னன்ஸ் அப்புறம் AI சிசிடிவி சர்வைலன்ஸ் எல்லாம் பண்ணிட்டு இருக்கோம் — 28 மாநிலங்கள்ல 500-க்கும் மேல ப்ராஜெக்ட் முடிச்சிருக்கோம்.",
            "tanglish": "Hey, I-NET 2008-la Chennai-la start pannom! Basically e-governance matrum AI surveillance company — ISO 27001 certified, 28 states-la 500+ projects mudichirukkom.",
        },
    ),
    (
        "D. Digital Platforms & e-Governance",
        {
            "english": "Oh, you gotta check out our Corpzee portal at corpzee.com — it's super handy! People use it for electricity and water bills, Aadhaar and PAN stuff, travel bookings, and citizen services all in one spot.",
            "hindi": "अरे हमारा Corpzee पोर्टल है ना, corpzee.com — बड़ा काम का है! वहाँ से बिजली-पानी के बिल, आधार-पैन के काम, ट्रैवल बुकिंग और सरकारी सेवाएँ सब एक साथ मिल जाती हैं।",
            "tamil": "நம்மோட Corpzee போர்ட்டல் இருக்குங்க, corpzee.com — செம யூஸ்ஃபுல்லா இருக்கும்! கரண்ட் பில், தண்ணி பில், ஆதார், பான் கார்டு, டிராவல் புக்கிங் எல்லாம் ஒரே இடத்துல பண்ணிக்கலாம்.",
            "tanglish": "Oh, namma Corpzee portal irukke — corpzee.com! Adhula current bill, Aadhaar, PAN, travel booking, citizen services ellame ore idathula easy-ah pannikalam.",
        },
    ),
    (
        "A. Advanced Surveillance",
        {
            "english": "Basically, we set up AI-powered CCTV, thermal cameras, and centralized command hubs for cities, businesses, and high-security zones.",
            "hindi": "देखो, हम शहरों, कंपनियों और बड़े सरकारी प्रोजेक्ट्स के लिए AI वाले CCTV कैमरे, थर्मल इमेजिंग और सेंट्रल कमांड सेंटर सेटअप करते हैं।",
            "tamil": "நாம சிட்டி முழுக்கவும் பெரிய ஆபீஸ்களுக்கும் AI சிசிடிவி கேமரா, தெர்மல் இமேஜிங் அப்புறம் மெயின் கமாண்ட் சென்டர் எல்லாம் செட்டப் பண்ணுறோம்ங்க.",
            "tanglish": "Basically namma cities-kum big enterprises-kum AI CCTV, thermal cameras, apram centralized command centers ellam setup pannrom.",
        },
    ),
    (
        "B. AI Video Analytics",
        {
            "english": "Oh, our AI Video Analytics is pretty wild — it runs crowd tracking, heatmaps, face detection, and risk alerts across 1,200 nodes with 99.2% accuracy.",
            "hindi": "हमारा AI वीडियो एनालिटिक्स बड़ा स्मार्ट है — 1,200 नोड्स पर 99.2% एक्यूरेसी के साथ भीड़ की निगरानी, हीटमैप, फेस ट्रैकिंग और रिस्क अलर्ट देता है।",
            "tamil": "நம்ம AI வீடியோ அனாலிடிக்ஸ் செம ஷார்ப்ங்க — 99.2% துல்லியமா கூட்டத்தை கண்காணிச்சு, முகம் அடையாளம் கண்டுபிடிச்சு ரிஸ்க் அலர்ட் கொடுக்கும்.",
            "tanglish": "Namma AI Video Analytics semma sharp — 1,200 nodes-la 99.2% accuracy-oda crowd monitoring, face tracking ellam easy-ah handle pannum.",
        },
    ),
    (
        "C. Biometric & Identity",
        {
            "english": "We also build rock-solid biometric and identity platforms hooked up with Aadhaar and AI face recognition so government verification stays smooth and fast.",
            "hindi": "हम लोग आधार और AI फेस रिकग्निशन से जुड़े सुरक्षित बायोमेट्रिक प्लेटफॉर्म भी बनाते हैं ताकि डिजिटल वेरिफिकेशन एकदम फटाफट और सेफ रहे।",
            "tamil": "ஆதார் அப்புறம் AI ஃபேஸ் ரெகக்னிஷன் வச்சு பாதுகாப்பான பயோமெட்ரிக் சிஸ்டம் எல்லாம் நாம பில்ட் பண்ணிக் கொடுக்குறோம்ங்க.",
            "tanglish": "Namma Aadhaar matrum AI face recognition-oda secure biometric identity platforms ellam smooth-ah build panni tharom.",
        },
    ),
    (
        "E. Election Monitoring",
        {
            "english": "During elections, we've got tamper-proof IP cameras and encrypted live feeds watching over 100,000+ polling booths straight from central command rooms.",
            "hindi": "इलेक्शन के टाइम पर हम 1 लाख से ज़्यादा पोलिंग बूथों पर सेफ AI CCTV कैमरे और एन्क्रिप्टेड लाइव स्ट्रीमिंग से सेंट्रल कमांड रूम से नज़र रखते हैं।",
            "tamil": "தேர்தல் நேரத்துல 1 லட்சத்துக்கும் மேல வாக்குச்சாவடிகள்ல AI சிசிடிவி கேமரா, லைவ் ஸ்ட்ரீமிங் எல்லாம் வச்சு பத்திரமா கண்காணிக்கிறோம்ங்க.",
            "tanglish": "Election time-la 1 lakh+ polling booths-la AI CCTV, encrypted live streaming panni central command room-la irundhu safe-ah monitor pannrom.",
        },
    ),
    (
        "F. Examination Oversight",
        {
            "english": "For big exams, we lock down 500+ centers and 5 million+ candidates using zero-blind-spot CCTV, AI malpractice alerts, and GPS tracking.",
            "hindi": "बड़े एग्जाम्स के लिए हम 500 से ज़्यादा सेंटर और 50 लाख से ज़्यादा स्टूडेंट्स को ज़ीरो-ब्लाइंड-स्पॉट CCTV, AI अलर्ट और GPS ट्रैकिंग से सिक्योर रखते हैं।",
            "tamil": "பெரிய தேர்வுகள்ல 500+ சென்டர்ஸ்ல 50 லட்சம் மாணவர்களுக்கு AI சிசிடிவி, சீட்டிங் அலர்ட் அப்புறம் ஜிபிஎஸ் டிராக்கிங் வச்சு பாதுகாப்பு கொடுக்குறோம்.",
            "tanglish": "Exam centers 500+ idathula AI CCTV, malpractice alerts matrum GPS tracking ellam pottu 50 lakh+ students-ku tight-ah security kudukkuraanga.",
        },
    ),
    (
        "G. Public Infrastructure",
        {
            "english": "Across 50+ smart cities, we keep public spots safe with Resilient NetMesh networking, CCTV command rooms, and predictive analytics.",
            "hindi": "50 से ज़्यादा स्मार्ट सिटीज़ में हम CCTV कमांड सेंटर, नेटमेश नेटवर्क और प्रेडिक्टिव एनालिटिक्स के ज़रिए पब्लिक ज़ोन को सेफ रखते हैं।",
            "tamil": "50-க்கும் மேல ஸ்மார்ட் சிட்டிகள்ல சிசிடிவி கமாண்ட் சென்டர் அப்புறம் ஸ்மார்ட் நெட்வொர்க்கிங் வச்சு பொது இடங்களைப் பாதுகாப்பா வச்சிருக்கோம்.",
            "tanglish": "50+ smart cities-la public places ellam safe-ah irukka CCTV command centers matrum NetMesh networking setup pannirukkom.",
        },
    ),
    (
        "2. Core Services & Solutions",
        {
            "english": "So basically, we do AI video analytics, smart surveillance, biometrics, election and exam monitoring, smart city infra, plus our Corpzee portal!",
            "hindi": "देखो यार, हम AI वीडियो एनालिटिक्स, स्मार्ट सर्विलांस, बायोमेट्रिक, इलेक्शन व एग्जाम मॉनिटरिंग, स्मार्ट सिटी और Corpzee पोर्टल जैसे कई काम करते हैं।",
            "tamil": "நாம மெயினா AI வீடியோ அனாலிடிக்ஸ், ஸ்மார்ட் சிசிடிவி, பயோமெட்ரிக், எலெக்ஷன் மற்றும் எக்ஸாம் மானிட்டரிங், ஸ்மார்ட் சிட்டி அப்புறம் Corpzee போர்ட்டல் எல்லாம் பண்றோம்ங்க.",
            "tanglish": "So basically namma AI surveillance, biometrics, election & exam monitoring, smart cities apram Corpzee portal services ellam tharom.",
        },
    ),
    (
        "9. Careers & Open Positions",
        {
            "english": "Yeah, we're hiring right now! Looking for a Senior Full Stack Engineer in Bangalore, AI/ML Engineer (Remote/Hybrid), UI/UX Designer in Chennai, and a Chennai Project Manager — just drop your resume to info@inetcsc.com.",
            "hindi": "हाँ बिल्कुल, हायरिंग चालू है! अभी बेंगलुरु में Senior Full Stack Engineer, Remote/Hybrid AI/ML Engineer, और चेन्नई में UI/UX Designer व Project Manager की ओपनिंग्स हैं — सीधे info@inetcsc.com पर रेज़्यूमे भेज दो!",
            "tamil": "ஆமாங்க, வேலைக்கு ஆள் எடுத்துக்கிட்டு இருக்கோம்! Senior Full Stack (பெங்களூரு), AI/ML Engineer (Remote/Hybrid), UI/UX Designer அப்புறம் Project Manager (சென்னை) ஓபனிங் இருக்கு — info@inetcsc.com-க்கு ரெஸ்யூம் அனுப்புங்க.",
            "tanglish": "Aama, ippo hiring poittu irukku! Senior Full Stack Engineer (Bangalore), AI/ML Engineer (Remote/Hybrid), UI/UX Designer (Chennai), apram Project Manager (Chennai) openings irukku — info@inetcsc.com-ku resume anuppunga!",
        },
    ),
    (
        "6. Strategic Partners",
        {
            "english": "Oh, we team up with major government and banking names — folks like Digital India, ECI, UIDAI, CSC, NPCI, BBPS, SBI, and Axis Bank.",
            "hindi": "हम Digital India, चुनाव आयोग (ECI), UIDAI, CSC, NPCI, BBPS, SBI और Axis Bank जैसे बड़े सरकारी और बैंकिंग पार्टनर्स के साथ मिलकर काम करते हैं।",
            "tamil": "நாம Digital India, தேர்தல் ஆணையம் (ECI), UIDAI, CSC, NPCI, BBPS, SBI அப்புறம் Axis Bank மாதிரி பெரிய பார்ட்னர்ஸ் கூட சேர்ந்து ஒர்க் பண்றோம்ங்க.",
            "tanglish": "Oh, namma Digital India, ECI, UIDAI, CSC, NPCI, BBPS, SBI apram Axis Bank kooda ellam work pannittu irukkom.",
        },
    ),
    (
        "3. Why Choose I-NET",
        {
            "english": "Honestly, teams stick with us for ISO 27001 security, 25+ years of solid leadership, fast rollouts across 1,000+ spots, and round-the-clock 24/7 NOC and SOC backup.",
            "hindi": "सच कहूँ तो क्लाइंट्स हमें ISO 27001 सिक्योरिटी, 25+ साल के एक्सपीरियंस, 1,000+ जगहों पर तेज़ डिप्लॉयमेंट और 24/7 NOC व SOC सपोर्ट की वजह से चुनते हैं।",
            "tamil": "உண்மைய சொல்லணும்னா, ISO 27001 செக்யூரிட்டி, 25+ வருஷ அனுபவம், 1,000+ இடங்கள்ல பாஸ்ட் செட்டப் அப்புறம் 24/7 சப்போர்ட் இருக்கறதால தான் எல்லாரும் எங்களை நம்புறாங்க.",
            "tanglish": "Honestly, ISO 27001 security, 25+ years experience, 1,000+ spots-la fast deployment apram 24/7 support irukkuradhu naala ellarum I-NET choose panranga.",
        },
    ),
)

_REGIONAL_DETAIL_PATTERN = re.compile(
    r"\b(?:bangalore|bengaluru|trichy|kannur|sultanpur|chitrakoot|regional)\b",
    re.IGNORECASE,
)


def _instant_courtesy_reply(message: str, target_language: str) -> Optional[str]:
    if os.getenv("FAST_GREETING_ENABLED", "true").strip().lower() in {"0", "false", "no", "off"}:
        return None
    collapsed = _collapse_repeated_letters(message)
    if _EXPLICIT_LANGUAGE_SWITCH_PATTERN.search(collapsed) and len(collapsed.split()) <= 7:
        table = _INSTANT_COURTESY_REPLIES["language_confirm"]
        return table.get(target_language, table["english"])
    if _HOW_ARE_YOU_PATTERN.match(collapsed) or _HOW_ARE_YOU_PATTERN.match(message):
        table = _INSTANT_COURTESY_REPLIES["how_are_you"]
        return table.get(target_language, table["english"])
    if _IDENTITY_QUESTION_PATTERN.match(collapsed) or _IDENTITY_QUESTION_PATTERN.match(message):
        table = _INSTANT_COURTESY_REPLIES["identity"]
        return table.get(target_language, table["english"])
    if not is_casual_greeting(collapsed) and not is_casual_greeting(message):
        return None
    lowered = collapsed.lower()
    if any(w in lowered for w in ("thank", "nandri", "nanri", "shukriya", "dhanyavaad", "dhanyawad", "நன்றி", "धन्यवाद")):
        bucket = "thanks"
    elif any(w in lowered for w in ("bye", "goodbye", "alvida")):
        bucket = "bye"
    else:
        bucket = "greeting"
    table = _INSTANT_COURTESY_REPLIES[bucket]
    return table.get(target_language, table["english"])


def _is_local_kb_fastpath_enabled(settings: ProviderSettings) -> bool:
    if settings.provider != "local_qwen":
        return False
    return os.getenv("LOCAL_KB_FASTPATH", "false").strip().lower() in {"1", "true", "yes", "on"}


_SCHEDULE_QUERY_PATTERN = re.compile(
    r"\b(?:sunday|monday|tuesday|wednesday|thursday|friday|saturday|weekend|weekday|"
    r"timing|timings|hours|hour|open|close|closed|visit|walk|walkin|walk-in|"
    r"interview|schedule|holiday|samay|time|நேரம்|ஞாயிறு|रविवार|समय)\b",
    re.IGNORECASE,
)

_SCHEDULE_HOURS_REPLIES: Dict[str, str] = {
    "english": "Yeah, regular office and phone hours (044 6644 0666) run Monday to Saturday, 9:00 AM to 6:00 PM — Sunday is usually off. Best bet before dropping by for a walk-in is to give 044 6644 0666 a quick ring or email info@inetcsc.com.",
    "hindi": "हाँ देखो, हमारा ऑफिस और फ़ोन (044 6644 0666) सोमवार से शनिवार, सुबह 9 से शाम 6 बजे तक खुला रहता है — संडे ऑफ रहता है। वॉक-इन के लिए आने से पहले एक बार 044 6644 0666 पर कॉल कर लेना या info@inetcsc.com पर मेल डाल देना।",
    "tamil": "ஆமாங்க, நம்ம ஆபீஸ் அப்புறம் போன் (044 6644 0666) திங்கள் முதல் சனி வரை காலை 9:00 மணியிலிருந்து சாயங்காலம் 6:00 மணி வரைக்கும் திறந்திருக்கும் — ஞாயிற்றுக்கிழமை லீவ்ங்க. நேர்ல வர்றதுக்கு முன்னாடி 044 6644 0666-க்கு கால் பண்ணிட்டு வாங்க!",
    "tanglish": "Aama, namma office matrum phone (044 6644 0666) Monday to Saturday, 9:00 AM to 6:00 PM varai irukku — Sunday regular hours illa. Walk-in varradhukku munnadi 044 6644 0666-ku oru call pannunga illana info@inetcsc.com-ku mail pottudunga.",
}

_SPECIFIC_QUERY_BYPASS_PATTERN = re.compile(
    r"\b(?:salary|ctc|package|fee|cost|price)\b",
    re.IGNORECASE,
)

_CLARIFICATION_FALLBACKS: Dict[str, str] = {
    "english": "Sorry, I didn't quite catch that! Hit me up about I-NET office timings, services, openings, or contact details — or just ring 044 6644 0666.",
    "hindi": "अरे सॉरी यार, मैं ठीक से समझ नहीं पाया! तुम I-NET के ऑफिस टाइमिंग, सर्विसेज, जॉब्स या कॉन्टैक्ट के बारे में पूछ सकते हो, या सीधे 044 6644 0666 पर कॉल कर लो।",
    "tamil": "சாரிங்க, நீங்க கேட்டது சரியாப் புரியல! I-NET ஆபீஸ் டைமிங், சேவைகள், வேலைவாய்ப்பு பத்தி கேளுங்க — இல்லன்னா 044 6644 0666-க்கு கால் பண்ணுங்க.",
    "tanglish": "Sorry boss, neenga sonnadhu sariya puriyala! I-NET office timing, services, illana careers pathi free-ah kelunga, illana 044 6644 0666-la contact pannunga.",
}


_AI_PREAMBLE_PATTERN = re.compile(
    r"^\s*(?:as an ai(?: language model)?[,:]?\s*|i am an ai(?: assistant| language model)?[.,:]?\s*|"
    r"certainly[,!.]\s*(?:here(?:'s| is)[^:]*:\s*)?)",
    re.IGNORECASE,
)
_MARKDOWN_BOLD_PATTERN = re.compile(r"\*\*([^*]+)\*\*|\*([^*]+)\*|`([^`]+)`")


def _humanize_spoken_reply(text: str) -> str:
    """Clean markdown/robotic preambles so replies sound like natural human speech."""
    cleaned = (text or "").strip()
    if not cleaned:
        return cleaned
    cleaned = _AI_PREAMBLE_PATTERN.sub("", cleaned).strip()
    cleaned = _MARKDOWN_BOLD_PATTERN.sub(lambda m: m.group(1) or m.group(2) or m.group(3) or "", cleaned)
    lines = [re.sub(r"^\s*(?:[-*]|\d+[.)])\s+", "", ln).strip() for ln in cleaned.splitlines()]
    joined = ", ".join(ln for ln in lines if ln)
    return re.sub(r"\s{2,}", " ", joined).strip()


def _has_excessive_repetition(text: str) -> bool:
    words = re.findall(r"[\w\u0B80-\u0BFF\u0900-\u097F]+", (text or "").lower())
    if len(words) < 4:
        return False
    consec = 1
    for idx in range(1, len(words)):
        if words[idx] == words[idx - 1]:
            consec += 1
            if consec >= 3:
                return True
        else:
            consec = 1
    counts: Dict[str, int] = {}
    for w in words:
        if len(w) >= 3 and not w.isdigit():
            counts[w] = counts.get(w, 0) + 1
            if counts[w] >= 4 and len(words) <= 35:
                return True
    return False


def _sanitize_or_fallback_local_reply(
    ai_reply: str,
    target_language: str,
    settings: ProviderSettings,
) -> str:
    cleaned = _humanize_spoken_reply(ai_reply)
    if settings.provider == "local_qwen" and _has_excessive_repetition(cleaned):
        logger.warning("Caught repetitive local_qwen output; returning grounded clarification.")
        return _CLARIFICATION_FALLBACKS.get(target_language, _CLARIFICATION_FALLBACKS["english"])
    return cleaned or ai_reply


def _match_local_kb_fastpath(
    cleaned_message: str,
    target_language: str,
    kb_meta: Dict[str, Any],
) -> Optional[str]:
    if kb_meta.get("used_fallback") or len(cleaned_message) > 160:
        return None
    if _REGIONAL_DETAIL_PATTERN.search(cleaned_message):
        return None
    if _SPECIFIC_QUERY_BYPASS_PATTERN.search(cleaned_message):
        return None
    headings = kb_meta.get("headings") or []
    if not headings:
        return None

    lowered = cleaned_message.lower()
    top_heading = str(headings[0])
    if _SCHEDULE_QUERY_PATTERN.search(cleaned_message) and (
        "10. Contact" in top_heading or "9. Careers" in top_heading
    ):
        return _SCHEDULE_HOURS_REPLIES.get(target_language, _SCHEDULE_HOURS_REPLIES["english"])

    if "corpzee" in lowered:
        for prefix, lang_map in _LOCAL_KB_FASTPATH_REPLIES:
            if "D. Digital Platforms" in prefix:
                return lang_map.get(target_language, lang_map["english"])

    if (
        any(w in lowered for w in ("service", "services", "seva", "sevai", "sevaigal", "சேவை", "सेवा"))
        and not any(w in lowered for w in ("election", "exam", "biometric", "aadhaar", "cctv", "surveillance", "smart city", "analytics"))
    ):
        for prefix, lang_map in _LOCAL_KB_FASTPATH_REPLIES:
            if prefix == "2. Core Services & Solutions":
                return lang_map.get(target_language, lang_map["english"])

    for prefix, lang_map in _LOCAL_KB_FASTPATH_REPLIES:
        if prefix in top_heading:
            return lang_map.get(target_language, lang_map["english"])
    return None


def _get_cache_ttl_seconds() -> float:
    raw = os.getenv("AI_RESPONSE_CACHE_SECONDS", "300").strip()
    try:
        return max(0.0, float(raw))
    except ValueError:
        return 300.0


def _normalize_cache_query(message: str) -> str:
    cleaned = _CACHE_PUNCT_PATTERN.sub(" ", message.strip().lower())
    stripped = _CACHE_FILLER_PATTERN.sub(" ", cleaned)
    normalized = re.sub(r"\s+", " ", stripped).strip()
    return normalized or re.sub(r"\s+", " ", cleaned).strip()


def _store_cache_entry(
    cache_key: Tuple[Any, ...],
    cache_ttl: float,
    reply_text: str,
    final_language: str,
) -> None:
    if cache_ttl <= 0 or not reply_text:
        return
    if len(_RESPONSE_CACHE) >= _MAX_CACHE_ENTRIES:
        oldest_key = next(iter(_RESPONSE_CACHE))
        _RESPONSE_CACHE.pop(oldest_key, None)
    _RESPONSE_CACHE[cache_key] = (time.monotonic(), reply_text, final_language)


def _prepare_turn(
    customer_message: str,
    language: Optional[str] = None,
) -> Dict[str, Any]:
    cleaned_message = validate_customer_message(customer_message)
    normalized_language = normalize_language(language)
    detected_language, is_mixed = analyze_language(cleaned_message)
    target_language = normalized_language or detected_language

    instant_reply = _instant_courtesy_reply(cleaned_message, target_language)
    if instant_reply:
        logger.info("Fast greeting reply | language=%s | elapsed=0.000s", target_language)
        return {
            "immediate": {
                "success": True,
                "detected_language": detect_response_language(instant_reply, target_language),
                "ai_response": instant_reply,
            }
        }

    try:
        settings: ProviderSettings = get_provider_settings()
    except ProviderConfigError as exc:
        raise AIConfigurationError(str(exc)) from exc

    cache_ttl = _get_cache_ttl_seconds()
    kb_enabled = _is_kb_enabled()
    cache_key: Tuple[Any, ...] = (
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
                "immediate": {
                    "success": True,
                    "detected_language": cached_lang,
                    "ai_response": cached_reply,
                }
            }
        _RESPONSE_CACHE.pop(cache_key, None)

    kb_context: Optional[str] = None
    kb_meta: Dict[str, Any] = {}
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

        if _is_local_kb_fastpath_enabled(settings):
            fast_kb_reply = _match_local_kb_fastpath(cleaned_message, target_language, kb_meta)
            if fast_kb_reply:
                logger.info(
                    "Local KB fastpath | language=%s | heading=%s | elapsed=0.000s",
                    target_language,
                    (kb_meta.get("headings") or [""])[0],
                )
                verified_lang = detect_response_language(fast_kb_reply, target_language)
                _store_cache_entry(cache_key, cache_ttl, fast_kb_reply, verified_lang)
                return {
                    "immediate": {
                        "success": True,
                        "detected_language": verified_lang,
                        "ai_response": fast_kb_reply,
                    }
                }
            if (
                kb_meta.get("used_fallback")
                and target_language in {"hindi", "tamil"}
                and "0.5b" in settings.model.lower()
            ):
                fallback_msg = _CLARIFICATION_FALLBACKS.get(
                    target_language, _CLARIFICATION_FALLBACKS["english"]
                )
                return {
                    "immediate": {
                        "success": True,
                        "detected_language": target_language,
                        "ai_response": fallback_msg,
                    }
                }

    messages = _build_chat_messages(
        cleaned_message=cleaned_message,
        target_language=target_language,
        is_mixed=is_mixed,
        kb_context=kb_context,
    )
    return {
        "immediate": None,
        "cleaned_message": cleaned_message,
        "target_language": target_language,
        "settings": settings,
        "cache_ttl": cache_ttl,
        "cache_key": cache_key,
        "messages": messages,
    }


def _map_provider_error(exc: Exception) -> AIEngineError:
    if isinstance(exc, ProviderConfigError):
        return AIConfigurationError(str(exc))
    if isinstance(exc, ProviderRateLimitError):
        return AIRateLimitError(str(exc))
    if isinstance(exc, ProviderTimeoutError):
        return AITimeoutError(str(exc))
    return AIServiceUnavailableError(str(exc))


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
    prep = _prepare_turn(customer_message, language=language)
    if prep["immediate"] is not None:
        return prep["immediate"]

    settings: ProviderSettings = prep["settings"]
    target_language: str = prep["target_language"]

    try:
        ai_reply, generation_s = await call_chat_provider(
            messages=prep["messages"],
            user_query=prep["cleaned_message"],
            target_language=target_language,
            settings=settings,
        )
    except ProviderError as exc:
        raise _map_provider_error(exc) from exc

    logger.info(
        "AI inference | provider=%s | model=%s | generation_time=%.3fs",
        settings.provider,
        settings.model,
        generation_s,
    )

    ai_reply = _sanitize_or_fallback_local_reply(ai_reply, target_language, settings)
    final_language = detect_response_language(ai_reply, target_language)
    _store_cache_entry(prep["cache_key"], prep["cache_ttl"], ai_reply, final_language)

    return {
        "success": True,
        "detected_language": final_language,
        "ai_response": ai_reply,
    }


async def stream_ai_response(
    customer_message: str,
    language: Optional[str] = None,
    conversation_history: Optional[Sequence[Dict[str, str]]] = None,
) -> AsyncIterator[Dict[str, Any]]:
    """
    Async event generator yielding `{"type": "delta", "text": ...}` chunks and
    a final `{"type": "done", "ai_response": ..., "detected_language": ..., "success": True}`.
    """
    _ = conversation_history
    prep = _prepare_turn(customer_message, language=language)
    if prep["immediate"] is not None:
        imm = prep["immediate"]
        yield {
            "type": "done",
            "ai_response": imm["ai_response"],
            "detected_language": imm["detected_language"],
            "success": True,
        }
        return

    settings: ProviderSettings = prep["settings"]
    target_language: str = prep["target_language"]
    collected: List[str] = []
    generation_s = 0.0

    try:
        async for piece, elapsed in stream_chat_provider(
            messages=prep["messages"],
            user_query=prep["cleaned_message"],
            target_language=target_language,
            settings=settings,
        ):
            if piece:
                collected.append(piece)
                yield {"type": "delta", "text": piece}
            if elapsed is not None:
                generation_s = elapsed
    except ProviderError as exc:
        raise _map_provider_error(exc) from exc

    ai_reply = "".join(collected).strip()
    if not ai_reply:
        raise AIServiceUnavailableError("AI provider returned an empty response.")

    logger.info(
        "AI inference (stream) | provider=%s | model=%s | generation_time=%.3fs",
        settings.provider,
        settings.model,
        generation_s,
    )

    ai_reply = _sanitize_or_fallback_local_reply(ai_reply, target_language, settings)
    final_language = detect_response_language(ai_reply, target_language)
    _store_cache_entry(prep["cache_key"], prep["cache_ttl"], ai_reply, final_language)

    yield {
        "type": "done",
        "ai_response": ai_reply,
        "detected_language": final_language,
        "success": True,
    }
