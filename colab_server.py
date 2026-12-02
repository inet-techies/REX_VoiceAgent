"""
colab_server.py - Google Colab Gemma 3 4B FastAPI Server with In-RAM KB Retrieval

Ready to paste into your Google Colab notebook (after `gemma_processor` and
`gemma_model` are loaded) and versioned alongside D:\\REX_VoiceAgent.

Features:
1. Loads `/content/knowledge_base/inet_knowledge.md` (and any sibling `.md`/`.txt`
   knowledge files if present) into RAM ONCE when the server starts.
2. Zero disk reads on `/chat` requests.
3. Precomputes subsection chunks and an in-RAM TF-IDF + keyword index with
   English, Tamil, Tanglish, and Hindi cross-lingual query expansion.
4. Injects only the top relevant chunks (never the full KB) into Gemma's prompt.
5. Preserves `/health` and Bearer-authenticated `/chat` contracts cleanly.
6. Logs retrieval timing and Gemma generation timing separately without
   ever logging API tokens.
"""

from __future__ import annotations

from collections import Counter
from contextlib import asynccontextmanager
from dataclasses import dataclass
import logging
import math
import os
from pathlib import Path
import re
import secrets
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from fastapi import Depends, FastAPI, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from google.colab import userdata
from pydantic import BaseModel
import torch


# ---------------------------------------------------------------------------
# Logging Configuration (Logs retrieval & generation timings separately)
# ---------------------------------------------------------------------------

logger = logging.getLogger("rex_colab_api")
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(
        logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    )
    logger.addHandler(_handler)
logger.setLevel(logging.INFO)
logger.propagate = False


# ---------------------------------------------------------------------------
# Configuration & Multilingual Helpers
# ---------------------------------------------------------------------------

KB_PATH = Path(os.getenv("REX_KB_PATH", "/content/knowledge_base/inet_knowledge.md"))
MAX_RETRIEVED_CHARS = 2000
TOP_K_CHUNKS = 2
LARGE_SECTION_SPLIT_CHARS = 1200
MIN_RELEVANCE_SCORE = 0.16

_TAMIL_WORD_PATTERN = re.compile(r"[\u0B80-\u0BFF]+")
_HINDI_WORD_PATTERN = re.compile(r"[\u0900-\u097F]+")
_LATIN_WORD_PATTERN = re.compile(r"[a-zA-Z]+")
_TOKEN_PATTERN = re.compile(r"[a-z0-9]+")

_TANGLISH_KEYWORDS: Set[str] = {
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

_NEUTRAL_DOMAIN_TOKENS: Set[str] = {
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

_STOPWORDS: Set[str] = {
    "a", "an", "and", "any", "are", "as", "at", "be", "been", "being", "but",
    "by", "can", "did", "do", "does", "for", "from", "had", "has", "have",
    "how", "i", "if", "in", "into", "is", "it", "its", "just", "me", "more",
    "my", "no", "not", "of", "on", "only", "or", "other", "our", "please",
    "so", "some", "still", "such", "tell", "than", "that", "the", "their",
    "them", "then", "there", "these", "they", "this", "to", "too", "us",
    "very", "was", "we", "were", "what", "when", "where", "which", "who",
    "whom", "whose", "will", "with", "would", "yet", "you", "your",
    # Generic company-name tokens excluded from expansion so specific topics rank cleanly
    "inet", "net", "secure", "labs", "pvt", "ltd",
}

_PLURAL_NORMALIZATIONS: Dict[str, str] = {
    "services": "service",
    "solutions": "solution",
    "offices": "office",
    "locations": "location",
    "projects": "project",
    "positions": "position",
    "openings": "opening",
    "careers": "career",
    "certifications": "certification",
    "partners": "partner",
    "events": "event",
    "clients": "client",
    "employees": "employee",
    "systems": "system",
    "elections": "election",
    "exams": "exam",
    "examinations": "examination",
    "records": "record",
    "cities": "city",
    "agencies": "agency",
    "companies": "company",
    "leaders": "leader",
    "directors": "director",
    "centers": "center",
    "centres": "center",
    "testimonials": "testimonial",
    "reviews": "review",
}

# Cross-lingual cue -> canonical English search terms for in-RAM TF-IDF + keyword matching.
_CROSS_LINGUAL_EXPANSIONS: Sequence[Tuple[Tuple[str, ...], str]] = (
    (
        (
            "overview", "about", "company", "founded", "established", "started",
            "when", "iso", "certification", "mission", "vision", "values",
            "turnover", "statistics", "employees", "states", "citizens",
            "நிறுவன", "தொடங்க", "எப்போது", "பற்றி", "நிறுவப்பட்டது", "சான்றிதழ்",
            "niruvanam", "eppo", "eppothu", "pathi", "pathina", "pannanga",
            "कंपनी", "कब", "शुरू", "स्थापना", "स्थापित", "बारे", "मिशन", "विजन",
        ),
        "company overview founded established 2008 chennai iso 27001 certification mission vision statistics",
    ),
    (
        (
            "ceo", "founder", "director", "md", "managing", "leader",
            "leadership", "management", "team", "vp", "head", "chief",
            "தலைவ", "நிறுவனர்", "யார்", "நிர்வாக", "இயக்குநர்", "குழு",
            "yaar", "yaaru", "thalaivar",
            "संस्थापक", "सीईओ", "कौन", "निदेशक", "प्रमुख", "नेतृत्व", "टीम",
        ),
        "leadership team founder ceo managing director gajapathy chakaravarthy prabakar natarajan",
    ),
    (
        (
            "contact", "email", "mail", "phone", "call", "number", "address",
            "office", "location", "headquarters", "hq", "branch", "reach",
            "chennai", "bangalore", "trichy", "kannur", "sultanpur", "chitrakoot",
            "தொடர்பு", "முகவரி", "அலுவலக", "எண்", "மின்னஞ்சல்", "எங்கே", "போன்",
            "enga", "engae", "iruku", "irukku", "mugavari", "number",
            "संपर्क", "पता", "ऑफिस", "कार्यालय", "फ़ोन", "फोन", "ईमेल", "नंबर", "कहाँ",
        ),
        "contact information office location headquarters address email inetcsc phone 044 6644 0666 chennai arumbakkam",
    ),
    (
        (
            "service", "solution", "surveillance", "cctv", "analytics", "vision",
            "biometric", "aadhaar", "pan", "corpzee", "portal", "website",
            "election", "exam", "examination", "smart city", "utility", "bill",
            "சேவை", "தேர்தல்", "தேர்வு", "போர்ட்டல்", "கண்காணிப்பு",
            "sevai", "sevaigal", "portal",
            "सेवा", "सेवाएं", "चुनाव", "परीक्षा", "निगरानी", "पोर्टल",
        ),
        "core service solution corpzee portal surveillance video analytics biometric election oversight examination smart city",
    ),
    (
        (
            "project", "case", "vms", "vts", "evm", "frs", "csc", "paccs",
            "pds", "land", "telemedicine", "sdc", "sdwan", "iot", "mamallapuram",
            "திட்ட", "திட்டங்கள்",
            "thittam",
            "प्रोजेक्ट", "परियोजना", "परियोजनाएं",
        ),
        "major project case study election monitoring egovernance infrastructure vms frs csc telemedicine sdwan",
    ),
    (
        (
            "career", "job", "hiring", "position", "opening", "vacancy",
            "apply", "engineer", "designer", "manager", "salary", "pay",
            "வேலை", "பணி", "சம்பளம்", "நியமனம்",
            "velai", "velaivaipu",
            "नौकरी", "करियर", "भर्ती", "पद", "वेतन", "सैलरी",
        ),
        "career open position full time hiring senior full stack engineer ai ml ui ux designer project manager",
    ),
    (
        (
            "partner", "client", "sbi", "npci", "uidai", "eci", "axis", "bbps",
            "பங்குதார", "வாடிக்கையாளர்",
            "पार्टनर", "साझेदार", "ग्राहक",
        ),
        "strategic partner trusted institution government digital india eci uidai npci bbps sbi axis bank",
    ),
    (
        (
            "roadmap", "timeline", "2035", "history", "future",
            "வளர்ச்சி", "வரலாறு",
            "रोडमैप", "इतिहास",
        ),
        "company roadmap timeline 2008 growth phase service network 2035",
    ),
    (
        (
            "culture", "event", "umagine", "ignite", "pongal", "women", "tiam", "summit",
            "நிகழ்வு", "கலாச்சாரம்",
            "कार्यक्रम", "इवेंट", "कल्चर", "संस्कृति",
        ),
        "people culture event umagine ignite pongal summit conference",
    ),
    (
        (
            "why", "choose", "edge", "advantage", "noc", "soc", "24",
            "ஏன்", "சிறப்பு", "பாதுகாப்பு",
            "क्यों", "विशेषता", "सुरक्षा",
        ),
        "why choose inet edge government expertise rapid deployment data security iso 27001 24 noc soc",
    ),
    (
        (
            "testimonial", "review", "feedback",
            "கருத்து", "பாராட்டு",
            "समीक्षा", "प्रतिक्रिया",
        ),
        "client testimonial review institutional governance",
    ),
)

_CONTACT_FALLBACK_SNIPPET = (
    "Official I-NET Contact (suggest if requested details are unavailable): "
    "Email: info@inetcsc.com | Phone: 044 6644 0666 (Mon-Sat, 9:00 AM - 6:00 PM) | "
    "HQ: 914, Poonamallee High Rd, Arumbakkam, Chennai, TN - 600106"
)

DEFAULT_SYSTEM_PROMPT = """
You are REX_VoiceAgent, the multilingual AI voice assistant for I-NET Secure Labs Pvt. Ltd. (i-NET).

CRITICAL LANGUAGE RULE:
- Always reply STRICTLY in the exact Customer language instructed below (english, tamil, tanglish, or hindi).
- Never switch to another language or add bilingual English translations.
- Keep responses brief (1 to 3 short spoken-friendly sentences).

CONTENT RULES:
- Casual greetings/thanks (hi, hello, vanakkam, namaste): reply warmly in 1 short sentence in the Customer language without disclaimers.
- Company questions: use ONLY the provided Knowledge Base context; never invent facts, prices, or salaries. If missing, politely refer to info@inetcsc.com or 044 6644 0666 in the Customer language.
- Order/support queries: help politely in the Customer language and ask for an Order ID when needed without inventing live status.
""".strip()

_CASUAL_GREETING_PATTERN = re.compile(
    r"^\s*(?:hi+|hello+|hey+|hlo|greetings|good\s+(?:morning|afternoon|evening)|"
    r"vanakkam|vanakam|namaste|namaskar|thanks|thank\s+you|nandri|nanri|"
    r"bye|goodbye|ok|okay|வணக்கம்|நன்றி|नमस्ते|नमस्कार|धन्यवाद)"
    r"(?:\s+(?:hi+|hello+|hey+|rex|sir|madam|there|team|friend))*\s*[!.,?]*\s*$",
    re.IGNORECASE,
)


def _is_casual_greeting(query: str) -> bool:
    """Return True when the input is purely a short greeting, acknowledgment, or thanks."""
    return bool(_CASUAL_GREETING_PATTERN.match(query or ""))


def build_language_instruction(target_language: str, is_mixed: bool = False) -> str:
    """Return strict model instructions anchoring output to target_language."""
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


def analyze_language(message: str) -> Tuple[str, bool]:
    """Detect dominant (language, is_mixed) from the customer query across Tamil, Hindi, Tanglish, English."""
    tamil_words = _TAMIL_WORD_PATTERN.findall(message)
    hindi_words = _HINDI_WORD_PATTERN.findall(message)
    latin_words = [w.lower() for w in _LATIN_WORD_PATTERN.findall(message)]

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
    """Detect English, Tamil, Tanglish, or Hindi from the incoming customer query."""
    lang, _ = analyze_language(message)
    return lang


def _tokenize_english(text: str) -> List[str]:
    """Tokenize lowercase Latin/numeric terms with light plural normalization."""
    tokens: List[str] = []
    for raw in _TOKEN_PATTERN.findall(text.lower()):
        tok = _PLURAL_NORMALIZATIONS.get(raw, raw)
        if len(tok) <= 1 or tok in _STOPWORDS:
            continue
        tokens.append(tok)
    return tokens


def _expand_multilingual_query(query: str) -> Tuple[List[str], List[str]]:
    """
    Extract raw English query tokens and multilingual expansion tokens
    covering English, Tamil, Tanglish, and Hindi stems/terms.
    """
    lowered = query.lower()
    raw_tokens = _tokenize_english(lowered)
    expanded_tokens: List[str] = []

    for cues, target_terms in _CROSS_LINGUAL_EXPANSIONS:
        matched = False
        for cue in cues:
            if cue.isascii():
                if re.search(rf"\b{re.escape(cue)}\w*\b", lowered):
                    matched = True
                    break
            elif cue in lowered:
                matched = True
                break
        if matched:
            expanded_tokens.extend(_tokenize_english(target_terms))

    return raw_tokens, expanded_tokens


# ---------------------------------------------------------------------------
# In-RAM Knowledge Chunk Index & Retriever (Loaded Once on Startup)
# ---------------------------------------------------------------------------

@dataclass
class KnowledgeChunk:
    chunk_id: int
    source_name: str
    section_heading: str
    heading: str
    text: str
    heading_tokens: Set[str]
    body_tokens: Set[str]
    norm_tfidf: Dict[str, float]


def _split_markdown_chunks(markdown_text: str, source_name: str) -> List[KnowledgeChunk]:
    """
    Split a structured markdown document into cohesive, self-contained chunks.

    Sections under LARGE_SECTION_SPLIT_CHARS stay intact (keeping e.g. all offices
    or all leaders together); larger multi-topic sections split at `### ` subheadings
    with their parent `## ` heading preserved for context and TF-IDF weighting.
    """
    raw_blocks = re.split(r"(?m)^(?=## )", markdown_text.strip())
    chunks: List[KnowledgeChunk] = []
    next_id = 0

    for block in raw_blocks:
        cleaned = re.sub(r"(?:\n+\s*---\s*)+$", "", block.strip()).strip()
        if not cleaned.startswith("## "):
            continue
        section_heading = cleaned.splitlines()[0].lstrip("#").strip()

        if len(cleaned) <= LARGE_SECTION_SPLIT_CHARS or "\n### " not in cleaned:
            chunks.append(
                KnowledgeChunk(
                    chunk_id=next_id,
                    source_name=source_name,
                    section_heading=section_heading,
                    heading=section_heading,
                    text=cleaned,
                    heading_tokens=set(_tokenize_english(section_heading)),
                    body_tokens=set(_tokenize_english(cleaned)),
                    norm_tfidf={},
                )
            )
            next_id += 1
            continue

        sub_parts = re.split(r"(?m)^(?=### )", cleaned)
        for idx, sub in enumerate(sub_parts):
            sub_clean = sub.strip()
            if not sub_clean:
                continue
            if idx == 0:
                heading = section_heading
                chunk_text = sub_clean
            else:
                sub_title = sub_clean.splitlines()[0].lstrip("#").strip()
                heading = f"{section_heading} > {sub_title}"
                chunk_text = f"## {section_heading}\n{sub_clean}"

            chunks.append(
                KnowledgeChunk(
                    chunk_id=next_id,
                    source_name=source_name,
                    section_heading=section_heading,
                    heading=heading,
                    text=chunk_text,
                    heading_tokens=set(_tokenize_english(heading)),
                    body_tokens=set(_tokenize_english(chunk_text)),
                    norm_tfidf={},
                )
            )
            next_id += 1

    return chunks


class InMemoryKnowledgeRetriever:
    """
    Precomputes and stores knowledge chunks and sparse TF-IDF vectors in RAM.
    Reads disk strictly once during startup; `/chat` queries use RAM only.
    """

    def __init__(self, primary_path: Path) -> None:
        self.primary_path = primary_path
        self.loaded: bool = False
        self.loaded_files: List[str] = []
        self.chunks: List[KnowledgeChunk] = []
        self.idf: Dict[str, float] = {}
        self.overview_chunk: Optional[KnowledgeChunk] = None

    def load_once(self) -> float:
        """Read knowledge file(s) from disk once and build the in-RAM TF-IDF index."""
        if self.loaded:
            return 0.0

        t0 = time.perf_counter()
        target = self.primary_path
        candidate_files: List[Path] = []

        if target.exists() and target.is_file():
            candidate_files.append(target)
            # Load any sibling .md/.txt knowledge files in the same folder once at startup
            for extra in sorted(target.parent.iterdir()):
                if (
                    extra.is_file()
                    and extra != target
                    and extra.suffix.lower() in {".md", ".txt"}
                    and not extra.name.startswith(".")
                ):
                    candidate_files.append(extra)
        elif target.exists() and target.is_dir():
            for f in sorted(target.iterdir()):
                if f.is_file() and f.suffix.lower() in {".md", ".txt"} and not f.name.startswith("."):
                    candidate_files.append(f)
        else:
            logger.warning("Knowledge base file not found at %s", target)
            self.loaded = True
            return time.perf_counter() - t0

        parsed_chunks: List[KnowledgeChunk] = []
        for path in candidate_files:
            try:
                content = path.read_text(encoding="utf-8")
                if not content.strip():
                    continue
                file_chunks = _split_markdown_chunks(content, source_name=path.name)
                for chunk in file_chunks:
                    chunk.chunk_id = len(parsed_chunks)
                    parsed_chunks.append(chunk)
                self.loaded_files.append(path.name)
            except (OSError, UnicodeDecodeError) as exc:
                logger.warning("Failed to read KB file %s (%s)", path.name, type(exc).__name__)

        self.chunks = parsed_chunks
        self._build_tfidf_index()
        self.overview_chunk = next(
            (c for c in self.chunks if c.section_heading.startswith("1.")),
            self.chunks[0] if self.chunks else None,
        )
        self.loaded = True
        elapsed = time.perf_counter() - t0
        logger.info(
            "Knowledge base loaded into RAM once | files=%s | chunks=%d | vocab=%d | load_time=%.4fs (%.2fms)",
            self.loaded_files,
            len(self.chunks),
            len(self.idf),
            elapsed,
            elapsed * 1000.0,
        )
        return elapsed

    def _build_tfidf_index(self) -> None:
        """Precompute smoothed IDF and L2-normalized sparse TF-IDF vectors in RAM."""
        n_docs = len(self.chunks)
        if n_docs == 0:
            self.idf = {}
            return

        doc_freq: Counter[str] = Counter()
        chunk_term_counts: List[Counter[str]] = []

        for chunk in self.chunks:
            # Give heading terms extra weight in the chunk representation
            counts = Counter(_tokenize_english(chunk.text))
            for h_tok in _tokenize_english(chunk.heading):
                counts[h_tok] += 2
            chunk_term_counts.append(counts)
            for term in counts.keys():
                doc_freq[term] += 1

        self.idf = {
            term: math.log((1.0 + n_docs) / (1.0 + df)) + 1.0
            for term, df in doc_freq.items()
        }

        for chunk, counts in zip(self.chunks, chunk_term_counts):
            weights: Dict[str, float] = {}
            sq_sum = 0.0
            for term, tf in counts.items():
                w = (1.0 + math.log(tf)) * self.idf[term]
                weights[term] = w
                sq_sum += w * w
            norm = math.sqrt(sq_sum) or 1.0
            chunk.norm_tfidf = {term: val / norm for term, val in weights.items()}

    def retrieve(
        self,
        query: str,
        top_k: int = TOP_K_CHUNKS,
        max_chars: int = MAX_RETRIEVED_CHARS,
    ) -> Tuple[str, Dict[str, Any]]:
        """
        Retrieve only the top-k relevant chunks from RAM without touching disk.
        Returns (formatted_context, metadata).
        """
        if not self.loaded:
            self.load_once()

        if not self.chunks:
            return (
                "Knowledge base unavailable; do not invent company facts and advise contacting info@inetcsc.com or 044 6644 0666.",
                {"chunk_count": 0, "headings": [], "used_fallback": True},
            )

        raw_tokens, expanded_tokens = _expand_multilingual_query(query)
        q_counts: Counter[str] = Counter()
        for tok in raw_tokens:
            q_counts[tok] += 1.5
        for tok in expanded_tokens:
            q_counts[tok] += 1.0

        raw_set = set(raw_tokens)
        default_idf = math.log(1.0 + len(self.chunks)) + 1.0
        q_weights: Dict[str, float] = {}
        q_sq = 0.0
        for tok, qtf in q_counts.items():
            tf_weight = 1.0 + math.log(qtf)
            if tok in self.idf:
                w = tf_weight * self.idf[tok]
                q_weights[tok] = w
                q_sq += w * w
            else:
                # Include out-of-vocabulary query words in norm so unrelated queries don't inflate cosine
                oov_w = tf_weight * default_idf
                q_sq += oov_w * oov_w
        q_norm = math.sqrt(q_sq) or 1.0
        norm_query = {tok: w / q_norm for tok, w in q_weights.items()}

        scored: List[Tuple[float, int, KnowledgeChunk]] = []
        for chunk in self.chunks:
            cosine = 0.0
            for tok, qw in norm_query.items():
                cw = chunk.norm_tfidf.get(tok)
                if cw:
                    cosine += qw * cw

            # Extra precision bonus for direct literal query words in body/heading
            raw_body_hits = len(raw_set & chunk.body_tokens)
            raw_head_hits = len(raw_set & chunk.heading_tokens)
            keyword_bonus = (0.08 * raw_body_hits) + (0.16 * raw_head_hits)

            total_score = cosine + keyword_bonus
            # Require either domain expansion, heading match, >=2 matching words, or high cosine
            if (
                not expanded_tokens
                and raw_head_hits == 0
                and raw_body_hits < 2
                and total_score < 0.28
            ):
                total_score = 0.0
            scored.append((total_score, -chunk.chunk_id, chunk))

        scored.sort(reverse=True)
        strong_hits = [item for item in scored if item[0] >= MIN_RELEVANCE_SCORE][:top_k]

        if not strong_hits and self.overview_chunk is not None:
            # No strong domain overlap -> send minimal overview + contact fallback only
            compact_overview = self.overview_chunk.text[:750].rsplit("\n", 1)[0].rstrip()
            context = f"{compact_overview}\n\n{_CONTACT_FALLBACK_SNIPPET}"[:max_chars]
            return context, {
                "chunk_count": 1,
                "headings": [self.overview_chunk.heading],
                "used_fallback": True,
            }

        selected_blocks: List[str] = []
        selected_headings: List[str] = []
        total_len = 0
        contact_included = False
        budget = max(400, max_chars - len(_CONTACT_FALLBACK_SNIPPET) - 4)

        for _, _, chunk in strong_hits:
            remaining = budget - total_len
            if remaining < 220 and selected_blocks:
                break
            piece = (
                chunk.text
                if len(chunk.text) <= remaining
                else (chunk.text[:remaining].rsplit("\n", 1)[0].rstrip() or chunk.text[:remaining])
            )
            selected_blocks.append(piece)
            selected_headings.append(chunk.heading)
            total_len += len(piece) + 2
            if chunk.section_heading.startswith("10."):
                contact_included = True

        if not contact_included:
            selected_blocks.append(_CONTACT_FALLBACK_SNIPPET)

        formatted = "\n\n".join(selected_blocks)[:max_chars]
        return formatted, {
            "chunk_count": len(selected_headings),
            "headings": selected_headings,
            "used_fallback": False,
        }


# Instantiate and load knowledge base into RAM once at server startup
kb_retriever = InMemoryKnowledgeRetriever(primary_path=KB_PATH)
kb_retriever.load_once()


@asynccontextmanager
async def lifespan(app_instance: FastAPI):
    kb_retriever.load_once()
    model_obj = globals().get("gemma_model")
    if model_obj is not None:
        try:
            first_param = next(model_obj.parameters())
            dtype_str = str(first_param.dtype)
            dev_map = getattr(model_obj, "hf_device_map", None)
            gpu_name = (
                torch.cuda.get_device_name(0)
                if getattr(torch, "cuda", None) and torch.cuda.is_available()
                else "cpu"
            )
            logger.info(
                "Gemma runtime device check | gpu=%s | dtype=%s | param_device=%s | hf_device_map=%s",
                gpu_name,
                dtype_str,
                first_param.device,
                dev_map,
            )
        except Exception as exc:
            logger.warning("Could not inspect gemma_model device check (%s)", type(exc).__name__)
    yield


# ---------------------------------------------------------------------------
# FastAPI App & Authentication (Preserved Contract)
# ---------------------------------------------------------------------------

app = FastAPI(title="REX Gemma API", lifespan=lifespan)

REX_API_TOKEN = userdata.get("REX_API_TOKEN")

if not REX_API_TOKEN:
    raise ValueError("REX_API_TOKEN secret not found!")

security = HTTPBearer()


def verify_token(
    credentials: HTTPAuthorizationCredentials = Depends(security),
):
    if not secrets.compare_digest(credentials.credentials, REX_API_TOKEN):
        raise HTTPException(status_code=401, detail="Invalid API token")
    return True


class ChatRequest(BaseModel):
    message: str
    max_new_tokens: int = 150


class ChatResponse(BaseModel):
    response: str
    response_time: float


def _build_grounded_prompt(raw_message: str) -> Tuple[str, str, Dict[str, Any]]:
    """
    Extract the customer query for retrieval, fetch only top relevant chunks
    from RAM, and build the final prompt preserving multilingual rules.
    Supports both Windows-formatted prompts (`Customer message: ...`) and raw queries.
    """
    # Strip any legacy pre-injected KB block if an older client sent one
    cleaned_input = re.sub(
        r"I-NET Secure Labs Knowledge Base Context:.*?(?=\n\nCustomer language:|\n\nCustomer message:|$)",
        "",
        raw_message,
        flags=re.DOTALL,
    ).strip()

    lang_match = re.search(r"(?im)^Customer language:\s*([a-zA-Z_-]+)\s*$", cleaned_input)
    instr_match = re.search(r"(?im)^Language instruction:\s*(.+)$", cleaned_input)
    msg_marker = "Customer message:"

    if msg_marker in cleaned_input:
        before_msg, after_msg = cleaned_input.rsplit(msg_marker, 1)
        customer_query = after_msg.strip()
        prefix_cleaned = re.sub(
            r"(?im)^(?:Customer language|Language instruction):.*$",
            "",
            before_msg,
        ).strip()
        detected_lang, is_mixed = analyze_language(customer_query)
        customer_lang = lang_match.group(1).strip().lower() if lang_match else detected_lang
        if customer_lang not in {"english", "tamil", "tanglish", "hindi"}:
            customer_lang = detected_lang
        language_instruction = (
            instr_match.group(1).strip()
            if instr_match
            else build_language_instruction(customer_lang, is_mixed=is_mixed)
        )
        system_header = prefix_cleaned or DEFAULT_SYSTEM_PROMPT
    else:
        customer_query = cleaned_input
        customer_lang, is_mixed = analyze_language(customer_query)
        language_instruction = build_language_instruction(customer_lang, is_mixed=is_mixed)
        system_header = DEFAULT_SYSTEM_PROMPT

    if _is_casual_greeting(customer_query):
        retrieved_context = (
            f"Casual greeting or thanks only — greet the user warmly as REX for I-NET Secure Labs "
            f"in {customer_lang} (1 short sentence, no disclaimers)."
        )
        meta: Dict[str, Any] = {
            "chunk_count": 0,
            "headings": [],
            "used_fallback": True,
        }
    else:
        retrieved_context, meta = kb_retriever.retrieve(customer_query)
    final_prompt = (
        f"{system_header}\n\n"
        f"I-NET Secure Labs Knowledge Base Context:\n{retrieved_context}\n\n"
        f"Customer language: {customer_lang}\n"
        f"Language instruction: {language_instruction}\n"
        f"Customer message: {customer_query}"
    )
    meta["language"] = customer_lang
    return final_prompt, customer_query, meta


@app.get("/health")
def health():
    return {
        "status": "online",
        "model": "Gemma 3 4B",
        "device": "cuda",
    }


@app.post("/chat", response_model=ChatResponse)
def chat(
    request: ChatRequest,
    authenticated: bool = Depends(verify_token),
):
    if not request.message.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty")

    request_start = time.perf_counter()

    # 1. In-RAM KB Retrieval (Zero disk I/O)
    retrieval_start = time.perf_counter()
    grounded_prompt, customer_query, meta = _build_grounded_prompt(request.message)
    retrieval_time = time.perf_counter() - retrieval_start

    logger.info(
        "KB retrieval | lang=%s | query_len=%d | chunks=%d | context_headings=%s | retrieval_time=%.4fs (%.2fms)",
        meta.get("language", "unknown"),
        len(customer_query),
        meta.get("chunk_count", 0),
        meta.get("headings", []),
        retrieval_time,
        retrieval_time * 1000.0,
    )

    # 2. Gemma 3 4B Generation
    generation_start = time.perf_counter()
    messages = [
        {
            "role": "user",
            "content": [{"type": "text", "text": grounded_prompt}],
        }
    ]

    inputs = gemma_processor.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    )

    device = gemma_model.get_input_embeddings().weight.device

    inputs = {
        k: v.to(device) if isinstance(v, torch.Tensor) else v
        for k, v in inputs.items()
    }

    with torch.inference_mode():
        outputs = gemma_model.generate(
            **inputs,
            max_new_tokens=request.max_new_tokens,
            do_sample=False,
            use_cache=True,
        )

    prompt_token_count = int(inputs["input_ids"].shape[-1])
    output_tokens = outputs[0][prompt_token_count:]
    answer = gemma_processor.decode(
        output_tokens,
        skip_special_tokens=True,
    )
    generation_time = time.perf_counter() - generation_start
    total_response_time = round(time.perf_counter() - request_start, 2)

    logger.info(
        "Gemma generation | input_tokens=%d | output_tokens=%d | max_new_tokens=%d | generation_time=%.4fs | total_response_time=%.2fs",
        prompt_token_count,
        len(output_tokens),
        request.max_new_tokens,
        generation_time,
        total_response_time,
    )

    return ChatResponse(
        response=answer.strip(),
        response_time=total_response_time,
    )


print("SECURE REX GEMMA API CREATED!")
