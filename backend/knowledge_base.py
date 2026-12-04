"""
knowledge_base.py - In-RAM Knowledge Base Loader & Cross-Lingual TF-IDF Retriever

Loads markdown knowledge files once at FastAPI startup into RAM and performs
fast keyword + sparse TF-IDF chunk retrieval across English, Tamil, Tanglish,
and Hindi with zero per-request disk I/O.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import logging
import math
import os
from pathlib import Path
import re
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_KB_PATH = Path(__file__).resolve().parent / "knowledge_base" / "inet_knowledge.md"

logger = logging.getLogger("rex_voice_agent.kb")

MAX_RETRIEVED_CHARS = 1800
TOP_K_CHUNKS = 2
LARGE_SECTION_SPLIT_CHARS = 1200
MIN_RELEVANCE_SCORE = 0.16

_TOKEN_PATTERN = re.compile(r"[a-z0-9]+")

_STOPWORDS: Set[str] = {
    "a", "an", "and", "any", "are", "as", "at", "be", "been", "being", "but",
    "by", "can", "did", "do", "does", "for", "from", "had", "has", "have",
    "how", "i", "if", "in", "into", "is", "it", "its", "just", "me", "more",
    "my", "no", "not", "of", "on", "only", "or", "other", "our", "please",
    "so", "some", "still", "such", "tell", "than", "that", "the", "their",
    "them", "then", "there", "these", "they", "this", "to", "too", "us",
    "very", "was", "we", "were", "what", "when", "where", "which", "who",
    "whom", "whose", "will", "with", "would", "yet", "you", "your",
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

_CROSS_LINGUAL_EXPANSIONS: Sequence[Tuple[Tuple[str, ...], str]] = (
    (
        (
            "overview", "about", "company", "founded", "established", "started",
            "iso", "certification", "mission", "vision", "values",
            "turnover", "statistics", "employees", "states", "citizens",
            "நிறுவன", "தொடங்க", "எப்போது", "பற்றி", "நிறுவப்பட்டது", "சான்றிதழ்",
            "niruvanam", "eppo", "eppothu", "pathi", "pathina", "pannanga",
            "कंपनी", "कब", "शुरू", "स्थापना", "स्थापित", "बारे", "मिशन", "विजन",
            "kab", "shuru", "baare", "jankari",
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
            "kaun", "sansthapak",
        ),
        "leadership team founder ceo managing director gajapathy chakaravarthy prabakar natarajan",
    ),
    (
        (
            "contact", "email", "mail", "phone", "call", "number", "address",
            "office", "location", "headquarters", "hq", "branch", "reach",
            "sunday", "monday", "saturday", "weekend", "weekday", "timing", "timings",
            "hours", "open", "closed", "visit", "walk", "walkin",
            "chennai", "bangalore", "trichy", "kannur", "sultanpur", "chitrakoot",
            "தொடர்பு", "முகவரி", "அலுவலக", "எண்", "மின்னஞ்சல்", "எங்கே", "போன்",
            "enga", "engae", "iruku", "irukku", "mugavari", "number",
            "संपर्क", "पता", "ऑफिस", "कार्यालय", "फ़ोन", "फोन", "ईमेल", "नंबर", "कहाँ",
            "pata", "kahan", "kaha", "karyalaya", "mukhyalay", "sampark",
        ),
        "contact information office location headquarters address email inetcsc phone 044 6644 0666 mon sat 9 00 am 6 00 pm chennai arumbakkam",
    ),
    (
        (
            "service", "solution", "surveillance", "cctv", "analytics", "vision",
            "biometric", "aadhaar", "pan", "corpzee", "portal", "website",
            "election", "exam", "examination", "smart city", "utility", "bill",
            "சேவை", "தேர்தல்", "தேர்வு", "போர்ட்டல்", "கண்காணிப்பு",
            "sevai", "sevaigal", "portal",
            "सेवा", "सेवाएं", "चुनाव", "परीक्षा", "निगरानी", "पोर्टल",
            "seva", "sevayein", "sevaen", "suvidha", "chunav",
        ),
        "core service solution corpzee portal surveillance video analytics biometric election oversight examination smart city",
    ),
    (
        (
            "project", "vms", "vts", "evm", "frs", "csc", "paccs",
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
            "apply", "interview", "engineer", "designer", "manager", "salary", "pay",
            "வேலை", "பணி", "சம்பளம்", "நியமனம்",
            "velai", "velaivaipu",
            "नौकरी", "करियर", "भर्ती", "पद", "वेतन", "सैलरी",
            "naukri", "bharti", "vetan",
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
            "edge", "advantage", "noc", "soc",
            "ஏன்", "சிறப்பு", "பாதுகாப்பு",
            "विशेषता", "सुरक्षा",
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

CONTACT_FALLBACK_SNIPPET = (
    "Contact: info@inetcsc.com | 044 6644 0666 | "
    "HQ: 914 Poonamallee High Rd, Arumbakkam, Chennai 600106"
)

_CASUAL_GREETING_PATTERN = re.compile(
    r"^\s*(?:hi+|hello+|hey+|hlo|greetings|good\s+(?:morning|afternoon|evening)|"
    r"vanakkam|vanakam|namaste|namaskar|thanks|thank\s+you|nandri|nanri|"
    r"bye|goodbye|ok|okay|வணக்கம்|நன்றி|नमस्ते|नमस्कार|धन्यवाद)"
    r"(?:\s+(?:hi+|hello+|hey+|rex|sir|madam|there|team|friend))*\s*[!.,?]*\s*$",
    re.IGNORECASE,
)


def is_casual_greeting(query: str) -> bool:
    """Return True when the input is purely a short greeting, acknowledgment, or thanks."""
    return bool(_CASUAL_GREETING_PATTERN.match(query or ""))


def _tokenize_english(text: str) -> List[str]:
    tokens: List[str] = []
    for raw in _TOKEN_PATTERN.findall(text.lower()):
        tok = _PLURAL_NORMALIZATIONS.get(raw, raw)
        if len(tok) <= 1 or tok in _STOPWORDS:
            continue
        tokens.append(tok)
    return tokens


def _expand_multilingual_query(query: str) -> Tuple[List[str], List[str]]:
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


def _resolve_default_kb_path() -> Path:
    raw = os.getenv("KB_PATH", "").strip()
    if not raw:
        return DEFAULT_KB_PATH
    candidate = Path(raw)
    return candidate if candidate.is_absolute() else (ROOT_DIR / candidate).resolve()


def _compact_kb_text(text: str) -> str:
    """Strip markdown symbols into clean plaintext lines to minimize LLM prompt tokens."""
    lines: List[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line == "---":
            continue
        line = re.sub(r"^#{1,6}\s+", "", line)
        line = re.sub(r"^[-*]\s+", "", line)
        line = line.replace("**", "").replace("`", "")
        line = re.sub(r"\s{2,}", " ", line).strip()
        if line:
            lines.append(line)
    return "\n".join(lines)


class InMemoryKnowledgeRetriever:
    """
    Loads markdown knowledge files once at startup into RAM and serves fast
    TF-IDF + multilingual keyword chunk retrieval with zero disk I/O per query.
    """

    def __init__(self, primary_path: Optional[Path] = None) -> None:
        self._explicit_path = primary_path
        self._lock = threading.Lock()
        self.loaded: bool = False
        self.loaded_files: List[str] = []
        self.chunks: List[KnowledgeChunk] = []
        self.idf: Dict[str, float] = {}
        self.overview_chunk: Optional[KnowledgeChunk] = None

    def load_once(self, force: bool = False) -> float:
        with self._lock:
            if self.loaded and not force:
                return 0.0

            t0 = time.perf_counter()
            target = self._explicit_path or _resolve_default_kb_path()
            candidate_files: List[Path] = []

            if target.exists() and target.is_file():
                candidate_files.append(target)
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
                logger.warning("Knowledge base path not found at %s", target)
                self.chunks = []
                self.idf = {}
                self.loaded_files = []
                self.overview_chunk = None
                self.loaded = True
                return time.perf_counter() - t0

            parsed_chunks: List[KnowledgeChunk] = []
            loaded_names: List[str] = []
            for path in candidate_files:
                try:
                    content = path.read_text(encoding="utf-8")
                    if not content.strip():
                        continue
                    file_chunks = _split_markdown_chunks(content, source_name=path.name)
                    for chunk in file_chunks:
                        chunk.chunk_id = len(parsed_chunks)
                        parsed_chunks.append(chunk)
                    loaded_names.append(path.name)
                except (OSError, UnicodeDecodeError) as exc:
                    logger.warning("Failed to read KB file %s (%s)", path.name, type(exc).__name__)

            self.chunks = parsed_chunks
            self.loaded_files = loaded_names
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
        n_docs = len(self.chunks)
        if n_docs == 0:
            self.idf = {}
            return

        doc_freq: Counter[str] = Counter()
        chunk_term_counts: List[Counter[str]] = []

        for chunk in self.chunks:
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
        top_k: Optional[int] = None,
        max_chars: Optional[int] = None,
    ) -> Tuple[str, Dict[str, Any]]:
        if top_k is None:
            try:
                top_k = max(1, int(os.getenv("KB_TOP_K", str(TOP_K_CHUNKS))))
            except ValueError:
                top_k = TOP_K_CHUNKS
        if max_chars is None:
            try:
                max_chars = max(300, int(os.getenv("KB_MAX_CHARS", str(MAX_RETRIEVED_CHARS))))
            except ValueError:
                max_chars = MAX_RETRIEVED_CHARS

        if not self.loaded:
            self.load_once()

        if is_casual_greeting(query):
            return (
                "Greeting only — reply warmly in 1 brief sentence.",
                {"chunk_count": 0, "headings": [], "used_fallback": True},
            )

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

            raw_body_hits = len(raw_set & chunk.body_tokens)
            raw_head_hits = len(raw_set & chunk.heading_tokens)
            keyword_bonus = (0.08 * raw_body_hits) + (0.16 * raw_head_hits)
            total_score = cosine + keyword_bonus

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
            compact_overview = self.overview_chunk.text[:600].rsplit("\n", 1)[0].rstrip()
            context = f"{compact_overview}\n\n{CONTACT_FALLBACK_SNIPPET}"[:max_chars]
            return context, {
                "chunk_count": 1,
                "headings": [self.overview_chunk.heading],
                "used_fallback": True,
            }

        selected_blocks: List[str] = []
        selected_headings: List[str] = []
        total_len = 0
        contact_included = False
        compact_hits = [(_compact_kb_text(chunk.text) or chunk.text, chunk) for _, _, chunk in strong_hits]
        has_contact_in_hits = any("info@inetcsc.com" in ctext for ctext, _ in compact_hits)
        budget = max_chars if has_contact_in_hits else max(240, max_chars - len(CONTACT_FALLBACK_SNIPPET) - 4)

        for compact_text, chunk in compact_hits:
            remaining = budget - total_len
            if remaining < 120 and selected_blocks:
                break
            piece = (
                compact_text
                if len(compact_text) <= remaining
                else (compact_text[:remaining].rsplit("\n", 1)[0].rstrip() or compact_text[:remaining])
            )
            selected_blocks.append(piece)
            selected_headings.append(chunk.heading)
            total_len += len(piece) + 2
            if "info@inetcsc.com" in piece:
                contact_included = True

        if not contact_included:
            selected_blocks.append(CONTACT_FALLBACK_SNIPPET)

        formatted = "\n\n".join(selected_blocks)[:max_chars]
        return formatted, {
            "chunk_count": len(selected_headings),
            "headings": selected_headings,
            "used_fallback": False,
        }


kb_retriever = InMemoryKnowledgeRetriever()

