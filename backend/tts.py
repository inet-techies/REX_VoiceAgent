"""
tts.py - Natural Neural Text-to-Speech Service for REX_VoiceAgent

Synthesizes expressive human-sounding speech using Microsoft Edge neural voices
mapped by (language, voice_profile) with in-RAM LRU audio caching and instant
progressive streaming fallback support.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import logging
import re
from typing import AsyncIterator, Dict, Optional, Tuple

import edge_tts

logger = logging.getLogger("rex_voice_agent.tts")

MAX_TTS_TEXT_LENGTH = 1500
_MAX_CACHE_ENTRIES = 96
_MAX_CACHED_AUDIO_BYTES = 350_000

VALID_VOICE_PROFILES = ("female", "male", "baby")


class TTSError(Exception):
    """Raised when neural TTS synthesis fails or input is invalid."""


@dataclass(frozen=True)
class VoiceSpec:
    voice_name: str
    rate_offset_pct: int = 0
    pitch: str = "+0Hz"


_VOICE_TABLE: Dict[Tuple[str, str], VoiceSpec] = {
    ("english", "female"): VoiceSpec("en-IN-NeerjaExpressiveNeural", rate_offset_pct=4, pitch="+0Hz"),
    ("english", "male"): VoiceSpec("en-IN-PrabhatNeural", rate_offset_pct=2, pitch="+0Hz"),
    ("english", "baby"): VoiceSpec("en-US-AnaNeural", rate_offset_pct=6, pitch="+8Hz"),
    ("tanglish", "female"): VoiceSpec("en-IN-NeerjaExpressiveNeural", rate_offset_pct=4, pitch="+0Hz"),
    ("tanglish", "male"): VoiceSpec("en-IN-PrabhatNeural", rate_offset_pct=2, pitch="+0Hz"),
    ("tanglish", "baby"): VoiceSpec("en-US-AnaNeural", rate_offset_pct=6, pitch="+8Hz"),
    ("hindi", "female"): VoiceSpec("hi-IN-SwaraNeural", rate_offset_pct=4, pitch="+0Hz"),
    ("hindi", "male"): VoiceSpec("hi-IN-MadhurNeural", rate_offset_pct=2, pitch="+0Hz"),
    ("hindi", "baby"): VoiceSpec("hi-IN-SwaraNeural", rate_offset_pct=10, pitch="+22Hz"),
    ("tamil", "female"): VoiceSpec("ta-IN-PallaviNeural", rate_offset_pct=4, pitch="+0Hz"),
    ("tamil", "male"): VoiceSpec("ta-IN-ValluvarNeural", rate_offset_pct=2, pitch="+0Hz"),
    ("tamil", "baby"): VoiceSpec("ta-IN-PallaviNeural", rate_offset_pct=10, pitch="+22Hz"),
}

_AUDIO_CACHE: "OrderedDict[Tuple[str, str, str, str], bytes]" = OrderedDict()

_MD_FORMAT_PATTERN = re.compile(r"\*\*([^*]+)\*\*|\*([^*]+)\*|`([^`]+)`")
_PHONE_NUMBER_PATTERN = re.compile(r"\b044\s*6644\s*0666\b")


def normalize_voice_profile(voice_profile: Optional[str]) -> str:
    cleaned = (voice_profile or "female").strip().lower()
    return cleaned if cleaned in VALID_VOICE_PROFILES else "female"


def prepare_speech_text(text: str) -> str:
    """Normalize brand names, URLs, emails, and punctuation for natural speech."""
    cleaned = (text or "").strip()
    if not cleaned:
        return ""
    cleaned = _MD_FORMAT_PATTERN.sub(lambda m: m.group(1) or m.group(2) or m.group(3) or "", cleaned)
    cleaned = re.sub(r"\bI-NET\b", "I Net", cleaned)
    cleaned = re.sub(r"\bi-NET\b", "I Net", cleaned)
    cleaned = re.sub(r"\be-[Gg]overnance\b", "e governance", cleaned)
    cleaned = cleaned.replace("info@inetcsc.com", "info at inet csc dot com")
    cleaned = cleaned.replace("corpzee.com", "corpzee dot com")
    cleaned = _PHONE_NUMBER_PATTERN.sub("044, 6644, 0666", cleaned)
    cleaned = cleaned.replace(" & ", " and ")
    cleaned = re.sub(r"(\d+(?:\.\d+)?)\s*%", r"\1 percent", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned[:MAX_TTS_TEXT_LENGTH]


def resolve_voice_config(
    language: Optional[str] = "english",
    voice_profile: Optional[str] = "female",
    speech_rate: float = 1.0,
) -> Tuple[str, str, str]:
    """Return (edge_voice_name, rate_str, pitch_str) for the requested persona."""
    lang = (language or "english").strip().lower()
    if lang not in {"english", "tanglish", "hindi", "tamil"}:
        lang = "english"
    profile = normalize_voice_profile(voice_profile)
    spec = _VOICE_TABLE.get((lang, profile), _VOICE_TABLE[("english", "female")])

    clamped_rate = min(1.5, max(0.7, float(speech_rate or 1.0)))
    pct = int(round((clamped_rate - 1.0) * 75)) + spec.rate_offset_pct
    pct = min(50, max(-35, pct))
    rate_str = f"{pct:+d}%"
    return spec.voice_name, rate_str, spec.pitch


async def synthesize_tts_stream(
    text: str,
    language: Optional[str] = "english",
    voice_profile: Optional[str] = "female",
    speech_rate: float = 1.0,
) -> AsyncIterator[bytes]:
    """Stream MP3 audio bytes from in-RAM cache or Edge neural voices."""
    prepared = prepare_speech_text(text)
    if not prepared:
        raise TTSError("Text for TTS cannot be empty.")

    voice_name, rate_str, pitch_str = resolve_voice_config(
        language=language,
        voice_profile=voice_profile,
        speech_rate=speech_rate,
    )
    cache_key = (prepared, voice_name, rate_str, pitch_str)
    cached = _AUDIO_CACHE.get(cache_key)
    if cached is not None:
        _AUDIO_CACHE.move_to_end(cache_key)
        yield cached
        return

    buffer = bytearray()
    emitted_audio = False
    try:
        communicate = edge_tts.Communicate(
            prepared,
            voice_name,
            rate=rate_str,
            pitch=pitch_str,
        )
        async for chunk in communicate.stream():
            if chunk.get("type") == "audio":
                data = chunk.get("data")
                if data:
                    emitted_audio = True
                    if len(buffer) + len(data) <= _MAX_CACHED_AUDIO_BYTES:
                        buffer.extend(data)
                    yield data
    except Exception as exc:
        logger.warning("Edge-TTS streaming failed (%s): %s", voice_name, exc)
        if not emitted_audio:
            raise TTSError(f"Neural TTS service failed: {exc}") from exc
        return

    if not emitted_audio:
        raise TTSError("Neural TTS returned zero audio bytes.")

    if len(buffer) > 0 and len(buffer) <= _MAX_CACHED_AUDIO_BYTES:
        if len(_AUDIO_CACHE) >= _MAX_CACHE_ENTRIES:
            _AUDIO_CACHE.popitem(last=False)
        _AUDIO_CACHE[cache_key] = bytes(buffer)

