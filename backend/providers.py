"""
providers.py - Adapter-Based Single-Switch AI Provider Layer for REX_VoiceAgent

Supports switching seamlessly between AI backends using a single flag:
  - Set `AI_PROVIDER` in root `.env` (`local_qwen` | `colab` | `kaggle` | `ollama` | `openai_compat` | `mock`), OR
  - Optionally pin `ACTIVE_AI_ADAPTER` in code below (leave `None` to follow `.env`).

Each adapter (`LocalQwenAdapter`, `ColabAdapter`, `KaggleAdapter`, `OllamaAdapter`,
`OpenAICompatAdapter`, `MockAdapter`) encapsulates its own endpoint configuration,
headers, health probe, request payload formatting, and response parsing.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import json
import logging
import os
from pathlib import Path
import time
from typing import Any, AsyncIterator, Dict, List, Optional, Tuple
from urllib.parse import urlparse

from dotenv import dotenv_values
import httpx

logger = logging.getLogger("rex_voice_agent.providers")

ROOT_DIR = Path(__file__).resolve().parent.parent
ENV_FILE_PATH = ROOT_DIR / ".env"

# ---------------------------------------------------------------------------
# Code-Level Adapter Switch Flags
# ---------------------------------------------------------------------------
# Set ACTIVE_AI_ADAPTER to "local_qwen", "colab", "kaggle", "ollama",
# "openai_compat", or "mock" to force that adapter in code; leave as None to
# follow AI_PROVIDER in root `.env` dynamically (no code edits required).
ACTIVE_AI_ADAPTER: Optional[str] = None
DEFAULT_AI_PROVIDER: str = "local_qwen"

SUPPORTED_PROVIDERS: Tuple[str, ...] = (
    "local_qwen",
    "colab",
    "kaggle",
    "ollama",
    "openai_compat",
    "mock",
)

_PROVIDER_ALIASES: Dict[str, str] = {
    "local_qwen": "local_qwen",
    "local_ai": "local_qwen",
    "local": "local_qwen",
    "qwen": "local_qwen",
    "ai_service": "local_qwen",
    "llama_cpp": "local_qwen",
    "colab": "colab",
    "google_colab": "colab",
    "google-colab": "colab",
    "gemma": "colab",
    "kaggle": "kaggle",
    "kaggle_notebook": "kaggle",
    "kaggle-notebook": "kaggle",
    "ollama": "ollama",
    "openai": "openai_compat",
    "openai_compat": "openai_compat",
    "openai_compatible": "openai_compat",
    "vllm": "openai_compat",
    "lmstudio": "openai_compat",
    "groq": "openai_compat",
    "mock": "mock",
}

_PLACEHOLDER_URLS = {
    "",
    "your_gemma_api_url_here",
    "https://your-colab-tunnel-url.ngrok-free.app",
    "https://your-kaggle-tunnel-url.ngrok-free.app",
}

_PLACEHOLDER_KEYS = {
    "",
    "none",
    "your_api_key_here",
    "your_gemma_api_token_here",
    "your_colab_token_here",
    "your_kaggle_token_here",
    "your_token_here",
}


class ProviderError(Exception):
    """Base error raised by upstream AI provider adapters."""


class ProviderConfigError(ProviderError):
    """Raised when AI_PROVIDER or its endpoint configuration is invalid."""


class ProviderRateLimitError(ProviderError):
    """Raised on HTTP 429 rate-limit responses."""


class ProviderTimeoutError(ProviderError):
    """Raised when upstream inference exceeds AI_TIMEOUT_SECONDS."""


class ProviderUnavailableError(ProviderError):
    """Raised when the upstream inference server is unreachable or errored."""


@dataclass(frozen=True)
class ProviderSettings:
    provider: str
    base_url: Optional[str]
    model: str
    api_key: Optional[str]
    timeout_seconds: float
    max_tokens: int
    temperature: float
    api_format: str = "openai"
    display_name: str = ""


# ---------------------------------------------------------------------------
# Live .env Hot-Reload Helper (preserves os.environ overrides in tests)
# ---------------------------------------------------------------------------

def _read_dotenv_raw() -> Tuple[Optional[Tuple[int, int]], Dict[str, str]]:
    if not ENV_FILE_PATH.exists():
        return None, {}
    try:
        st = ENV_FILE_PATH.stat()
        sig = (st.st_mtime_ns, st.st_size)
        parsed = {k: (v or "") for k, v in dotenv_values(ENV_FILE_PATH).items()}
        return sig, parsed
    except OSError:
        return None, {}


_INITIAL_ENV_SIG, _INITIAL_DOTENV = _read_dotenv_raw()
_CACHED_ENV_SIG = _INITIAL_ENV_SIG
_CACHED_DOTENV = dict(_INITIAL_DOTENV)


def _get_live_dotenv() -> Dict[str, str]:
    global _CACHED_ENV_SIG, _CACHED_DOTENV
    if not ENV_FILE_PATH.exists():
        _CACHED_ENV_SIG = None
        _CACHED_DOTENV = {}
        return _CACHED_DOTENV
    try:
        st = ENV_FILE_PATH.stat()
        sig = (st.st_mtime_ns, st.st_size)
    except OSError:
        return _CACHED_DOTENV

    if sig != _CACHED_ENV_SIG:
        _, parsed = _read_dotenv_raw()
        _CACHED_ENV_SIG = sig
        _CACHED_DOTENV = parsed
    return _CACHED_DOTENV


def _getenv_live(key: str) -> str:
    """
    Read an environment setting dynamically.
    If root `.env` changed on disk since startup, updated values apply live
    without requiring a server restart; otherwise `os.environ` takes priority.
    """
    live_dotenv = _get_live_dotenv()
    if key in live_dotenv and live_dotenv.get(key) != _INITIAL_DOTENV.get(key):
        return live_dotenv.get(key, "").strip()

    env_val = os.getenv(key)
    if env_val is not None:
        return env_val.strip()
    return live_dotenv.get(key, "").strip()


def _clean_url(raw: str) -> Optional[str]:
    val = (raw or "").strip().rstrip("/")
    if not val or val.lower() in _PLACEHOLDER_URLS:
        return None
    parsed = urlparse(val)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return None
    return val


def _clean_secret(raw: str) -> Optional[str]:
    val = (raw or "").strip()
    if not val or val.lower() in _PLACEHOLDER_KEYS:
        return None
    return val


def _first_clean_url(keys: Tuple[str, ...], default: str = "") -> Optional[str]:
    for key in keys:
        cleaned = _clean_url(_getenv_live(key))
        if cleaned:
            return cleaned
    return _clean_url(default) if default else None


def _first_text(keys: Tuple[str, ...], default: str = "") -> str:
    for key in keys:
        val = _getenv_live(key)
        if val:
            return val
    return default


def _first_clean_secret(keys: Tuple[str, ...]) -> Optional[str]:
    for key in keys:
        cleaned = _clean_secret(_getenv_live(key))
        if cleaned:
            return cleaned
    return None


def _read_float_env(keys: Tuple[str, ...], default: float, low: float, high: float) -> float:
    for key in keys:
        raw = _getenv_live(key)
        if raw:
            try:
                return max(low, min(float(raw), high))
            except ValueError:
                pass
    return default


def _read_int_env(keys: Tuple[str, ...], default: int, low: int, high: int) -> int:
    for key in keys:
        raw = _getenv_live(key)
        if raw:
            try:
                return max(low, min(int(raw), high))
            except ValueError:
                pass
    return default


def _build_url(base_url: str, suffix: str) -> str:
    cleaned = base_url.rstrip("/")
    path = suffix if suffix.startswith("/") else f"/{suffix}"
    if cleaned.endswith(path):
        return cleaned
    return f"{cleaned}{path}"


def _extract_openai_text(data: Dict[str, Any], label: str) -> str:
    choices = data.get("choices")
    if isinstance(choices, list) and choices:
        first = choices[0] if isinstance(choices[0], dict) else {}
        msg = first.get("message", {}) if isinstance(first.get("message"), dict) else {}
        text = msg.get("content") or first.get("text") or ""
        if isinstance(text, str) and text.strip():
            return text.strip()
    raise ProviderUnavailableError(f"{label} returned empty completion choices.")


def _extract_rest_or_openai_text(data: Dict[str, Any], label: str) -> str:
    if isinstance(data.get("choices"), list):
        return _extract_openai_text(data, label)
    msg = data.get("message")
    if isinstance(msg, dict) and isinstance(msg.get("content"), str) and msg["content"].strip():
        return msg["content"].strip()
    raw = (
        data.get("ai_response")
        or data.get("response")
        or data.get("reply")
        or data.get("output")
        or data.get("text")
        or ""
    )
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    raise ProviderUnavailableError(f"{label} returned an empty response.")


# ---------------------------------------------------------------------------
# Offline Deterministic I-NET Mock Responder (`AI_PROVIDER=mock`)
# ---------------------------------------------------------------------------

_MOCK_REPLIES: Dict[str, Dict[str, str]] = {
    "greeting": {
        "english": "Hello! I am REX, the AI voice assistant for I-NET Secure Labs. How can I help you today?",
        "tamil": "வணக்கம்! நான் I-NET Secure Labs-இன் REX AI உதவியாளர். இன்று நான் உங்களுக்கு எப்படி உதவ முடியும்?",
        "tanglish": "Vanakkam! Naan I-NET Secure Labs-oda REX AI voice assistant. Innaiku naan ungalukku epdi help panren?",
        "hindi": "नमस्ते! मैं I-NET Secure Labs का REX AI वॉयस असिस्टेंट हूँ। आज मैं आपकी कैसे सहायता कर सकता हूँ?",
    },
    "contact": {
        "english": "I-NET Secure Labs is headquartered at 914, Poonamallee High Rd, Arumbakkam, Chennai 600106. Email info@inetcsc.com or call 044 6644 0666.",
        "tamil": "I-NET Secure Labs தலைமையகம் 914, பூந்தமல்லி நெடுஞ்சாலை, அரும்பாக்கம், சென்னை 600106-இல் உள்ளது. மின்னஞ்சல்: info@inetcsc.com | தொலைபேசி: 044 6644 0666.",
        "tanglish": "I-NET head office 914, Poonamallee High Rd, Arumbakkam, Chennai 600106-la iruku. Email info@inetcsc.com illana 044 6644 0666-ku call pannunga.",
        "hindi": "I-NET Secure Labs का मुख्यालय 914, पूनमल्ली हाई रोड, अरुंबक्कम, चेन्नई 600106 में है। ईमेल: info@inetcsc.com या फ़ोन: 044 6644 0666।",
    },
    "general": {
        "english": "I-NET Secure Labs (founded in 2008, Chennai) delivers e-Governance platforms like Corpzee, AI surveillance, and examination security. Contact info@inetcsc.com or 044 6644 0666 for details.",
        "tamil": "I-NET Secure Labs (2008-இல் சென்னையில் நிறுவப்பட்டது) Corpzee, AI கண்காணிப்பு மற்றும் தேர்வு பாதுகாப்பு சேவைகளை வழங்குகிறது. மேலும் விவரங்களுக்கு info@inetcsc.com அல்லது 044 6644 0666-ஐ தொடர்பு கொள்ளவும்.",
        "tanglish": "I-NET Secure Labs (2008 Chennai) Corpzee portal, AI surveillance, matrum e-Governance services provide panranga. Details-ku info@inetcsc.com illana 044 6644 0666 contact pannunga.",
        "hindi": "I-NET Secure Labs (2008, चेन्नई) Corpzee पोर्टल, AI निगरानी और ई-गवर्नेंस सेवाएं प्रदान करता है। अधिक जानकारी के लिए info@inetcsc.com या 044 6644 0666 पर संपर्क करें।",
    },
}


def generate_mock_reply(user_query: str, target_language: str) -> str:
    lowered = user_query.lower()
    if any(w in lowered for w in ("hi", "hello", "vanakkam", "namaste", "வணக்கம்", "नमस्ते")):
        intent = "greeting"
    elif any(w in lowered for w in ("address", "office", "contact", "phone", "email", "enga", "முகவரி", "पता", "फ़ोन")):
        intent = "contact"
    else:
        intent = "general"
    table = _MOCK_REPLIES.get(intent, _MOCK_REPLIES["general"])
    return table.get(target_language, table["english"])


# ---------------------------------------------------------------------------
# Adapter Base & Concrete Implementations
# ---------------------------------------------------------------------------

class BaseAIAdapter(ABC):
    """Contract implemented by every REX_VoiceAgent upstream inference adapter."""

    name: str
    display_name: str
    url_env_keys: Tuple[str, ...] = ("AI_BASE_URL",)
    model_env_keys: Tuple[str, ...] = ("AI_MODEL",)
    key_env_keys: Tuple[str, ...] = ("AI_API_KEY",)
    default_url: str = ""
    default_model: str = ""
    requires_base_url: bool = True

    def resolve_settings(
        self,
        timeout_seconds: float,
        max_tokens: int,
        temperature: float,
    ) -> ProviderSettings:
        return ProviderSettings(
            provider=self.name,
            base_url=_first_clean_url(self.url_env_keys, self.default_url),
            model=_first_text(self.model_env_keys, self.default_model),
            api_key=_first_clean_secret(self.key_env_keys),
            timeout_seconds=timeout_seconds,
            max_tokens=max_tokens,
            temperature=temperature,
            api_format=self.resolve_api_format(),
            display_name=self.display_name,
        )

    def resolve_api_format(self) -> str:
        return "openai"

    def build_headers(self, settings: ProviderSettings) -> Dict[str, str]:
        headers: Dict[str, str] = {"Content-Type": "application/json"}
        if settings.api_key:
            headers["Authorization"] = f"Bearer {settings.api_key}"
        return headers

    def health_url(self, settings: ProviderSettings) -> str:
        assert settings.base_url is not None
        return _build_url(settings.base_url, "/health")

    def parse_health_response(self, resp: httpx.Response) -> bool:
        return 200 <= resp.status_code < 300

    @abstractmethod
    def build_request(
        self,
        settings: ProviderSettings,
        messages: List[Dict[str, str]],
    ) -> Tuple[str, Dict[str, Any]]:
        """Return (endpoint_url, json_payload) for the upstream inference call."""

    @abstractmethod
    def extract_reply(self, data: Any) -> str:
        """Extract non-empty reply text from parsed upstream JSON."""

    def raise_for_http_status(self, status_code: int, settings: ProviderSettings) -> None:
        logger.error(
            "Upstream AI adapter=%s returned HTTP status=%d",
            settings.provider,
            status_code,
        )
        if status_code == 429:
            raise ProviderRateLimitError("AI service rate limit exceeded. Please wait briefly.")
        if status_code in {401, 403}:
            raise ProviderUnavailableError(
                f"Authentication failed contacting {settings.display_name}. Check {self.key_env_keys[0]} in .env."
            )
        if status_code == 404:
            raise ProviderUnavailableError(
                f"AI endpoint was not found on {settings.display_name}. Check {self.url_env_keys[0]} in .env."
            )
        if status_code in {408, 504}:
            raise ProviderTimeoutError("AI inference timed out upstream.")
        if status_code in {502, 503}:
            raise ProviderUnavailableError(
                f"{settings.display_name} is currently unavailable or still loading its model."
            )
        if status_code in {400, 422}:
            raise ProviderUnavailableError(
                f"{settings.display_name} rejected the request payload."
            )
        raise ProviderUnavailableError(
            f"Unexpected HTTP {status_code} from {settings.display_name}."
        )


class _OpenAICompatBase(BaseAIAdapter):
    """Shared OpenAI `/v1/chat/completions` request/response adapter."""

    def build_request(
        self,
        settings: ProviderSettings,
        messages: List[Dict[str, str]],
    ) -> Tuple[str, Dict[str, Any]]:
        if not settings.base_url:
            raise ProviderConfigError(
                f"{self.url_env_keys[0]} is not configured for AI_PROVIDER={settings.provider}."
            )
        base = settings.base_url.rstrip("/")
        if base.endswith("/chat/completions"):
            endpoint = base
        elif base.endswith("/v1"):
            endpoint = f"{base}/chat/completions"
        else:
            endpoint = f"{base}/v1/chat/completions"

        payload: Dict[str, Any] = {
            "model": settings.model,
            "messages": messages,
            "max_tokens": settings.max_tokens,
            "temperature": settings.temperature,
        }
        return endpoint, payload

    def extract_reply(self, data: Any) -> str:
        if not isinstance(data, dict):
            raise ProviderUnavailableError(f"{self.display_name} returned non-object JSON payload.")
        return _extract_openai_text(data, self.display_name)


class LocalQwenAdapter(_OpenAICompatBase):
    """Adapter for the local `ai-service` running Qwen GGUF via llama-cpp-python."""

    name = "local_qwen"
    display_name = "Local Qwen (ai-service)"
    url_env_keys = ("LOCAL_AI_URL", "AI_BASE_URL")
    model_env_keys = ("LOCAL_AI_MODEL", "AI_MODEL")
    key_env_keys = ("LOCAL_AI_API_KEY", "AI_API_KEY")
    default_url = "http://127.0.0.1:8000"
    default_model = "qwen2.5-1.5b-instruct-q4_k_m.gguf"

    def parse_health_response(self, resp: httpx.Response) -> bool:
        if not (200 <= resp.status_code < 300):
            return False
        if "application/json" in resp.headers.get("content-type", ""):
            try:
                return bool(resp.json().get("model_loaded", True))
            except ValueError:
                return False
        return True


class OpenAICompatAdapter(_OpenAICompatBase):
    """Adapter for generic OpenAI-compatible endpoints (vLLM, LM Studio, Groq, OpenAI)."""

    name = "openai_compat"
    display_name = "OpenAI-Compatible API"
    url_env_keys = ("OPENAI_BASE_URL", "AI_BASE_URL")
    model_env_keys = ("OPENAI_MODEL", "AI_MODEL")
    key_env_keys = ("OPENAI_API_KEY", "AI_API_KEY")
    default_model = "gpt-4o-mini"

    def health_url(self, settings: ProviderSettings) -> str:
        assert settings.base_url is not None
        base = settings.base_url.rstrip("/")
        return f"{base}/models" if base.endswith("/v1") else f"{base}/v1/models"


class _NotebookTunnelAdapter(BaseAIAdapter):
    """
    Shared adapter for remote GPU notebook FastAPI servers (Google Colab & Kaggle).
    Supports both `{message, max_new_tokens}` (`/chat`) and OpenAI (`/v1/chat/completions`)
    via `<PREFIX>_API_FORMAT=chat|openai`.
    """

    format_env_key: str = ""
    default_api_format: str = "chat"

    def resolve_api_format(self) -> str:
        if self.format_env_key:
            fmt = _getenv_live(self.format_env_key).lower()
            if fmt in {"chat", "openai"}:
                return fmt
        return self.default_api_format

    def build_headers(self, settings: ProviderSettings) -> Dict[str, str]:
        headers = super().build_headers(settings)
        headers["ngrok-skip-browser-warning"] = "true"
        headers["Bypass-Tunnel-Reminder"] = "true"
        return headers

    def build_request(
        self,
        settings: ProviderSettings,
        messages: List[Dict[str, str]],
    ) -> Tuple[str, Dict[str, Any]]:
        if not settings.base_url:
            raise ProviderConfigError(
                f"{self.url_env_keys[0]} is not configured for AI_PROVIDER={settings.provider}. "
                f"Set {self.url_env_keys[0]} in root .env."
            )

        if settings.api_format == "openai":
            base = settings.base_url.rstrip("/")
            endpoint = f"{base}/chat/completions" if base.endswith("/v1") else f"{base}/v1/chat/completions"
            payload: Dict[str, Any] = {
                "model": settings.model,
                "messages": messages,
                "max_tokens": settings.max_tokens,
                "temperature": settings.temperature,
            }
            return endpoint, payload

        endpoint = _build_url(settings.base_url, "/chat")
        combined_prompt = "\n\n".join(m["content"] for m in messages if m.get("content"))
        payload = {
            "message": combined_prompt,
            "max_new_tokens": settings.max_tokens,
        }
        return endpoint, payload

    def extract_reply(self, data: Any) -> str:
        if not isinstance(data, dict):
            raise ProviderUnavailableError(f"{self.display_name} returned non-object JSON payload.")
        return _extract_rest_or_openai_text(data, self.display_name)


class ColabAdapter(_NotebookTunnelAdapter):
    """Adapter for remote Google Colab GPU FastAPI servers."""

    name = "colab"
    display_name = "Google Colab"
    url_env_keys = ("COLAB_API_URL", "GEMMA_API_URL", "AI_BASE_URL")
    model_env_keys = ("COLAB_MODEL", "GEMMA_MODEL", "AI_MODEL")
    key_env_keys = ("COLAB_API_TOKEN", "GEMMA_API_TOKEN", "AI_API_KEY")
    format_env_key = "COLAB_API_FORMAT"
    default_model = "google/gemma-3-4b-it"


class KaggleAdapter(_NotebookTunnelAdapter):
    """Adapter for remote Kaggle GPU notebook FastAPI / vLLM servers."""

    name = "kaggle"
    display_name = "Kaggle Notebook"
    url_env_keys = ("KAGGLE_API_URL", "AI_BASE_URL")
    model_env_keys = ("KAGGLE_MODEL", "AI_MODEL")
    key_env_keys = ("KAGGLE_API_TOKEN", "AI_API_KEY")
    format_env_key = "KAGGLE_API_FORMAT"
    default_model = "google/gemma-3-4b-it"


class OllamaAdapter(BaseAIAdapter):
    """Adapter for local or remote Ollama `/api/chat` servers."""

    name = "ollama"
    display_name = "Ollama"
    url_env_keys = ("OLLAMA_BASE_URL", "AI_BASE_URL")
    model_env_keys = ("OLLAMA_MODEL", "AI_MODEL")
    key_env_keys = ("OLLAMA_API_KEY", "AI_API_KEY")
    default_url = "http://127.0.0.1:11434"
    default_model = "qwen2.5:1.5b"

    def health_url(self, settings: ProviderSettings) -> str:
        assert settings.base_url is not None
        return _build_url(settings.base_url, "/api/tags")

    def build_request(
        self,
        settings: ProviderSettings,
        messages: List[Dict[str, str]],
    ) -> Tuple[str, Dict[str, Any]]:
        if not settings.base_url:
            raise ProviderConfigError(
                f"{self.url_env_keys[0]} is not configured for AI_PROVIDER={settings.provider}."
            )
        endpoint = _build_url(settings.base_url, "/api/chat")
        payload: Dict[str, Any] = {
            "model": settings.model,
            "messages": messages,
            "stream": False,
            "options": {
                "num_predict": settings.max_tokens,
                "temperature": settings.temperature,
            },
        }
        return endpoint, payload

    def extract_reply(self, data: Any) -> str:
        if not isinstance(data, dict):
            raise ProviderUnavailableError("Ollama returned non-object JSON payload.")
        return _extract_rest_or_openai_text(data, self.display_name)


class MockAdapter(BaseAIAdapter):
    """Deterministic offline I-NET responder for smoke and UI tests."""

    name = "mock"
    display_name = "Offline Mock"
    url_env_keys = ("AI_BASE_URL",)
    model_env_keys = ("AI_MODEL",)
    key_env_keys = ("AI_API_KEY",)
    default_model = "rex-mock"
    requires_base_url = False

    def build_request(
        self,
        settings: ProviderSettings,
        messages: List[Dict[str, str]],
    ) -> Tuple[str, Dict[str, Any]]:
        return "mock://local", {"messages": messages}

    def extract_reply(self, data: Any) -> str:
        return str(data or "")


ADAPTER_REGISTRY: Dict[str, BaseAIAdapter] = {
    "local_qwen": LocalQwenAdapter(),
    "colab": ColabAdapter(),
    "kaggle": KaggleAdapter(),
    "ollama": OllamaAdapter(),
    "openai_compat": OpenAICompatAdapter(),
    "mock": MockAdapter(),
}


def resolve_adapter_name() -> str:
    """Resolve the active adapter name from code flag, root .env, or legacy env."""
    raw_provider = (
        ACTIVE_AI_ADAPTER
        or _getenv_live("AI_PROVIDER")
        or _getenv_live("REX_AI_MODE")
        or DEFAULT_AI_PROVIDER
    ).strip().lower()

    if raw_provider == "gemini":
        raise ProviderConfigError(
            "Legacy 'gemini' mode is disabled. Use AI_PROVIDER=local_qwen, colab, kaggle, ollama, openai_compat, or mock."
        )

    provider = _PROVIDER_ALIASES.get(raw_provider)
    if not provider or provider not in ADAPTER_REGISTRY:
        valid = ", ".join(SUPPORTED_PROVIDERS)
        raise ProviderConfigError(
            f"Unsupported AI_PROVIDER '{raw_provider}'. Supported providers: {valid}."
        )
    return provider


def get_active_adapter(provider_name: Optional[str] = None) -> BaseAIAdapter:
    if provider_name:
        canonical = _PROVIDER_ALIASES.get(provider_name.strip().lower(), provider_name.strip().lower())
        adapter = ADAPTER_REGISTRY.get(canonical)
        if adapter is None:
            valid = ", ".join(SUPPORTED_PROVIDERS)
            raise ProviderConfigError(
                f"Unsupported AI_PROVIDER '{provider_name}'. Supported providers: {valid}."
            )
        return adapter
    return ADAPTER_REGISTRY[resolve_adapter_name()]


def get_provider_settings() -> ProviderSettings:
    """Resolve active adapter settings dynamically from code flag and root .env."""
    adapter = get_active_adapter()
    timeout_seconds = _read_float_env(("AI_TIMEOUT_SECONDS", "GEMMA_TIMEOUT_SECONDS"), 120.0, 5.0, 600.0)
    max_tokens = _read_int_env(("AI_MAX_TOKENS",), 60, 16, 2048)
    temperature = _read_float_env(("AI_TEMPERATURE",), 0.1, 0.0, 2.0)
    return adapter.resolve_settings(
        timeout_seconds=timeout_seconds,
        max_tokens=max_tokens,
        temperature=temperature,
    )


def is_provider_configured(settings: Optional[ProviderSettings] = None) -> bool:
    try:
        cfg = settings or get_provider_settings()
    except ProviderConfigError:
        return False
    adapter = get_active_adapter(cfg.provider)
    if not adapter.requires_base_url:
        return True
    return cfg.base_url is not None


def create_async_client(timeout_seconds: float) -> httpx.AsyncClient:
    return httpx.AsyncClient(timeout=httpx.Timeout(timeout_seconds))


async def check_provider_health(
    settings: Optional[ProviderSettings] = None,
    timeout_seconds: float = 3.0,
) -> Optional[bool]:
    cfg = settings or get_provider_settings()
    adapter = get_active_adapter(cfg.provider)
    if not adapter.requires_base_url:
        return True
    if not cfg.base_url:
        return None

    headers = adapter.build_headers(cfg)
    health_url = adapter.health_url(cfg)

    try:
        async with create_async_client(timeout_seconds) as client:
            resp = await client.get(health_url, headers=headers)
        return adapter.parse_health_response(resp)
    except (httpx.HTTPError, ValueError):
        return False


async def call_chat_provider(
    messages: List[Dict[str, str]],
    user_query: str,
    target_language: str,
    settings: Optional[ProviderSettings] = None,
) -> Tuple[str, float]:
    """
    Dispatch chat messages through the active adapter (`local_qwen`, `colab`,
    `kaggle`, `ollama`, `openai_compat`, or `mock`). Returns `(reply_text, elapsed_s)`.
    """
    cfg = settings or get_provider_settings()
    adapter = get_active_adapter(cfg.provider)

    if adapter.name == "mock":
        t0 = time.perf_counter()
        return generate_mock_reply(user_query, target_language), time.perf_counter() - t0

    endpoint, payload = adapter.build_request(cfg, messages)
    headers = adapter.build_headers(cfg)
    host_display = urlparse(endpoint).netloc or cfg.provider

    logger.info(
        "Sending request | adapter=%s | format=%s | host=%s | model=%s | language=%s | timeout=%.1fs",
        cfg.provider,
        cfg.api_format,
        host_display,
        cfg.model,
        target_language,
        cfg.timeout_seconds,
    )

    started = time.perf_counter()
    try:
        async with create_async_client(cfg.timeout_seconds) as client:
            response = await client.post(endpoint, json=payload, headers=headers)
    except httpx.TimeoutException as exc:
        logger.warning(
            "AI adapter timeout after %.1fs | adapter=%s | host=%s",
            cfg.timeout_seconds,
            cfg.provider,
            host_display,
        )
        raise ProviderTimeoutError(
            f"AI inference timed out after {int(cfg.timeout_seconds)}s."
        ) from exc
    except httpx.HTTPError as exc:
        logger.error(
            "Network error calling AI adapter=%s (%s) host=%s",
            cfg.provider,
            type(exc).__name__,
            host_display,
        )
        raise ProviderUnavailableError(
            f"Unable to reach {cfg.display_name or cfg.provider} at {host_display}."
        ) from exc

    if response.status_code >= 400:
        adapter.raise_for_http_status(response.status_code, cfg)

    try:
        data = response.json()
    except ValueError as exc:
        raise ProviderUnavailableError(
            f"{cfg.display_name or cfg.provider} returned non-JSON content."
        ) from exc

    elapsed = time.perf_counter() - started
    reply_text = adapter.extract_reply(data)
    logger.info(
        "Generation completed | adapter=%s | model=%s | elapsed=%.3fs",
        cfg.provider,
        cfg.model,
        elapsed,
    )
    return reply_text, elapsed


async def stream_chat_provider(
    messages: List[Dict[str, str]],
    user_query: str,
    target_language: str,
    settings: Optional[ProviderSettings] = None,
) -> AsyncIterator[Tuple[str, Optional[float]]]:
    """
    Yield `(delta_text, None)` chunks while streaming upstream tokens, and a final
    `("", elapsed_s)` sentinel at completion. Falls back to single-shot `call_chat_provider`
    when the active adapter uses a non-streaming endpoint.
    """
    cfg = settings or get_provider_settings()
    adapter = get_active_adapter(cfg.provider)

    if adapter.name == "mock":
        t0 = time.perf_counter()
        reply = generate_mock_reply(user_query, target_language)
        yield reply, None
        yield "", time.perf_counter() - t0
        return

    supports_sse = cfg.api_format == "openai" or adapter.name == "ollama"
    if not supports_sse:
        reply, elapsed = await call_chat_provider(
            messages=messages,
            user_query=user_query,
            target_language=target_language,
            settings=cfg,
        )
        yield reply, None
        yield "", elapsed
        return

    endpoint, payload = adapter.build_request(cfg, messages)
    payload["stream"] = True
    headers = adapter.build_headers(cfg)
    host_display = urlparse(endpoint).netloc or cfg.provider

    logger.info(
        "Streaming request | adapter=%s | format=%s | host=%s | model=%s | language=%s | timeout=%.1fs",
        cfg.provider,
        cfg.api_format,
        host_display,
        cfg.model,
        target_language,
        cfg.timeout_seconds,
    )

    started = time.perf_counter()
    emitted_any = False
    try:
        async with create_async_client(cfg.timeout_seconds) as client:
            async with client.stream("POST", endpoint, json=payload, headers=headers) as response:
                if response.status_code >= 400:
                    adapter.raise_for_http_status(response.status_code, cfg)

                async for raw_line in response.aiter_lines():
                    line = raw_line.strip()
                    if not line:
                        continue
                    if adapter.name == "ollama":
                        try:
                            obj = json.loads(line)
                        except ValueError:
                            continue
                        piece = ((obj.get("message") or {}).get("content")) or ""
                        if piece:
                            emitted_any = True
                            yield piece, None
                        if obj.get("done"):
                            break
                        continue

                    if line.startswith("data:"):
                        data_str = line[5:].strip()
                    else:
                        data_str = line
                    if data_str == "[DONE]":
                        break
                    try:
                        obj = json.loads(data_str)
                    except ValueError:
                        continue
                    choices = obj.get("choices") or []
                    if choices and isinstance(choices[0], dict):
                        delta = choices[0].get("delta") or {}
                        piece = delta.get("content")
                        if piece is None and isinstance(choices[0].get("message"), dict):
                            piece = choices[0]["message"].get("content")
                        if piece:
                            emitted_any = True
                            yield piece, None
    except httpx.TimeoutException as exc:
        logger.warning(
            "AI adapter stream timeout after %.1fs | adapter=%s | host=%s",
            cfg.timeout_seconds,
            cfg.provider,
            host_display,
        )
        raise ProviderTimeoutError(
            f"AI inference timed out after {int(cfg.timeout_seconds)}s."
        ) from exc
    except httpx.HTTPError as exc:
        logger.error(
            "Network error streaming AI adapter=%s (%s) host=%s",
            cfg.provider,
            type(exc).__name__,
            host_display,
        )
        raise ProviderUnavailableError(
            f"Unable to reach {cfg.display_name or cfg.provider} at {host_display}."
        ) from exc

    if not emitted_any:
        raise ProviderUnavailableError(f"{cfg.display_name or cfg.provider} returned an empty response.")

    elapsed = time.perf_counter() - started
    logger.info(
        "Stream completed | adapter=%s | model=%s | elapsed=%.3fs",
        cfg.provider,
        cfg.model,
        elapsed,
    )
    yield "", elapsed
