"""
ai-service/main.py - Dedicated Local AI Inference Service for REX_VoiceAgent

Runs any GGUF model via llama-cpp-python entirely from settings in the shared
root .env (AI_MODEL_DIR, AI_MODEL, AI_N_CTX, AI_N_THREADS, AI_N_GPU_LAYERS).
Switching to another GGUF model later requires only changing AI_MODEL in .env.

Endpoints:
- GET  /health               : Model readiness & runtime diagnostics
- POST /v1/chat/completions  : OpenAI-compatible chat endpoint (primary)
- POST /chat                 : Simple {message, max_new_tokens} compatibility route
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import logging
import os
from pathlib import Path
import secrets
import time
from typing import Any, Dict, List, Optional

import anyio
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(dotenv_path=ROOT_DIR / ".env", override=False)

logger = logging.getLogger("rex_voice_agent.ai_service")
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(
        logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    )
    logger.addHandler(_handler)
logger.setLevel(logging.INFO)
logger.propagate = False


def _read_int_env(name: str, default: int, minimum: int = 0) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return max(minimum, int(raw))
    except ValueError:
        return default


def _read_bool_env(name: str, default: bool) -> bool:
    raw = os.getenv(name, "").strip().lower()
    if not raw:
        return default
    if raw in {"1", "true", "yes", "on"}:
        return True
    if raw in {"0", "false", "no", "off"}:
        return False
    return default


def _get_api_key() -> Optional[str]:
    key = (
        os.getenv("AI_API_KEY")
        or os.getenv("GEMMA_API_TOKEN")
        or ""
    ).strip()
    if not key or key.lower() in {"none", "your_api_key_here", "your_gemma_api_token_here"}:
        return None
    return key


def resolve_model_path() -> Path:
    model_dir_raw = os.getenv("AI_MODEL_DIR", str(Path(__file__).resolve().parent / "models")).strip()
    model_dir = Path(model_dir_raw)
    if not model_dir.is_absolute():
        model_dir = (ROOT_DIR / model_dir).resolve()

    model_name = (
        os.getenv("AI_MODEL")
        or "qwen2.5-3b-instruct-q4_k_m.gguf"
    ).strip()
    candidate = Path(model_name)
    if candidate.is_absolute():
        return candidate
    if candidate.suffix.lower() != ".gguf":
        # Allow bare model names when paired with a matching .gguf file in AI_MODEL_DIR
        gguf_path = model_dir / f"{candidate.name}.gguf"
        if gguf_path.exists():
            return gguf_path
    return model_dir / candidate


class _ModelRuntimeState:
    def __init__(self) -> None:
        self.llm: Any = None
        self.model_path: Optional[Path] = None
        self.model_name: str = ""
        self.load_time_seconds: Optional[float] = None
        self.load_error: Optional[str] = None
        self.inference_lock = asyncio.Lock()

    def load(self) -> None:
        self.llm = None
        self.load_error = None
        self.load_time_seconds = None
        self.model_path = resolve_model_path()
        self.model_name = self.model_path.name

        if not self.model_path.exists() or not self.model_path.is_file():
            self.load_error = (
                f"GGUF model file not found at {self.model_path}. "
                "Run `python scripts/download-model.py` to download it onto D:."
            )
            logger.warning(self.load_error)
            return

        n_ctx = _read_int_env("AI_N_CTX", 2048, minimum=512)
        n_threads = _read_int_env("AI_N_THREADS", min(4, os.cpu_count() or 4), minimum=1)
        n_batch = _read_int_env("AI_N_BATCH", 256, minimum=32)
        n_gpu_layers = _read_int_env("AI_N_GPU_LAYERS", 0, minimum=0)
        use_mmap = _read_bool_env("AI_USE_MMAP", False)
        chat_format = os.getenv("AI_CHAT_FORMAT", "").strip() or None

        started = time.perf_counter()
        try:
            from llama_cpp import Llama

            kwargs: Dict[str, Any] = {
                "model_path": str(self.model_path),
                "n_ctx": n_ctx,
                "n_threads": n_threads,
                "n_threads_batch": n_threads,
                "n_batch": n_batch,
                "n_gpu_layers": n_gpu_layers,
                "use_mmap": use_mmap,
                "use_mlock": False,
                "verbose": False,
            }
            if chat_format:
                kwargs["chat_format"] = chat_format

            self.llm = Llama(**kwargs)
            if _read_bool_env("AI_WARMUP", True):
                self.llm.create_chat_completion(
                    messages=[
                        {"role": "system", "content": "Reply concisely in one short sentence."},
                        {"role": "user", "content": "Introduce REX."},
                    ],
                    max_tokens=8,
                    temperature=0.0,
                )
            self.load_time_seconds = round(time.perf_counter() - started, 3)
            logger.info(
                "Loaded GGUF model into RAM | file=%s | n_ctx=%d | n_threads=%d | n_gpu_layers=%d | load_time=%.3fs",
                self.model_name,
                n_ctx,
                n_threads,
                n_gpu_layers,
                self.load_time_seconds,
            )
        except Exception as exc:
            self.load_error = f"Failed to initialize llama-cpp-python model ({type(exc).__name__}): {exc}"
            logger.error(self.load_error)

    def unload(self) -> None:
        self.llm = None


runtime = _ModelRuntimeState()


@asynccontextmanager
async def lifespan(app_instance: FastAPI):
    await anyio.to_thread.run_sync(runtime.load)
    try:
        yield
    finally:
        runtime.unload()


app = FastAPI(
    title="REX AI Inference Service",
    version="1.0.0",
    lifespan=lifespan,
)

security = HTTPBearer(auto_error=False)


def verify_optional_token(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(security),
) -> bool:
    expected = _get_api_key()
    if not expected:
        return True
    if not credentials or not secrets.compare_digest(credentials.credentials, expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing AI service Bearer token.",
        )
    return True


class ChatMessageInput(BaseModel):
    role: str = Field(..., pattern="^(system|user|assistant)$")
    content: str


class OpenAIChatRequest(BaseModel):
    model: Optional[str] = None
    messages: List[ChatMessageInput] = Field(..., min_length=1)
    max_tokens: int = Field(default=120, ge=1, le=1024)
    temperature: float = Field(default=0.1, ge=0.0, le=2.0)


class SimpleChatRequest(BaseModel):
    message: str = Field(..., min_length=1)
    max_new_tokens: int = Field(default=120, ge=1, le=1024)
    temperature: float = Field(default=0.1, ge=0.0, le=2.0)


class SimpleChatResponse(BaseModel):
    response: str
    response_time: float


def _run_chat_completion_sync(
    messages: List[Dict[str, str]],
    max_tokens: int,
    temperature: float,
) -> Dict[str, Any]:
    if runtime.llm is None:
        raise RuntimeError(runtime.load_error or "Model is not loaded.")

    started = time.perf_counter()
    completion = runtime.llm.create_chat_completion(
        messages=messages,
        max_tokens=max_tokens,
        temperature=temperature,
    )
    elapsed = time.perf_counter() - started
    usage = completion.get("usage", {}) if isinstance(completion, dict) else {}
    completion_tokens = usage.get("completion_tokens", 0)
    prompt_tokens = usage.get("prompt_tokens", 0)
    tps = (completion_tokens / elapsed) if elapsed > 0 and completion_tokens else 0.0

    logger.info(
        "AI generation | model=%s | prompt_tokens=%s | completion_tokens=%s | time=%.2fs (%.2f tok/s)",
        runtime.model_name,
        prompt_tokens,
        completion_tokens,
        elapsed,
        tps,
    )
    return {
        "completion": completion,
        "generation_time": round(elapsed, 3),
    }


@app.get("/health")
def health() -> Dict[str, Any]:
    loaded = runtime.llm is not None
    return {
        "status": "online" if loaded else "degraded",
        "service": "REX AI Service",
        "runtime": "llama-cpp-python",
        "model": runtime.model_name,
        "model_loaded": loaded,
        "model_path": str(runtime.model_path) if runtime.model_path else None,
        "load_time_seconds": runtime.load_time_seconds,
        "error": runtime.load_error,
    }


@app.post("/v1/chat/completions")
async def openai_chat_completions(
    payload: OpenAIChatRequest,
    request: Request,
    authenticated: bool = Depends(verify_optional_token),
) -> Dict[str, Any]:
    _ = (authenticated, request)
    if runtime.llm is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=runtime.load_error or "Local AI model is not loaded yet.",
        )

    formatted_messages = [
        {"role": msg.role, "content": msg.content}
        for msg in payload.messages
        if msg.content.strip()
    ]
    if not formatted_messages:
        raise HTTPException(status_code=400, detail="messages must contain non-empty content.")

    async with runtime.inference_lock:
        result = await anyio.to_thread.run_sync(
            _run_chat_completion_sync,
            formatted_messages,
            payload.max_tokens,
            payload.temperature,
        )

    completion = result["completion"]
    choices = completion.get("choices", [])
    content = ""
    if choices and isinstance(choices[0], dict):
        content = (choices[0].get("message", {}).get("content") or "").strip()

    if not content:
        raise HTTPException(status_code=502, detail="Local model returned an empty response.")

    return {
        "id": completion.get("id", f"chatcmpl-{int(time.time())}"),
        "object": "chat.completion",
        "created": completion.get("created", int(time.time())),
        "model": runtime.model_name,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": choices[0].get("finish_reason", "stop"),
            }
        ],
        "usage": completion.get("usage", {}),
        "generation_time": result["generation_time"],
    }


@app.post("/chat", response_model=SimpleChatResponse)
async def simple_chat(
    payload: SimpleChatRequest,
    authenticated: bool = Depends(verify_optional_token),
) -> SimpleChatResponse:
    _ = authenticated
    if runtime.llm is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=runtime.load_error or "Local AI model is not loaded yet.",
        )
    if not payload.message.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty.")

    async with runtime.inference_lock:
        result = await anyio.to_thread.run_sync(
            _run_chat_completion_sync,
            [{"role": "user", "content": payload.message.strip()}],
            payload.max_new_tokens,
            payload.temperature,
        )

    choices = result["completion"].get("choices", [])
    content = ""
    if choices and isinstance(choices[0], dict):
        content = (choices[0].get("message", {}).get("content") or "").strip()

    if not content:
        raise HTTPException(status_code=502, detail="Local model returned an empty response.")

    return SimpleChatResponse(
        response=content,
        response_time=round(float(result["generation_time"]), 2),
    )


if __name__ == "__main__":
    import uvicorn

    host = os.getenv("AI_SERVICE_HOST", "127.0.0.1").strip() or "127.0.0.1"
    port = _read_int_env("AI_SERVICE_PORT", 8000, minimum=1)
    uvicorn.run(app, host=host, port=port)

