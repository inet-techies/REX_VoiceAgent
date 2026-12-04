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
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
import inspect
import json
import logging
import os
from pathlib import Path
import queue
import secrets
import threading
import time
from typing import Any, Dict, Iterator, List, Optional

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.responses import StreamingResponse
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
_LLAMA_EXECUTOR: Optional[ThreadPoolExecutor] = None


def _get_llama_executor() -> ThreadPoolExecutor:
    global _LLAMA_EXECUTOR
    if _LLAMA_EXECUTOR is None:
        _LLAMA_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="llama-engine")
    return _LLAMA_EXECUTOR


@asynccontextmanager
async def lifespan(app_instance: FastAPI):
    global _LLAMA_EXECUTOR
    loop = asyncio.get_running_loop()
    await loop.run_in_executor(_get_llama_executor(), runtime.load)
    try:
        yield
    finally:
        runtime.unload()
        if _LLAMA_EXECUTOR is not None:
            _LLAMA_EXECUTOR.shutdown(wait=False)
            _LLAMA_EXECUTOR = None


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
    max_tokens: int = Field(default=60, ge=1, le=1024)
    temperature: float = Field(default=0.1, ge=0.0, le=2.0)
    stream: bool = False


class SimpleChatRequest(BaseModel):
    message: str = Field(..., min_length=1)
    max_new_tokens: int = Field(default=60, ge=1, le=1024)
    temperature: float = Field(default=0.1, ge=0.0, le=2.0)


class SimpleChatResponse(BaseModel):
    response: str
    response_time: float


def _supports_kwarg(llm_obj: Any, kwarg_name: str) -> bool:
    try:
        sig = inspect.signature(llm_obj.create_chat_completion)
    except (TypeError, ValueError):
        return False
    params = sig.parameters
    return kwarg_name in params or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    )


def _max_generation_seconds() -> float:
    return float(_read_int_env("AI_MAX_GENERATION_SECONDS", 60, minimum=10))


def _stream_or_collect_sync(
    messages: List[Dict[str, str]],
    max_tokens: int,
    temperature: float,
    cancel_event: threading.Event,
    token_queue: Optional["queue.Queue[Optional[Dict[str, Any]]]"] = None,
) -> Dict[str, Any]:
    if runtime.llm is None:
        raise RuntimeError(runtime.load_error or "Model is not loaded.")

    started = time.perf_counter()
    deadline = started + _max_generation_seconds()

    extra_kwargs: Dict[str, Any] = {}
    if _supports_kwarg(runtime.llm, "repeat_penalty"):
        extra_kwargs["repeat_penalty"] = 1.18

    if not _supports_kwarg(runtime.llm, "stream"):
        completion = runtime.llm.create_chat_completion(
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            **extra_kwargs,
        )
        elapsed = time.perf_counter() - started
        choices = completion.get("choices", []) if isinstance(completion, dict) else []
        content = ""
        finish_reason = "stop"
        if choices and isinstance(choices[0], dict):
            content = (choices[0].get("message", {}).get("content") or "").strip()
            finish_reason = choices[0].get("finish_reason", "stop")
        if token_queue is not None:
            if content:
                token_queue.put({"delta": content})
            token_queue.put({"done": True, "finish_reason": finish_reason, "elapsed": elapsed})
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
        return {"content": content, "finish_reason": finish_reason, "usage": usage, "generation_time": round(elapsed, 3)}

    chunks: List[str] = []
    finish_reason = "stop"
    token_count = 0
    usage: Dict[str, Any] = {}
    aborted = False

    iterator: Iterator[Dict[str, Any]] = runtime.llm.create_chat_completion(
        messages=messages,
        max_tokens=max_tokens,
        temperature=temperature,
        stream=True,
        **extra_kwargs,
    )
    for part in iterator:
        if cancel_event.is_set():
            aborted = True
            finish_reason = "cancelled"
            break
        if time.perf_counter() > deadline:
            aborted = True
            finish_reason = "timeout"
            break
        if isinstance(part, dict) and isinstance(part.get("usage"), dict):
            usage = part["usage"]
        part_choices = part.get("choices", []) if isinstance(part, dict) else []
        if not part_choices or not isinstance(part_choices[0], dict):
            continue
        delta_obj = part_choices[0].get("delta") or {}
        piece = delta_obj.get("content") or ""
        if piece:
            chunks.append(piece)
            token_count += 1
            if token_queue is not None:
                token_queue.put({"delta": piece})
        if part_choices[0].get("finish_reason"):
            finish_reason = part_choices[0]["finish_reason"]

    elapsed = time.perf_counter() - started
    content = "".join(chunks).strip()
    if "completion_tokens" not in usage:
        usage = {
            "prompt_tokens": usage.get("prompt_tokens", 0),
            "completion_tokens": token_count,
        }
    tps = (token_count / elapsed) if elapsed > 0 and token_count else 0.0
    logger.info(
        "AI generation | model=%s | completion_tokens=%s | aborted=%s | time=%.2fs (%.2f tok/s)",
        runtime.model_name,
        token_count,
        aborted,
        elapsed,
        tps,
    )
    if token_queue is not None:
        token_queue.put({"done": True, "finish_reason": finish_reason, "elapsed": elapsed})
    return {
        "content": content,
        "finish_reason": finish_reason,
        "usage": usage,
        "generation_time": round(elapsed, 3),
        "aborted": aborted,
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


async def _run_with_disconnect_guard(
    request: Request,
    messages: List[Dict[str, str]],
    max_tokens: int,
    temperature: float,
) -> Dict[str, Any]:
    cancel_event = threading.Event()
    while runtime.inference_lock.locked():
        if await request.is_disconnected():
            raise HTTPException(status_code=499, detail="Request cancelled by client.")
        await asyncio.sleep(0.1)

    async with runtime.inference_lock:
        if await request.is_disconnected():
            raise HTTPException(status_code=499, detail="Request cancelled by client.")

        async def _watch() -> None:
            while not cancel_event.is_set():
                if await request.is_disconnected():
                    cancel_event.set()
                    return
                await asyncio.sleep(0.15)

        watcher = asyncio.create_task(_watch())
        try:
            loop = asyncio.get_running_loop()
            return await loop.run_in_executor(
                _get_llama_executor(),
                _stream_or_collect_sync,
                messages,
                max_tokens,
                temperature,
                cancel_event,
                None,
            )
        finally:
            cancel_event.set()
            watcher.cancel()
            try:
                await watcher
            except asyncio.CancelledError:
                pass


def _stream_worker(
    messages: List[Dict[str, str]],
    max_tokens: int,
    temperature: float,
    cancel_event: threading.Event,
    token_queue: "queue.Queue[Dict[str, Any]]",
) -> None:
    try:
        _stream_or_collect_sync(messages, max_tokens, temperature, cancel_event, token_queue)
    except Exception as exc:
        token_queue.put({"error": f"{type(exc).__name__}: {exc}"})


@app.post("/v1/chat/completions")
async def openai_chat_completions(
    payload: OpenAIChatRequest,
    request: Request,
    authenticated: bool = Depends(verify_optional_token),
) -> Any:
    _ = authenticated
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

    if payload.stream:
        async def sse_events():
            cancel_event = threading.Event()
            token_q: "queue.Queue[Dict[str, Any]]" = queue.Queue()
            completion_id = f"chatcmpl-{int(time.time())}"
            created_ts = int(time.time())

            while runtime.inference_lock.locked():
                if await request.is_disconnected():
                    return
                await asyncio.sleep(0.1)

            async with runtime.inference_lock:
                if await request.is_disconnected():
                    return

                loop = asyncio.get_running_loop()
                worker = loop.run_in_executor(
                    _get_llama_executor(),
                    _stream_worker,
                    formatted_messages,
                    payload.max_tokens,
                    payload.temperature,
                    cancel_event,
                    token_q,
                )
                try:
                    while True:
                        if await request.is_disconnected():
                            cancel_event.set()
                            break
                        drained = False
                        while True:
                            try:
                                item = token_q.get_nowait()
                            except queue.Empty:
                                break
                            drained = True
                            if "delta" in item:
                                chunk = {
                                    "id": completion_id,
                                    "object": "chat.completion.chunk",
                                    "created": created_ts,
                                    "model": runtime.model_name,
                                    "choices": [
                                        {
                                            "index": 0,
                                            "delta": {"content": item["delta"]},
                                            "finish_reason": None,
                                        }
                                    ],
                                }
                                yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
                            elif item.get("done") or "error" in item:
                                final_chunk = {
                                    "id": completion_id,
                                    "object": "chat.completion.chunk",
                                    "created": created_ts,
                                    "model": runtime.model_name,
                                    "choices": [
                                        {
                                            "index": 0,
                                            "delta": {},
                                            "finish_reason": item.get("finish_reason", "stop"),
                                        }
                                    ],
                                }
                                yield f"data: {json.dumps(final_chunk, ensure_ascii=False)}\n\n"
                                yield "data: [DONE]\n\n"
                                return
                        if worker.done() and token_q.empty():
                            yield "data: [DONE]\n\n"
                            return
                        if not drained:
                            await asyncio.sleep(0.03)
                finally:
                    cancel_event.set()
                    try:
                        await worker
                    except Exception:
                        pass

        return StreamingResponse(sse_events(), media_type="text/event-stream")

    result = await _run_with_disconnect_guard(
        request=request,
        messages=formatted_messages,
        max_tokens=payload.max_tokens,
        temperature=payload.temperature,
    )

    content = result.get("content", "")
    if not content:
        raise HTTPException(status_code=502, detail="Local model returned an empty response.")

    return {
        "id": f"chatcmpl-{int(time.time())}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": runtime.model_name,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": result.get("finish_reason", "stop"),
            }
        ],
        "usage": result.get("usage", {}),
        "generation_time": result["generation_time"],
    }


@app.post("/chat", response_model=SimpleChatResponse)
async def simple_chat(
    payload: SimpleChatRequest,
    request: Request,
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

    result = await _run_with_disconnect_guard(
        request=request,
        messages=[{"role": "user", "content": payload.message.strip()}],
        max_tokens=payload.max_new_tokens,
        temperature=payload.temperature,
    )

    content = result.get("content", "")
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

