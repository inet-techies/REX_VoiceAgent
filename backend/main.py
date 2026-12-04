"""
main.py - FastAPI Gateway Server for REX_VoiceAgent

Routes:
- GET  /         : API summary
- GET  /health   : Gateway, AI provider, and in-RAM knowledge base readiness
- POST /chat     : Multilingual customer query endpoint
"""

from __future__ import annotations

from contextlib import asynccontextmanager
import json
import logging
import os
from pathlib import Path
from typing import Any, List, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, Query, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field, field_validator

try:
    from backend.ai_engine import (
        MAX_MESSAGE_LENGTH,
        SUPPORTED_LANGUAGES,
        AIConfigurationError,
        AIEngineError,
        AIRateLimitError,
        AIServiceUnavailableError,
        AITimeoutError,
        InvalidInputError,
        check_ai_health,
        generate_ai_response,
        get_active_model_name,
        get_ai_mode,
        is_ai_configured,
        normalize_language,
        stream_ai_response,
    )
    from backend.knowledge_base import kb_retriever
    from backend.tts import (
        MAX_TTS_TEXT_LENGTH,
        TTSError,
        normalize_voice_profile,
        synthesize_tts_stream,
    )
except ImportError:
    from ai_engine import (
        MAX_MESSAGE_LENGTH,
        SUPPORTED_LANGUAGES,
        AIConfigurationError,
        AIEngineError,
        AIRateLimitError,
        AIServiceUnavailableError,
        AITimeoutError,
        InvalidInputError,
        check_ai_health,
        generate_ai_response,
        get_active_model_name,
        get_ai_mode,
        is_ai_configured,
        normalize_language,
        stream_ai_response,
    )
    from knowledge_base import kb_retriever
    from tts import (
        MAX_TTS_TEXT_LENGTH,
        TTSError,
        normalize_voice_profile,
        synthesize_tts_stream,
    )

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(dotenv_path=ROOT_DIR / ".env", override=False)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("rex_voice_agent.api")


@asynccontextmanager
async def lifespan(app_instance: FastAPI):
    kb_retriever.load_once()
    yield


app = FastAPI(
    title="REX_VoiceAgent API",
    description="Multilingual AI voice assistant gateway supporting English, Tamil, Tanglish, and Hindi.",
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

_frontend_port = os.getenv("FRONTEND_PORT", "5173").strip() or "5173"
_raw_cors = os.getenv("CORS_ORIGINS", "").strip()
_allowed_origins = (
    [origin.strip() for origin in _raw_cors.split(",") if origin.strip()]
    if _raw_cors
    else [
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        f"http://localhost:{_frontend_port}",
        f"http://127.0.0.1:{_frontend_port}",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
    ]
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class HealthResponse(BaseModel):
    status: str
    service: str
    version: str
    ai_provider: str
    ai_mode: str
    ai_model: Optional[str] = None
    ai_configured: bool
    ai_service_reachable: Optional[bool] = None
    colab_reachable: Optional[bool] = None
    kb_loaded: bool
    kb_chunks: int
    supported_languages: List[str]


class ChatRequest(BaseModel):
    customer_message: str = Field(..., min_length=1, max_length=MAX_MESSAGE_LENGTH)
    language: Optional[str] = Field(default=None)

    @field_validator("customer_message")
    @classmethod
    def check_message_not_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("customer_message cannot be empty or whitespace only.")
        return cleaned

    @field_validator("language")
    @classmethod
    def check_supported_language(cls, value: Optional[str]) -> Optional[str]:
        try:
            return normalize_language(value)
        except InvalidInputError as exc:
            raise ValueError(str(exc)) from exc


class ChatResponse(BaseModel):
    ai_response: str
    detected_language: str
    success: bool


class TTSRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=MAX_TTS_TEXT_LENGTH)
    language: Optional[str] = Field(default="english")
    voice_profile: Optional[str] = Field(default="female")
    speech_rate: float = Field(default=1.0, ge=0.7, le=1.5)

    @field_validator("text")
    @classmethod
    def check_tts_text_not_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("text cannot be empty or whitespace only.")
        return cleaned

    @field_validator("voice_profile")
    @classmethod
    def check_voice_profile(cls, value: Optional[str]) -> str:
        return normalize_voice_profile(value)


class ErrorResponse(BaseModel):
    success: bool = False
    error: str
    detail: Any = None


@app.exception_handler(RequestValidationError)
async def request_validation_exception_handler(
    request: Request, exc: RequestValidationError
) -> JSONResponse:
    formatted = [
        {
            "type": err.get("type", "validation_error"),
            "loc": list(err.get("loc", ())),
            "msg": err.get("msg", "Invalid value"),
        }
        for err in exc.errors()
    ]
    logger.warning("Validation error on %s %s: %s", request.method, request.url.path, formatted)
    return JSONResponse(
        status_code=getattr(status, "HTTP_422_UNPROCESSABLE_CONTENT", 422),
        content=ErrorResponse(success=False, error="Invalid request payload", detail=formatted).model_dump(),
    )


@app.exception_handler(InvalidInputError)
async def invalid_input_exception_handler(request: Request, exc: InvalidInputError) -> JSONResponse:
    logger.warning("Invalid input on %s %s: %s", request.method, request.url.path, exc)
    return JSONResponse(
        status_code=status.HTTP_400_BAD_REQUEST,
        content=ErrorResponse(success=False, error="Invalid input", detail=str(exc)).model_dump(),
    )


@app.exception_handler(AIConfigurationError)
async def ai_configuration_exception_handler(
    request: Request, exc: AIConfigurationError
) -> JSONResponse:
    logger.error("AI configuration error on %s %s: %s", request.method, request.url.path, exc)
    return JSONResponse(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        content=ErrorResponse(success=False, error="AI configuration error", detail=str(exc)).model_dump(),
    )


@app.exception_handler(AIRateLimitError)
async def ai_rate_limit_exception_handler(request: Request, exc: AIRateLimitError) -> JSONResponse:
    return JSONResponse(
        status_code=status.HTTP_429_TOO_MANY_REQUESTS,
        content=ErrorResponse(success=False, error="AI rate limit exceeded", detail=str(exc)).model_dump(),
    )


@app.exception_handler(AITimeoutError)
async def ai_timeout_exception_handler(request: Request, exc: AITimeoutError) -> JSONResponse:
    return JSONResponse(
        status_code=status.HTTP_504_GATEWAY_TIMEOUT,
        content=ErrorResponse(success=False, error="AI request timed out", detail=str(exc)).model_dump(),
    )


@app.exception_handler(AIServiceUnavailableError)
async def ai_unavailable_exception_handler(
    request: Request, exc: AIServiceUnavailableError
) -> JSONResponse:
    logger.error("AI service unavailable on %s %s: %s", request.method, request.url.path, exc)
    return JSONResponse(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        content=ErrorResponse(success=False, error="AI service unavailable", detail=str(exc)).model_dump(),
    )


@app.exception_handler(AIEngineError)
async def ai_engine_exception_handler(request: Request, exc: AIEngineError) -> JSONResponse:
    logger.error("AI engine error on %s %s: %s", request.method, request.url.path, exc)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content=ErrorResponse(
            success=False,
            error="AI processing error",
            detail="Unable to generate a response right now. Please try again shortly.",
        ).model_dump(),
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.exception("Unhandled error on %s %s", request.method, request.url.path, exc_info=exc)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content=ErrorResponse(
            success=False,
            error="Internal server error",
            detail="An unexpected server error occurred.",
        ).model_dump(),
    )


@app.get("/", tags=["General"])
async def root() -> dict[str, str]:
    return {
        "message": "Welcome to REX_VoiceAgent Backend API",
        "health_check": "/health",
        "swagger_docs": "/docs",
    }


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check() -> HealthResponse:
    if not kb_retriever.loaded:
        kb_retriever.load_once()

    try:
        provider = get_ai_mode()
    except AIConfigurationError:
        provider = "unconfigured"

    configured = is_ai_configured()
    reachable = await check_ai_health() if configured else None

    return HealthResponse(
        status="healthy",
        service="REX_VoiceAgent Backend",
        version=app.version,
        ai_provider=provider,
        ai_mode=provider,
        ai_model=get_active_model_name(),
        ai_configured=configured,
        ai_service_reachable=reachable,
        colab_reachable=reachable,
        kb_loaded=kb_retriever.loaded and len(kb_retriever.chunks) > 0,
        kb_chunks=len(kb_retriever.chunks),
        supported_languages=list(SUPPORTED_LANGUAGES),
    )


@app.post("/chat", response_model=ChatResponse, tags=["Chat"])
async def chat(request: ChatRequest) -> ChatResponse:
    logger.info(
        "Processing /chat request (language_hint=%s, message_length=%d)",
        request.language or "auto",
        len(request.customer_message),
    )

    result = await generate_ai_response(
        customer_message=request.customer_message,
        language=request.language,
    )

    return ChatResponse(
        ai_response=str(result["ai_response"]),
        detected_language=str(result["detected_language"]),
        success=bool(result["success"]),
    )


@app.post("/chat/stream", tags=["Chat"])
async def chat_stream(payload: ChatRequest, request: Request) -> StreamingResponse:
    logger.info(
        "Processing /chat/stream request (language_hint=%s, message_length=%d)",
        payload.language or "auto",
        len(payload.customer_message),
    )

    async def ndjson_generator():
        try:
            async for event in stream_ai_response(
                customer_message=payload.customer_message,
                language=payload.language,
            ):
                if await request.is_disconnected():
                    break
                yield json.dumps(event, ensure_ascii=False) + "\n"
        except AIEngineError as exc:
            yield json.dumps({"type": "error", "detail": str(exc)}, ensure_ascii=False) + "\n"
        except Exception as exc:
            logger.exception("Unhandled error in /chat/stream", exc_info=exc)
            yield (
                json.dumps(
                    {"type": "error", "detail": "Unable to generate a response right now."},
                    ensure_ascii=False,
                )
                + "\n"
            )

    return StreamingResponse(
        ndjson_generator(),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


async def _build_tts_response(
    text: str,
    language: Optional[str],
    voice_profile: Optional[str],
    speech_rate: float,
) -> StreamingResponse:
    audio_stream = synthesize_tts_stream(
        text=text,
        language=language,
        voice_profile=voice_profile,
        speech_rate=speech_rate,
    )
    iterator = audio_stream.__aiter__()
    try:
        first_chunk = await iterator.__anext__()
    except StopAsyncIteration:
        raise TTSError("No audio generated.")

    async def mp3_generator():
        yield first_chunk
        async for chunk in iterator:
            yield chunk

    return StreamingResponse(
        mp3_generator(),
        media_type="audio/mpeg",
        headers={"Cache-Control": "public, max-age=300", "X-Accel-Buffering": "no"},
    )


@app.post("/tts", tags=["Voice"])
async def synthesize_speech_post(payload: TTSRequest) -> StreamingResponse:
    try:
        return await _build_tts_response(
            text=payload.text,
            language=payload.language,
            voice_profile=payload.voice_profile,
            speech_rate=payload.speech_rate,
        )
    except TTSError as exc:
        raise AIServiceUnavailableError(str(exc)) from exc


@app.get("/tts", tags=["Voice"])
async def synthesize_speech_get(
    text: str = Query(..., min_length=1, max_length=MAX_TTS_TEXT_LENGTH),
    language: Optional[str] = Query(default="english"),
    voice_profile: Optional[str] = Query(default="female"),
    speech_rate: float = Query(default=1.0, ge=0.7, le=1.5),
) -> StreamingResponse:
    cleaned = text.strip()
    if not cleaned:
        raise InvalidInputError("text cannot be empty or whitespace only.")
    try:
        return await _build_tts_response(
            text=cleaned,
            language=language,
            voice_profile=voice_profile,
            speech_rate=speech_rate,
        )
    except TTSError as exc:
        raise AIServiceUnavailableError(str(exc)) from exc


if __name__ == "__main__":
    import uvicorn

    host = os.getenv("BACKEND_HOST", "127.0.0.1").strip() or "127.0.0.1"
    try:
        port = int(os.getenv("BACKEND_PORT", "8001"))
    except ValueError:
        port = 8001
    uvicorn.run(app, host=host, port=port)
