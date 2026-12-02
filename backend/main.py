"""
main.py - FastAPI Application Entry Point for REX_VoiceAgent

This module defines the REST API server for REX_VoiceAgent:
- GET  /         : Friendly API overview with links to /health and /docs
- GET  /health   : Health-check endpoint showing AI mode and configuration status
- POST /chat     : Multilingual customer-support endpoint (English, Tamil, Tanglish)

Run from the REX_VoiceAgent root directory on Windows:
    uvicorn backend.main:app --reload --port 8001
"""

from __future__ import annotations

import logging
from typing import Any, List, Optional

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

# Support running from either the project root (`uvicorn backend.main:app`)
# or inside the backend folder (`uvicorn main:app`).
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
        check_gemma_health,
        generate_ai_response,
        get_active_model_name,
        get_ai_mode,
        is_ai_configured,
        normalize_language,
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
        check_gemma_health,
        generate_ai_response,
        get_active_model_name,
        get_ai_mode,
        is_ai_configured,
        normalize_language,
    )

# ---------------------------------------------------------------------------
# Logging Configuration
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("rex_voice_agent.api")


# ---------------------------------------------------------------------------
# FastAPI App Initialization
# ---------------------------------------------------------------------------

app = FastAPI(
    title="REX_VoiceAgent API",
    description=(
        "AI-powered multilingual customer support API supporting "
        "English, Tamil, Tanglish, and Hindi."
    ),
    version="0.3.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# Allow local React development servers to call this API once the frontend is added.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Pydantic Request & Response Models (Schemas)
# ---------------------------------------------------------------------------

class HealthResponse(BaseModel):
    """Schema returned by the GET /health endpoint."""

    status: str = Field(..., examples=["healthy"])
    service: str = Field(..., examples=["REX_VoiceAgent Backend"])
    version: str = Field(..., examples=["0.3.0"])
    ai_mode: str = Field(..., examples=["gemma"])
    ai_model: Optional[str] = Field(default=None, examples=["google/gemma-3-4b-it"])
    ai_configured: bool = Field(..., examples=[True])
    colab_reachable: Optional[bool] = Field(default=None, examples=[True])
    supported_languages: List[str] = Field(
        ..., examples=[["english", "tamil", "tanglish", "hindi"]]
    )


class ChatRequest(BaseModel):
    """Schema accepted by the POST /chat endpoint."""

    customer_message: str = Field(
        ...,
        min_length=1,
        max_length=MAX_MESSAGE_LENGTH,
        description="Customer's message in English, Tamil, Tanglish, or Hindi.",
        examples=["En order innum delivery aagala. Enna panrathu?"],
    )
    language: Optional[str] = Field(
        default=None,
        description=(
            "Optional language hint ('english', 'tamil', 'tanglish', 'hindi', or omit / 'auto' "
            "for automatic language detection)."
        ),
        examples=["tanglish"],
    )

    @field_validator("customer_message")
    @classmethod
    def check_message_not_blank(cls, value: str) -> str:
        """Reject messages that contain only spaces, tabs, or newlines."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("customer_message cannot be empty or whitespace only.")
        return cleaned

    @field_validator("language")
    @classmethod
    def check_supported_language(cls, value: Optional[str]) -> Optional[str]:
        """Validate and normalize the optional language field."""
        try:
            return normalize_language(value)
        except InvalidInputError as exc:
            # Pydantic field validators expect ValueError for clean 422 reporting.
            raise ValueError(str(exc)) from exc


class ChatResponse(BaseModel):
    """Schema returned by the POST /chat endpoint."""

    ai_response: str = Field(
        ...,
        description="Generated customer support reply in the detected/selected language.",
        examples=[
            "Kandippa unga order track panna help panren. Dayavu seidhu unga Order ID sollunga."
        ],
    )
    detected_language: str = Field(
        ...,
        description="Detected or selected language ('english', 'tamil', 'tanglish', or 'hindi').",
        examples=["tanglish"],
    )
    success: bool = Field(
        ...,
        description="Indicates whether the request was processed successfully.",
        examples=[True],
    )


class ErrorResponse(BaseModel):
    """Standard error payload returned when validation or server errors occur."""

    success: bool = Field(default=False, examples=[False])
    error: str = Field(..., examples=["Validation error"])
    detail: Any = Field(default=None)


# ---------------------------------------------------------------------------
# Global Exception Handlers
# ---------------------------------------------------------------------------

@app.exception_handler(RequestValidationError)
async def request_validation_exception_handler(
    request: Request, exc: RequestValidationError
) -> JSONResponse:
    """Format FastAPI / Pydantic validation errors cleanly as JSON (HTTP 422)."""
    formatted_errors = [
        {
            "type": err.get("type", "validation_error"),
            "loc": list(err.get("loc", ())),
            "msg": err.get("msg", "Invalid value"),
        }
        for err in exc.errors()
    ]
    logger.warning(
        "Validation error on %s %s: %s", request.method, request.url.path, formatted_errors
    )
    payload = ErrorResponse(
        success=False,
        error="Invalid request payload",
        detail=formatted_errors,
    )
    return JSONResponse(
        status_code=getattr(status, "HTTP_422_UNPROCESSABLE_CONTENT", 422),
        content=payload.model_dump(),
    )


@app.exception_handler(InvalidInputError)
async def invalid_input_exception_handler(
    request: Request, exc: InvalidInputError
) -> JSONResponse:
    """Handle domain-level input validation errors raised by ai_engine (HTTP 400)."""
    logger.warning("Invalid input on %s %s: %s", request.method, request.url.path, exc)
    payload = ErrorResponse(
        success=False,
        error="Invalid input",
        detail=str(exc),
    )
    return JSONResponse(
        status_code=status.HTTP_400_BAD_REQUEST,
        content=payload.model_dump(),
    )


@app.exception_handler(AIConfigurationError)
async def ai_configuration_exception_handler(
    request: Request, exc: AIConfigurationError
) -> JSONResponse:
    """Handle missing or invalid AI configuration (HTTP 503)."""
    logger.error("AI configuration error on %s %s: %s", request.method, request.url.path, exc)
    payload = ErrorResponse(
        success=False,
        error="AI configuration error",
        detail=str(exc),
    )
    return JSONResponse(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        content=payload.model_dump(),
    )


@app.exception_handler(AIRateLimitError)
async def ai_rate_limit_exception_handler(
    request: Request, exc: AIRateLimitError
) -> JSONResponse:
    """Handle upstream rate limits / quota exhaustion cleanly (HTTP 429)."""
    logger.warning("AI rate limit hit on %s %s", request.method, request.url.path)
    payload = ErrorResponse(
        success=False,
        error="AI rate limit exceeded",
        detail=str(exc),
    )
    return JSONResponse(
        status_code=status.HTTP_429_TOO_MANY_REQUESTS,
        content=payload.model_dump(),
    )


@app.exception_handler(AITimeoutError)
async def ai_timeout_exception_handler(
    request: Request, exc: AITimeoutError
) -> JSONResponse:
    """Handle upstream AI timeout errors cleanly (HTTP 504)."""
    logger.warning("AI request timed out on %s %s", request.method, request.url.path)
    payload = ErrorResponse(
        success=False,
        error="AI request timed out",
        detail=str(exc),
    )
    return JSONResponse(
        status_code=status.HTTP_504_GATEWAY_TIMEOUT,
        content=payload.model_dump(),
    )


@app.exception_handler(AIServiceUnavailableError)
async def ai_unavailable_exception_handler(
    request: Request, exc: AIServiceUnavailableError
) -> JSONResponse:
    """Handle upstream network or Gemini service failures cleanly (HTTP 503)."""
    logger.error("AI service unavailable on %s %s: %s", request.method, request.url.path, exc)
    payload = ErrorResponse(
        success=False,
        error="AI service unavailable",
        detail=str(exc),
    )
    return JSONResponse(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        content=payload.model_dump(),
    )


@app.exception_handler(AIEngineError)
async def ai_engine_exception_handler(
    request: Request, exc: AIEngineError
) -> JSONResponse:
    """Handle any other unexpected AI engine errors (HTTP 500)."""
    logger.error("AI engine error on %s %s: %s", request.method, request.url.path, exc)
    payload = ErrorResponse(
        success=False,
        error="AI processing error",
        detail="Unable to generate a response right now. Please try again shortly.",
    )
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content=payload.model_dump(),
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Catch-all handler so internal stack traces are never leaked to callers."""
    logger.exception("Unhandled error on %s %s", request.method, request.url.path, exc_info=exc)
    payload = ErrorResponse(
        success=False,
        error="Internal server error",
        detail="An unexpected server error occurred.",
    )
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content=payload.model_dump(),
    )


# ---------------------------------------------------------------------------
# API Endpoints
# ---------------------------------------------------------------------------

@app.get(
    "/",
    tags=["General"],
    summary="API Root Overview",
)
async def root() -> dict[str, str]:
    """Welcome endpoint directing users to Swagger docs and health checks."""
    return {
        "message": "Welcome to REX_VoiceAgent Backend API",
        "health_check": "/health",
        "swagger_docs": "/docs",
    }


@app.get(
    "/health",
    response_model=HealthResponse,
    status_code=status.HTTP_200_OK,
    tags=["Health"],
    summary="Health Check",
)
async def health_check() -> HealthResponse:
    """
    Verify that the FastAPI backend is alive and inspect active AI service status.
    """
    try:
        ai_mode = get_ai_mode()
    except AIConfigurationError:
        # Report misconfigured legacy mode cleanly without breaking /health
        ai_mode = "gemma"

    ai_configured = is_ai_configured()
    colab_reachable = (
        await check_gemma_health() if ai_mode == "gemma" and ai_configured else None
    )

    return HealthResponse(
        status="healthy",
        service="REX_VoiceAgent Backend",
        version=app.version,
        ai_mode=ai_mode,
        ai_model=get_active_model_name(),
        ai_configured=ai_configured,
        colab_reachable=colab_reachable,
        supported_languages=list(SUPPORTED_LANGUAGES),
    )


@app.post(
    "/chat",
    response_model=ChatResponse,
    responses={
        400: {"model": ErrorResponse, "description": "Bad request / invalid input"},
        422: {"model": ErrorResponse, "description": "Validation error"},
        429: {"model": ErrorResponse, "description": "AI rate limit exceeded"},
        503: {"model": ErrorResponse, "description": "AI configuration or upstream error"},
        504: {"model": ErrorResponse, "description": "AI request timed out"},
        500: {"model": ErrorResponse, "description": "Internal server error"},
    },
    status_code=status.HTTP_200_OK,
    tags=["Chat"],
    summary="Multilingual Customer Support Chat",
)
async def chat(request: ChatRequest) -> ChatResponse:
    """
    Accept a customer message and optional language hint, detect the language
    (if not explicitly provided), and return a customer-support AI response.
    """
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


# Allow starting the server directly via `python backend/main.py` if desired.
if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8001)
