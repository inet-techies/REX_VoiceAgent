/**
 * REX_VoiceAgent Frontend API Client
 * Connects cleanly to the FastAPI backend endpoints:
 *   - GET  /health
 *   - POST /chat
 */

const STORAGE_KEY_API_URL = "rex_backend_base_url";
export const DEFAULT_BACKEND_URL =
  import.meta.env?.VITE_BACKEND_URL || "http://127.0.0.1:8001";

export function getSavedBackendUrl() {
  try {
    const saved = window.localStorage.getItem(STORAGE_KEY_API_URL);
    return saved && saved.trim() ? saved.trim().replace(/\/+$/, "") : DEFAULT_BACKEND_URL;
  } catch {
    return DEFAULT_BACKEND_URL;
  }
}

export function saveBackendUrl(url) {
  const cleaned = (url || "").trim().replace(/\/+$/, "") || DEFAULT_BACKEND_URL;
  try {
    window.localStorage.setItem(STORAGE_KEY_API_URL, cleaned);
  } catch {
    // Ignore storage quota / privacy mode errors
  }
  return cleaned;
}

/**
 * Uses the Vite /api proxy during `npm run dev` when targeting the default local backend
 * so local development works without CORS port mismatches, and uses the direct
 * configured URL (`http://127.0.0.1:8001`) in production static builds or custom URLs.
 */
function buildEndpointUrl(baseUrl, endpointPath) {
  const normalizedBase = (baseUrl || DEFAULT_BACKEND_URL).replace(/\/+$/, "");
  const normalizedPath = endpointPath.startsWith("/") ? endpointPath : `/${endpointPath}`;

  if (
    import.meta.env?.DEV &&
    normalizedBase === DEFAULT_BACKEND_URL &&
    typeof window !== "undefined"
  ) {
    return `/api${normalizedPath}`;
  }
  return `${normalizedBase}${normalizedPath}`;
}

function parseErrorPayload(payload, statusCode, displayBaseUrl) {
  if (!payload || typeof payload !== "object") {
    if (statusCode === 502 || statusCode === 504) {
      return `Cannot reach FastAPI backend at ${displayBaseUrl}. Ensure Uvicorn is running on that port.`;
    }
    return `Request failed with HTTP ${statusCode}.`;
  }

  if (typeof payload.detail === "string" && payload.detail.trim()) {
    return payload.detail;
  }

  if (Array.isArray(payload.detail) && payload.detail.length > 0) {
    return payload.detail
      .map((item) => item?.msg || JSON.stringify(item))
      .join(" ");
  }

  if (typeof payload.error === "string" && payload.error.trim()) {
    return payload.error;
  }

  return `Request failed with HTTP ${statusCode}.`;
}

async function requestBackend(
  endpointPath,
  { method = "GET", body, timeoutMs = 15000, customBaseUrl, signal: externalSignal } = {}
) {
  const displayBaseUrl = (customBaseUrl || getSavedBackendUrl()).replace(/\/+$/, "");
  const url = buildEndpointUrl(displayBaseUrl, endpointPath);
  const startedAt = performance.now();
  const controller = new AbortController();
  let timedOut = false;

  const onExternalAbort = () => controller.abort();
  if (externalSignal) {
    if (externalSignal.aborted) {
      controller.abort();
    } else {
      externalSignal.addEventListener("abort", onExternalAbort, { once: true });
    }
  }

  const timer = globalThis.setTimeout(() => {
    timedOut = true;
    controller.abort();
  }, timeoutMs);

  let response;
  try {
    response = await fetch(url, {
      method,
      ...(body !== undefined
        ? {
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(body),
          }
        : {}),
      signal: controller.signal,
    });
  } catch (err) {
    if (err?.name === "AbortError") {
      err.timedOut = timedOut;
      err.cancelled = Boolean(externalSignal?.aborted && !timedOut);
    }
    throw err;
  } finally {
    globalThis.clearTimeout(timer);
    externalSignal?.removeEventListener("abort", onExternalAbort);
  }

  const latencyMs = Math.round(performance.now() - startedAt);
  const contentType = response.headers.get("content-type") || "";
  const data = contentType.includes("application/json")
    ? await response.json().catch(() => null)
    : null;

  return { response, data, latencyMs, displayBaseUrl };
}

/**
 * Calls GET /health on the REX_VoiceAgent FastAPI backend.
 */
export async function checkBackendHealth(customBaseUrl) {
  const fallbackBaseUrl = (customBaseUrl || getSavedBackendUrl()).replace(/\/+$/, "");

  try {
    const { response, data, latencyMs, displayBaseUrl } = await requestBackend("/health", {
      method: "GET",
      timeoutMs: 6000,
      customBaseUrl,
    });

    if (!response.ok || !data || data.status !== "healthy") {
      return {
        reachable: false,
        baseUrl: displayBaseUrl,
        latencyMs,
        error: parseErrorPayload(data, response.status, displayBaseUrl),
      };
    }

    const aiServiceReachable =
      data.ai_service_reachable ?? data.colab_reachable ?? null;

    return {
      reachable: true,
      baseUrl: displayBaseUrl,
      latencyMs,
      status: data.status,
      service: data.service || "REX_VoiceAgent Backend",
      version: data.version || "0.1.0",
      aiProvider: data.ai_provider || data.ai_mode || "local_qwen",
      aiMode: data.ai_mode || data.ai_provider || "local_qwen",
      aiModel: data.ai_model || null,
      aiConfigured: data.ai_configured ?? true,
      aiServiceReachable,
      colabReachable: data.colab_reachable ?? aiServiceReachable,
      kbLoaded: data.kb_loaded ?? null,
      kbChunks: data.kb_chunks ?? 0,
      supportedLanguages: Array.isArray(data.supported_languages)
        ? data.supported_languages
        : ["english", "tamil", "tanglish", "hindi"],
    };
  } catch (err) {
    const isAbort = err?.name === "AbortError";
    return {
      reachable: false,
      baseUrl: fallbackBaseUrl,
      latencyMs: null,
      error: isAbort
        ? `Health check timed out reaching ${fallbackBaseUrl}.`
        : `Backend unreachable at ${fallbackBaseUrl}. Start Uvicorn and try again.`,
    };
  }
}

/**
 * Calls POST /chat with { customer_message, language? } and returns
 * { ai_response, detected_language, success, latencyMs }.
 */
export async function sendChatMessage({
  customerMessage,
  language = "auto",
  customBaseUrl,
  signal,
}) {
  const fallbackBaseUrl = (customBaseUrl || getSavedBackendUrl()).replace(/\/+$/, "");
  const bodyPayload = {
    customer_message: customerMessage,
  };
  if (language && language !== "auto") {
    bodyPayload.language = language;
  }

  let result;
  try {
    result = await requestBackend("/chat", {
      method: "POST",
      body: bodyPayload,
      timeoutMs: 190000,
      customBaseUrl,
      signal,
    });
  } catch (err) {
    if (err?.name === "AbortError") {
      if (err.cancelled || signal?.aborted) {
        const cancelError = new Error("Request cancelled by interruption.");
        cancelError.name = "AbortError";
        cancelError.cancelled = true;
        throw cancelError;
      }
      throw new Error("The AI response timed out after 190 seconds. Please try again.");
    }
    throw new Error(
      `Cannot connect to backend at ${fallbackBaseUrl}. Verify FastAPI is running on port 8001.`
    );
  }

  const { response, data, latencyMs, displayBaseUrl } = result;
  if (!response.ok) {
    throw new Error(parseErrorPayload(data, response.status, displayBaseUrl));
  }

  if (!data || data.success !== true || typeof data.ai_response !== "string") {
    throw new Error("Unexpected response format returned by /chat.");
  }

  return {
    ai_response: data.ai_response,
    detected_language: data.detected_language || "english",
    success: true,
    latencyMs,
  };
}

/**
 * Calls POST /chat/stream (NDJSON) so the UI renders tokens and starts
 * voice playback as soon as the first sentence arrives, falling back to
 * POST /chat automatically if streaming is unavailable.
 */
export async function sendChatMessageStream({
  customerMessage,
  language = "auto",
  customBaseUrl,
  signal,
  onDelta,
}) {
  const displayBaseUrl = (customBaseUrl || getSavedBackendUrl()).replace(/\/+$/, "");
  const url = buildEndpointUrl(displayBaseUrl, "/chat/stream");
  const startedAt = performance.now();
  const controller = new AbortController();
  let timedOut = false;

  const onExternalAbort = () => controller.abort();
  if (signal) {
    if (signal.aborted) {
      controller.abort();
    } else {
      externalSignalAdd(signal, onExternalAbort);
    }
  }

  const timer = globalThis.setTimeout(() => {
    timedOut = true;
    controller.abort();
  }, 190000);

  let response;
  try {
    response = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        customer_message: customerMessage,
        ...(language && language !== "auto" ? { language } : {}),
      }),
      signal: controller.signal,
    });
  } catch (err) {
    globalThis.clearTimeout(timer);
    signal?.removeEventListener("abort", onExternalAbort);
    if (err?.name === "AbortError") {
      if (!timedOut || signal?.aborted) {
        const cancelError = new Error("Request cancelled by interruption.");
        cancelError.name = "AbortError";
        cancelError.cancelled = true;
        throw cancelError;
      }
      throw new Error("The AI response timed out after 190 seconds. Please try again.");
    }
    throw new Error(
      `Cannot connect to backend at ${displayBaseUrl}. Verify FastAPI is running on port 8001.`
    );
  }

  if (response.status === 404 || response.status === 405) {
    globalThis.clearTimeout(timer);
    signal?.removeEventListener("abort", onExternalAbort);
    return sendChatMessage({ customerMessage, language, customBaseUrl, signal });
  }

  if (!response.ok) {
    globalThis.clearTimeout(timer);
    signal?.removeEventListener("abort", onExternalAbort);
    const data = await response.json().catch(() => null);
    throw new Error(parseErrorPayload(data, response.status, displayBaseUrl));
  }

  if (!response.body) {
    globalThis.clearTimeout(timer);
    signal?.removeEventListener("abort", onExternalAbort);
    return sendChatMessage({ customerMessage, language, customBaseUrl, signal });
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let accumulated = "";
  let donePayload = null;
  let ttftMs = null;

  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split("\n");
      buffer = lines.pop() ?? "";

      for (const rawLine of lines) {
        const line = rawLine.trim();
        if (!line) continue;
        let evt;
        try {
          evt = JSON.parse(line);
        } catch {
          continue;
        }
        if (evt.type === "delta" && typeof evt.text === "string" && evt.text) {
          if (ttftMs === null) {
            ttftMs = Math.round(performance.now() - startedAt);
          }
          accumulated += evt.text;
          onDelta?.(evt.text, accumulated, ttftMs);
        } else if (evt.type === "done") {
          donePayload = evt;
        } else if (evt.type === "error") {
          throw new Error(evt.detail || "AI streaming request failed.");
        }
      }
    }

    if (buffer.trim()) {
      try {
        const evt = JSON.parse(buffer.trim());
        if (evt.type === "done") {
          donePayload = evt;
        } else if (evt.type === "error") {
          throw new Error(evt.detail || "AI streaming request failed.");
        }
      } catch (e) {
        if (e instanceof Error && e.message !== "Unexpected end of JSON input") {
          throw e;
        }
      }
    }
  } catch (err) {
    if (err?.name === "AbortError") {
      if (!timedOut || signal?.aborted) {
        const cancelError = new Error("Request cancelled by interruption.");
        cancelError.name = "AbortError";
        cancelError.cancelled = true;
        throw cancelError;
      }
      throw new Error("The AI response timed out after 190 seconds. Please try again.");
    }
    throw err;
  } finally {
    globalThis.clearTimeout(timer);
    signal?.removeEventListener("abort", onExternalAbort);
  }

  const latencyMs = Math.round(performance.now() - startedAt);
  if (donePayload && typeof donePayload.ai_response === "string") {
    return {
      ai_response: donePayload.ai_response,
      detected_language: donePayload.detected_language || "english",
      success: true,
      latencyMs,
      ttftMs: ttftMs ?? latencyMs,
    };
  }
  if (accumulated.trim()) {
    return {
      ai_response: accumulated.trim(),
      detected_language: "english",
      success: true,
      latencyMs,
      ttftMs: ttftMs ?? latencyMs,
    };
  }
  throw new Error("Empty response returned by /chat/stream.");
}

function externalSignalAdd(signal, listener) {
  signal.addEventListener("abort", listener, { once: true });
}

/**
 * Builds the progressive neural TTS audio endpoint URL (/api/tts in Vite dev,
 * direct backend /tts in static builds) so <audio> streams MP3 audio chunks immediately.
 */
export function buildTtsAudioUrl({
  text,
  language = "english",
  voiceProfile = "female",
  speechRate = 1.0,
  customBaseUrl,
} = {}) {
  const cleaned = String(text || "").trim().slice(0, 1500);
  if (!cleaned) return "";
  const displayBaseUrl = (customBaseUrl || getSavedBackendUrl()).replace(/\/+$/, "");
  const basePath = buildEndpointUrl(displayBaseUrl, "/tts");
  const params = new URLSearchParams({
    text: cleaned,
    language: String(language || "english").toLowerCase(),
    voice_profile: String(voiceProfile || "female").toLowerCase(),
    speech_rate: String(Number(speechRate) || 1.0),
  });
  return `${basePath}?${params.toString()}`;
}


