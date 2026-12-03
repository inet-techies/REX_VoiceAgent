"""Unit & integration tests for the REX_VoiceAgent 3-service monorepo."""

from __future__ import annotations

import importlib.util
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import sys
import threading
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend import main as backend_main
from backend.ai_engine import (
    AIConfigurationError,
    analyze_language,
    detect_language,
    detect_response_language,
    get_ai_mode,
)
from backend.knowledge_base import InMemoryKnowledgeRetriever, kb_retriever


def _load_ai_service_module():
    ai_main_path = REPO_ROOT / "ai-service" / "main.py"
    spec = importlib.util.spec_from_file_location("rex_ai_service_main", ai_main_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class _MockUpstreamState:
    def __init__(self) -> None:
        self.requests: list[tuple[str, dict[str, str], dict]] = []
        self.reply_text = "I-NET Secure Labs office is in Arumbakkam, Chennai."


def _start_stub_server():
    state = _MockUpstreamState()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return

        def _send_json(self, code: int, payload: dict) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/health":
                self._send_json(200, {"status": "online", "model_loaded": True})
            elif self.path in {"/v1/models", "/api/tags"}:
                self._send_json(200, {"data": [{"id": "stub-model"}], "models": []})
            else:
                self._send_json(404, {"detail": "not found"})

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length).decode("utf-8") if length else "{}"
            body = json.loads(raw_body)
            headers = {k.lower(): v for k, v in self.headers.items()}
            state.requests.append((self.path, headers, body))

            if self.path == "/v1/chat/completions":
                self._send_json(
                    200,
                    {
                        "id": "chatcmpl-test",
                        "choices": [
                            {"index": 0, "message": {"role": "assistant", "content": state.reply_text}}
                        ],
                    },
                )
            elif self.path == "/api/chat":
                self._send_json(
                    200,
                    {"message": {"role": "assistant", "content": state.reply_text}},
                )
            elif self.path == "/chat":
                self._send_json(200, {"response": state.reply_text, "response_time": 0.12})
            else:
                self._send_json(404, {"detail": "not found"})

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread, state


class TestKnowledgeBaseStartupAndSecurity(unittest.TestCase):
    def test_kb_sanitized_and_loaded_in_ram_without_disk_reads_on_query(self) -> None:
        kb_file = REPO_ROOT / "backend" / "knowledge_base" / "inet_knowledge.md"
        self.assertTrue(kb_file.exists())
        text = kb_file.read_text(encoding="utf-8")
        self.assertIn("I-NET Secure Labs", text)
        self.assertNotIn("password=123456", text)

        retriever = InMemoryKnowledgeRetriever(primary_path=kb_file)
        retriever.load_once(force=True)
        self.assertTrue(retriever.loaded)
        self.assertGreater(len(retriever.chunks), 3)

        read_count = 0
        orig_read_text = Path.read_text

        def spy_read_text(path_self: Path, *args, **kwargs):
            nonlocal read_count
            if path_self.name == "inet_knowledge.md":
                read_count += 1
            return orig_read_text(path_self, *args, **kwargs)

        with patch.object(Path, "read_text", new=spy_read_text):
            ctx_en, meta_en = retriever.retrieve("Where is I-NET Secure Labs Chennai office address?")
            ctx_ta, meta_ta = retriever.retrieve("நிறுவனத்தின் சேவைகள் மற்றும் அலுவலக முகவரி என்ன?")
            ctx_tg, meta_tg = retriever.retrieve("Chennai office address enga iruku")
            ctx_hi, meta_hi = retriever.retrieve("कंपनी का पता और फोन नंबर बताओ")
            ctx_hi_greet, meta_greet = retriever.retrieve("hi hello")

        self.assertEqual(read_count, 0)
        self.assertIn("Arumbakkam", ctx_en)
        self.assertGreaterEqual(meta_en["chunk_count"], 1)
        self.assertGreaterEqual(meta_ta["chunk_count"], 1)
        self.assertGreaterEqual(meta_tg["chunk_count"], 1)
        self.assertGreaterEqual(meta_hi["chunk_count"], 1)
        self.assertEqual(meta_greet["chunk_count"], 0)
        self.assertIn("greeting", ctx_hi_greet.lower())


class TestSingleSwitchProviders(unittest.TestCase):
    def test_single_env_switch_across_all_providers(self) -> None:
        server, thread, state = _start_stub_server()
        base_url = f"http://127.0.0.1:{server.server_port}"
        try:
            env_overrides = {
                "AI_PROVIDER": "local_qwen",
                "LOCAL_AI_URL": base_url,
                "LOCAL_AI_MODEL": "qwen2.5-1.5b-instruct-q4_k_m.gguf",
                "LOCAL_AI_API_KEY": "secret-local-token",
                "COLAB_API_URL": base_url,
                "COLAB_MODEL": "google/gemma-3-4b-it",
                "COLAB_API_TOKEN": "secret-colab-token",
                "COLAB_API_FORMAT": "chat",
                "KAGGLE_API_URL": base_url,
                "KAGGLE_MODEL": "kaggle-qwen-gemma-gpu",
                "KAGGLE_API_TOKEN": "secret-kaggle-token",
                "KAGGLE_API_FORMAT": "chat",
                "OLLAMA_BASE_URL": base_url,
                "OLLAMA_MODEL": "qwen2.5:1.5b",
                "OPENAI_BASE_URL": base_url,
                "OPENAI_MODEL": "gpt-4o-mini",
                "OPENAI_API_KEY": "secret-openai-token",
                "AI_BASE_URL": "",
                "AI_API_KEY": "",
                "AI_TIMEOUT_SECONDS": "15",
                "KB_ENABLED": "true",
            }
            with patch.dict(os.environ, env_overrides, clear=False):
                with TestClient(backend_main.app) as client:
                    self.assertTrue(kb_retriever.loaded)
                    health_resp = client.get("/health")
                    self.assertEqual(health_resp.status_code, 200)
                    health_data = health_resp.json()
                    self.assertEqual(health_data["ai_provider"], "local_qwen")
                    self.assertEqual(health_data["ai_model"], "qwen2.5-1.5b-instruct-q4_k_m.gguf")
                    self.assertTrue(health_data["ai_service_reachable"])
                    self.assertTrue(health_data["kb_loaded"])

                    # 1a. local_qwen -> POST /v1/chat/completions
                    res_local = client.post(
                        "/chat",
                        json={"customer_message": "Where is your Chennai office located?"},
                    )
                    self.assertEqual(res_local.status_code, 200)
                    self.assertEqual(res_local.json()["detected_language"], "english")
                    path, headers, payload = state.requests[-1]
                    self.assertEqual(path, "/v1/chat/completions")
                    self.assertEqual(headers.get("authorization"), "Bearer secret-local-token")
                    self.assertEqual(payload["model"], "qwen2.5-1.5b-instruct-q4_k_m.gguf")
                    self.assertIn("Arumbakkam", payload["messages"][1]["content"])

                    # 1b. Backward-compatible local_ai alias -> local_qwen
                    os.environ["AI_PROVIDER"] = "local_ai"
                    self.assertEqual(get_ai_mode(), "local_qwen")

                    # 2. Switch ONE flag -> colab (/chat + Colab token + ngrok header)
                    os.environ["AI_PROVIDER"] = "colab"
                    res_colab = client.post("/chat", json={"customer_message": "Where is your office?"})
                    self.assertEqual(res_colab.status_code, 200)
                    path, headers, payload = state.requests[-1]
                    self.assertEqual(path, "/chat")
                    self.assertEqual(headers.get("authorization"), "Bearer secret-colab-token")
                    self.assertEqual(headers.get("ngrok-skip-browser-warning"), "true")
                    self.assertIn("message", payload)
                    self.assertIn("max_new_tokens", payload)

                    # 3a. Switch ONE flag -> kaggle in chat mode (/chat + Kaggle token + tunnel headers)
                    os.environ["AI_PROVIDER"] = "kaggle"
                    os.environ["KAGGLE_API_FORMAT"] = "chat"
                    self.assertTrue(client.get("/health").json()["ai_service_reachable"])
                    res_kaggle_chat = client.post("/chat", json={"customer_message": "Where is your office?"})
                    self.assertEqual(res_kaggle_chat.status_code, 200)
                    path, headers, payload = state.requests[-1]
                    self.assertEqual(path, "/chat")
                    self.assertEqual(headers.get("authorization"), "Bearer secret-kaggle-token")
                    self.assertEqual(headers.get("bypass-tunnel-reminder"), "true")
                    self.assertIn("message", payload)
                    self.assertIn("max_new_tokens", payload)

                    # 3b. Switch KAGGLE_API_FORMAT=openai -> /v1/chat/completions with KAGGLE_MODEL
                    os.environ["KAGGLE_API_FORMAT"] = "openai"
                    res_kaggle_oai = client.post("/chat", json={"customer_message": "Tell me about Corpzee"})
                    self.assertEqual(res_kaggle_oai.status_code, 200)
                    path, headers, payload = state.requests[-1]
                    self.assertEqual(path, "/v1/chat/completions")
                    self.assertEqual(headers.get("authorization"), "Bearer secret-kaggle-token")
                    self.assertEqual(payload["model"], "kaggle-qwen-gemma-gpu")

                    # 4. Switch ONE flag -> ollama (/api/chat)
                    os.environ["AI_PROVIDER"] = "ollama"
                    res_ollama = client.post("/chat", json={"customer_message": "Tell me about Corpzee"})
                    self.assertEqual(res_ollama.status_code, 200)
                    path, _, payload = state.requests[-1]
                    self.assertEqual(path, "/api/chat")
                    self.assertEqual(payload["model"], "qwen2.5:1.5b")
                    self.assertFalse(payload["stream"])

                    # 5. Switch ONE flag -> openai_compat (/v1/chat/completions)
                    os.environ["AI_PROVIDER"] = "openai_compat"
                    res_oai = client.post("/chat", json={"customer_message": "What services do you offer?"})
                    self.assertEqual(res_oai.status_code, 200)
                    path, headers, payload = state.requests[-1]
                    self.assertEqual(path, "/v1/chat/completions")
                    self.assertEqual(headers.get("authorization"), "Bearer secret-openai-token")
                    self.assertEqual(payload["model"], "gpt-4o-mini")

                    # 6. Switch ONE flag -> mock (in-process deterministic Tamil reply)
                    os.environ["AI_PROVIDER"] = "mock"
                    res_mock = client.post(
                        "/chat",
                        json={"customer_message": "உங்கள் அலுவலக முகவரி என்ன?"},
                    )
                    self.assertEqual(res_mock.status_code, 200)
                    self.assertEqual(res_mock.json()["detected_language"], "tamil")
                    self.assertIn("சென்னை", res_mock.json()["ai_response"])

                    # 7. Fast greeting bypasses upstream + repeated question hits RAM cache
                    before_count = len(state.requests)
                    os.environ["AI_PROVIDER"] = "local_qwen"
                    res_greet = client.post("/chat", json={"customer_message": "hiiiii"})
                    self.assertEqual(res_greet.status_code, 200)
                    self.assertEqual(res_greet.json()["detected_language"], "english")
                    self.assertEqual(len(state.requests), before_count)

                    res_repeat = client.post(
                        "/chat",
                        json={"customer_message": "Where is your Chennai office located?"},
                    )
                    self.assertEqual(res_repeat.status_code, 200)
                    self.assertEqual(len(state.requests), before_count)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_code_flag_active_ai_adapter_switches_between_colab_kaggle_and_qwen(self) -> None:
        from backend import providers

        with patch.dict(
            os.environ,
            {
                "AI_PROVIDER": "local_qwen",
                "COLAB_API_URL": "http://127.0.0.1:9001",
                "KAGGLE_API_URL": "http://127.0.0.1:9002",
                "LOCAL_AI_URL": "http://127.0.0.1:9003",
            },
            clear=False,
        ):
            with patch.object(providers, "ACTIVE_AI_ADAPTER", "kaggle"):
                cfg = providers.get_provider_settings()
                self.assertEqual(cfg.provider, "kaggle")
                self.assertEqual(cfg.base_url, "http://127.0.0.1:9002")

            with patch.object(providers, "ACTIVE_AI_ADAPTER", "colab"):
                cfg = providers.get_provider_settings()
                self.assertEqual(cfg.provider, "colab")
                self.assertEqual(cfg.base_url, "http://127.0.0.1:9001")

            with patch.object(providers, "ACTIVE_AI_ADAPTER", "local_qwen"):
                cfg = providers.get_provider_settings()
                self.assertEqual(cfg.provider, "local_qwen")
                self.assertEqual(cfg.base_url, "http://127.0.0.1:9003")

    def test_missing_kaggle_url_returns_config_error(self) -> None:
        from backend import providers

        with patch.dict(
            os.environ,
            {"AI_PROVIDER": "kaggle", "KAGGLE_API_URL": "", "AI_BASE_URL": ""},
            clear=False,
        ):
            self.assertFalse(providers.is_provider_configured())
            with TestClient(backend_main.app) as client:
                resp = client.post(
                    "/chat",
                    json={"customer_message": "Where is your Chennai office?"},
                )
                self.assertEqual(resp.status_code, 503)
                self.assertIn("KAGGLE_API_URL", resp.json()["detail"])

    def test_live_dotenv_hot_reload_switches_between_adapters(self) -> None:
        import tempfile
        from backend import providers

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_env = Path(tmpdir) / ".env"
            tmp_env.write_text(
                "AI_PROVIDER=local_qwen\n"
                "LOCAL_AI_URL=http://127.0.0.1:8000\n"
                "COLAB_API_URL=https://colab-example.ngrok-free.app\n"
                "KAGGLE_API_URL=https://kaggle-example.ngrok-free.app\n",
                encoding="utf-8",
            )
            with (
                patch.object(providers, "ENV_FILE_PATH", tmp_env),
                patch.object(providers, "_INITIAL_DOTENV", {"AI_PROVIDER": "local_qwen"}),
                patch.object(providers, "_CACHED_ENV_SIG", None),
                patch.object(providers, "_CACHED_DOTENV", {}),
            ):
                self.assertEqual(providers.get_provider_settings().provider, "local_qwen")

                tmp_env.write_text(
                    "AI_PROVIDER=colab\n"
                    "LOCAL_AI_URL=http://127.0.0.1:8000\n"
                    "COLAB_API_URL=https://colab-example.ngrok-free.app\n"
                    "KAGGLE_API_URL=https://kaggle-example.ngrok-free.app\n",
                    encoding="utf-8",
                )
                cfg_colab = providers.get_provider_settings()
                self.assertEqual(cfg_colab.provider, "colab")
                self.assertEqual(cfg_colab.base_url, "https://colab-example.ngrok-free.app")

                tmp_env.write_text(
                    "AI_PROVIDER=kaggle\n"
                    "LOCAL_AI_URL=http://127.0.0.1:8000\n"
                    "COLAB_API_URL=https://colab-example.ngrok-free.app\n"
                    "KAGGLE_API_URL=https://kaggle-example.ngrok-free.app\n",
                    encoding="utf-8",
                )
                cfg_kaggle = providers.get_provider_settings()
                self.assertEqual(cfg_kaggle.provider, "kaggle")
                self.assertEqual(cfg_kaggle.base_url, "https://kaggle-example.ngrok-free.app")

    def test_legacy_gemini_mode_is_rejected_cleanly(self) -> None:
        with patch.dict(os.environ, {"AI_PROVIDER": "gemini"}, clear=False):
            with self.assertRaises(AIConfigurationError):
                get_ai_mode()


class TestLanguageDetectionAndVerification(unittest.TestCase):
    def test_multilingual_detection_and_response_badge_guard(self) -> None:
        self.assertEqual(detect_language("வணக்கம், உங்கள் அலுவலகம் எங்கே உள்ளது?"), "tamil")
        self.assertEqual(detect_language("Vanakkam bro, Chennai office enga iruku?"), "tanglish")
        self.assertEqual(detect_language("नमस्ते, आपका ऑफिस कहां है?"), "hindi")
        self.assertEqual(detect_language("What AI solutions do you provide?"), "english")

        lang, is_mixed = analyze_language("I-NET office address enga iruku sollunga please")
        self.assertEqual(lang, "tanglish")
        self.assertTrue(is_mixed)

        self.assertEqual(
            detect_response_language("I-NET office Arumbakkam Chennai-la iruku bro.", "tanglish"),
            "tanglish",
        )
        self.assertEqual(
            detect_response_language("I-NET Secure Labs is located in Arumbakkam, Chennai.", "tanglish"),
            "english",
        )


class TestAiServiceApp(unittest.TestCase):
    def test_ai_service_endpoints_and_bearer_auth(self) -> None:
        ai_mod = _load_ai_service_module()

        class DummyLlama:
            def create_chat_completion(self, messages, max_tokens, temperature):
                return {
                    "id": "cmpl-local-1",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "Chennai Arumbakkam"},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 24, "completion_tokens": 3},
                }

        with patch.object(ai_mod.runtime, "load", lambda: None):
            with patch.dict(os.environ, {"AI_API_KEY": "test-local-secret"}, clear=False):
                ai_mod.runtime.llm = DummyLlama()
                ai_mod.runtime.model_name = "qwen2.5-3b-instruct-q4_k_m.gguf"
                ai_mod.runtime.load_time_seconds = 1.25
                ai_mod.runtime.load_error = None

                with TestClient(ai_mod.app) as client:
                    health = client.get("/health")
                    self.assertEqual(health.status_code, 200)
                    self.assertTrue(health.json()["model_loaded"])
                    self.assertEqual(health.json()["runtime"], "llama-cpp-python")

                    unauth = client.post(
                        "/v1/chat/completions",
                        json={"messages": [{"role": "user", "content": "Hello"}]},
                    )
                    self.assertEqual(unauth.status_code, 401)

                    ok_oai = client.post(
                        "/v1/chat/completions",
                        headers={"Authorization": "Bearer test-local-secret"},
                        json={"messages": [{"role": "user", "content": "Where is office?"}]},
                    )
                    self.assertEqual(ok_oai.status_code, 200)
                    self.assertEqual(
                        ok_oai.json()["choices"][0]["message"]["content"],
                        "Chennai Arumbakkam",
                    )

                    ok_chat = client.post(
                        "/chat",
                        headers={"Authorization": "Bearer test-local-secret"},
                        json={"message": "Where is office?", "max_new_tokens": 64},
                    )
                    self.assertEqual(ok_chat.status_code, 200)
                    self.assertEqual(ok_chat.json()["response"], "Chennai Arumbakkam")

                # Degraded state when model is not loaded
                ai_mod.runtime.llm = None
                ai_mod.runtime.load_error = "Missing test weights"
                with TestClient(ai_mod.app) as client_degraded:
                    health_down = client_degraded.get("/health")
                    self.assertEqual(health_down.json()["status"], "degraded")
                    chat_down = client_degraded.post(
                        "/v1/chat/completions",
                        headers={"Authorization": "Bearer test-local-secret"},
                        json={"messages": [{"role": "user", "content": "hi"}]},
                    )
                    self.assertEqual(chat_down.status_code, 503)


if __name__ == "__main__":
    unittest.main()
