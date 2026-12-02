"""
Unit and integration tests for moving I-NET Secure Labs knowledge base
loading and TF-IDF + keyword retrieval to the Google Colab Gemma API server,
plus Windows FastAPI (/health, /chat) end-to-end compatibility.
"""

from __future__ import annotations

import builtins
import importlib
import json
import os
import sys
import tempfile
import threading
import types
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend import ai_engine
from backend.main import app


class _FakeTensor:
    """Minimal tensor stand-in supporting `.shape` and `.to(device)` without PyTorch."""

    def __init__(self, rows: list[list[int]]) -> None:
        self._rows = rows
        self.shape = (len(rows), len(rows[0]) if rows else 0)

    def to(self, device: str) -> "_FakeTensor":
        return self


class _FakeWeight:
    device = "cpu"


class _FakeEmbeddingLayer:
    weight = _FakeWeight()


class _FakeGemmaProcessor:
    """Captures formatted prompts sent to Gemma on Colab."""

    def __init__(self) -> None:
        self.captured_prompts: list[str] = []

    def apply_chat_template(
        self,
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    ):
        prompt_text = messages[0]["content"][0]["text"]
        self.captured_prompts.append(prompt_text)
        # 5 dummy input token ids
        return {"input_ids": _FakeTensor([[1, 2, 3, 4, 5]])}

    def decode(self, token_slice, skip_special_tokens=True) -> str:
        last_prompt = self.captured_prompts[-1]
        customer_msg = last_prompt.split("Customer message:")[-1].strip().lower()

        if "Customer language: tamil" in last_prompt:
            return "I-NET Secure Labs நிறுவனத்தின் CEO கஜபதி சக்கரவர்த்தி (Gajapathy Chakaravarthy) ஆவார்."
        if "Customer language: tanglish" in last_prompt:
            return "I-NET head office 914, Poonamallee High Rd, Arumbakkam, Chennai-la iruku. Phone: 044 6644 0666."
        if "Customer language: hindi" in last_prompt:
            return "I-NET Secure Labs की स्थापना 2008 में चेन्नई में हुई थी।"
        if "salary" in customer_msg:
            return (
                "I do not have salary details in our knowledge base. "
                "Please contact info@inetcsc.com or 044 6644 0666."
            )
        return "Gajapathy Chakaravarthy is the Founder & CEO of I-NET Secure Labs Pvt. Ltd. (founded in 2008)."


class _FakeGemmaModel:
    def get_input_embeddings(self):
        return _FakeEmbeddingLayer()

    def generate(self, **kwargs):
        # 5 prompt tokens + 6 generated token ids
        return [[1, 2, 3, 4, 5, 101, 102, 103, 104, 105, 106]]


def _load_colab_server_module(kb_path: Path, token: str = "TEST_COLAB_SECRET_TOKEN"):
    """
    Import `colab_server.py` locally with lightweight stubs for Colab-only
    modules (`google.colab.userdata`, `torch`, `gemma_processor`, `gemma_model`).
    """
    fake_google = types.ModuleType("google")
    fake_colab = types.ModuleType("google.colab")
    fake_userdata = types.SimpleNamespace(
        get=lambda name: token if name == "REX_API_TOKEN" else None
    )
    fake_colab.userdata = fake_userdata
    fake_google.colab = fake_colab

    class _NoOpInferenceMode:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

    fake_torch = types.ModuleType("torch")
    fake_torch.Tensor = _FakeTensor
    fake_torch.inference_mode = _NoOpInferenceMode

    sys.modules["google"] = fake_google
    sys.modules["google.colab"] = fake_colab
    sys.modules["torch"] = fake_torch
    if "colab_server" in sys.modules:
        del sys.modules["colab_server"]

    with patch.dict(os.environ, {"REX_KB_PATH": str(kb_path)}):
        mod = importlib.import_module("colab_server")

    mod.gemma_processor = _FakeGemmaProcessor()
    mod.gemma_model = _FakeGemmaModel()
    return mod


class TestColabKBRetrievalAndIntegration(unittest.TestCase):
    KB_FILE = ROOT_DIR / "backend" / "knowledge_base" / "inet_knowledge.md"

    def test_colab_loads_kb_once_at_startup_and_never_reads_disk_on_chat(self) -> None:
        colab_mod = _load_colab_server_module(self.KB_FILE)
        self.assertTrue(colab_mod.kb_retriever.loaded)
        self.assertGreater(len(colab_mod.kb_retriever.chunks), 10)
        self.assertIn("inet_knowledge.md", colab_mod.kb_retriever.loaded_files)

        colab_client = TestClient(colab_mod.app)
        headers = {"Authorization": "Bearer TEST_COLAB_SECRET_TOKEN"}

        # Fail immediately if any disk-read API is invoked during retrieval or /chat
        def _forbid_disk(*args, **kwargs):
            raise AssertionError("Disk I/O must not happen during /chat requests!")

        with patch.object(Path, "read_text", side_effect=_forbid_disk), patch.object(
            builtins, "open", side_effect=_forbid_disk
        ):
            r1 = colab_client.post(
                "/chat",
                json={"message": "Who is the CEO of I-NET?", "max_new_tokens": 150},
                headers=headers,
            )
            r2 = colab_client.post(
                "/chat",
                json={"message": "I-NET office address enga iruku?", "max_new_tokens": 150},
                headers=headers,
            )
        self.assertEqual(r1.status_code, 200)
        self.assertEqual(r2.status_code, 200)

        # Missing KB path must fail safely without crashing server initialization
        with tempfile.TemporaryDirectory() as tmpdir:
            missing_mod = _load_colab_server_module(Path(tmpdir) / "missing_kb.md")
            self.assertTrue(missing_mod.kb_retriever.loaded)
            self.assertEqual(len(missing_mod.kb_retriever.chunks), 0)
            ctx, meta = missing_mod.kb_retriever.retrieve("Who is CEO?")
            self.assertIn("info@inetcsc.com", ctx)
            self.assertTrue(meta["used_fallback"])

    def test_in_ram_tfidf_keyword_retrieval_bounds_and_multilingual(self) -> None:
        colab_mod = _load_colab_server_module(self.KB_FILE)
        full_doc_len = len(self.KB_FILE.read_text(encoding="utf-8"))

        queries = [
            ("Who is the CEO of I-NET Secure Labs and when was it founded?", ("2008", "Gajapathy Chakaravarthy")),
            ("I-NET நிறுவனத்தின் CEO யார்? எப்போது தொடங்கப்பட்டது?", ("2008", "Gajapathy Chakaravarthy")),
            ("I-NET office address enga iruku? Phone number sollunga", ("914, Poonamallee High Rd", "044 6644 0666")),
            ("I-NET कंपनी कब शुरू हुई और क्या सेवाएं देती है?", ("2008", "Corpzee")),
            ("What is the salary for Senior Full Stack Engineer?", ("Senior Full Stack Engineer", "info@inetcsc.com")),
        ]

        for query, expected_snippets in queries:
            ctx, meta = colab_mod.kb_retriever.retrieve(query)
            self.assertLessEqual(len(ctx), colab_mod.MAX_RETRIEVED_CHARS)
            self.assertLess(len(ctx), full_doc_len * 0.25)
            self.assertLessEqual(meta["chunk_count"], colab_mod.TOP_K_CHUNKS)
            self.assertNotIn("password=123456", ctx)
            for snippet in expected_snippets:
                self.assertIn(snippet, ctx, msg=f"Missing {snippet!r} for query {query!r}")

        # Generic non-company query stays concise (fallback only, not multiple unrelated chunks)
        ctx_order, meta_order = colab_mod.kb_retriever.retrieve("Where is my order? It has not been delivered.")
        self.assertTrue(meta_order["used_fallback"])
        self.assertIn("info@inetcsc.com", ctx_order)
        self.assertLess(len(ctx_order), 1100)

        # Casual greetings bypass full KB overview and avoid missing-info disclaimers
        for greet in ("hi hello", "vanakkam", "வணக்கம்", "नमस्ते"):
            prompt_greet, _, meta_greet = colab_mod._build_grounded_prompt(greet)
            self.assertEqual(meta_greet["chunk_count"], 0)
            self.assertTrue(meta_greet["used_fallback"])
            self.assertIn("Casual greeting", prompt_greet)

    def test_colab_endpoints_auth_and_separate_timing_logs(self) -> None:
        secret = "SUPER_SECRET_TEST_TOKEN_987"
        colab_mod = _load_colab_server_module(self.KB_FILE, token=secret)
        colab_client = TestClient(colab_mod.app)

        # /health preserved cleanly
        health = colab_client.get("/health")
        self.assertEqual(health.status_code, 200)
        self.assertEqual(
            health.json(),
            {"status": "online", "model": "Gemma 3 4B", "device": "cuda"},
        )

        # Authentication enforced on /chat
        no_auth = colab_client.post("/chat", json={"message": "Hello"})
        self.assertIn(no_auth.status_code, {401, 403})
        bad_auth = colab_client.post(
            "/chat",
            json={"message": "Hello"},
            headers={"Authorization": "Bearer WRONG_TOKEN"},
        )
        self.assertEqual(bad_auth.status_code, 401)

        # Blank message rejected
        blank = colab_client.post(
            "/chat",
            json={"message": "   "},
            headers={"Authorization": f"Bearer {secret}"},
        )
        self.assertEqual(blank.status_code, 400)

        # Valid request logs retrieval & generation separately without leaking secret
        with self.assertLogs("rex_colab_api", level="INFO") as captured:
            res = colab_client.post(
                "/chat",
                json={"message": "Tell me about I-NET Corpzee portal", "max_new_tokens": 150},
                headers={"Authorization": f"Bearer {secret}"},
            )
        self.assertEqual(res.status_code, 200)
        body = res.json()
        self.assertEqual(set(body.keys()), {"response", "response_time"})
        self.assertIsInstance(body["response_time"], float)

        joined_logs = "\n".join(captured.output)
        self.assertIn("KB retrieval", joined_logs)
        self.assertIn("retrieval_time=", joined_logs)
        self.assertIn("Gemma generation", joined_logs)
        self.assertIn("generation_time=", joined_logs)
        self.assertNotIn(secret, joined_logs)
        self.assertNotIn(secret, res.text)

    def test_windows_backend_delegates_kb_to_colab_across_all_languages(self) -> None:
        colab_mod = _load_colab_server_module(self.KB_FILE, token="TEST_COLAB_SECRET_TOKEN")
        colab_client = TestClient(colab_mod.app)
        forwarded_payloads: list[dict] = []

        class _ProxyToColabAppHandler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                return

            def do_GET(self):
                r = colab_client.get(self.path)
                self.send_response(r.status_code)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(r.content)

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                raw_body = self.rfile.read(length)
                forwarded_payloads.append(json.loads(raw_body.decode("utf-8")))
                headers = {}
                if self.headers.get("Authorization"):
                    headers["Authorization"] = self.headers["Authorization"]
                r = colab_client.post(self.path, json=forwarded_payloads[-1], headers=headers)
                self.send_response(r.status_code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.end_headers()
                self.wfile.write(r.content)

        server = HTTPServer(("127.0.0.1", 0), _ProxyToColabAppHandler)
        port = server.server_address[1]
        threading.Thread(target=server.serve_forever, daemon=True).start()

        windows_client = TestClient(app)
        env_patch = {
            "REX_AI_MODE": "gemma",
            "GEMMA_API_URL": f"http://127.0.0.1:{port}",
            "GEMMA_API_TOKEN": "TEST_COLAB_SECRET_TOKEN",
            "GEMMA_TIMEOUT_SECONDS": "10",
        }

        try:
            with patch.dict(os.environ, env_patch):
                r_health = windows_client.get("/health")
                self.assertEqual(r_health.status_code, 200)
                self.assertTrue(r_health.json()["colab_reachable"])

                cases = [
                    ("Who is the CEO of I-NET Secure Labs?", None, "english", "Gajapathy Chakaravarthy"),
                    ("I-NET நிறுவனத்தின் CEO யார்?", None, "tamil", "Gajapathy Chakaravarthy"),
                    ("I-NET office address enga iruku?", "tanglish", "tanglish", "Chennai"),
                    ("I-NET Secure Labs की स्थापना कब हुई?", None, "hindi", "2008"),
                    ("What is the salary for Senior Full Stack Engineer at I-NET?", None, "english", "info@inetcsc.com"),
                ]

                for msg, lang_hint, expected_lang, expected_snippet in cases:
                    req = {"customer_message": msg}
                    if lang_hint:
                        req["language"] = lang_hint

                    resp = windows_client.post("/chat", json=req)
                    self.assertEqual(resp.status_code, 200, resp.text)
                    data = resp.json()
                    self.assertTrue(data["success"])
                    self.assertEqual(data["detected_language"], expected_lang)
                    self.assertIn(expected_snippet, data["ai_response"])

                    # Windows sends ONLY {"message", "max_new_tokens"} WITHOUT local KB injection
                    outbound = forwarded_payloads[-1]
                    self.assertEqual(set(outbound.keys()), {"message", "max_new_tokens"})
                    self.assertEqual(outbound["max_new_tokens"], 150)
                    self.assertNotIn("I-NET Secure Labs Knowledge Base Context:", outbound["message"])

                    # Colab injected focused KB chunks into the prompt given to Gemma
                    prompt_to_gemma = colab_mod.gemma_processor.captured_prompts[-1]
                    self.assertIn("I-NET Secure Labs Knowledge Base Context:", prompt_to_gemma)
                    self.assertIn(f"Customer language: {expected_lang}", prompt_to_gemma)
                    self.assertIn(f"Customer message: {msg}", prompt_to_gemma)
                    self.assertLess(len(prompt_to_gemma), 3600)

                # Confirm mock mode & 422 validation stay intact
                bad = windows_client.post("/chat", json={"customer_message": "   "})
                self.assertEqual(bad.status_code, 422)

            with patch.dict(os.environ, {"REX_AI_MODE": "mock"}):
                mock_resp = windows_client.post(
                    "/chat",
                    json={"customer_message": "Where is my order?"},
                )
                self.assertEqual(mock_resp.status_code, 200)
                self.assertTrue(mock_resp.json()["success"])
        finally:
            server.shutdown()
            server.server_close()

    def test_dominant_language_detection_mixed_and_response_badge(self) -> None:
        colab_mod = _load_colab_server_module(self.KB_FILE, token="TEST_COLAB_SECRET_TOKEN")

        detection_cases = [
            # Pure Tamil & Tamil-dominant mixed (Tamil grammar + English brand/tech nouns)
            ("என்னுடைய ஆர்டர் இன்னும் டெலிவரி ஆகவில்லை. என்ன செய்வது?", "tamil"),
            ("I-NET CEO யார்?", "tamil"),
            ("Corpzee portal பத்தி சொல்லுங்க", "tamil"),
            # Pure Tanglish & Tanglish-dominant mixed
            ("En order innum delivery aagala. Enna panrathu?", "tanglish"),
            ("I-NET office chennai-la enga iruku? Contact number sollunga", "tanglish"),
            ("I-NET services evlo states-la iruku?", "tanglish"),
            # Pure Hindi & Hindi-dominant mixed
            ("मेरा ऑर्डर अभी तक डिलीवर नहीं हुआ है। मुझे क्या करना चाहिए?", "hindi"),
            ("I-NET की services क्या हैं और office कहाँ है?", "hindi"),
            # English & English-dominant mixed (minor trailing non-English greeting/thanks)
            ("Where is my order? It has not been delivered yet.", "english"),
            ("Tell me about all I-NET surveillance services and biometric systems in detail please, நன்றி", "english"),
            ("Please describe all ISO certifications and government election projects across India, vanakkam", "english"),
            ("Can you explain all video analytics and smart city projects in detail please, धन्यवाद", "english"),
        ]

        for text, expected in detection_cases:
            self.assertEqual(ai_engine.detect_language(text), expected, msg=f"Backend failed on {text!r}")
            self.assertEqual(colab_mod.detect_language(text), expected, msg=f"Colab failed on {text!r}")

        # Prompt instruction passes detected language consistently even for language="auto"
        prompt_ta, _, meta_ta = colab_mod._build_grounded_prompt("Corpzee portal பத்தி சொல்லுங்க")
        self.assertEqual(meta_ta["language"], "tamil")
        self.assertIn("Customer language: tamil", prompt_ta)
        self.assertIn("Respond STRICTLY in natural Tamil script", prompt_ta)

        prompt_tg, _, meta_tg = colab_mod._build_grounded_prompt("I-NET office chennai-la enga iruku?")
        self.assertEqual(meta_tg["language"], "tanglish")
        self.assertIn("Customer language: tanglish", prompt_tg)
        self.assertIn("Respond STRICTLY in natural Tanglish ONLY", prompt_tg)

        # Response badge reflects the ACTUAL response language even if upstream model drifts
        self.assertEqual(
            ai_engine.detect_response_language("I-NET தலைமையகம் சென்னையில் உள்ளது.", "english"),
            "tamil",
        )
        self.assertEqual(
            ai_engine.detect_response_language("I-NET head office Chennai-la iruku.", "english"),
            "tanglish",
        )
        self.assertEqual(
            ai_engine.detect_response_language("I-NET की स्थापना 2008 में हुई थी।", "english"),
            "hindi",
        )
        self.assertEqual(
            ai_engine.detect_response_language(
                "Our head office is located in Chennai. Please contact us for help.",
                "tanglish",
            ),
            "english",
        )

        # _parse_colab_response reports actual reply language when model ignored hint
        drifted_lang, _ = ai_engine._parse_colab_response(
            {
                "response": "Our head office is located in Chennai. Please reach out for assistance.",
                "response_time": 1.1,
            },
            expected_language="tanglish",
        )
        self.assertEqual(drifted_lang, "english")


if __name__ == "__main__":
    unittest.main()
