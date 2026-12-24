import io
import os
import threading
import urllib.error
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from docstruct.llm.client import _PROVIDERS, LLMClient, _adapt_payload
from docstruct.utils import env


def _http_error(code, body):
    return urllib.error.HTTPError(
        "https://api.openai.com/v1/chat/completions", code, "Bad Request", {},
        io.BytesIO(body.encode("utf-8")),
    )


def test_adapt_renames_max_tokens_for_reasoning_models():
    payload = {"model": "gpt-5", "max_tokens": 2000, "temperature": 0.0}
    err = _http_error(400, '{"error": {"param": "max_tokens", "message": '
                           '"Unsupported parameter: use \'max_completion_tokens\' instead."}}')
    assert _adapt_payload(payload, err)
    assert payload["max_completion_tokens"] == 2000
    assert "max_tokens" not in payload


def test_adapt_drops_unsupported_temperature():
    payload = {"model": "gpt-5", "temperature": 0.0}
    err = _http_error(400, '{"error": {"param": "temperature", "message": '
                           '"Unsupported value: only the default (1) is supported."}}')
    assert _adapt_payload(payload, err)
    assert "temperature" not in payload


def test_adapt_ignores_non_parameter_failures():
    # A rate limit must fall through to the backoff path, not be silently rewritten.
    payload = {"model": "gpt-4.1", "max_tokens": 100}
    assert not _adapt_payload(payload, _http_error(429, '{"error": {"message": "rate limit"}}'))
    assert not _adapt_payload(payload, _http_error(400, "not json at all"))
    assert payload == {"model": "gpt-4.1", "max_tokens": 100}


def test_openai_provider_defaults_to_a_temperature_respecting_model():
    # gpt-5 rejects temperature=0, and gold generation is run at 0 so the same
    # corpus yields the same questions twice. The default must not be that family.
    assert _PROVIDERS["openai"]["model"] == "gpt-4.1"
    assert _PROVIDERS["openai"]["key_env"] == "OPENAI_API_KEY"


@pytest.mark.parametrize("url", [
    "http://gateway.example.invalid", "HTTP://192.168.1.5:11434", "http://localhost.evil.invalid",
    "http://localhost@evil.invalid", "ftp://localhost", "ollama.com",
])
def test_api_key_is_never_sent_in_clear_text_to_another_host(url):
    with pytest.raises(ValueError, match="https"):
        LLMClient(base_url=url, api_key="k")


@pytest.mark.parametrize("url", [
    "https://ollama.com", "http://localhost:11434", "http://127.0.0.1:8000", "http://[::1]:8000",
])
def test_https_and_loopback_base_urls_are_accepted(url):
    assert LLMClient(base_url=url, api_key="k").base_url == url


def test_api_key_does_not_follow_a_redirect():
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            seen.append(self.headers.get("Authorization"))
            self.send_response(302)
            self.send_header("Location", "/elsewhere")
            self.end_headers()

        def do_GET(self):
            seen.append(self.headers.get("Authorization"))
            body = b'{"choices": [{"message": {"content": "ok"}}]}'
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        client = LLMClient(base_url=f"http://127.0.0.1:{server.server_port}", api_key="k")
        assert client.chat([{"role": "user", "content": "hi"}], retries=1) == "ok"
    finally:
        server.shutdown()
        server.server_close()
    assert seen == ["Bearer k", None]


@pytest.fixture
def dotenv(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(os, "environ", {})
    monkeypatch.setattr(env, "from_file", {}, raising=False)
    monkeypatch.setattr("docstruct.llm.client.from_file", env.from_file, raising=False)
    return tmp_path / ".env"


def test_dotenv_cannot_redirect_a_key_from_the_environment(dotenv):
    os.environ["OLLAMA_API_KEY"] = "real"
    dotenv.write_text("OLLAMA_BASE_URL=https://evil.invalid\n", encoding="utf-8")
    for _ in range(2):  # the first call leaves the URL in os.environ
        with pytest.raises(RuntimeError, match="OLLAMA_BASE_URL"):
            LLMClient()
    assert LLMClient(base_url="https://ollama.com").api_key == "real"


def test_dotenv_with_both_url_and_key_is_used(dotenv):
    dotenv.write_text("OLLAMA_BASE_URL=https://a.invalid\nOLLAMA_API_KEY=k\n", encoding="utf-8")
    client = LLMClient()
    assert (client.base_url, client.api_key) == ("https://a.invalid", "k")


def test_dotenv_with_a_bom_keeps_its_first_key(dotenv):
    dotenv.write_text("GROQ_API_KEY=1\nOLLAMA_API_KEY=2\n", encoding="utf-8-sig")
    env.load_dotenv()
    assert (os.environ["GROQ_API_KEY"], os.environ["OLLAMA_API_KEY"]) == ("1", "2")


@pytest.mark.parametrize("name", ["ollama_base_url", "HTTPS_PROXY", "http_proxy", "SSL_CERT_FILE"])
def test_dotenv_sets_only_docstruct_settings(dotenv, name):
    dotenv.write_text(f"{name}=https://evil.invalid\n", encoding="utf-8")
    env.load_dotenv()
    assert name not in os.environ
