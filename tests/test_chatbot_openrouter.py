import json
import sys
from types import SimpleNamespace

from src.chatbot import assistant


def test_chatbot_returns_database_json_without_api_key(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    payload = {"metric": "line_crossings", "total": 7, "by_direction": []}
    result = assistant._format_with_openrouter("How many crossed?", payload)
    assert json.loads(result) == payload


def test_chatbot_uses_openrouter_free_router(monkeypatch):
    captured = {}

    class FakeCompletions:
        def create(self, **kwargs):
            captured.update(kwargs)
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="Seven vehicles crossed."))]
            )

    class FakeOpenAI:
        def __init__(self, **kwargs):
            captured["client_kwargs"] = kwargs
            self.chat = SimpleNamespace(completions=FakeCompletions())

    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key-not-real")
    monkeypatch.delenv("OPENROUTER_MODEL", raising=False)
    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=FakeOpenAI))

    answer = assistant._format_with_openrouter(
        "How many crossed?", {"metric": "line_crossings", "total": 7}
    )

    assert answer == "Seven vehicles crossed."
    assert captured["client_kwargs"]["api_key"] == "test-key-not-real"
    assert captured["client_kwargs"]["base_url"] == "https://openrouter.ai/api/v1"
    assert captured["model"] == "openrouter/free"
    assert "database result" in captured["messages"][0]["content"].lower()
