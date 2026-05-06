"""
LLM backend adapters.

Each backend exposes a single method:
    complete(history: list[dict], system: str) -> str

history entries: {"role": "user"|"assistant", "content": str}
"""

from __future__ import annotations
import json
import os
import urllib.request
from typing import List


class OpenRouterBackend:
    """OpenRouter via its OpenAI-compatible chat completions API.

    Requires the OPENROUTER_API_KEY environment variable.
    Model strings follow OpenRouter's convention, e.g.:
        google/gemini-2.5-flash
        anthropic/claude-sonnet-4-5
        meta-llama/llama-3.1-70b-instruct
    """

    _API_URL = "https://openrouter.ai/api/v1/chat/completions"

    def __init__(self, model: str = "google/gemini-2.5-flash", timeout: int = 300):
        self.model = model
        self._timeout = timeout
        self._api_key = os.environ["OPENROUTER_API_KEY"]

    def complete(self, history: List[dict], system: str) -> str:
        messages = [{"role": "system", "content": system}] + history

        payload = json.dumps({
            "model": self.model,
            "messages": messages,
            "max_tokens": 2048,
            "temperature": 1.0,
        }).encode()

        req = urllib.request.Request(
            self._API_URL,
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self._api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self._timeout) as resp:
            data = json.loads(resp.read())

        return data["choices"][0]["message"]["content"]


class OllamaBackend:
    """Locally hosted Ollama instance via its OpenAI-compatible REST API."""

    def __init__(self, model: str = "llama3.1:8b", base_url: str = "http://localhost:11434", timeout: int = 300):
        self.model = model
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout

    def complete(self, history: List[dict], system: str) -> str:
        import urllib.request
        import json

        messages = [{"role": "system", "content": system}] + history

        payload = json.dumps({
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": 1.0, "num_predict": 2048},
        }).encode()

        req = urllib.request.Request(
            f"{self._base_url}/api/chat",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self._timeout) as resp:
            data = json.loads(resp.read())
        return data["message"]["content"]


def make_backend(backend: str, model: str, ollama_url: str = "http://localhost:11434", **kwargs):
    """Factory — returns the appropriate backend instance."""
    if backend == "openrouter":
        return OpenRouterBackend(model=model, timeout=kwargs.get("ollama_timeout", 300))
    elif backend == "ollama":
        return OllamaBackend(model=model, base_url=ollama_url, timeout=kwargs.get("ollama_timeout", 300))
    else:
        raise ValueError(f"Unknown backend {backend!r}. Choose 'openrouter' or 'ollama'.")
