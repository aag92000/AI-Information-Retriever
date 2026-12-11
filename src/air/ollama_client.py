"""Thin client for the local Ollama HTTP API (no extra dependencies)."""
from __future__ import annotations

import json
from typing import Any, Optional

import requests


class OllamaError(RuntimeError):
    pass


class OllamaClient:
    def __init__(self, base_url: str, chat_model: str, embed_model: str,
                 num_ctx: int = 4096, temperature: float = 0.0, timeout: int = 600):
        self.base_url = base_url.rstrip("/")
        self.chat_model = chat_model
        self.embed_model = embed_model
        self.num_ctx = num_ctx
        self.temperature = temperature
        self.timeout = timeout
        # Local server: do not route through any corporate/system proxy.
        self.session = requests.Session()
        self.session.trust_env = False

    # -- helpers -------------------------------------------------------------
    def _post(self, path: str, payload: dict) -> dict:
        try:
            r = self.session.post(self.base_url + path, json=payload, timeout=self.timeout)
        except requests.ConnectionError as e:
            raise OllamaError(
                f"Cannot reach Ollama at {self.base_url}. Is it running? (start the Ollama app or run `ollama serve`)"
            ) from e
        if r.status_code == 404 and "not found" in r.text.lower():
            model = payload.get("model")
            raise OllamaError(f"Model '{model}' is not installed. Run: ollama pull {model}")
        if r.status_code >= 400:
            raise OllamaError(f"Ollama error {r.status_code}: {r.text[:300]}")
        return r.json()

    def installed_models(self) -> list[str]:
        try:
            r = self.session.get(self.base_url + "/api/tags", timeout=10)
            r.raise_for_status()
        except requests.RequestException as e:
            raise OllamaError(f"Cannot reach Ollama at {self.base_url}: {e}") from e
        return [m["name"] for m in r.json().get("models", [])]

    # -- embeddings ----------------------------------------------------------
    def _prefix(self, kind: str) -> str:
        # nomic-embed-text was trained with task prefixes; they improve retrieval.
        if "nomic" in self.embed_model:
            return "search_query: " if kind == "query" else "search_document: "
        return ""

    def embed(self, texts: list[str], kind: str = "document", batch: int = 16) -> list[list[float]]:
        out: list[list[float]] = []
        pre = self._prefix(kind)
        for i in range(0, len(texts), batch):
            part = [pre + t for t in texts[i:i + batch]]
            data = self._post("/api/embed", {"model": self.embed_model, "input": part,
                                             "options": {"num_ctx": 2048}})
            out.extend(data["embeddings"])
        return out

    # -- chat ----------------------------------------------------------------
    def chat(self, messages: list[dict], schema: Optional[dict] = None,
             num_predict: int = 700, num_ctx: Optional[int] = None) -> str:
        payload: dict[str, Any] = {
            "model": self.chat_model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": self.temperature, "num_ctx": num_ctx or self.num_ctx,
                        "num_predict": num_predict, "seed": 7},
        }
        if schema is not None:
            payload["format"] = schema  # Ollama structured outputs (JSON schema)
        data = self._post("/api/chat", payload)
        return data["message"]["content"]

    def chat_json(self, messages: list[dict], schema: dict, num_predict: int = 700,
                  num_ctx: Optional[int] = None) -> dict:
        raw = self.chat(messages, schema=schema, num_predict=num_predict, num_ctx=num_ctx)
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            # one retry with an explicit nudge
            raw = self.chat(messages + [{"role": "assistant", "content": raw},
                                        {"role": "user", "content": "That was not valid JSON. Reply again with valid JSON only."}],
                            schema=schema, num_predict=num_predict, num_ctx=num_ctx)
            return json.loads(raw)
