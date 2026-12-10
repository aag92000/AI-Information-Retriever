"""Grounded answer generation.

The model sees only tagged excerpts ([S1], [S2] ...) and must return JSON in
which every sentence lists the tags it relies on. Ollama's structured-output
mode constrains the reply to that schema, so citations cannot be "forgotten".
"""
from __future__ import annotations

import re

from .models import Claim, RetrievedChunk
from .ollama_client import OllamaClient

SYSTEM_PROMPT = """You answer questions using ONLY the numbered excerpts you are given.
Rules:
1. Every sentence you write must be directly supported by the excerpts, and must list the tag(s) of the excerpt(s) it came from, e.g. ["S2"].
2. Never use outside knowledge, even if you are confident. If it is not in the excerpts, it does not exist.
3. If the excerpts do not answer the question, set "answerable" to false and return no sentences.
4. If they only partly answer it, answer that part and add a sentence saying what the excerpts do not cover (cite the closest excerpt).
5. Copy numbers, units, names, requirement IDs and quoted terms exactly as written.
6. Prefer the excerpt's own wording. Be concise: at most 6 sentences."""

ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "answerable": {"type": "boolean"},
        "sentences": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "sources": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["text", "sources"],
            },
        },
    },
    "required": ["answerable", "sentences"],
}

_TAG = re.compile(r"S\d+")


def build_context(hits: list[RetrievedChunk]) -> str:
    parts = []
    for i, h in enumerate(hits, start=1):
        h.tag = f"S{i}"
        parts.append(f"[{h.tag}] ({h.chunk.location.label()})\n{h.chunk.text}")
    return "\n\n".join(parts)


def generate(client: OllamaClient, question: str, hits: list[RetrievedChunk]) -> list[Claim]:
    context = build_context(hits)
    user = (f"Excerpts:\n\n{context}\n\n---\nQuestion: {question}\n\n"
            "Reply as JSON: {\"answerable\": true|false, \"sentences\": [{\"text\": \"...\", \"sources\": [\"S1\"]}]}")
    data = client.chat_json(
        [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}],
        schema=ANSWER_SCHEMA,
    )
    if not data.get("answerable", False) and not data.get("sentences"):
        return []
    claims = []
    for s in data.get("sentences", []):
        text = str(s.get("text", "")).strip()
        if not text:
            continue
        tags: list[str] = []
        for raw in s.get("sources", []) or []:
            tags.extend(_TAG.findall(str(raw).upper()))
        tags.extend(_TAG.findall(text))           # tags the model put inline
        text = re.sub(r"\s*\[(S\d+(,\s*)?)+\]", "", text).strip()
        claims.append(Claim(text=text, citations=list(dict.fromkeys(tags))))
    return claims
