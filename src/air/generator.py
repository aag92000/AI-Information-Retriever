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
6. Prefer the excerpt's own wording. Be concise: at most {max_sentences} sentences."""

BROAD_RULES = """
The excerpts below come from several documents and are grouped by document.
7. Cover every document that has relevant excerpts: first give one or two sentences per
   document, naming the document, each citing that document's excerpts.
8. Then, only if the excerpts support it, add up to two sentences on what the documents
   have in common or how they differ; such a sentence must cite excerpts from each
   document it mentions.
9. Never attribute something to a document unless one of that document's excerpts says it."""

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


def doc_name(h: RetrievedChunk) -> str:
    return h.chunk.location.source_name.rsplit(".", 1)[0]


def build_context(hits: list[RetrievedChunk], grouped: bool = False) -> str:
    """Tag excerpts [S1], [S2] ... with their location. Grouped mode puts each
    document's excerpts together under a document heading (tags stay unique)."""
    if grouped:
        order: list[str] = []
        for h in hits:
            if doc_name(h) not in order:
                order.append(doc_name(h))
        hits[:] = [h for d in order for h in hits if doc_name(h) == d]
    parts, current = [], None
    for i, h in enumerate(hits, start=1):
        h.tag = f"S{i}"
        if grouped and doc_name(h) != current:
            current = doc_name(h)
            parts.append(f"=== Document: {current} ===")
        parts.append(f"[{h.tag}] ({h.chunk.location.label()})\n{h.chunk.text}")
    return "\n\n".join(parts)


def generate(client: OllamaClient, question: str, hits: list[RetrievedChunk], broad: bool = False,
             max_sentences: int = 6, num_ctx: int | None = None) -> list[Claim]:
    context = build_context(hits, grouped=broad)
    system = SYSTEM_PROMPT.format(max_sentences=max_sentences) + (BROAD_RULES if broad else "")
    user = (f"Excerpts:\n\n{context}\n\n---\nQuestion: {question}\n\n"
            "Reply as JSON: {\"answerable\": true|false, \"sentences\": [{\"text\": \"...\", \"sources\": [\"S1\"]}]}")
    data = client.chat_json(
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
        schema=ANSWER_SCHEMA, num_predict=1100 if broad else 700, num_ctx=num_ctx,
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
