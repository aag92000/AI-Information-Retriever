"""Grounded answer generation.

The model sees only tagged excerpts ([S1], [S2] ...) and must return JSON in
which every sentence lists the tags it relies on. Ollama's structured-output
mode constrains the reply to that schema, so citations cannot be "forgotten".
"""
from __future__ import annotations

import re

from .models import Claim, RetrievedChunk, doc_title
from .ollama_client import OllamaClient

SYSTEM_PROMPT = """You answer questions using ONLY the numbered excerpts you are given.
Rules:
1. Every sentence you write must be directly supported by the excerpts, and must list the tag(s) of the excerpt(s) it came from, e.g. ["S2"].
2. Never use outside knowledge, even if you are confident. If it is not in the excerpts, it does not exist.
3. If the excerpts do not answer the question, set "answerable" to false and return no sentences.
4. If they only partly answer it, answer that part and add a sentence saying what the excerpts do not cover (cite the closest excerpt).
5. Copy numbers, units, names, requirement IDs and quoted terms exactly as written.
6. Keep the excerpt's key terms, numbers and "shall/should" wording, but write complete
   sentences: do not paste list fragments such as "b) ..." and do not copy reference
   numbers such as [7]. Be concise: at most {max_sentences} sentences."""

BROAD_RULES = """
The excerpts below come from several documents and are grouped by document.
7. Cover every document that has relevant excerpts: first give one or two sentences per
   document, each starting with the document's name exactly as written in its heading
   (for example "UL 4600 requires ..."), each citing that document's excerpts.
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

_TAG = re.compile(r"\bS\d+\b")
_TAG_GROUP = re.compile(r"\s*[\[(]\s*S\d+(?:\s*[,;&]\s*S\d+|\s+and\s+S\d+)*\s*[\])]")
_BIB_REF = re.compile(r"\s*\[\d{1,3}(?:\s*[,\u2013-]\s*\d{1,3})*\](?:\s*\[\d{1,3}\])*")
_EMPTY_PARENS = re.compile(r"\s*\(\s*[,;]?\s*\)")


def clean_sentence(text: str) -> str:
    """Remove excerpt tags the model wrote inline ([S2], (S2, S3)), copied bibliography
    numbers ([7], [48][49]) and the empty brackets they leave behind."""
    text = _TAG_GROUP.sub("", text)
    text = _BIB_REF.sub("", text)
    text = _EMPTY_PARENS.sub("", text)
    text = re.sub(r"\s*,\s*\)", ")", text)
    text = re.sub(r"\s+([.,;:])", r"\1", text)
    return re.sub(r"\s{2,}", " ", text).strip()


def _for_prompt(text: str) -> str:
    """Excerpt text as shown to the model: bibliography numbers removed so they are not
    confused with citations."""
    return re.sub(r"\s{2,}", " ", _BIB_REF.sub("", text))


SIMPLE_PROMPT = """You summarise excerpts that are grouped by document.
For EACH document heading, write one sentence stating what that document's excerpts say that
is relevant to the question. Start the sentence with the document's name exactly as written in
its heading, and list the tags of the excerpts you used. Use only the excerpts. Write complete
sentences and do not copy reference numbers such as [7]. If a document's excerpts say nothing
relevant, skip that document."""


def doc_name(h: RetrievedChunk) -> str:
    return doc_title(h.chunk.location.source_name)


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
        parts.append(f"[{h.tag}] ({h.chunk.location.label()})\n{_for_prompt(h.chunk.text)}")
    return "\n\n".join(parts)


def generate(client: OllamaClient, question: str, hits: list[RetrievedChunk], broad: bool = False,
             max_sentences: int = 6, num_ctx: int | None = None, simple: bool = False) -> list[Claim]:
    """simple=True: a plainer one-sentence-per-document instruction, used as a retry when
    a small model declines to answer a cross-document question despite relevant excerpts."""
    context = build_context(hits, grouped=broad or simple)
    system = SIMPLE_PROMPT if simple else SYSTEM_PROMPT.format(max_sentences=max_sentences) + (BROAD_RULES if broad else "")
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
        text = clean_sentence(text)
        if not text:
            continue
        claims.append(Claim(text=text, citations=list(dict.fromkeys(tags))))
    return claims
