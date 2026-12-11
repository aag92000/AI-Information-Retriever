"""Turn a verified Answer into text (CLI) or a JSON-able dict (web UI)."""
from __future__ import annotations

import re

from .models import Answer, RetrievedChunk
from .store import tokenize

NOT_FOUND = ("I could not find this in your documents. Nothing was answered from "
             "outside knowledge. Try rephrasing, or ingest the document that covers it.")


def best_quote(hit: RetrievedChunk, claim_texts: list[str], max_len: int = 240) -> str:
    """The sentence of the excerpt that best matches the claims citing it."""
    sentences = re.split(r"(?<=[.!?])\s+|\n", hit.chunk.text)
    want = set(tokenize(" ".join(claim_texts)))
    best = max(sentences, key=lambda s: len(want & set(tokenize(s))), default=hit.chunk.text)
    best = best.strip()
    return best if len(best) <= max_len else best[: max_len - 1].rstrip() + "…"


def to_dict(ans: Answer) -> dict:
    num = {h.tag: i for i, h in enumerate(ans.sources, start=1)}
    sentences = []
    for c in ans.claims:
        refs = [num[t] for t in c.citations if t in num]
        sentences.append({"text": c.text, "refs": refs, "note": c.note})
    sources = []
    for h in ans.sources:
        loc = h.chunk.location
        claims = [c.text for c in ans.claims if h.tag in c.citations]
        sources.append({
            "n": num[h.tag], "source": loc.source_name, "type": loc.source_type, "uri": loc.uri,
            "page": loc.page, "section": loc.section, "label": loc.label(),
            "quote": best_quote(h, claims), "relevance": round(h.dense, 2),
        })
    return {
        "question": ans.question, "found": ans.found,
        "answer": " ".join(s["text"] + "".join(f" [{r}]" for r in s["refs"]) for s in sentences) if ans.found else NOT_FOUND,
        "sentences": sentences, "sources": sources,
        "removed": [{"text": c.text, "reason": c.note} for c in ans.dropped_claims],
        "model": ans.model, "timings": ans.timings,
        "mode": ans.mode, "searched": ans.searched,
        "not_covered": [_short(n) for n in ans.not_covered],
    }


def _short(name: str) -> str:
    return name.rsplit(".", 1)[0]


def to_text(ans: Answer, show_removed: bool = False) -> str:
    d = to_dict(ans)
    lines = ["", "Answer", "------"]
    if not d["found"]:
        lines.append(NOT_FOUND)
    else:
        for s in d["sentences"]:
            refs = "".join(f"[{r}]" for r in s["refs"])
            lines.append(f"{s['text']} {refs}".rstrip() if refs else f"({s['text']})")
        lines += ["", "Sources", "-------"]
        for s in d["sources"]:
            lines.append(f"[{s['n']}] {s['label']}")
            lines.append(f"    \"{s['quote']}\"")
            if s["type"] == "web":
                lines.append(f"    {s['uri']}")
    if d["mode"] == "broad" or d["not_covered"]:
        lines.append("")
        n = len(d["searched"])
        lines.append(f"(Cross-document question: searched {n} document(s) separately."
                     if d["mode"] == "broad" else "(Searched only the document(s) named in the question.")
        if d["not_covered"]:
            lines.append(" No relevant passages in: " + "; ".join(d["not_covered"]) + ")")
        else:
            lines[-1] += ")"
    if d["removed"]:
        lines.append("")
        lines.append(f"({len(d['removed'])} statement(s) removed because they could not be verified against the sources"
                     + (")" if not show_removed else "):"))
        if show_removed:
            for r in d["removed"]:
                lines.append(f"  - {r['text']}  <- {r['reason']}")
    t = d["timings"]
    lines.append("")
    lines.append(f"[{d['model']} | retrieve {t.get('retrieve_s', 0)}s, generate {t.get('generate_s', 0)}s, "
                 f"verify {t.get('verify_s', 0)}s]")
    return "\n".join(lines)
