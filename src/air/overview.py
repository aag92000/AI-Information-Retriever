"""Themes overview: "what do these documents have in common?"

Answering such a question from a handful of retrieved paragraphs fails: themes live at
the level of a document's structure, not of single passages. This mode:

1. builds an outline of each selected document from the index: its main clauses or
   stages, their page ranges and sub-clause titles (no LLM, no re-ingest needed);
2. asks the model to name themes shared by at least two documents, citing outline entries;
3. checks every citation: the entry must exist and share a distinctive word with the theme;
4. picks, for every theme x document, the best passage inside the cited clause(s), so
   each cell of the answer has a page, a section and a quote you can check.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .models import Chunk, Claim, RetrievedChunk, doc_title, is_front_matter
from .store import Store, tokenize

_CLAUSE = re.compile(r"^((?:[1-9]\d{0,2}|[A-Z])(?:\.(?:0|[1-9]\d{0,2}))*)(?=[\s:)]|\.?\s|\.?$)")
_ANNEX = re.compile(r"^(?:Annex|Appendix)\s+([A-Z])\b", re.I)
_LINES = re.compile(r"\s*\(lines \d+-\d+\)$")
_SKIP = re.compile(r"\b(terms and definitions|definitions|abbreviat\w*|requirements for conformity|conformance|"
                   r"change history|afterword|bibliography|normative references|document history|acknowledg\w*)\b", re.I)

SYSTEM_PROMPT = """You compare documents using ONLY their outlines: each entry is a main clause or stage
with its page range, its sub-clause titles and sometimes its first words.
Rules:
1. Name up to {max_themes} themes that clearly appear in at least two different documents.
2. For each theme, list the tags (e.g. "O3") of the entries where each document covers it:
   at least two entries from two different documents.
3. Cite an entry only if its title, sub-clause titles or text clearly concern the theme. Never guess.
4. Theme names are short (2 to 6 words), concrete, and use words that appear in the cited
   entries, e.g. "Dataset life cycle and data quality", "Monitoring during operation"."""

THEME_SCHEMA = {
    "type": "object",
    "properties": {
        "themes": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "theme": {"type": "string"},
                    "entries": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["theme", "entries"],
            },
        }
    },
    "required": ["themes"],
}

# Words too general to show that an entry is about a theme.
_VAGUE = {"safety", "safe", "system", "systems", "requirement", "general", "process", "management", "approach",
          "aspect", "consideration", "related", "element", "component", "standard", "document", "use",
          "theme", "overall", "key", "main", "area", "topic", "technique", "method", "measure", "activity"}

_TAG = re.compile(r"\bO\d+\b")


@dataclass
class Entry:
    tag: str
    source_id: str
    doc: str
    title: str
    lo: Optional[int]
    hi: Optional[int]
    children: list[str] = field(default_factory=list)
    snippet: str = ""
    idx: list[int] = field(default_factory=list)       # chunk positions in the store
    content_df: dict[str, int] = field(default_factory=dict)  # word -> number of passages containing it

    @property
    def pages(self) -> str:
        if self.lo is None:
            return ""
        return f"p. {self.lo}" if self.lo == self.hi else f"pp. {self.lo}-{self.hi}"

    def prompt_line(self) -> str:
        bits = [f"[{self.tag}] {self.title}"]
        if self.pages:
            bits.append(f"({self.pages})")
        line = " ".join(bits)
        if self.children:
            line += ": " + "; ".join(self.children)
        if self.snippet:
            line += f" — \"{self.snippet}\""
        return line

    def text(self) -> str:
        return " ".join([self.title, *self.children, self.snippet])


def _depth(num: str) -> int:
    return num.count(".") + 1


def _short(s: str, n: int = 48) -> str:
    s = " ".join(s.split())
    return s if len(s) <= n else s[: n - 1].rstrip() + "…"


def build_outline(store: Store, source_ids: list[str], max_children: int = 8,
                  max_entries: int = 24) -> list[Entry]:
    chunks: list[Chunk] = store._load()[0]
    names = {s["source_id"]: s["display"] for s in store.sources()}
    entries: list[Entry] = []
    for sid in source_ids:
        mine = [(i, c) for i, c in enumerate(chunks) if c.location.source_id == sid
                and not is_front_matter(c.location.section, c.location.page, c.location.source_type)
                and not _SKIP.search(c.location.section)]
        if not mine:
            continue
        titles: dict[str, str] = {}
        for _, c in mine:
            for el in c.location.section.split(" > "):
                el = _LINES.sub("", el.strip())
                if m := _ANNEX.match(el):
                    titles.setdefault(m.group(1).upper(), el)
                elif m := _CLAUSE.match(el):
                    titles.setdefault(m.group(1), el)
        numeric = {k for k in titles if k[0].isdigit()}
        numbered = len(numeric) >= 5
        min_depth = min((_depth(k) for k in numeric), default=1)

        groups: dict[str, Entry] = {}
        child_keys: dict[str, list[str]] = {}
        for i, c in mine:
            path = [_LINES.sub("", el.strip()) for el in c.location.section.split(" > ") if el.strip()]
            if numbered:
                nums = [m.group(1) for el in path if (m := _CLAUSE.match(el))]
                annex = next((m.group(1).upper() for el in path if (m := _ANNEX.match(el))), None)
                if nums:
                    comps = nums[-1].split(".")
                    if comps[0].isalpha():          # annex clause such as G.5.2
                        k1, k2 = comps[0], ".".join(comps[:2]) if len(comps) > 1 else None
                    else:
                        k1 = ".".join(comps[:min_depth])
                        k2 = ".".join(comps[:min_depth + 1]) if len(comps) > min_depth else None
                elif annex:
                    k1, k2 = annex, None
                else:
                    continue                          # text before clause 1
                title1 = titles.get(k1, (f"Annex {k1}" if k1.isalpha() else k1))
                title2 = titles.get(k2, k2) if k2 else None
            else:
                if not path:
                    continue
                k1, title1 = path[0], path[0]
                k2 = title2 = path[1] if len(path) > 1 else None
            e = groups.get(k1)
            if e is None:
                e = groups[k1] = Entry("", sid, names[sid], _short(title1, 70), c.location.page, c.location.page)
                child_keys[k1] = []
            e.idx.append(i)
            p = c.location.page
            if p is not None:
                e.lo = p if e.lo is None else min(e.lo, p)
                e.hi = p if e.hi is None else max(e.hi, p)
            if title2 and title2 not in child_keys[k1]:
                child_keys[k1].append(title2)

        doc_entries = list(groups.values())
        for e in doc_entries:
            for i in e.idx:
                for tok in set(tokenize(chunks[i].text)):
                    e.content_df[tok] = e.content_df.get(tok, 0) + 1
        for k, e in groups.items():
            e.children = [_short(t) for t in child_keys[k][:max_children]]
            words = re.sub(r"^[\w.]+\s*", "", e.title) if _CLAUSE.match(e.title) else e.title
            if len(re.findall(r"[A-Za-z]{3,}", words)) < 2:   # untitled clause: show its first words
                first = re.sub(r"^\s*[\w.]+\s+", "", chunks[e.idx[0]].text.strip())
                e.snippet = _short(" ".join(first.split()[:16]), 110)
        if len(doc_entries) > max_entries:                    # keep the largest clauses, in order
            keep = set(map(id, sorted(doc_entries, key=lambda e: len(e.idx), reverse=True)[:max_entries]))
            doc_entries = [e for e in doc_entries if id(e) in keep]
        entries.extend(doc_entries)
    for n, e in enumerate(entries, start=1):
        e.tag = f"O{n}"
    return entries


def outline_prompt(entries: list[Entry]) -> str:
    parts, current = [], None
    for e in entries:
        if e.doc != current:
            current = e.doc
            parts.append(f"\n=== Document: {doc_title(e.doc)} ===")
        parts.append(e.prompt_line())
    return "\n".join(parts).strip()


def _informative(theme: str, entries: list[Entry]) -> set[str]:
    """Theme words that are distinctive across the outlines (not in most entries)."""
    toks = {t for t in tokenize(theme) if t not in _VAGUE and len(t) > 2}
    if not entries:
        return toks
    df = {t: sum(1 for e in entries if t in set(tokenize(e.text()))) for t in toks}
    return {t for t in toks if df[t] <= max(2, 0.5 * len(entries))}


def _mentions(entry: Entry, words: set[str]) -> bool:
    """A distinctive theme word appears in the clause's titles, or in at least two of its passages."""
    etoks = set(tokenize(entry.text()))

    def hit(w: str, toks) -> bool:
        return w in toks or (len(w) >= 6 and any(t.startswith(w[:6]) for t in toks))
    if any(hit(w, etoks) for w in words):
        return True
    frequent = {t for t, n in entry.content_df.items() if n >= min(2, len(entry.idx))}
    return any(hit(w, frequent) for w in words)


@dataclass
class Theme:
    name: str
    by_doc: dict[str, list[Entry]]                     # doc display name -> entries
    evidence: dict[str, RetrievedChunk] = field(default_factory=dict)


def check_themes(raw: list[dict], entries: list[Entry], min_docs: int) -> tuple[list[Theme], list[str]]:
    """Keep only cited entries that exist and share a distinctive word with the theme."""
    by_tag = {e.tag: e for e in entries}
    themes, rejected = [], []
    for t in raw:
        name = " ".join(str(t.get("theme", "")).split()).strip(" .")
        tags = []
        for x in t.get("entries", []) or []:
            tags.extend(_TAG.findall(str(x).upper()))
        if not name:
            continue
        words = _informative(name, entries)
        kept = [by_tag[g] for g in dict.fromkeys(tags) if g in by_tag and words and _mentions(by_tag[g], words)]
        by_doc: dict[str, list[Entry]] = {}
        for e in kept:
            by_doc.setdefault(e.doc, []).append(e)
        if len(by_doc) >= min_docs and not any(_same_theme(name, th.name) for th in themes):
            themes.append(Theme(name, by_doc))
        else:
            rejected.append(name)
    return themes, rejected


def _same_theme(a: str, b: str) -> bool:
    ta, tb = set(tokenize(a)), set(tokenize(b))
    return bool(ta and tb) and len(ta & tb) / len(ta | tb) >= 0.6


def attach_evidence(themes: list[Theme], store: Store, embed, question: str) -> list[RetrievedChunk]:
    """For each theme x document, the best passage inside the cited clause(s)."""
    hits: list[RetrievedChunk] = []
    for th in themes:
        dense = store.dense_scores(embed(th.name))
        lex = store.lexical_scores(th.name)
        for doc, ents in th.by_doc.items():
            idx = np.array(sorted({i for e in ents for i in e.idx}))
            if idx.size == 0:
                continue
            r_d = {int(i): r for r, i in enumerate(idx[np.argsort(-dense[idx])])}
            r_l = {int(i): r for r, i in enumerate(idx[np.argsort(-lex[idx])])}
            best = min(idx, key=lambda i: r_d[int(i)] + r_l[int(i)])
            h = RetrievedChunk(store.chunk_at(int(best)), 0.0, float(dense[best]), float(lex[best]))
            th.evidence[doc] = h
            hits.append(h)
    for n, h in enumerate(hits, start=1):
        h.tag = f"S{n}"
    return hits


def _label(e: Entry) -> str:
    title = e.title
    if e.snippet and len(re.findall(r"[A-Za-z]{3,}", title)) < 2:   # bare clause number: add what it says
        title = f"{title} \"{_short(e.snippet, 70)}\""
    return f"{title} ({e.pages})" if e.pages else title


def to_claims(themes: list[Theme]) -> list[Claim]:
    claims = []
    for th in themes:
        for doc, ents in th.by_doc.items():
            where = "; ".join(_label(e) for e in ents)
            h = th.evidence.get(doc)
            claims.append(Claim(text=f"{doc_title(doc)}: {where}", citations=[h.tag] if h else [],
                                supported=True, note="theme coverage", group=th.name))
    return claims


def run_overview(client, store: Store, question: str, source_ids: list[str], max_themes: int = 6,
                 num_ctx: Optional[int] = None):
    """Returns (claims, evidence hits, documents with no shared theme, rejected theme names)."""
    entries = build_outline(store, source_ids)
    docs = list(dict.fromkeys(e.doc for e in entries))
    if len(docs) < 2:
        return [], [], [], []
    user = (f"Outlines:\n\n{outline_prompt(entries)}\n\n---\nQuestion: {question}\n\n"
            "Reply as JSON: {\"themes\": [{\"theme\": \"...\", \"entries\": [\"O1\", \"O7\"]}]}")
    data = client.chat_json([{"role": "system", "content": SYSTEM_PROMPT.format(max_themes=max_themes)},
                             {"role": "user", "content": user}],
                            schema=THEME_SCHEMA, num_predict=900, num_ctx=num_ctx)
    themes, rejected = check_themes(data.get("themes", []) or [], entries, min_docs=2)
    themes = themes[:max_themes]
    hits = attach_evidence(themes, store, lambda text: client.embed([text], kind="query")[0], question)
    covered = {d for th in themes for d in th.by_doc}
    return to_claims(themes), hits, [d for d in docs if d not in covered], rejected
