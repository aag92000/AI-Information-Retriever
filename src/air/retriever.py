"""Hybrid retrieval: semantic (embeddings) + keyword (BM25), fused with
Reciprocal Rank Fusion. Keyword search matters for exact terms such as
clause numbers, part numbers and acronyms that embeddings often blur.

Two modes:

* focused - the best excerpts overall (good for "what does clause 8.5.2 require?");
* broad   - the best excerpts from *each* document, so a question that spans several
            standards is not answered from whichever document happens to be largest
            or uses the question's wording most often.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .config import Config
from .models import RetrievedChunk, is_front_matter

FRONT_MATTER_WEIGHT = 0.4
from .ollama_client import OllamaClient
from .store import Store


@dataclass
class Retrieval:
    hits: list[RetrievedChunk]
    searched: list[str] = field(default_factory=list)      # document names searched
    not_covered: list[str] = field(default_factory=list)   # searched, nothing relevant


class Retriever:
    def __init__(self, store: Store, client: OllamaClient, cfg: Config):
        self.store, self.client, self.cfg = store, client, cfg

    # -- scoring ---------------------------------------------------------------
    def _scores(self, query: str):
        qvec = self.client.embed([query], kind="query")[0]
        return self.store.dense_scores(qvec), self.store.lexical_scores(query), self.store.source_ids()

    def _fuse(self, idx: np.ndarray, dense: np.ndarray, lex: np.ndarray) -> list[RetrievedChunk]:
        """RRF over the chunks in idx; returns them best-first."""
        k, rrf = self.cfg.candidate_k, self.cfg.rrf_k
        fused: dict[int, float] = {}
        by_dense = idx[np.argsort(-dense[idx])][:k]
        for rank, i in enumerate(by_dense):
            fused[int(i)] = fused.get(int(i), 0.0) + 1.0 / (rrf + rank + 1)
        by_lex = [i for i in idx[np.argsort(-lex[idx])][:k] if lex[i] > 0]
        for rank, i in enumerate(by_lex):
            fused[int(i)] = fused.get(int(i), 0.0) + 1.0 / (rrf + rank + 1)
        # Scope / Introduction / abbreviations pages match broad wording but rarely answer anything:
        # they only win when nothing more substantive in the document is relevant.
        for i in fused:
            loc = self.store.chunk_at(i).location
            if is_front_matter(loc.section, loc.page, loc.source_type):
                fused[i] *= FRONT_MATTER_WEIGHT
        ranked = sorted(fused.items(), key=lambda kv: kv[1], reverse=True)
        return [RetrievedChunk(self.store.chunk_at(i), s, float(dense[i]), float(lex[i])) for i, s in ranked]

    def _relevant(self, h: RetrievedChunk) -> bool:
        return h.dense >= self.cfg.min_dense_score or h.lexical > 1.0

    # -- public ------------------------------------------------------------------
    def retrieve(self, query: str, sources: Optional[set[str]] = None) -> list[RetrievedChunk]:
        """Focused mode: best excerpts overall (optionally only from some documents)."""
        if self.store.count() == 0:
            return []
        dense, lex, sids = self._scores(query)
        idx = np.arange(len(sids)) if not sources else np.flatnonzero(np.isin(sids, list(sources)))
        return self._fuse(idx, dense, lex)[: self.cfg.top_k]

    def retrieve_broad(self, query: str, sources: Optional[set[str]] = None) -> Retrieval:
        """Broad mode: up to broad_per_source relevant excerpts from each document,
        taken round-robin (best document first) up to broad_max_excerpts."""
        if self.store.count() == 0:
            return Retrieval([])
        dense, lex, sids = self._scores(query)
        names = {s["source_id"]: s["display"] for s in self.store.sources()}
        wanted = [sid for sid in names if not sources or sid in sources]

        per_doc: list[tuple[float, str, list[RetrievedChunk]]] = []
        not_covered: list[str] = []
        for sid in wanted:
            idx = np.flatnonzero(sids == sid)
            ranked = [h for h in self._fuse(idx, dense, lex) if self._relevant(h)]
            if ranked:
                per_doc.append((max(h.dense for h in ranked), sid, ranked[: self.cfg.broad_per_source]))
            else:
                not_covered.append(names[sid])
        per_doc.sort(key=lambda t: t[0], reverse=True)

        hits: list[RetrievedChunk] = []
        for rnd in range(self.cfg.broad_per_source):          # 1st best of every doc, then 2nd ...
            for _, _, ranked in per_doc:
                if rnd < len(ranked) and len(hits) < self.cfg.broad_max_excerpts:
                    hits.append(ranked[rnd])
        dropped_docs = [names[sid] for _, sid, r in per_doc if not any(h in hits for h in r)]
        return Retrieval(hits, [names[s] for s in wanted], not_covered + dropped_docs)

    def has_evidence(self, hits: list[RetrievedChunk]) -> bool:
        """Evidence gate: refuse early (no LLM call) when nothing is even close."""
        if not hits:
            return False
        best_dense = max(h.dense for h in hits)
        best_lex = max(h.lexical for h in hits)
        return best_dense >= self.cfg.min_dense_score or best_lex > 1.0
