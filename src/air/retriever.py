"""Hybrid retrieval: semantic (embeddings) + keyword (BM25), fused with
Reciprocal Rank Fusion. Keyword search matters for exact terms such as
clause numbers, part numbers and acronyms that embeddings often blur."""
from __future__ import annotations

from .config import Config
from .models import RetrievedChunk
from .ollama_client import OllamaClient
from .store import Store


class Retriever:
    def __init__(self, store: Store, client: OllamaClient, cfg: Config):
        self.store, self.client, self.cfg = store, client, cfg

    def retrieve(self, query: str) -> list[RetrievedChunk]:
        if self.store.count() == 0:
            return []
        qvec = self.client.embed([query], kind="query")[0]
        dense = self.store.dense_search(qvec, self.cfg.candidate_k)
        lexical = self.store.lexical_search(query, self.cfg.candidate_k)

        fused: dict[int, RetrievedChunk] = {}
        for rank, (i, s) in enumerate(dense):
            rc = fused.setdefault(i, RetrievedChunk(self.store.chunk_at(i), 0.0))
            rc.dense = s
            rc.score += 1.0 / (self.cfg.rrf_k + rank + 1)
        for rank, (i, s) in enumerate(lexical):
            rc = fused.setdefault(i, RetrievedChunk(self.store.chunk_at(i), 0.0))
            rc.lexical = s
            rc.score += 1.0 / (self.cfg.rrf_k + rank + 1)

        ranked = sorted(fused.values(), key=lambda r: r.score, reverse=True)
        # fill in cosine for chunks only found by BM25 (needed by the evidence gate)
        dense_map = dict(dense)
        for r in ranked:
            if r.dense == 0.0:
                for i, s in dense_map.items():
                    if self.store.chunk_at(i).chunk_id == r.chunk.chunk_id:
                        r.dense = s
        return ranked[: self.cfg.top_k]

    def has_evidence(self, hits: list[RetrievedChunk]) -> bool:
        """Evidence gate: refuse early (no LLM call) when nothing is even close."""
        if not hits:
            return False
        best_dense = max(h.dense for h in hits)
        best_lex = max(h.lexical for h in hits)
        return best_dense >= self.cfg.min_dense_score or best_lex > 1.0
