"""The agent: orchestrates ingest -> retrieve -> generate -> verify -> cite."""
from __future__ import annotations

import hashlib
import re
import time
from pathlib import Path

from .chunking import chunk_source
from .config import Config
from .generator import generate
from .loaders import is_url, iter_targets, load_source
from .models import Answer
from .ollama_client import OllamaClient
from .retriever import Retriever
from .store import Store
from .verifier import verify

_FOLLOW_UP = re.compile(r"\b(it|its|this|that|these|those|they|them|he|she|above|previous)\b", re.I)


class Agent:
    def __init__(self, cfg: Config | None = None, client: OllamaClient | None = None):
        self.cfg = cfg or Config.load()
        self.client = client or OllamaClient(self.cfg.ollama_url, self.cfg.chat_model, self.cfg.embed_model,
                                             self.cfg.num_ctx, self.cfg.temperature, self.cfg.request_timeout)
        self.store = Store(self.cfg.index_path)
        self.retriever = Retriever(self.store, self.client, self.cfg)
        self._last_question: str | None = None

    # ------------------------------------------------------------------ ingest
    def ingest(self, targets: list[str], force: bool = False, log=print) -> dict:
        report = {"added": 0, "skipped": 0, "failed": 0, "chunks": 0, "warnings": []}
        for t in iter_targets(targets):
            try:
                fp = _fingerprint(t)
                src = load_source(t)
                if not force and self.store.fingerprint(src.source_id) == fp:
                    log(f"  = {src.name} (unchanged, skipped)")
                    report["skipped"] += 1
                    continue
                chunks = chunk_source(src, self.cfg.chunk_chars, self.cfg.chunk_overlap)
                if not chunks:
                    raise ValueError("no text could be extracted")
                t0 = time.time()
                # embed the heading path with the text so section names are searchable
                vecs = self.client.embed([f"{c.location.section}\n{c.text}" for c in chunks])
                self.store.upsert_source(chunks, vecs, source_id=src.source_id, name=src.name,
                                         source_type=src.source_type, uri=src.uri, fingerprint=fp,
                                         embed_model=self.client.embed_model)
                pages = {c.location.page for c in chunks if c.location.page}
                log(f"  + {src.name}: {len(chunks)} chunks"
                    + (f", {len(pages)} pages/slides" if pages else "") + f" ({time.time() - t0:.1f}s)")
                for w in src.warnings:
                    log(f"    ! {w}")
                report["warnings"].extend(src.warnings)
                report["added"] += 1
                report["chunks"] += len(chunks)
            except Exception as e:  # keep going with the other files
                log(f"  x {t}: {e}")
                report["failed"] += 1
        return report

    # --------------------------------------------------------------------- ask
    def ask(self, question: str) -> Answer:
        question = question.strip()
        timings: dict[str, float] = {}
        models = self.store.embed_models()
        if models and self.client.embed_model not in models:
            raise RuntimeError(f"Index was built with {', '.join(models)} but config uses "
                               f"{self.client.embed_model}. Re-ingest with --force or change embed_model.")

        # short follow-ups ("what about its limits?") borrow the previous question for retrieval
        query = question
        if self._last_question and len(question.split()) <= 10 and _FOLLOW_UP.search(question):
            query = f"{self._last_question} {question}"

        t = time.time()
        hits = self.retriever.retrieve(query)
        timings["retrieve_s"] = round(time.time() - t, 2)

        if not self.retriever.has_evidence(hits):
            self._last_question = question
            return Answer(question, [], [], found=False, model=self.client.chat_model, timings=timings)

        t = time.time()
        claims = generate(self.client, question, hits)
        timings["generate_s"] = round(time.time() - t, 2)

        t = time.time()
        kept, dropped = verify(claims, hits, self.cfg.min_support, self.client, self.cfg.llm_verify)
        timings["verify_s"] = round(time.time() - t, 2)

        cited_tags = [tag for c in kept for tag in c.citations]
        order = list(dict.fromkeys(cited_tags))
        sources = [h for tag in order for h in hits if h.tag == tag]
        found = any(c.citations for c in kept)
        self._last_question = question
        return Answer(question, kept if found else [], sources if found else [], found, dropped,
                      self.client.chat_model, timings)

    def sources(self) -> list[dict]:
        return self.store.sources()

    def remove(self, key: str) -> int:
        return self.store.remove(key)


def _fingerprint(target: str) -> str:
    if is_url(target):
        return "url:" + time.strftime("%Y-%m-%d")  # re-fetch web pages at most daily
    data = Path(target).expanduser().read_bytes()
    return hashlib.sha1(data).hexdigest()
