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
from .models import Answer, is_front_matter, name_tokens
from .ollama_client import OllamaClient
from .retriever import Retriever
from .store import Store
from .verifier import verify

_FOLLOW_UP = re.compile(r"\b(it|its|this|that|these|those|they|them|he|she|above|previous)\b", re.I)
# Signals that a question spans several documents rather than one clause.
_BROAD = re.compile(
    r"\b(standards|documents|sources|frameworks|guidelines|compare[ds]?|comparison|comparing|across|"
    r"differ(s|ence|ences|ent)?|similar(ity|ities|ly)?|in common|both|versus|vs\.?|overall|"
    r"landscape|consensus|gaps? between|which (standard|document)s?)\b", re.I)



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

    # --------------------------------------------------------------- routing
    def named_sources(self, question: str) -> set[str]:
        """Documents the question names, e.g. 'PAS 8800', 'UL 4600', 'AMLAS', 'TR 5469'."""
        q = question.upper().replace(" ", "")
        hits: set[str] = set()
        for src in self.store.sources():
            for tok in name_tokens(src["name"].rsplit(".", 1)[0] + " " + src["display"]):
                if tok in q:
                    hits.add(src["source_id"])
        return hits

    def is_broad(self, question: str, named: set[str]) -> bool:
        if self.cfg.broad_mode == "always":
            return True
        if self.cfg.broad_mode == "never" or len(self.store.sources()) < 2:
            return False
        return len(named) >= 2 or (not named and bool(_BROAD.search(question)))

    # --------------------------------------------------------------------- ask
    def ask(self, question: str, broad: bool | None = None) -> Answer:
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

        named = self.named_sources(question)
        wide = self.is_broad(question, named) if broad is None else broad
        names = {s["source_id"]: s["display"] for s in self.store.sources()}

        t = time.time()
        searched: list[str] = [names[s] for s in named]
        not_covered: list[str] = []
        if wide:
            r = self.retriever.retrieve_broad(query, named or None)
            hits, searched, not_covered = r.hits, r.searched, r.not_covered
        else:
            hits = self.retriever.retrieve(query, named or None)
        timings["retrieve_s"] = round(time.time() - t, 2)
        mode = "broad" if wide else "focused"

        if not self.retriever.has_evidence(hits):
            self._last_question = question
            return Answer(question, [], [], found=False, model=self.client.chat_model, timings=timings,
                          mode=mode, searched=searched, not_covered=not_covered)

        t = time.time()
        claims = generate(self.client, question, hits, broad=wide,
                          max_sentences=self.cfg.broad_max_sentences if wide else 6,
                          num_ctx=self.cfg.broad_num_ctx if wide else None)
        timings["generate_s"] = round(time.time() - t, 2)

        t = time.time()
        kept, dropped = verify(claims, hits, self.cfg.min_support, self.client, self.cfg.llm_verify)
        timings["verify_s"] = round(time.time() - t, 2)

        cited_tags = [tag for c in kept for tag in c.citations]
        order = list(dict.fromkeys(cited_tags))
        sources = [h for tag in order for h in hits if h.tag == tag]
        found = any(c.citations for c in kept)
        # Broad mode: relevant passages from documents the answer left out, so they can still be checked.
        used_docs = {h.chunk.location.source_id for h in sources}
        unused: list = []
        if wide:
            for h in hits:
                sid = h.chunk.location.source_id
                if (sid not in used_docs and not is_front_matter(h.chunk.location.section, h.chunk.location.page,
                                                                 h.chunk.location.source_type)
                        and all(u.chunk.location.source_id != sid for u in unused)):
                    unused.append(h)
        self._last_question = question
        return Answer(question, kept if found else [], sources if found else [], found, dropped,
                      self.client.chat_model, timings, mode, searched, not_covered,
                      unused if found else [])

    def sources(self) -> list[dict]:
        return self.store.sources()

    def remove(self, key: str) -> int:
        return self.store.remove(key)

    def rename(self, key: str, display_name: str | None) -> int:
        return self.store.rename(key, display_name)


def _fingerprint(target: str) -> str:
    if is_url(target):
        return "url:" + time.strftime("%Y-%m-%d")  # re-fetch web pages at most daily
    data = Path(target).expanduser().read_bytes()
    return hashlib.sha1(data).hexdigest()
