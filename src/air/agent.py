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
from .overview import run_overview
from .store import _STD_ID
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
# Standard references typed in a question ("ISO 26262", "UL4600"); upper case only, so ordinary
# words such as "do 1000 tests" are not mistaken for a standard.
_STD_REF = re.compile(_STD_ID.pattern)
# Questions about the documents as a whole: answered from their outlines (overview mode).
_OVERVIEW = re.compile(
    r"\b(common themes?|themes?|in common|common ground|overview|similarities|shared (topics|concepts|ideas)|"
    r"key (topics|areas|concepts)|main (topics|areas|ideas)|high[- ]level|big picture)\b", re.I)


def _one_edit(a: str, b: str) -> bool:
    """True if a and b (4+ characters) differ by one substitution, insertion or deletion."""
    if min(len(a), len(b)) < 4 or abs(len(a) - len(b)) > 1 or a == b:
        return False
    if len(a) == len(b):
        return sum(x != y for x, y in zip(a, b)) == 1
    s, t = (a, b) if len(a) < len(b) else (b, a)
    return any(t[:i] + t[i + 1:] == s for i in range(len(t)))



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
    def resolve_names(self, question: str) -> tuple[set[str], list[str]]:
        """Documents the question names ('PAS 8800', 'UL 4600', 'AMLAS', 'TR 5469'), allowing a
        one-digit slip ('TS22400' -> TS 22440-1). Returns (source ids, notes for the user)."""
        q = question.upper().replace(" ", "")
        docs = {s["source_id"]: (s["display"], name_tokens(s["name"].rsplit(".", 1)[0] + " " + s["display"]))
                for s in self.store.sources()}
        ids = {sid for sid, (_, toks) in docs.items() if any(t in q for t in toks)}
        known = {t for _, toks in docs.values() for t in toks}
        notes: list[str] = []
        resolved_nums: set[str] = set()
        for num in dict.fromkeys(re.findall(r"\d{4,}", question)):
            if num in known:
                continue
            near = {sid for sid, (_, toks) in docs.items() for t in toks if t.isdigit() and _one_edit(num, t)}
            if len(near) == 1:
                sid = near.pop()
                ids.add(sid)
                resolved_nums.add(num)
                ref = next((m.group() for m in _STD_REF.finditer(question) if num in m.group()), num)
                notes.append(f"Took \"{ref.strip()}\" to mean {docs[sid][0]}.")
        for m in _STD_REF.finditer(question):          # e.g. "ISO 26262" when it isn't indexed
            nums = re.findall(r"\d{3,}", m.group())
            if nums and not any(n in known or n in resolved_nums for n in nums):
                notes.append(f"\"{m.group().strip()}\" is not among your indexed documents, so it was not searched.")
        return ids, notes

    def named_sources(self, question: str) -> set[str]:
        return self.resolve_names(question)[0]

    def is_broad(self, question: str, named: set[str]) -> bool:
        if self.cfg.broad_mode == "always":
            return True
        if self.cfg.broad_mode == "never" or len(self.store.sources()) < 2:
            return False
        return len(named) >= 2 or (not named and bool(_BROAD.search(question)))

    def is_overview(self, question: str, named: set[str]) -> bool:
        if self.cfg.broad_mode == "never" or len(self.store.sources()) < 2 or len(named) == 1:
            return False
        return bool(_OVERVIEW.search(question))

    # --------------------------------------------------------------------- ask
    def ask(self, question: str, broad: bool | None = None, mode: str | None = None) -> Answer:
        """mode: None (auto), 'focused', 'broad' or 'overview'. broad=True/False is the older
        way of forcing broad/focused."""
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

        named, notes = self.resolve_names(question)
        if mode is None and broad is not None:
            mode = "broad" if broad else "focused"
        if mode is None:
            mode = ("overview" if self.is_overview(question, named)
                    else "broad" if self.is_broad(question, named) else "focused")
        names = {s["source_id"]: s["display"] for s in self.store.sources()}
        self._last_question = question

        if mode == "overview":
            t = time.time()
            ids = sorted(named) if len(named) >= 2 else list(names)
            claims, hits, no_theme, _ = run_overview(self.client, self.store, question, ids,
                                                     num_ctx=self.cfg.broad_num_ctx)
            timings["generate_s"] = round(time.time() - t, 2)
            if claims:
                return Answer(question, claims, hits, True, [], self.client.chat_model, timings, "overview",
                              [names[i] for i in ids], no_theme, [], notes)
            notes.append("No themes shared by two or more documents could be identified from the documents' "
                         "outlines, so the question was answered in cross-document mode instead.")
            mode = "broad"

        wide = mode == "broad"
        t = time.time()
        searched: list[str] = [names[s] for s in named]
        not_covered: list[str] = []
        if wide:
            r = self.retriever.retrieve_broad(query, named or None)
            hits, searched, not_covered = r.hits, r.searched, r.not_covered
        else:
            hits = self.retriever.retrieve(query, named or None)
        timings["retrieve_s"] = round(time.time() - t, 2)

        if not self.retriever.has_evidence(hits):
            return Answer(question, [], [], found=False, model=self.client.chat_model, timings=timings,
                          mode=mode, searched=searched, not_covered=not_covered, notes=notes)

        t = time.time()
        claims = generate(self.client, question, hits, broad=wide,
                          max_sentences=self.cfg.broad_max_sentences if wide else 6,
                          num_ctx=self.cfg.broad_num_ctx if wide else None)
        timings["generate_s"] = round(time.time() - t, 2)
        t = time.time()
        kept, dropped = verify(claims, hits, self.cfg.min_support, self.client, self.cfg.llm_verify)
        timings["verify_s"] = round(time.time() - t, 2)

        if wide and not any(c.citations for c in kept):
            # A small model sometimes declines a cross-document question although the excerpts are
            # relevant. Retry once with a plainer instruction before giving up.
            t = time.time()
            claims = generate(self.client, question, hits, broad=True, simple=True,
                              num_ctx=self.cfg.broad_num_ctx)
            timings["generate_s"] = round(timings["generate_s"] + time.time() - t, 2)
            kept2, dropped2 = verify(claims, hits, self.cfg.min_support, self.client, self.cfg.llm_verify)
            dropped += dropped2
            if any(c.citations for c in kept2):
                kept = kept2
                notes.append("The first attempt gave no verifiable answer; this is from a simpler second attempt.")

        cited_tags = [tag for c in kept for tag in c.citations]
        order = list(dict.fromkeys(cited_tags))
        sources = [h for tag in order for h in hits if h.tag == tag]
        found = any(c.citations for c in kept)

        # Relevant passages from documents the answer did not use (broad mode), or, when there is
        # no verified answer at all, the best passage of each document so the evidence is still shown.
        used_docs = {h.chunk.location.source_id for h in sources}
        unused: list = []
        if wide or not found:
            for h in hits:
                loc = h.chunk.location
                if (loc.source_id not in used_docs and not is_front_matter(loc.section, loc.page, loc.source_type)
                        and all(u.chunk.location.source_id != loc.source_id for u in unused)):
                    unused.append(h)
        fallback = not found and bool(unused)
        return Answer(question, kept if found else [], sources if found else [], found, dropped,
                      self.client.chat_model, timings, mode, searched, not_covered, unused, notes, fallback)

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
