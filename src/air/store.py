"""Local index: SQLite for chunks + metadata, NumPy for vectors, BM25 for keywords.

Deliberately simple (no vector-DB server): one file, easy to inspect, fast
enough for tens of thousands of chunks on a laptop.
"""
from __future__ import annotations

import re
import sqlite3
import time
from pathlib import Path
from typing import Optional

import numpy as np
from rank_bm25 import BM25Okapi

from .models import Chunk, Location

_SCHEMA = """
CREATE TABLE IF NOT EXISTS sources (
    source_id TEXT PRIMARY KEY, name TEXT, source_type TEXT, uri TEXT,
    fingerprint TEXT, n_chunks INTEGER, indexed_at REAL, embed_model TEXT
);
CREATE TABLE IF NOT EXISTS chunks (
    chunk_id TEXT PRIMARY KEY, source_id TEXT, ordinal INTEGER, text TEXT,
    page INTEGER, section TEXT, embedding BLOB
);
CREATE INDEX IF NOT EXISTS idx_chunks_source ON chunks(source_id);
"""

STOPWORDS = set("""a an the and or but if then else of to in on at by for with from as is are was were be been
being it its this that these those there their they them he she his her we our you your i me my not no do does did
done can could should would may might must shall will which who whom what when where why how all any each both
few more most other some such only own same so than too very just about into over under again further once also""".split())

_TOKEN = re.compile(r"[a-z0-9]+(?:[.\-][a-z0-9]+)*")


def tokenize(text: str) -> list[str]:
    toks = _TOKEN.findall(text.lower())
    out = []
    for t in toks:
        if t in STOPWORDS:
            continue
        if len(t) > 4 and t.endswith("s") and not t.endswith("ss"):
            t = t[:-1]
        out.append(t)
    return out


class Store:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.db.executescript(_SCHEMA)
        self._cache: Optional[tuple] = None

    # -- writes --------------------------------------------------------------
    def fingerprint(self, source_id: str) -> Optional[str]:
        row = self.db.execute("SELECT fingerprint FROM sources WHERE source_id=?", (source_id,)).fetchone()
        return row[0] if row else None

    def upsert_source(self, chunks: list[Chunk], vectors: list[list[float]], *, source_id: str,
                      name: str, source_type: str, uri: str, fingerprint: str, embed_model: str) -> None:
        with self.db:
            self.db.execute("DELETE FROM chunks WHERE source_id=?", (source_id,))
            self.db.execute("DELETE FROM sources WHERE source_id=?", (source_id,))
            self.db.execute("INSERT INTO sources VALUES (?,?,?,?,?,?,?,?)",
                            (source_id, name, source_type, uri, fingerprint, len(chunks), time.time(), embed_model))
            self.db.executemany(
                "INSERT INTO chunks VALUES (?,?,?,?,?,?,?)",
                [(c.chunk_id, source_id, c.ordinal, c.text, c.location.page, c.location.section,
                  np.asarray(v, dtype=np.float32).tobytes()) for c, v in zip(chunks, vectors)],
            )
        self._cache = None

    def remove(self, key: str) -> int:
        rows = self.db.execute("SELECT source_id FROM sources WHERE source_id=? OR name=? OR uri=?",
                               (key, key, key)).fetchall()
        with self.db:
            for (sid,) in rows:
                self.db.execute("DELETE FROM chunks WHERE source_id=?", (sid,))
                self.db.execute("DELETE FROM sources WHERE source_id=?", (sid,))
        self._cache = None
        return len(rows)

    # -- reads ---------------------------------------------------------------
    def sources(self) -> list[dict]:
        cur = self.db.execute("SELECT source_id, name, source_type, uri, n_chunks, indexed_at, embed_model "
                              "FROM sources ORDER BY name")
        cols = [d[0] for d in cur.description]
        return [dict(zip(cols, r)) for r in cur.fetchall()]

    def embed_models(self) -> set[str]:
        return {r[0] for r in self.db.execute("SELECT DISTINCT embed_model FROM sources")}

    def _load(self):
        if self._cache is not None:
            return self._cache
        rows = self.db.execute(
            "SELECT c.chunk_id, c.ordinal, c.text, c.page, c.section, c.embedding, "
            "s.source_id, s.name, s.source_type, s.uri FROM chunks c JOIN sources s USING(source_id) "
            "ORDER BY s.name, c.ordinal").fetchall()
        chunks: list[Chunk] = []
        vecs = []
        for cid, ordn, text, page, section, emb, sid, name, stype, uri in rows:
            chunks.append(Chunk(cid, text, Location(sid, name, stype, uri, page, section or ""), ordn))
            vecs.append(np.frombuffer(emb, dtype=np.float32))
        if chunks:
            mat = np.vstack(vecs)
            mat = mat / (np.linalg.norm(mat, axis=1, keepdims=True) + 1e-9)
            # section titles are searchable too ("what does section 4 say...")
            bm25 = BM25Okapi([tokenize(c.location.section + " " + c.text) or ["_"] for c in chunks])
        else:
            mat, bm25 = np.zeros((0, 1), dtype=np.float32), None
        self._cache = (chunks, mat, bm25)
        return self._cache

    def dense_scores(self, qvec: list[float]) -> np.ndarray:
        """Cosine similarity of the query to every chunk."""
        _, mat, _ = self._load()
        if mat.shape[0] == 0:
            return np.zeros(0, dtype=np.float32)
        q = np.asarray(qvec, dtype=np.float32)
        return mat @ (q / (np.linalg.norm(q) + 1e-9))

    def lexical_scores(self, query: str) -> np.ndarray:
        """BM25 score of the query for every chunk."""
        chunks, _, bm25 = self._load()
        toks = tokenize(query)
        if not chunks or bm25 is None or not toks:
            return np.zeros(len(chunks), dtype=np.float32)
        return np.asarray(bm25.get_scores(toks), dtype=np.float32)

    def source_ids(self) -> np.ndarray:
        """source_id of every chunk, aligned with the score arrays."""
        chunks = self._load()[0]
        return np.array([c.location.source_id for c in chunks])

    def dense_search(self, qvec: list[float], k: int) -> list[tuple[int, float]]:
        chunks, mat, _ = self._load()
        if not chunks:
            return []
        q = np.asarray(qvec, dtype=np.float32)
        q = q / (np.linalg.norm(q) + 1e-9)
        sims = mat @ q
        idx = np.argsort(-sims)[:k]
        return [(int(i), float(sims[i])) for i in idx]

    def lexical_search(self, query: str, k: int) -> list[tuple[int, float]]:
        chunks, _, bm25 = self._load()
        toks = tokenize(query)
        if not chunks or bm25 is None or not toks:
            return []
        scores = bm25.get_scores(toks)
        idx = np.argsort(-scores)[:k]
        return [(int(i), float(scores[i])) for i in idx if scores[i] > 0]

    def chunk_at(self, i: int) -> Chunk:
        return self._load()[0][i]

    def count(self) -> int:
        return len(self._load()[0])
