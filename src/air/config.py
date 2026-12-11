"""Configuration: defaults tuned for a CPU-only laptop running Ollama.

Override with an `air.toml` file in the working directory, or with
environment variables prefixed AIR_ (e.g. AIR_CHAT_MODEL=qwen2.5:3b).
"""
from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, fields
from pathlib import Path


@dataclass
class Config:
    # --- Ollama -----------------------------------------------------------
    ollama_url: str = "http://localhost:11434"
    chat_model: str = "llama3.2:3b"          # small enough for 12 GB RAM, CPU only
    embed_model: str = "nomic-embed-text"    # 768-d, fast on CPU
    num_ctx: int = 4096                      # prompt + excerpts + answer
    temperature: float = 0.0                 # deterministic, less invention
    request_timeout: int = 600               # CPU generation can be slow

    # --- Storage ----------------------------------------------------------
    data_dir: str = "data"                   # index lives in data/index.sqlite

    # --- Chunking ---------------------------------------------------------
    chunk_chars: int = 900
    chunk_overlap: int = 150

    # --- Retrieval --------------------------------------------------------
    top_k: int = 5                           # excerpts shown to the model
    candidate_k: int = 20                    # per retriever before fusion
    min_dense_score: float = 0.45            # below this the evidence is "weak"
    rrf_k: int = 60

    # --- Broad (cross-document) questions ----------------------------------
    broad_mode: str = "auto"                 # auto | always | never
    broad_per_source: int = 2                # excerpts taken from each relevant document
    broad_max_excerpts: int = 8              # cap on excerpts in the prompt
    broad_num_ctx: int = 6144                # larger context for the larger prompt
    broad_max_sentences: int = 10

    # --- Grounding / verification ----------------------------------------
    min_support: float = 0.5                 # lexical support needed per claim
    llm_verify: bool = False                 # second LLM pass (slower, stricter)

    @property
    def index_path(self) -> Path:
        return Path(self.data_dir) / "index.sqlite"

    @classmethod
    def load(cls, path: str | None = None) -> "Config":
        cfg = cls()
        p = Path(path) if path else Path("air.toml")
        if p.exists():
            with open(p, "rb") as f:
                data = tomllib.load(f)
            for k, v in data.items():
                if hasattr(cfg, k):
                    setattr(cfg, k, v)
        for f_ in fields(cls):
            env = os.environ.get("AIR_" + f_.name.upper())
            if env is not None:
                setattr(cfg, f_.name, _coerce(env, f_.type))
        return cfg


def _coerce(value: str, typ) -> object:
    t = str(typ)
    if "bool" in t:
        return value.lower() in {"1", "true", "yes", "on"}
    if "int" in t:
        return int(value)
    if "float" in t:
        return float(value)
    return value
