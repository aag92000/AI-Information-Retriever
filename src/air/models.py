"""Core data structures shared across the pipeline.

Every piece of text that can ever reach the LLM is a `Chunk`, and every chunk
carries a `Location` that says exactly where it came from. Nothing without a
location is allowed into a prompt, which is what makes citations possible.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Optional

_EXTS = (".pdf", ".docx", ".pptx", ".md", ".markdown", ".txt", ".html", ".htm")


def doc_title(name: str) -> str:
    """Document name without a file extension, e.g. 'AMLAS v1.1.pdf' -> 'AMLAS v1.1'."""
    return name[: -len(ext)] if (ext := next((e for e in _EXTS if name.lower().endswith(e)), "")) else name


@dataclass(frozen=True)
class Location:
    """Where a chunk lives inside its source."""

    source_id: str              # stable hash of the file path / URL
    source_name: str            # human-readable name, e.g. "ISO26262-6.pdf"
    source_type: str            # pdf | docx | pptx | web | text
    uri: str                    # absolute path or URL
    page: Optional[int] = None  # 1-based page (PDF) or slide number (PPTX)
    section: str = ""           # heading path, e.g. "7 Software design > 7.4.2"

    def label(self) -> str:
        """Short citation label, e.g. 'manual.pdf, p. 12, § 3.2 Braking'."""
        parts = [self.source_name]
        if self.page is not None:
            parts.append(("slide " if self.source_type == "pptx" else "p. ") + str(self.page))
        if self.section:
            parts.append("§ " + self.section)
        return ", ".join(parts)


@dataclass
class Chunk:
    chunk_id: str
    text: str
    location: Location
    ordinal: int = 0  # position of the chunk within its source

    def to_row(self) -> dict:
        d = asdict(self.location)
        d.update(chunk_id=self.chunk_id, text=self.text, ordinal=self.ordinal)
        return d


@dataclass
class RetrievedChunk:
    chunk: Chunk
    score: float            # fused retrieval score (higher is better)
    dense: float = 0.0      # cosine similarity
    lexical: float = 0.0    # BM25 score
    tag: str = ""           # prompt tag assigned at generation time, e.g. "S1"


@dataclass
class Claim:
    """One sentence of the answer and the evidence it rests on."""

    text: str
    citations: list[str] = field(default_factory=list)  # prompt tags, e.g. ["S1", "S3"]
    supported: bool = False
    support_score: float = 0.0
    note: str = ""


@dataclass
class Answer:
    question: str
    claims: list[Claim]
    sources: list[RetrievedChunk]          # only the sources actually cited
    found: bool                            # False => "not in your documents"
    dropped_claims: list[Claim] = field(default_factory=list)
    model: str = ""
    timings: dict = field(default_factory=dict)
    mode: str = "focused"                                  # focused | broad
    searched: list[str] = field(default_factory=list)      # documents searched (broad mode / named)
    not_covered: list[str] = field(default_factory=list)   # searched but nothing relevant found
    unused: list[RetrievedChunk] = field(default_factory=list)  # relevant passages from documents the answer did not use
