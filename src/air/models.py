"""Core data structures shared across the pipeline.

Every piece of text that can ever reach the LLM is a `Chunk`, and every chunk
carries a `Location` that says exactly where it came from. Nothing without a
location is allowed into a prompt, which is what makes citations possible.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Optional

import re
from typing import Optional

_NAME_TOKEN = re.compile(r"\d{3,}|\b[A-Z]{4,}\b")
_FRONT_MATTER = re.compile(
    r"^(\d+\s+)?(foreword|introduction|scope|normative references|abbreviat\w*( terms)?|"
    r"symbols and abbreviat\w*|bibliography|references|contents|table of contents|"
    r"using this document|working draft|key changes)\b", re.I)


def name_tokens(name: str) -> set[str]:
    """Identifying tokens of a document name: numbers ('8800', '4600') and acronyms ('AMLAS')."""
    return {t.upper() for t in _NAME_TOKEN.findall(name) if t.upper() not in {"PDF", "DOCX", "FILE", "WORD", "DRAFT"}}


# A clause number ("8.5.1", "G.7", "4 Scope"); "0.01" or "01.2" are values, not clauses.
_CLAUSE_START = re.compile(r"^([1-9]\d{0,2}|[A-Z])(\.(0|[1-9]\d{0,2}))*(\s|$)|^(annex|appendix|stage|activity)\b", re.I)


def is_front_matter(section: str, page: Optional[int] = None, source_type: str = "") -> bool:
    """Scope, Introduction, Foreword, abbreviations, bibliography, cover sheets, text before
    the first heading: these match a broad question's words without saying anything
    substantive about it."""
    if any(_FRONT_MATTER.match(part.strip()) for part in section.split(">")):
        return True
    if source_type in ("pdf", "docx"):
        if not section.strip():
            return True                                   # before the first heading
        if page is not None and page <= 3 and not _CLAUSE_START.match(section.strip()):
            return True                                   # cover sheet / committee header
    return False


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
    group: str = ""          # overview mode: the theme this line belongs to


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
    notes: list[str] = field(default_factory=list)       # assumptions and explanations shown with the answer
    fallback: bool = False                              # model gave no verified answer; passages shown instead
