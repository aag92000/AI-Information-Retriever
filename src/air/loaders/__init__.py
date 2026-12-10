"""Source loaders.

Each loader turns one source into an ordered list of `Block`s. A block is a
run of text that sits on exactly one page/slide and under exactly one section
heading, so anything cut from it can always be cited precisely.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass
class Block:
    text: str
    page: Optional[int] = None
    section: str = ""


@dataclass
class LoadedSource:
    source_id: str
    name: str
    source_type: str
    uri: str
    blocks: list[Block]
    warnings: list[str]


SUPPORTED_EXTENSIONS = {
    ".pdf": "pdf",
    ".docx": "docx",
    ".pptx": "pptx",
    ".txt": "text",
    ".md": "text",
    ".markdown": "text",
    ".html": "web",
    ".htm": "web",
}


def source_id_for(uri: str) -> str:
    return hashlib.sha1(uri.encode("utf-8")).hexdigest()[:12]


def is_url(s: str) -> bool:
    return s.lower().startswith(("http://", "https://"))


def load_source(target: str) -> LoadedSource:
    """Load a file path or URL into blocks."""
    if is_url(target):
        from .web import load_url
        return load_url(target)

    path = Path(target).expanduser().resolve()
    kind = SUPPORTED_EXTENSIONS.get(path.suffix.lower())
    if kind is None:
        raise ValueError(f"Unsupported file type: {path.suffix} ({path.name})")
    if kind == "pdf":
        from .pdf import load_pdf
        return load_pdf(path)
    if kind == "docx":
        from .docx_loader import load_docx
        return load_docx(path)
    if kind == "pptx":
        from .pptx_loader import load_pptx
        return load_pptx(path)
    if kind == "web":
        from .web import load_html_file
        return load_html_file(path)
    from .text import load_text
    return load_text(path)


def iter_targets(targets: list[str]) -> list[str]:
    """Expand folders into the supported files they contain."""
    out: list[str] = []
    for t in targets:
        if is_url(t):
            out.append(t)
            continue
        p = Path(t).expanduser()
        if p.is_dir():
            for f in sorted(p.rglob("*")):
                if f.is_file() and f.suffix.lower() in SUPPORTED_EXTENSIONS and not f.name.startswith("~$"):
                    out.append(str(f))
        else:
            out.append(str(p))
    return out


class SectionStack:
    """Tracks the current heading path (e.g. '3 Design > 3.2 Braking')."""

    def __init__(self, max_depth: int = 3):
        self._stack: list[tuple[float, str]] = []
        self.max_depth = max_depth

    def push(self, level: float, title: str) -> None:
        title = " ".join(title.split())[:120]
        while self._stack and self._stack[-1][0] >= level:
            self._stack.pop()
        self._stack.append((level, title))

    @property
    def path(self) -> str:
        return " > ".join(t for _, t in self._stack[-self.max_depth:])
