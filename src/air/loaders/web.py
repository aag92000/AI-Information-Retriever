"""Web page / HTML loader. Web pages have no pages, so citations give the URL
and the heading the text sits under (with a #anchor link when the page has one)."""
from __future__ import annotations

from pathlib import Path
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup

from . import Block, LoadedSource, SectionStack, source_id_for

_DROP = ["script", "style", "noscript", "nav", "footer", "header", "aside", "form", "svg"]
_TEXT_TAGS = ["p", "li", "td", "th", "pre", "blockquote", "dd", "dt", "figcaption"]


def _parse(html: str, uri: str, name: str) -> LoadedSource:
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(_DROP):
        tag.decompose()
    root = soup.find("main") or soup.find("article") or soup.body or soup
    page_title = (soup.title.string or "").strip() if soup.title else ""

    sections = SectionStack()
    if page_title:
        sections.push(0, page_title)
    blocks: list[Block] = []
    for el in root.find_all(["h1", "h2", "h3", "h4"] + _TEXT_TAGS):
        if el.name in {"h1", "h2", "h3", "h4"}:
            title = el.get_text(" ", strip=True)
            if title:
                anchor = el.get("id")
                sections.push(int(el.name[1]), f"{title} (#{anchor})" if anchor else title)
            continue
        # skip containers whose text is captured by a nested text tag
        if el.find(_TEXT_TAGS):
            continue
        text = el.get_text(" ", strip=True)
        if len(text) >= 3:
            blocks.append(Block(text, None, sections.path))
    warnings = [] if blocks else [f"No readable text found at {uri} (page may need JavaScript)."]
    return LoadedSource(source_id_for(uri), name, "web", uri, blocks, warnings)


def load_url(url: str) -> LoadedSource:
    resp = requests.get(url, timeout=30, headers={"User-Agent": "AI-Information-Retriever/0.1"})
    resp.raise_for_status()
    parsed = urlparse(url)
    name = parsed.netloc + (parsed.path if parsed.path not in ("", "/") else "")
    return _parse(resp.text, url, name)


def load_html_file(path: Path) -> LoadedSource:
    return _parse(path.read_text(encoding="utf-8", errors="replace"), str(path), path.name)
