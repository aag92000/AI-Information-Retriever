"""PowerPoint (.pptx) loader: citation 'page' is the slide number and the
section is the slide title. Speaker notes are included and labelled."""
from __future__ import annotations

from pathlib import Path

from pptx import Presentation

from . import Block, LoadedSource, source_id_for


def _shape_texts(shape) -> list[str]:
    out: list[str] = []
    if getattr(shape, "has_text_frame", False) and shape.has_text_frame:
        for para in shape.text_frame.paragraphs:
            t = "".join(r.text for r in para.runs).strip()
            if t:
                out.append(t)
    if getattr(shape, "has_table", False) and shape.has_table:
        for row in shape.table.rows:
            cells = [c.text.strip() for c in row.cells]
            if any(cells):
                out.append(" | ".join(cells))
    if shape.shape_type == 6:  # group
        for s in shape.shapes:
            out.extend(_shape_texts(s))
    return out


def load_pptx(path: Path) -> LoadedSource:
    prs = Presentation(str(path))
    blocks: list[Block] = []
    for n, slide in enumerate(prs.slides, start=1):
        title_shape = slide.shapes.title
        title = title_shape.text.strip() if title_shape is not None and title_shape.text else f"Slide {n}"
        texts: list[str] = []
        for shape in slide.shapes:
            if title_shape is not None and shape.shape_id == title_shape.shape_id:
                continue
            texts.extend(_shape_texts(shape))
        if texts:
            blocks.append(Block(" \n".join(texts), n, title))
        if slide.has_notes_slide:
            notes = slide.notes_slide.notes_text_frame.text.strip()
            if notes:
                blocks.append(Block(notes, n, f"{title} (speaker notes)"))
    uri = str(path)
    return LoadedSource(source_id_for(uri), path.name, "pptx", uri, blocks, [])
