"""Test fixtures: sample PDF/DOCX/PPTX/HTML files and a fake Ollama client,
so the whole pipeline can be tested without Ollama running."""
from __future__ import annotations

import hashlib
import json
import re

import numpy as np
import pytest

from air.store import tokenize


class FakeOllama:
    """Deterministic stand-in: hashed bag-of-words embeddings and a scripted chat."""

    chat_model = "fake-llm"
    embed_model = "fake-embed"

    def __init__(self):
        self.responder = None  # fn(question, excerpts: dict[tag -> text]) -> dict
        self.calls = 0

    def embed(self, texts, kind="document", batch=16):
        out = []
        for t in texts:
            v = np.zeros(256, dtype=np.float32)
            for tok in tokenize(t):
                v[int(hashlib.md5(tok.encode()).hexdigest(), 16) % 256] += 1.0
            out.append(v.tolist())
        return out

    def chat_json(self, messages, schema, num_predict=700, num_ctx=None):
        self.last_messages = messages
        self.calls += 1
        user = messages[-1]["content"]
        q = user.split("Question:", 1)[-1].split("\n")[0].strip()
        excerpts = dict(re.findall(r"\[(S\d+)\] \([^\n]*\)\n(.*?)(?=\n\n\[S\d+\]|\n\n===|\n\n---)", user, re.S))
        return self.responder(q, excerpts)

    def installed_models(self):
        return [self.chat_model, self.embed_model]


@pytest.fixture
def fake():
    return FakeOllama()


@pytest.fixture
def docs(tmp_path):
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas

    # --- PDF: 3 pages, numbered bold headings
    pdf = tmp_path / "brake_manual.pdf"
    c = canvas.Canvas(str(pdf), pagesize=A4)
    pages = [
        [("H", "1 Introduction"), ("B", "This manual describes the electronic parking brake of the vehicle."),
         ("B", "It is intended for service engineers.")],
        [("H", "2 Operation"), ("H2", "2.1 Engagement"),
         ("B", "The parking brake engages automatically when the ignition is switched off."),
         ("B", "The clamping force applied is 18 kN at each rear wheel.")],
        [("H", "3 Maintenance"), ("B", "Brake pads must be inspected every 20000 km."),
         ("B", "The service mode is entered from the diagnostic tool.")],
    ]
    for page in pages:
        y = 780
        for kind, text in page:
            if kind == "H":
                c.setFont("Helvetica-Bold", 16)
            elif kind == "H2":
                c.setFont("Helvetica-Bold", 13)
            else:
                c.setFont("Helvetica", 10)
            c.drawString(60, y, text)
            y -= 28
        c.showPage()
    c.save()

    # --- DOCX: headings + explicit page break
    import docx
    from docx.enum.text import WD_BREAK
    d = docx.Document()
    d.add_heading("Software Safety Plan", 0)
    d.add_heading("Scope", 1)
    d.add_paragraph("The plan covers the DADC compute platform software.")
    d.add_paragraph("").add_run().add_break(WD_BREAK.PAGE)
    d.add_heading("Verification", 1)
    d.add_paragraph("Unit test coverage target is 95 percent statement coverage for ASIL B components.")
    t = d.add_table(rows=2, cols=2)
    t.cell(0, 0).text, t.cell(0, 1).text = "Activity", "Owner"
    t.cell(1, 0).text, t.cell(1, 1).text = "Code review", "Safety team"
    docx_path = tmp_path / "safety_plan.docx"
    d.save(str(docx_path))

    # --- PPTX: two slides with titles and notes
    from pptx import Presentation
    from pptx.util import Inches
    prs = Presentation()
    for title, body, notes in [("Project timeline", "Start of production is planned for March 2028.", "Dates are provisional."),
                               ("Team structure", "The team has 12 engineers across two sites.", "")]:
        s = prs.slides.add_slide(prs.slide_layouts[1])
        s.shapes.title.text = title
        s.placeholders[1].text = body
        if notes:
            s.notes_slide.notes_text_frame.text = notes
    pptx_path = tmp_path / "kickoff.pptx"
    prs.save(str(pptx_path))

    # --- HTML page
    html = tmp_path / "faq.html"
    html.write_text("<html><head><title>Charging FAQ</title></head><body><main>"
                    "<h2 id='speed'>Charging speed</h2><p>The onboard charger supports 11 kW AC charging.</p>"
                    "<h2 id='cable'>Cables</h2><p>A Type 2 cable is supplied with the car.</p></main></body></html>")
    return {"pdf": pdf, "docx": docx_path, "pptx": pptx_path, "html": html, "dir": tmp_path}


def answer_from(keyword_map):
    """Responder that answers with the excerpt sentence containing a keyword."""
    def respond(question, excerpts):
        sentences = []
        for kw, extra in keyword_map.items():
            if kw.lower() in question.lower():
                for tag, text in excerpts.items():
                    for s in re.split(r"(?<=\.)\s+|\n", text):
                        if extra.lower() in s.lower():
                            sentences.append({"text": s.strip(), "sources": [tag]})
                            break
                    if sentences:
                        break
        return {"answerable": bool(sentences), "sentences": sentences}
    return respond


@pytest.fixture
def make_agent(tmp_path, fake):
    from air.agent import Agent
    from air.config import Config

    def _make(**overrides):
        cfg = Config(**{"data_dir": str(tmp_path / "idx"), "min_dense_score": 0.2, **overrides})
        return Agent(cfg, client=fake)
    return _make
