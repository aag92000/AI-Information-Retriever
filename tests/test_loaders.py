from air.chunking import chunk_source
from air.loaders import load_source


def test_pdf_pages_and_sections(docs):
    src = load_source(str(docs["pdf"]))
    found = {b.text: (b.page, b.section) for b in src.blocks}
    page, section = next(v for k, v in found.items() if "18 kN" in k)
    assert page == 2
    assert "2 Operation" in section and "2.1 Engagement" in section
    page, section = next(v for k, v in found.items() if "20000 km" in k)
    assert page == 3 and section.startswith("3 Maintenance")


def test_docx_headings_pages_tables(docs):
    src = load_source(str(docs["docx"]))
    cov = next(b for b in src.blocks if "95 percent" in b.text)
    assert cov.page == 2
    assert cov.section.endswith("Verification")
    assert any(b.text.startswith("Table:") and "Code review" in b.text for b in src.blocks)


def test_pptx_slides_titles_notes(docs):
    src = load_source(str(docs["pptx"]))
    sop = next(b for b in src.blocks if "March 2028" in b.text)
    assert sop.page == 1 and sop.section == "Project timeline"
    assert any("speaker notes" in b.section for b in src.blocks)


def test_html_sections_with_anchor(docs):
    src = load_source(str(docs["html"]))
    b = next(b for b in src.blocks if "11 kW" in b.text)
    assert "Charging speed (#speed)" in b.section


def test_chunks_never_cross_pages(docs):
    src = load_source(str(docs["pdf"]))
    for c in chunk_source(src, size=200, overlap=40):
        assert c.location.page is not None
        assert c.location.label().startswith("brake_manual.pdf, p. ")


def test_standards_style_pdf(tmp_path):
    """Running headers, margin line numbers and inline clause numbers (as in ISO/UL drafts)."""
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas

    pdf = tmp_path / "draft_standard.pdf"
    c = canvas.Canvas(str(pdf), pagesize=A4)
    body = [
        ["Contents", "1 Scope ........ 2", "8 Machine learning ........ 3", "Annex A Examples ........ 4"],
        ["1 Scope", "This document applies to road vehicles with AI components."],
        ["8 Machine learning", "8.5.1.2 REQUIRED: The training data shall be representative of the ODD.",
         "Further explanation of representativeness follows here."],
        ["Annex A (informative) Examples", "A.1 Perception example", "Table A.2 lists A.19 as a related measure.",
         "C.2.11 Cross reference row in a table"],
    ]
    for n, lines in enumerate(body):
        c.setFont("Helvetica-Bold", 10)
        c.drawString(380, 810, "ISO/IEC TR 9999:202x(E)")           # running header
        y = 760
        for i, t in enumerate(lines):
            c.setFont("Helvetica", 9)
            c.drawString(20, y, str(100 + 10 * n + i))                 # margin line number
            heading = t[0].isdigit() and " " in t and not t.startswith("8.5") or t.startswith(("Annex", "A.1 "))
            c.setFont("Helvetica-Bold" if heading else "Helvetica", 12 if heading else 10)
            c.drawString(60, y, t)
            y -= 24
        c.showPage()
    c.save()

    src = load_source(str(pdf))
    texts = " ".join(b.text for b in src.blocks)
    assert "ISO/IEC TR 9999" not in texts                             # header removed
    assert " 121 " not in f" {texts} "                                 # line numbers removed
    req = next(b for b in src.blocks if "representative of the ODD" in b.text)
    assert req.page == 3 and req.section == "8 Machine learning > 8.5.1.2"
    assert req.text.startswith("8.5.1.2 REQUIRED")                    # clause sentence kept as content
    row = next(b for b in src.blocks if "Cross reference row" in b.text)
    assert row.section.endswith("A.1 Perception example")             # C.2.11 inside Annex A is a cross-reference
    assert not any(b.page == 1 and b.section for b in src.blocks)     # contents page gives no headings
