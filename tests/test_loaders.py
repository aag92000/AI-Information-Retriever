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
