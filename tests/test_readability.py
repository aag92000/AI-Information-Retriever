"""Short document names, answer clean-up, grouped broad answers, verifier loophole."""
import sqlite3
from pathlib import Path

from air.generator import clean_sentence
from air.models import Chunk, Claim, Location, RetrievedChunk
from air.render import to_dict
from air.store import Store, short_name
from air.verifier import verify

from test_broad import _corpus


def test_short_names():
    assert short_name("ISO PAS 8800 DPAS ballot - SC42 JWG4 N137.pdf") == "ISO PAS 8800"
    assert short_name("ISO IEC TR 5469.pdf") == "ISO/IEC TR 5469"
    assert short_name("ISO-IEC JTC 1-SC 42-JWG 4_N809_2ndCD first draft - TS 22440-1 - amended.docx") == "TS 22440-1"
    assert short_name("UL4600 Machine learning and AI techniques.pdf") == "UL 4600"
    assert short_name("ISO 26262-6.pdf") == "ISO 26262-6"
    assert short_name("project_plan.docx") == "project_plan.docx"


def test_old_index_is_migrated_and_rename_works(tmp_path):
    db = tmp_path / "index.sqlite"
    con = sqlite3.connect(db)  # v0.1 schema: no display_name column
    con.executescript("""CREATE TABLE sources (source_id TEXT PRIMARY KEY, name TEXT, source_type TEXT, uri TEXT,
        fingerprint TEXT, n_chunks INTEGER, indexed_at REAL, embed_model TEXT);
        INSERT INTO sources VALUES ('a1','UL4600 extract.pdf','pdf','/x','f',0,0,'m');""")
    con.commit(); con.close()
    st = Store(db)
    assert st.sources()[0]["display"] == "UL 4600"
    assert st.rename("a1", "UL 4600 (8.5 ML clause)") == 1
    assert st.sources()[0]["display"] == "UL 4600 (8.5 ML clause)"
    st.rename("a1", "")
    assert st.sources()[0]["display"] == "UL 4600"


def test_clean_sentence():
    assert clean_sentence("Monitoring detects shifts (S2).") == "Monitoring detects shifts."
    assert clean_sentence("An assurance argument shall be provided ( ).") == "An assurance argument shall be provided."
    assert clean_sentence("Methods include abstract interpretation. [48][49]") == "Methods include abstract interpretation."
    assert clean_sentence("Guidance (NIST, [140]) applies [S1, S3].") == "Guidance (NIST) applies."


def _hit(tag, text, name="DOC 1234.pdf"):
    h = RetrievedChunk(Chunk("c" + tag, text, Location("s" + tag, name, "pdf", "/x", 1, "4.1"), 0), 1.0, 0.9)
    h.tag = tag
    return h


def test_gap_note_with_a_claim_attached_is_verified():
    hits = [_hit("S1", "Runtime monitoring shall detect distribution shift.")]
    plain = Claim("The documents do not specify a monitoring frequency.", [])
    sneaky = Claim("The documents do not give details, but they do require quarterly audits by regulators.", ["S1"])
    kept, dropped = verify([plain, sneaky], hits, 0.5)
    assert plain in kept and plain.note == "coverage note"
    assert sneaky in dropped


def test_broad_answer_grouped_and_unused_listed(tmp_path, make_agent, fake):
    agent = make_agent()
    agent.ingest([str(_corpus(tmp_path))], log=lambda *_: None)

    def respond(q, ex):  # the model ignores BETA although BETA's excerpt was provided
        alpha = next(t for t, x in ex.items() if "Runtime monitoring" in x)
        return {"answerable": True, "sentences": [
            {"text": "ALPHA 1111 requires runtime monitoring of the model output (S1).", "sources": [alpha]}]}
    fake.responder = respond
    d = to_dict(agent.ask("How do the documents handle monitoring of model drift?"))
    assert d["groups"] == [{"document": "ALPHA 1111 guide", "sentences": d["sentences"]}]
    assert "(S1)" not in d["answer"] and d["answer"].startswith("ALPHA 1111 guide: ")
    assert [a["label"].split(",")[0] for a in d["also_relevant"]] == ["BETA 2222 standard.md"]
