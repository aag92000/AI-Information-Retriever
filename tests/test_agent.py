from air.render import NOT_FOUND, to_dict, to_text
from air.verifier import support

from conftest import answer_from


def test_answer_has_page_and_section_citation(docs, make_agent, fake):
    agent = make_agent()
    rep = agent.ingest([str(docs["dir"])], log=lambda *_: None)
    assert rep["added"] == 4 and rep["failed"] == 0
    fake.responder = answer_from({"clamping force": "18 kN"})

    d = to_dict(agent.ask("What clamping force does the parking brake apply?"))
    assert d["found"]
    assert "18 kN" in d["answer"] and "[1]" in d["answer"]
    src = d["sources"][0]
    assert src["source"] == "brake_manual.pdf" and src["page"] == 2
    assert "2.1 Engagement" in src["section"]
    assert "18 kN" in src["quote"]


def test_slide_citation(docs, make_agent, fake):
    agent = make_agent()
    agent.ingest([str(docs["pptx"])], log=lambda *_: None)
    fake.responder = answer_from({"production": "March 2028"})
    d = to_dict(agent.ask("When is start of production?"))
    assert d["sources"][0]["label"] == "kickoff.pptx, slide 1, § Project timeline"


def test_hallucinated_number_is_removed(docs, make_agent, fake):
    agent = make_agent()
    agent.ingest([str(docs["pdf"])], log=lambda *_: None)

    def respond(q, ex):
        tag = next(t for t, x in ex.items() if "20000" in x)
        return {"answerable": True, "sentences": [
            {"text": "Brake pads must be inspected every 20000 km.", "sources": [tag]},
            {"text": "Brake pads must be replaced every 60000 km.", "sources": [tag]},  # invented
        ]}
    fake.responder = respond
    d = to_dict(agent.ask("How often must brake pads be inspected?"))
    assert "20000 km" in d["answer"]
    assert "60000" not in d["answer"]
    assert d["removed"] and "60000" in d["removed"][0]["reason"]


def test_wrong_citation_is_corrected(docs, make_agent, fake):
    agent = make_agent()
    agent.ingest([str(docs["pdf"])], log=lambda *_: None)

    def respond(q, ex):
        wrong = next(t for t, x in ex.items() if "20000" not in x)
        return {"answerable": True, "sentences": [
            {"text": "Brake pads must be inspected every 20000 km.", "sources": [wrong]}]}
    fake.responder = respond
    ans = agent.ask("How often must brake pads be inspected?")
    assert ans.found and ans.claims[0].note == "citation corrected"
    assert ans.sources[0].chunk.location.page == 3


def test_uncited_claim_is_not_shown(docs, make_agent, fake):
    agent = make_agent()
    agent.ingest([str(docs["pdf"])], log=lambda *_: None)
    fake.responder = lambda q, ex: {"answerable": True, "sentences": [
        {"text": "The brake was designed by a team in Munich in 2019.", "sources": []}]}
    d = to_dict(agent.ask("Who designed the parking brake?"))
    assert not d["found"] and d["answer"] == NOT_FOUND


def test_model_says_unanswerable(docs, make_agent, fake):
    agent = make_agent()
    agent.ingest([str(docs["pdf"])], log=lambda *_: None)
    fake.responder = lambda q, ex: {"answerable": False, "sentences": []}
    ans = agent.ask("What is the top speed of the vehicle?")
    assert not ans.found
    assert "could not find" in to_text(ans)


def test_evidence_gate_skips_llm(docs, make_agent, fake):
    agent = make_agent(min_dense_score=0.9)
    agent.ingest([str(docs["pdf"])], log=lambda *_: None)
    fake.responder = lambda q, ex: (_ for _ in ()).throw(AssertionError("LLM should not be called"))
    ans = agent.ask("Recipe for banana bread with walnuts")
    assert not ans.found and fake.calls == 0


def test_reingest_skips_unchanged(docs, make_agent):
    agent = make_agent()
    agent.ingest([str(docs["pdf"])], log=lambda *_: None)
    rep = agent.ingest([str(docs["pdf"])], log=lambda *_: None)
    assert rep["skipped"] == 1 and rep["added"] == 0


def test_support_scoring():
    ev = "The parking brake engages automatically when the ignition is switched off."
    assert support("The parking brake engages automatically when the ignition is off.", ev)[0] >= 0.8
    assert support("The parking brake uses 4 motors.", ev)[0] == 0.0
