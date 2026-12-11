"""Cross-document ("broad") questions: routing, per-document retrieval, grouped prompt."""
import re
import shutil

from air.render import to_dict


def _write(path, sections):
    path.write_text("\n\n".join(f"# {h}\n\n{body}" for h, body in sections), encoding="utf-8")


def _corpus(tmp_path):
    d = tmp_path / "corpus"
    d.mkdir()
    # ALPHA dominates the topic with many passages; BETA has one; GAMMA is unrelated.
    _write(d / "ALPHA 1111 guide.md", [(f"Monitoring {i}",
           f"Runtime monitoring of the model output is required in operation case {i}. "
           f"Monitoring detects drift of the model.") for i in range(8)])
    _write(d / "BETA 2222 standard.md", [("Field monitoring",
           "Field monitoring of the model shall record drift and trigger a safety review."),
           ("Scope", "This standard applies to delivery robots.")])
    _write(d / "GAMMA 3333 recipes.md", [("Bread", "Knead the dough for ten minutes and bake it.")])
    return d


def test_routing(tmp_path, make_agent):
    agent = make_agent()
    agent.ingest([str(_corpus(tmp_path))], log=lambda *_: None)
    ids = {s["name"]: s["source_id"] for s in agent.sources()}
    assert agent.named_sources("What does BETA 2222 say about drift?") == {ids["BETA 2222 standard.md"]}
    assert agent.named_sources("Is it in ALPHA?") == {ids["ALPHA 1111 guide.md"]}
    assert agent.is_broad("How do the standards treat monitoring?", set())
    assert agent.is_broad("Compare 1111 and 2222", agent.named_sources("Compare 1111 and 2222"))
    assert not agent.is_broad("What is required for runtime monitoring?", set())
    assert not agent.is_broad("What does BETA 2222 say?", agent.named_sources("What does BETA 2222 say?"))


def test_broad_covers_each_document_and_verifies_named_claims(tmp_path, make_agent, fake):
    agent = make_agent(top_k=2)
    agent.ingest([str(_corpus(tmp_path))], log=lambda *_: None)

    q = "How do the documents handle monitoring of model drift?"
    focused = agent.retriever.retrieve(q)
    assert {h.chunk.location.source_name for h in focused} == {"ALPHA 1111 guide.md"}   # the problem

    def respond(question, ex):
        alpha = next(t for t, x in ex.items() if "Runtime monitoring" in x)
        beta = next(t for t, x in ex.items() if "Field monitoring" in x)
        return {"answerable": True, "sentences": [
            {"text": "ALPHA 1111 requires runtime monitoring of the model output in operation.", "sources": [alpha]},
            {"text": "BETA 2222 requires field monitoring to record drift and trigger a safety review.", "sources": [beta]},
            {"text": "Both documents require monitoring of model drift.", "sources": [alpha, beta]},
        ]}
    fake.responder = respond
    d = to_dict(agent.ask(q))

    assert d["mode"] == "broad"
    assert {s["source"] for s in d["sources"]} == {"ALPHA 1111 guide.md", "BETA 2222 standard.md"}
    assert len(d["sentences"]) == 3 and not d["removed"]          # names with numbers now verify
    assert d["not_covered"] == ["GAMMA 3333 recipes"]
    system, user = fake.last_messages[0]["content"], fake.last_messages[1]["content"]
    assert "Cover every document" in system
    assert user.count("=== Document:") == 2


def test_named_single_document_is_searched_alone(tmp_path, make_agent, fake):
    agent = make_agent()
    agent.ingest([str(_corpus(tmp_path))], log=lambda *_: None)
    fake.responder = lambda q, ex: {"answerable": True, "sentences": [
        {"text": "Field monitoring of the model shall record drift.", "sources": [next(iter(ex))]}]}
    ans = agent.ask("What does BETA 2222 require for monitoring?")
    assert ans.mode == "focused"
    assert {s.chunk.location.source_name for s in ans.sources} == {"BETA 2222 standard.md"}


def test_forced_modes(tmp_path, make_agent, fake):
    agent = make_agent()
    agent.ingest([str(_corpus(tmp_path))], log=lambda *_: None)
    fake.responder = lambda q, ex: {"answerable": False, "sentences": []}
    assert agent.ask("What is required for runtime monitoring?", broad=True).mode == "broad"
    assert agent.ask("How do the standards treat monitoring?", broad=False).mode == "focused"
