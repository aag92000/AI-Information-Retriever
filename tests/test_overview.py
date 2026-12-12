"""Themes overview, forgiving document names, never-empty answers."""
import re

from air.render import to_dict, to_text


def _write(path, sections):
    path.write_text("\n\n".join(f"# {h}\n\n{body}" for h, body in sections), encoding="utf-8")


def _standards(tmp_path):
    d = tmp_path / "std"
    d.mkdir()
    _write(d / "STD 4600 autonomy.md", [
        ("8.5.3 Data", "Machine learning training data shall be of acceptable quality and integrity."),
        ("8.5.5 Field changes", "Post-deployment changes to machine learning behaviour shall be monitored in the field."),
    ])
    _write(d / "STD 8800 vehicles.md", [
        ("11 Data-related considerations", "The dataset life cycle covers data quality, labelling and dataset maintenance."),
        ("14 Measures during operation", "Field monitoring of the AI system during operation detects degradation."),
        ("15 Tool confidence", "Confidence in AI development frameworks and tools is required."),
    ])
    _write(d / "STD 22440 generic.md", [
        ("Requirements on Data Quality", "Relevant data properties shall be measured with data quality metrics."),
        ("AI-SRS testing", "Testing of the AI-SRS uses statistical methods."),
    ])
    return d


def _tag(prompt, doc, word):
    """Outline tag of the entry of `doc` whose line contains `word`."""
    block = prompt.split(f"=== Document: {doc} ===")[1].split("===")[0]
    return next(re.match(r"\[(O\d+)\]", l).group(1) for l in block.splitlines() if word in l and l.startswith("[O"))


def test_typo_in_document_number_is_resolved(tmp_path, make_agent):
    agent = make_agent()
    agent.ingest([str(_standards(tmp_path))], log=lambda *_: None)
    ids, notes = agent.resolve_names("common themes across STD4600, STD 22400 and 8800")
    shown = {s["source_id"]: s["display"] for s in agent.sources()}
    assert sorted(shown[i] for i in ids) == ["STD 22440 generic.md", "STD 4600 autonomy.md", "STD 8800 vehicles.md"]
    assert notes and "22400" in notes[0] and "STD 22440 generic.md" in notes[0]
    _, notes = agent.resolve_names("How does ISO 26262 relate to STD 8800?")
    assert notes == ['"ISO 26262" is not among your indexed documents, so it was not searched.']
    assert agent.resolve_names("Do 1000 tests suffice under STD 4600?")[1] == []


def test_overview_themes_with_checked_citations(tmp_path, make_agent, fake):
    agent = make_agent()
    agent.ingest([str(_standards(tmp_path))], log=lambda *_: None)

    def respond(question, ex):
        p = fake.last_messages[-1]["content"]
        return {"themes": [
            {"theme": "Data quality", "entries": [_tag(p, "STD 4600 autonomy", "8.5.3"),
                                                  _tag(p, "STD 8800 vehicles", "Data-related"),
                                                  _tag(p, "STD 22440 generic", "Data Quality")]},
            {"theme": "Field monitoring", "entries": [_tag(p, "STD 4600 autonomy", "8.5.5"),
                                                      _tag(p, "STD 8800 vehicles", "Measures during operation"),
                                                      _tag(p, "STD 22440 generic", "AI-SRS testing")]},  # wrong cite
            {"theme": "Vague safety theme", "entries": ["O1", "O2"]},           # no distinctive word
        ]}
    fake.responder = respond
    ans = agent.ask("What are the common themes across the standards?")
    d = to_dict(ans)
    assert d["mode"] == "overview" and d["found"]
    assert [g["document"] for g in d["groups"]] == ["Data quality", "Field monitoring"]
    monitoring = [s["text"] for s in d["groups"][1]["sentences"]]
    assert not any("22440" in t for t in monitoring)          # unsupported citation dropped
    assert all(s["refs"] for g in d["groups"] for s in g["sentences"])   # every line has a passage
    assert "Common themes" in to_text(ans)


def test_overview_falls_back_to_cross_document(tmp_path, make_agent, fake):
    agent = make_agent()
    agent.ingest([str(_standards(tmp_path))], log=lambda *_: None)
    calls = []

    def respond(question, ex):
        calls.append(1)
        if len(calls) == 1:
            return {"themes": []}
        tag = next(t for t, x in ex.items() if "data quality" in x.lower())
        return {"answerable": True, "sentences": [
            {"text": "STD 8800 vehicles: the dataset life cycle covers data quality, labelling and dataset maintenance.",
             "sources": [tag]}]}
    fake.responder = respond
    d = to_dict(agent.ask("What are the common themes in data quality across the standards?"))
    assert d["mode"] == "broad" and any("cross-document mode instead" in n for n in d["notes"])


def test_never_empty_when_evidence_exists(tmp_path, make_agent, fake):
    agent = make_agent()
    agent.ingest([str(_standards(tmp_path))], log=lambda *_: None)
    fake.responder = lambda q, ex: {"answerable": False, "sentences": []}
    ans = agent.ask("How do the standards treat field monitoring of machine learning?", mode="broad")
    d = to_dict(ans)
    assert not d["found"] and d["fallback"] and len(d["also_relevant"]) >= 2
    assert fake.calls == 2                                    # one retry with the simpler prompt
    assert "most relevant passage" in to_text(ans)
