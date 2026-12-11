"""Post-generation grounding check: the anti-hallucination guard.

The LLM's citations are not trusted blindly. Each sentence is checked against
the text of the excerpts it cites:

  * it must cite at least one excerpt that was actually provided;
  * every number in the sentence must appear in a cited excerpt;
  * enough of its content words must appear in the cited excerpts.

A sentence that fails against its own citations but passes against another
retrieved excerpt is re-attributed to that excerpt. Anything that still fails
is removed from the answer (and reported), never shown as fact.
Optionally (llm_verify) a second LLM pass asks a yes/no entailment question.
"""
from __future__ import annotations

import re

from .models import Claim, RetrievedChunk, doc_title, name_tokens
from .ollama_client import OllamaClient
from .store import tokenize

_GAP = re.compile(r"\b(excerpts?|documents?|sources?|provided (text|material))\b.*\b(do(es)? not|don't|doesn't|no information|not (mention|specif|cover|state|include))", re.I)
# "The documents do not cover X, but they do say Y": the second half is a claim, so verify it.
_CONTRAST = re.compile(r"\b(but|however|although|though|while|whereas|yet|instead)\b", re.I)
_NUM = re.compile(r"(?<![A-Za-z])\d+(?:[.,]\d+)*")
# Words a cross-document answer uses that never appear in the excerpts themselves.
_GENERIC = {"standard", "document", "both", "each", "either", "neither", "across", "overall",
            "similarly", "whereas", "while", "however", "additionally", "likewise", "respectively",
            "approach", "emphasi", "emphasise", "emphasize", "highlight", "address", "addresse",
            "discusse", "discuss", "describe", "state", "stated", "note", "notes", "mention",
            "mentioned", "focuse", "focus", "cover", "covers", "provide", "provides", "guidance"}


def _numbers(text: str) -> set[str]:
    return {n.replace(",", "") for n in _NUM.findall(text)}


def support(claim_text: str, evidence: str) -> tuple[float, str]:
    """Return (score 0..1, reason). Score is the share of the claim's content
    words found in the evidence; 0 if a number in the claim is missing."""
    missing = _numbers(claim_text) - _numbers(evidence)
    if missing:
        return 0.0, f"number(s) {', '.join(sorted(missing))} not found in cited source"
    ctoks = {t for t in tokenize(claim_text) if t not in _GENERIC}
    if not ctoks:
        return 1.0, ""
    etoks = set(tokenize(evidence))
    # allow simple morphological variants (require / requirement / required)
    hit = sum(1 for t in ctoks if t in etoks or any(e.startswith(t[:6]) for e in etoks if len(t) >= 6))
    score = hit / len(ctoks)
    return score, "" if score else "no overlap with cited source"


ENTAIL_SCHEMA = {"type": "object", "properties": {"supported": {"type": "boolean"}}, "required": ["supported"]}


def _llm_entails(client: OllamaClient, claim: str, evidence: str) -> bool:
    msg = (f"Evidence:\n{evidence}\n\nStatement: {claim}\n\n"
           "Is the statement fully supported by the evidence alone? Reply as JSON {\"supported\": true|false}.")
    try:
        return bool(client.chat_json([{"role": "user", "content": msg}], ENTAIL_SCHEMA, num_predict=20)["supported"])
    except Exception:
        return True  # a verifier failure should not silently drop answers; lexical check still applied


def _evidence(h: RetrievedChunk) -> str:
    """Text a claim may draw on: the excerpt plus its document name and section,
    so "ISO PAS 8800 requires ..." or "Clause 8.5.2 states ..." can be verified.
    (The page number is left out so it cannot vouch for a number in the claim.)"""
    loc = h.chunk.location
    return f"{doc_title(loc.source_name)} {loc.section}\n{h.chunk.text}"


def _subject_docs(text: str, hits: list[RetrievedChunk]) -> set[str]:
    """Documents a sentence is *about*: named in its opening words ("UL 4600 requires ...").
    A name later in the sentence ("... as discussed in ISO/PAS 8800") is only a reference."""
    head = text[:45].upper().replace(" ", "")
    out: set[str] = set()
    for h in hits:
        loc = h.chunk.location
        if any(tok in head for tok in name_tokens(loc.source_name)):
            out.add(loc.source_id)
    return out


def _same(a: str, b: str) -> bool:
    ta, tb = set(tokenize(a)), set(tokenize(b))
    return bool(ta and tb) and len(ta & tb) / len(ta | tb) >= 0.8


def verify(claims: list[Claim], hits: list[RetrievedChunk], min_support: float,
           client: OllamaClient | None = None, llm_verify: bool = False) -> tuple[list[Claim], list[Claim]]:
    by_tag = {h.tag: h for h in hits}
    kept: list[Claim] = []
    dropped: list[Claim] = []
    for c in claims:
        if _GAP.search(c.text) and len(c.text) < 180 and not _CONTRAST.search(c.text):
            # "The documents do not specify X" is a statement about absence,
            # not a fact to verify; keep it, but without a citation.
            c.citations, c.supported, c.note = [], True, "coverage note"
            kept.append(c)
            continue
        valid = [t for t in c.citations if t in by_tag]
        evidence = "\n".join(_evidence(by_tag[t]) for t in valid)
        score, reason = support(c.text, evidence) if valid else (0.0, "no valid citation")

        if score < min_support:
            # find the excerpt (or, for a comparison, the pair of excerpts) that really supports it
            singles = sorted(((support(c.text, _evidence(h))[0], h.tag) for h in hits), reverse=True)
            options = [([t], s) for s, t in singles[:1]]
            top = [t for _, t in singles[:3]]
            for i in range(len(top)):
                for j in range(i + 1, len(top)):
                    pair = [top[i], top[j]]
                    options.append((pair, support(c.text, "\n".join(_evidence(by_tag[t]) for t in pair))[0]))
            if options:
                tags, best = max(options, key=lambda o: (o[1], -len(o[0])))
                if best >= min_support:
                    valid, score = tags, best
                    evidence = "\n".join(_evidence(by_tag[t]) for t in tags)
                    c.note = "citation corrected"

        # Attribution: "UL 4600 requires X" must be supported by UL 4600's own excerpts.
        subject = _subject_docs(c.text, hits) if score >= min_support and valid else set()
        if subject:
            own = [t for t in valid if by_tag[t].chunk.location.source_id in subject]
            own_score = support(c.text, "\n".join(_evidence(by_tag[t]) for t in own))[0] if own else 0.0
            if own_score < min_support:  # look in the named document's other excerpts
                cands = [h.tag for h in hits if h.chunk.location.source_id in subject]
                if cands:
                    alt = "\n".join(_evidence(by_tag[t]) for t in cands)
                    if support(c.text, alt)[0] >= min_support:
                        own = [t for t in cands if support(c.text, _evidence(by_tag[t]))[0] > 0] or cands
                        own_score = support(c.text, "\n".join(_evidence(by_tag[t]) for t in own))[0]
            if own_score >= min_support:
                if set(own) != set(valid):
                    c.note = c.note or "citations limited to the document named"
                valid, score = own, own_score
            else:
                score, reason = 0.0, "not supported by the document it names"
                c.note = ""

        c.citations, c.support_score = valid, round(score, 2)
        if score >= min_support and valid:
            dup = next((k for k in kept if _same(k.text, c.text)), None)
            if dup is not None:  # same point made twice: keep one, with both sets of citations
                dup.citations = list(dict.fromkeys(dup.citations + valid))
                continue
            if llm_verify and client is not None and not _llm_entails(client, c.text, evidence):
                c.note = "rejected by LLM verification"
                dropped.append(c)
                continue
            c.supported = True
            kept.append(c)
        else:
            c.note = c.note or reason or f"weak support ({score:.0%})"
            dropped.append(c)
    return kept, dropped
