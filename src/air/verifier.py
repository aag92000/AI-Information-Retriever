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

from .models import Claim, RetrievedChunk
from .ollama_client import OllamaClient
from .store import tokenize

_GAP = re.compile(r"\b(excerpts?|documents?|sources?|provided (text|material))\b.*\b(do(es)? not|don't|doesn't|no information|not (mention|specif|cover|state|include))", re.I)
_NUM = re.compile(r"(?<![A-Za-z])\d+(?:[.,]\d+)*")


def _numbers(text: str) -> set[str]:
    return {n.replace(",", "") for n in _NUM.findall(text)}


def support(claim_text: str, evidence: str) -> tuple[float, str]:
    """Return (score 0..1, reason). Score is the share of the claim's content
    words found in the evidence; 0 if a number in the claim is missing."""
    missing = _numbers(claim_text) - _numbers(evidence)
    if missing:
        return 0.0, f"number(s) {', '.join(sorted(missing))} not found in cited source"
    ctoks = set(tokenize(claim_text))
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


def verify(claims: list[Claim], hits: list[RetrievedChunk], min_support: float,
           client: OllamaClient | None = None, llm_verify: bool = False) -> tuple[list[Claim], list[Claim]]:
    by_tag = {h.tag: h for h in hits}
    kept: list[Claim] = []
    dropped: list[Claim] = []
    for c in claims:
        if _GAP.search(c.text) and len(c.text) < 220:
            # "The documents do not specify X" is a statement about absence,
            # not a fact to verify; keep it, but without a citation.
            c.citations, c.supported, c.note = [], True, "coverage note"
            kept.append(c)
            continue
        valid = [t for t in c.citations if t in by_tag]
        evidence = "\n".join(by_tag[t].chunk.location.section + " " + by_tag[t].chunk.text for t in valid)
        score, reason = support(c.text, evidence) if valid else (0.0, "no valid citation")

        if score < min_support:
            # try to find the excerpt that really supports it
            best_tag, best = None, 0.0
            for h in hits:
                s, _ = support(c.text, h.chunk.location.section + " " + h.chunk.text)
                if s > best:
                    best_tag, best = h.tag, s
            if best_tag and best >= min_support:
                valid, score = [best_tag], best
                evidence = by_tag[best_tag].chunk.text
                c.note = "citation corrected"

        c.citations, c.support_score = valid, round(score, 2)
        if score >= min_support and valid:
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
