"""Compare focused vs broad (cross-document) answers on the same questions.

Usage (from the repository folder, with the venv active and Ollama running):

    python scripts/compare_modes.py                      # built-in cross-standard questions
    python scripts/compare_modes.py questions.txt        # one question per line

Writes a Markdown report to data/compare-<date-time>.md and prints a summary:
documents cited, sentences kept / removed, and time per answer for each mode.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from air.agent import Agent  # noqa: E402
from air.render import to_dict  # noqa: E402

DEFAULT_QUESTIONS = [
    "How do the standards address data quality for machine learning?",
    "What do the documents say about monitoring AI systems after deployment?",
    "Compare how the standards treat the safety case or assurance argument for ML components.",
    "What verification and validation methods are recommended across the standards?",
    "How is the operational design domain used in the different standards?",
]


def main() -> int:
    questions = DEFAULT_QUESTIONS
    if len(sys.argv) > 1:
        questions = [q.strip() for q in Path(sys.argv[1]).read_text(encoding="utf-8").splitlines() if q.strip()]

    agent = Agent()
    out = [f"# Focused vs broad comparison ({time.strftime('%Y-%m-%d %H:%M')})",
           f"Model: {agent.client.chat_model}; documents indexed: {len(agent.sources())}", ""]
    print(f"{len(questions)} questions x 2 modes on {agent.client.chat_model}. This takes a while on CPU.\n")

    for q in questions:
        out.append(f"## {q}")
        for mode, flag in (("focused", False), ("broad", True)):
            t = time.time()
            d = to_dict(agent.ask(q, broad=flag))
            secs = time.time() - t
            docs = sorted({s["source"] for s in d["sources"]})
            line = (f"{mode:<8} {secs:6.0f}s  docs cited: {len(docs)}  "
                    f"kept: {len(d['sentences'])}  removed: {len(d['removed'])}  "
                    f"relevant-unused docs: {len(d['also_relevant'])}")
            print(f"{q[:60]:<60} | {line}")
            out += [f"### {mode} ({secs:.0f}s, {len(docs)} document(s) cited)", "", d["answer"], ""]
            for s in d["sources"]:
                out.append(f"- [{s['n']}] {s['label']}")
            if d["not_covered"]:
                out.append(f"- No relevant passages in: {'; '.join(d['not_covered'])}")
            for a in d["also_relevant"]:
                out.append(f"- relevant but not used: {a['label']}")
            for r in d["removed"]:
                out.append(f"- removed: {r['text']} ({r['reason']})")
            out.append("")

    path = Path(agent.cfg.data_dir) / f"compare-{time.strftime('%Y%m%d-%H%M')}.md"
    path.write_text("\n".join(out), encoding="utf-8")
    print(f"\nReport: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
