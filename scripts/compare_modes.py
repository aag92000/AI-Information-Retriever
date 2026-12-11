"""Compare focused vs broad (cross-document) answers on the same questions.

Usage (from the repository folder, with the venv active and Ollama running):

    python scripts/compare_modes.py                      # built-in cross-standard questions
    python scripts/compare_modes.py questions.txt        # one question per line
    python scripts/compare_modes.py --strict             # add the LLM check of every sentence
    python scripts/compare_modes.py --model qwen2.5:3b   # try another Ollama model

Writes a Markdown report to data/compare-<date-time>.md and prints a summary:
documents cited, sentences kept / removed, and time per answer for each mode.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from air.agent import Agent  # noqa: E402
from air.config import Config  # noqa: E402
from air.render import to_dict  # noqa: E402

DEFAULT_QUESTIONS = [
    "How do the standards address data quality for machine learning?",
    "What do the documents say about monitoring AI systems after deployment?",
    "Compare how the standards treat the safety case or assurance argument for ML components.",
    "What verification and validation methods are recommended across the standards?",
    "How is the operational design domain used in the different standards?",
]


def main() -> int:
    ap = argparse.ArgumentParser(description="Compare focused vs broad answers.")
    ap.add_argument("questions", nargs="?", help="text file, one question per line")
    ap.add_argument("--strict", action="store_true", help="extra LLM check of every sentence")
    ap.add_argument("--model", help="chat model to use, e.g. qwen2.5:3b")
    args = ap.parse_args()
    questions = DEFAULT_QUESTIONS
    if args.questions:
        questions = [q.strip() for q in Path(args.questions).read_text(encoding="utf-8").splitlines() if q.strip()]

    cfg = Config.load()
    cfg.llm_verify = cfg.llm_verify or args.strict
    if args.model:
        cfg.chat_model = args.model
    agent = Agent(cfg)
    out = [f"# Focused vs broad comparison ({time.strftime('%Y-%m-%d %H:%M')})",
           f"Model: {agent.client.chat_model}; strict check: {cfg.llm_verify}; "
           f"documents indexed: {len(agent.sources())}", ""]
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
