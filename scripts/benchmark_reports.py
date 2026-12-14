"""Benchmark summary across comparison reports (data/compare-*.md).

Reads every report written by scripts/compare_modes.py and writes one side-by-side
summary per model and mode: time per answer, documents cited, "not found" answers,
statements removed by verification, and relevant documents the answer left out.

    python scripts/benchmark_reports.py                 # all reports in data/
    python scripts/benchmark_reports.py data/compare-2026121*.md

Standard library only; does not need Ollama.
"""
from __future__ import annotations

import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from statistics import mean

NOT_FOUND = "I could not find this in your documents"


@dataclass
class Result:
    question: str
    mode: str
    seconds: float
    docs_cited: int
    sources: int = 0
    not_found: bool = False
    removed: int = 0
    unused_docs: int = 0
    answer: str = ""


@dataclass
class Report:
    path: Path
    model: str
    strict: str
    started: str
    results: list[Result] = field(default_factory=list)

    @property
    def label(self) -> str:
        return f"{self.model}{' (strict)' if self.strict == 'True' else ''}"


def parse(path: Path) -> Report:
    text = path.read_text(encoding="utf-8")
    head = re.search(r"^# .*\((.*?)\)", text, re.M)
    model = re.search(r"Model: ([^;\n]+)", text)
    strict = re.search(r"strict check: (\w+)", text)
    rep = Report(path, model.group(1).strip() if model else "?", strict.group(1) if strict else "n/a",
                 head.group(1) if head else "")
    for qblock in re.split(r"^## ", text, flags=re.M)[1:]:
        question = qblock.splitlines()[0].strip()
        for mblock in re.split(r"^### ", qblock, flags=re.M)[1:]:
            m = re.match(r"(\w+) \((\d+)s, (\d+) document", mblock)
            if not m:
                continue
            lines = mblock.splitlines()[1:]
            rep.results.append(Result(
                question, m.group(1), float(m.group(2)), int(m.group(3)),
                sources=sum(1 for l in lines if re.match(r"- \[\d+\] ", l)),
                not_found=NOT_FOUND in mblock,
                removed=sum(1 for l in lines if l.startswith("- removed:")),
                unused_docs=sum(1 for l in lines if l.startswith("- relevant but not used:")),
                answer=" ".join(l for l in lines if l and not l.startswith("- ")).strip(),
            ))
    return rep


def summarise(reports: list[Report]) -> str:
    out = [f"# Benchmark summary ({time.strftime('%Y-%m-%d %H:%M')})", "",
           "One row per report and mode, averaged over its questions. Docs cited is the total across",
           "questions; higher is better for cross-document questions. 'Left out' counts relevant",
           "documents that were given to the model but not used (broad mode only).", ""]
    out += ["| Report | Model | Mode | Avg time (s) | Max time (s) | Docs cited | Not found | Removed | Left out |",
            "|---|---|---|---|---|---|---|---|---|"]
    for r in reports:
        for mode in ("focused", "broad"):
            rs = [x for x in r.results if x.mode == mode]
            if not rs:
                continue
            out.append(f"| {r.path.stem.replace('compare-', '')} | {r.label} | {mode} | {mean(x.seconds for x in rs):.0f} | "
                       f"{max(x.seconds for x in rs):.0f} | {sum(x.docs_cited for x in rs)} | "
                       f"{sum(x.not_found for x in rs)} | {sum(x.removed for x in rs)} | "
                       f"{sum(x.unused_docs for x in rs) if mode == 'broad' else '-'} |")

    questions = list(dict.fromkeys(x.question for r in reports for x in r.results))
    for mode in ("broad", "focused"):
        out += ["", f"## Documents cited per question ({mode})", "",
                "| Question | " + " | ".join(r.label + " " + r.path.stem[-4:] for r in reports) + " |",
                "|---|" + "---|" * len(reports)]
        for q in questions:
            cells = []
            for r in reports:
                x = next((x for x in r.results if x.question == q and x.mode == mode), None)
                cells.append("-" if x is None else ("not found" if x.not_found else f"{x.docs_cited} ({x.seconds:.0f}s)"))
            out.append(f"| {q[:60]} | " + " | ".join(cells) + " |")
    return "\n".join(out)


def main() -> int:
    args = sys.argv[1:]
    data = Path(__file__).resolve().parents[1] / "data"
    paths = [Path(a) for a in args] if args else sorted(data.glob("compare-*.md"))
    if not paths:
        print("No compare-*.md reports found. Run scripts/compare_modes.py first.")
        return 1
    reports = [parse(p) for p in paths]
    text = summarise(reports)
    target = (paths[0].parent if args else data) / f"benchmark-{time.strftime('%Y%m%d-%H%M')}.md"
    target.write_text(text, encoding="utf-8")
    print(text)
    print(f"\nSaved: {target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
