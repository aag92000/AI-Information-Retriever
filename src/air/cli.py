"""Command-line interface.

    air doctor                       check Ollama and models
    air ingest <files|folders|urls>  add material to the index
    air sources                      list what is indexed
    air remove <name|id|uri>         drop a source
    air rename <name|id> "UL 4600"   set the name shown in citations
    air ask "question"               one-shot question
    air chat                         interactive Q&A session
    air serve [--host 0.0.0.0]       local web UI (http://localhost:8765)
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime

from .agent import Agent
from .config import Config
from .ollama_client import OllamaError
from .render import to_dict, to_text


def _agent(args) -> Agent:
    cfg = Config.load(args.config)
    if args.model:
        cfg.chat_model = args.model
    if getattr(args, "strict", False):
        cfg.llm_verify = True
    return Agent(cfg)


def cmd_doctor(args) -> int:
    cfg = Config.load(args.config)
    agent = Agent(cfg)
    print(f"Ollama URL : {cfg.ollama_url}")
    try:
        models = agent.client.installed_models()
    except OllamaError as e:
        print(f"FAIL       : {e}")
        return 1
    ok = True
    for role, m in (("chat", cfg.chat_model), ("embed", cfg.embed_model)):
        present = m in models or f"{m}:latest" in models
        print(f"{role:<11}: {m:<22} {'OK' if present else 'MISSING -> ollama pull ' + m}")
        ok &= present
    print(f"Index      : {cfg.index_path}  ({agent.store.count()} chunks, {len(agent.sources())} sources)")
    return 0 if ok else 1


def cmd_ingest(args) -> int:
    agent = _agent(args)
    print(f"Ingesting with embedding model {agent.client.embed_model} ...")
    rep = agent.ingest(args.targets, force=args.force)
    print(f"Done: {rep['added']} added, {rep['skipped']} unchanged, {rep['failed']} failed, {rep['chunks']} chunks.")
    return 0 if rep["failed"] == 0 else 2


def cmd_sources(args) -> int:
    rows = _agent(args).sources()
    if not rows:
        print("No sources indexed yet. Use: air ingest <files or folders>")
        return 0
    for r in rows:
        when = datetime.fromtimestamp(r["indexed_at"]).strftime("%Y-%m-%d %H:%M")
        shown = r["display"] if r["display"] == r["name"] else f"{r['display']:<18} ({r['name']})"
        print(f"{r['source_id']}  {r['source_type']:<5} {r['n_chunks']:>5} chunks  {when}  {shown}")
    return 0


def cmd_rename(args) -> int:
    n = _agent(args).rename(args.key, args.display_name)
    print(f"Renamed {n} source(s)." if n else "No matching source. Use `air sources` to see ids and names.")
    return 0 if n else 1


def cmd_remove(args) -> int:
    n = _agent(args).remove(args.key)
    print(f"Removed {n} source(s).")
    return 0 if n else 1


def _mode_flag(args):
    for m in ("overview", "broad", "focused"):
        if getattr(args, m, False):
            return m
    return None


MODES = [None, "broad", "overview", "focused"]
MODE_TEXT = {None: "auto (chosen from the question)", "broad": "cross-document (every question)",
             "overview": "themes overview (every question)", "focused": "best match only"}


def cmd_ask(args) -> int:
    ans = _agent(args).ask(args.question, mode=_mode_flag(args))
    print(json.dumps(to_dict(ans), indent=2) if args.json else to_text(ans, args.show_removed))
    return 0


def cmd_chat(args) -> int:
    agent = _agent(args)
    n = agent.store.count()
    print(f"AI Information Retriever  |  model {agent.client.chat_model}  |  {n} chunks indexed")
    print("Ask a question. Commands: /sources, /removed (toggle), "
          "/mode (cycle auto -> cross-document -> themes overview -> best match), /quit\n")
    show_removed = False
    mode = _mode_flag(args)
    while True:
        try:
            q = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not q:
            continue
        if q in {"/quit", "/exit", "/q"}:
            return 0
        if q == "/sources":
            cmd_sources(args)
            continue
        if q in ("/mode", "/broad"):
            mode = MODES[(MODES.index(mode) + 1) % len(MODES)]
            print("Mode: " + MODE_TEXT[mode])
            continue
        if q == "/removed":
            show_removed = not show_removed
            print(f"Show removed statements: {show_removed}")
            continue
        try:
            print("...thinking (CPU models can take a little while)")
            print(to_text(agent.ask(q, mode=mode), show_removed) + "\n")
        except (OllamaError, RuntimeError) as e:
            print(f"Error: {e}\n")


def cmd_serve(args) -> int:
    from .web import serve
    serve(_agent(args), args.host, args.port)
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="air", description="Grounded Q&A over your documents with local Ollama.")
    p.add_argument("--config", help="path to air.toml (default ./air.toml)")
    p.add_argument("--model", help="override chat model, e.g. qwen2.5:3b")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("doctor").set_defaults(fn=cmd_doctor)
    s = sub.add_parser("ingest")
    s.add_argument("targets", nargs="+", help="files, folders or URLs")
    s.add_argument("--force", action="store_true", help="re-index even if unchanged")
    s.set_defaults(fn=cmd_ingest)
    sub.add_parser("sources").set_defaults(fn=cmd_sources)
    s = sub.add_parser("rename", help='set the name shown in citations, e.g. air rename <id> "UL 4600"')
    s.add_argument("key", help="source id, file name or path")
    s.add_argument("display_name", nargs="?", default="", help="new name (omit to go back to the automatic one)")
    s.set_defaults(fn=cmd_rename)
    s = sub.add_parser("remove")
    s.add_argument("key")
    s.set_defaults(fn=cmd_remove)
    s = sub.add_parser("ask")
    s.add_argument("question")
    s.add_argument("--json", action="store_true")
    s.add_argument("--show-removed", action="store_true")
    s.add_argument("--strict", action="store_true", help="extra LLM verification pass (slower)")
    g = s.add_mutually_exclusive_group()
    g.add_argument("--broad", action="store_true", help="force cross-document mode")
    g.add_argument("--overview", action="store_true", help="force themes overview (from document outlines)")
    g.add_argument("--focused", action="store_true", help="force single best-match mode")
    s.set_defaults(fn=cmd_ask)
    s = sub.add_parser("chat")
    s.add_argument("--strict", action="store_true")
    g = s.add_mutually_exclusive_group()
    g.add_argument("--broad", action="store_true", help="start in cross-document mode")
    g.add_argument("--overview", action="store_true", help="start in themes overview mode")
    g.add_argument("--focused", action="store_true", help="start in best-match mode")
    s.set_defaults(fn=cmd_chat)
    s = sub.add_parser("serve")
    s.add_argument("--host", default="127.0.0.1", help="0.0.0.0 to allow other devices on your Wi-Fi")
    s.add_argument("--port", type=int, default=8765)
    s.add_argument("--strict", action="store_true")
    s.set_defaults(fn=cmd_serve)

    args = p.parse_args(argv)
    try:
        return args.fn(args)
    except OllamaError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
