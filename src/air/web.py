"""Minimal local web UI using only the standard library."""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .agent import Agent
from .render import to_dict

_STATIC = Path(__file__).parent / "static"


def serve(agent: Agent, host: str = "127.0.0.1", port: int = 8765) -> None:
    lock = threading.Lock()  # one question at a time: CPU inference is the bottleneck

    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code: int, obj) -> None:
            self._send(code, json.dumps(obj).encode(), "application/json")

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self._send(200, (_STATIC / "index.html").read_bytes(), "text/html; charset=utf-8")
            elif self.path == "/api/sources":
                self._json(200, agent.sources())
            else:
                self._send(404, b"not found", "text/plain")

        def do_POST(self):
            if self.path != "/api/ask":
                return self._send(404, b"not found", "text/plain")
            try:
                n = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(n) or b"{}")
                q = body.get("question", "").strip()
                broad = body.get("broad")  # true / false / null (auto); older clients
                mode = body.get("mode") if body.get("mode") in ("broad", "overview", "focused") else None
                if not q:
                    return self._json(400, {"error": "empty question"})
                with lock:
                    ans = agent.ask(q, broad=broad if isinstance(broad, bool) else None, mode=mode)
                self._json(200, to_dict(ans))
            except Exception as e:
                self._json(500, {"error": str(e)})

        def log_message(self, fmt, *args):
            pass

    httpd = ThreadingHTTPServer((host, port), Handler)
    shown = "localhost" if host in ("127.0.0.1", "0.0.0.0") else host
    print(f"AI Information Retriever UI on http://{shown}:{port}  (Ctrl+C to stop)")
    if host == "0.0.0.0":
        print("Reachable from other devices on your network at http://<this-PC's-IP>:%d" % port)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
