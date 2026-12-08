"""A minimal local web UI: one page, one JSON endpoint, standard library only.

GET  /          the page (web.html), /app.js its script (web.js)
POST /api/ask   {"question": "...", "retrieve_only": false}
                -> {"route", "searched", "answer", "sources": [...]}

It binds to 127.0.0.1 by default and serves one request at a time: the
retriever and router are loaded once and reused, and Ollama runs one
generation at a time anyway."""
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from .answer import build_messages, gather, generate, how_found
from .config import Config
from .retrieve import Retriever

HERE = Path(__file__).parent
STATIC = {"/": ("web.html", "text/html; charset=utf-8"),
          "/app.js": ("web.js", "text/javascript; charset=utf-8")}
MAX_BODY = 4096          # bytes; a question is a sentence
MAX_QUESTION = 500       # characters
LOOPBACK = ("127.0.0.1", "::1", "localhost")


def ask(cfg: Config, question: str, retrieve_only: bool, retriever: Retriever, router) -> dict:
    route, hits = gather(cfg, question, cfg.top_k, retriever, router)
    sources = [{"n": n, "title": h["metadata"]["title"], "section": h["metadata"]["section"],
                "url": h["metadata"]["url"], "how": how_found(h), "text": h["text"]}
               for n, h in enumerate(hits, 1)]
    answer = None
    if hits and not retrieve_only:
        answer = generate(cfg, build_messages(question, hits))
    return {"route": route if cfg.router else None, "searched": retriever.rewrite(question),
            "answer": answer, "sources": sources}


def make_handler(cfg: Config):
    retriever = Retriever(cfg)
    router = None
    if cfg.router:
        from .router import Router
        router = Router(cfg)
    files = {path: ((HERE / name).read_bytes(), ctype) for path, (name, ctype) in STATIC.items()}

    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy",
                             "default-src 'none'; script-src 'self'; style-src 'unsafe-inline'; "
                             "connect-src 'self'; base-uri 'none'; form-action 'none'")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code: int, obj: dict) -> None:
            self._send(code, json.dumps(obj).encode("utf-8"), "application/json; charset=utf-8")

        def _host_ok(self) -> bool:
            """On a loopback bind, accept only requests addressed to this
            machine by name. A page on another site that rebinds its own
            hostname to 127.0.0.1 (DNS rebinding) sends its hostname here and
            is refused."""
            host, port = self.server.server_address[:2]
            if host not in LOOPBACK:
                return True
            allowed = {f"127.0.0.1:{port}", f"localhost:{port}", f"[::1]:{port}"}
            if self.headers.get("Host", "").lower() in allowed:
                return True
            self._json(403, {"error": "unexpected Host header"})
            return False

        def do_GET(self) -> None:
            if not self._host_ok():
                return
            if self.path in files:
                self._send(200, *files[self.path])
            else:
                self._json(404, {"error": "not found"})

        def do_POST(self) -> None:
            if not self._host_ok():
                return
            if self.path != "/api/ask":
                return self._json(404, {"error": "not found"})
            if self.headers.get("Content-Type", "").split(";")[0].strip() != "application/json":
                return self._json(415, {"error": "send application/json"})
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                length = -1
            if not 0 < length <= MAX_BODY:
                return self._json(413, {"error": "request too large or empty"})
            try:
                req = json.loads(self.rfile.read(length))
                question = str(req.get("question", "")).strip()
            except (ValueError, AttributeError):
                return self._json(400, {"error": "invalid JSON"})
            if not question or len(question) > MAX_QUESTION:
                return self._json(400, {"error": f"question must be 1-{MAX_QUESTION} characters"})
            try:
                self._json(200, ask(cfg, question, bool(req.get("retrieve_only")), retriever, router))
            except Exception as e:  # report, keep serving
                self.log_error("ask failed: %r", e)
                self._json(500, {"error": "the question failed; see the server log"})

    return Handler


def serve(cfg: Config, host: str = "127.0.0.1", port: int = 8000) -> None:
    if host not in LOOPBACK:
        print(f"Warning: binding {host} makes the UI reachable from other machines, "
              "with no authentication.")
    server = HTTPServer((host, port), make_handler(cfg))
    print(f"Serving on http://{host}:{port}  (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        from .answer import unload
        unload(cfg)
