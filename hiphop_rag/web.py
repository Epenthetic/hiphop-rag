"""A minimal local web UI: one page, one JSON endpoint, standard library only.

GET  /            the page (web.html), /app.js its script (web.js)
GET  /api/config  {"web": null | {"provider": label}}: whether the owner
                  turned on the optional web lookup (web_lookup.py)
POST /api/ask     {"question": "...", "retrieve_only": false,
                   "history": [{"question", "answer", "source_ids"}], "more": false,
                   "web": false}
                  -> {"question", "route", "searched", "answer", "withheld", "sources",
                      "source_ids", "web": null | {"provider", "kept", "discarded", "error"}}

The server keeps no conversation state: the page sends the earlier turns
with each request.

It binds to 127.0.0.1 by default and serves one request at a time: the
retriever and router are loaded once and reused, and Ollama runs one
generation at a time anyway."""
import errno
import json
import os
import socket
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from . import models, web_lookup
from .answer import gather, how_found, respond, search_text, source_ids
from .config import Config
from .retrieve import Retriever

HERE = Path(__file__).parent
STATIC = {"/": ("web.html", "text/html; charset=utf-8"),
          "/app.js": ("web.js", "text/javascript; charset=utf-8")}
MAX_QUESTION = 500       # characters
MAX_ANSWER = 6000        # characters per earlier answer sent back as history
MAX_TURNS = 6            # earlier turns accepted (only the last few are used)
MAX_IDS = 60             # source ids per turn
MAX_BODY = 64 * 1024     # bytes: a question plus a short conversation
LOOPBACK = ("127.0.0.1", "::1", "localhost")


def ask(cfg: Config, question: str, retrieve_only: bool, retriever: Retriever, router,
        history: list[dict] | None = None, more: bool = False,
        web: bool = False, limiter: web_lookup.RateLimiter | None = None) -> dict:
    """One turn. history: earlier turns of this conversation, oldest first, as
    {"question", "answer", "source_ids"}. more: repeat the last question with
    the next sources in the ranking instead of asking a new one. web: also run
    the optional web lookup (only if the owner configured a provider)."""
    history = history or []
    if more:
        if not history:
            raise ValueError("nothing to expand")
        question = history[-1]["question"]
        # every source already shown for this question
        exclude = {i for t in history if t["question"] == question for i in t["source_ids"]}
        searched = search_text(question, [t for t in history if t["question"] != question])
    else:
        exclude = set()
        searched = search_text(question, history)
    route, hits = gather(cfg, searched, cfg.top_k, retriever, router,
                         exclude=exclude, followup=bool(history))
    web_result = None
    provider = web_lookup.configured(cfg)
    # A gated question has no sources and never reaches the paid lookup
    if web and provider and not retrieve_only and route != "gated":
        if limiter is not None and not limiter.allow():
            web_result = web_lookup.Lookup(provider, error="web lookup limit reached for this hour")
        else:
            entities = router.route(searched) if router is not None else None
            web_result = web_lookup.lookup(cfg, provider, question, hits, entities)
            hits = hits + web_lookup.as_sources(web_result.kept)
    sources = [{"n": n, "title": h["metadata"]["title"], "section": h["metadata"]["section"],
                "url": h["metadata"]["url"], "how": how_found(h), "text": h["text"],
                "web": h["metadata"].get("kind") == "web"}
               for n, h in enumerate(hits, 1)]
    answer, withheld = None, False
    if (hits or route == "gated") and not retrieve_only:
        answer, withheld = respond(cfg, question, hits, history, more=more)
    return {"question": question, "route": route if cfg.router else None,
            "searched": retriever.rewrite(searched), "answer": answer, "withheld": withheld,
            "sources": sources,
            "source_ids": source_ids(hits),
            "web": web_result.to_json() if web_result else None}


def parse_history(raw) -> list[dict]:
    """Validate the client's conversation history; raise ValueError if malformed."""
    if raw is None:
        return []
    if not isinstance(raw, list) or len(raw) > MAX_TURNS:
        raise ValueError(f"history must be a list of at most {MAX_TURNS} turns")
    out = []
    for t in raw:
        if not isinstance(t, dict):
            raise ValueError("each turn must be an object")
        q, a, ids = t.get("question"), t.get("answer") or "", t.get("source_ids") or []
        if not isinstance(q, str) or not 0 < len(q) <= MAX_QUESTION:
            raise ValueError("bad question in history")
        if not isinstance(a, str) or len(a) > MAX_ANSWER:
            raise ValueError("bad answer in history")
        if (not isinstance(ids, list) or len(ids) > MAX_IDS
                or not all(isinstance(i, str) and len(i) <= 300 for i in ids)):
            raise ValueError("bad source_ids in history")
        out.append({"question": q, "answer": a, "source_ids": ids})
    return out


def make_handler(cfg: Config):
    retriever = Retriever(cfg)
    router = None
    if cfg.router:
        from .router import get_router
        router = get_router(cfg)
    files = {path: ((HERE / name).read_bytes(), ctype) for path, (name, ctype) in STATIC.items()}
    limiter = web_lookup.RateLimiter(cfg.web_hourly_limit)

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
            elif self.path == "/api/config":
                provider = web_lookup.configured(cfg)
                self._json(200, {"web": {"provider": web_lookup.PROVIDERS[provider][2]}
                                 if provider else None})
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
                more = bool(req.get("more"))
                web = req.get("web") is True
            except (ValueError, AttributeError):
                return self._json(400, {"error": "invalid JSON"})
            try:
                history = parse_history(req.get("history"))
            except ValueError as e:
                return self._json(400, {"error": str(e)})
            if more and not history:
                return self._json(400, {"error": "more needs a previous turn"})
            if not more and (not question or len(question) > MAX_QUESTION):
                return self._json(400, {"error": f"question must be 1-{MAX_QUESTION} characters"})
            try:
                self._json(200, ask(cfg, question, bool(req.get("retrieve_only")), retriever, router,
                                    history, more, web=web, limiter=limiter))
            except Exception as e:  # report, keep serving
                self.log_error("ask failed: %r", e)
                self._json(500, {"error": "the question failed; see the server log"})

    return Handler


class Server(HTTPServer):
    """HTTPServer that owns its port exclusively.

    HTTPServer sets SO_REUSEADDR. On Windows that lets a second process bind
    the same address and port while the first still listens, and requests may
    reach either one. Here it is off on Windows, and SO_EXCLUSIVEADDRUSE also
    stops another program from binding the port. Elsewhere SO_REUSEADDR only
    allows a quick restart past TIME_WAIT, so it stays on."""
    allow_reuse_address = os.name != "nt"

    def server_bind(self) -> None:
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()

    def handle_error(self, request, client_address) -> None:
        """A client that disconnects before its reply (a closed tab, a timed-out
        script) is routine; log one line instead of a traceback."""
        if isinstance(sys.exc_info()[1], (ConnectionAbortedError, ConnectionResetError, BrokenPipeError)):
            print(f"{client_address[0]} disconnected before the reply was sent")
            return
        super().handle_error(request, client_address)


DEFAULT_PORT = 8000


class PortError(ValueError):
    """A port the server won't use, with the reason. Never replaced by a fallback."""


def parse_port(value) -> int:
    """The port to serve on: DEFAULT_PORT when none is given (None or blank).

    A given port is used as is or rejected; it is never swapped for the
    default, so a typo can't silently start the server somewhere else.
    - not a whole number, or outside 1-65535: rejected (0 would mean "any free
      port", which the page's address can't know in advance)
    - 1-1023: rejected. These are the system ("well-known") ports reserved for
      standard services such as HTTP (80) and SSH (22); Linux and macOS also
      require administrator rights to bind them."""
    if value is None or str(value).strip() == "":
        return DEFAULT_PORT
    text = str(value).strip()
    try:
        port = int(text)
    except ValueError:
        raise PortError(f"port {text!r} is not a whole number") from None
    if not 1 <= port <= 65535:
        raise PortError(f"port {port} is outside the valid range 1-65535")
    if port <= 1023:
        raise PortError(f"port {port} is a reserved system port (1-1023, for standard services); "
                        "choose one from 1024-65535")
    return port


def bind(host: str, port: int, handler) -> Server:
    """Create the server, turning bind failures into a PortError with the reason."""
    try:
        return Server((host, port), handler)
    except OSError as e:
        code = getattr(e, "winerror", None) or e.errno
        if code in (10048, errno.EADDRINUSE):
            raise PortError(f"port {port} is already in use by another program") from None
        if code in (10013, errno.EACCES):
            raise PortError(f"port {port} is reserved or blocked by the operating system "
                            "(on Windows, see: netsh interface ipv4 show excludedportrange "
                            "protocol=tcp)") from None
        raise PortError(f"can't listen on {host}:{port}: {e.strerror or e}") from None


def serve(cfg: Config, host: str = "127.0.0.1", port: int = DEFAULT_PORT,
          models_dirs: list = ()) -> None:
    """Raises PortError, before the index is loaded, if the port can't be used,
    and models.ModelError if Ollama lacks a required model (checked before
    serving, so a missing model is reported at start, not as failed questions)."""
    port = parse_port(port)
    if host not in LOOPBACK:
        print(f"Warning: binding {host} makes the UI reachable from other machines, "
              "with no authentication.")
    server = bind(host, port, BaseHTTPRequestHandler)  # claim the port before loading the index
    try:
        print(models.check(cfg, list(models_dirs)))
    except models.ModelError:
        server.server_close()
        raise
    server.RequestHandlerClass = make_handler(cfg)
    print(f"Serving on http://{host}:{port}  (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        from .answer import unload
        unload(cfg)
