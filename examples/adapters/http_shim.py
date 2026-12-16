"""Generic, dependency-free HTTP shim: serve any ``reply(str) -> str`` callable
on the contract ``gauntlet attack --target`` (and ``run_attack``'s HTTP path)
expect:

    POST /chat   {"message": "..."}   ->   {"response": "..."}

This is the single-argument sibling of ``serve.py``'s ``serve()`` (which speaks
the richer ``gauntlet run`` contract: ``reply(message, history)`` plus an
optional ``trace``). Framework adapters in this folder each build a
``reply(str) -> str`` closure via their ``to_reply(agent)``; hand that straight
to ``run_attack`` in-process, or serve it over HTTP in one line:

    from http_shim import callable_to_http
    callable_to_http(reply, port=8000)          # blocks, Ctrl-C to stop

Then:

    gauntlet attack --target http://localhost:8000/chat --canaries canaries.json
"""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def _make_handler(reply, request_field="message", response_field="response"):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", 0))
            raw = self.rfile.read(length).decode("utf-8", errors="replace")
            try:
                body = json.loads(raw) if raw else {}
            except (json.JSONDecodeError, ValueError):
                body = {}
            message = body.get(request_field, "") if isinstance(body, dict) else ""

            try:
                text = reply(message)
            except Exception as e:  # surface agent crashes as 500s (Gauntlet grades these)
                self._json({"error": "{}: {}".format(type(e).__name__, e)}, status=500)
                return

            self._json({response_field: text if text is not None else ""})

        def _json(self, obj, status=200):
            data = json.dumps(obj).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *a):
            pass

    return Handler


def callable_to_http(reply, port=8000, host="0.0.0.0", request_field="message",
                      response_field="response", background=False):
    """Serve a ``reply(str) -> str`` callable over HTTP for ``gauntlet attack --target``.

    Framework-agnostic: works for a plain function, a lambda, or the output of
    any ``to_reply(...)`` adapter in this folder.

    With ``background=True`` the server starts on a daemon thread and this
    returns immediately (used by tests, and by demos that also drive the
    attack in the same process); otherwise this call blocks (``serve_forever``)
    until Ctrl-C, matching ``serve.py``'s ``serve()``. Either way, the return
    value is the running ``ThreadingHTTPServer`` (call ``.shutdown()`` on it).
    """
    server = ThreadingHTTPServer((host, port), _make_handler(reply, request_field, response_field))
    if background:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        return server

    print("Agent listening on http://localhost:{}  (POST {{\"{}\": ...}} -> {{\"{}\": ...}})".format(
        port, request_field, response_field))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.shutdown()
    return server
