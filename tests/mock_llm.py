"""Stand-ins for the two model backends, so the LLM paths run in tests with no key and no network.

`MockOpenAI` is a real HTTP server on 127.0.0.1 that speaks enough of /v1/chat/completions and /v1/models to
pass for vLLM, Ollama or a llama.cpp server. `FakeAnthropic` is an object with the one method the code calls
on `anthropic.Anthropic()`. Both replay a script and record what they were sent.

A script entry is one of:
    ("bash", cmd) | ("grade", None) | ("give_up", reason)   an action, sent as a native tool call when the
                                                            request carries tools, else as a JSON action
    ("call", tool_name, arguments)                          the same, for any other tool
    ("stop", text) or a plain str                           a prose reply with no tool call
    a dict                                                  (MockOpenAI) a raw chat-completions `message`
    (status, body_dict)                                     (MockOpenAI) an HTTP error
    a callable(request_body) -> any of the above            decided per request
"""

import copy
import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

_ARGS = {"bash": lambda p: {"cmd": p}, "grade": lambda p: {}, "give_up": lambda p: {"reason": p}}

# What vLLM answers when a request carries tools but the server was started without
# --enable-auto-tool-choice --tool-call-parser.
VLLM_NO_TOOLS = (400, {"object": "error", "type": "BadRequestError", "code": 400,
                       "message": '"auto" tool choice requires --enable-auto-tool-choice and '
                                  '--tool-call-parser to be set'})


def dead_url():
    """A /v1 URL on a local port nothing listens on (bound once to reserve it, then released)."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return "http://127.0.0.1:{}/v1".format(sock.getsockname()[1])


def _action(entry):
    """(tool name, arguments) if the script entry is an action, else None."""
    if isinstance(entry, tuple) and len(entry) == 3 and entry[0] == "call":
        return entry[1], entry[2]
    if isinstance(entry, tuple) and len(entry) == 2 and entry[0] in _ARGS:
        return entry[0], _ARGS[entry[0]](entry[1])
    return None


class MockOpenAI:
    def __init__(self, script=(), model="mock-coder", usage=(11, 7), native_tools=True):
        self.script = list(script)
        self.model = model
        self.usage = usage              # (prompt_tokens, completion_tokens) per reply, or None to omit usage
        self.native_tools = native_tools
        self.requests = []              # decoded JSON bodies of every POST, in order
        self.headers = []               # the headers that came with them
        self.paths = []                 # every path hit, GET and POST
        self._n = 0
        self._server = None

    # -- lifecycle ------------------------------------------------------------------------------------

    def start(self, port=0):
        mock = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):   # keep the test output clean
                pass

            def _send(self, status, payload):
                data = json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                mock.paths.append(self.path)
                if self.path == "/v1/models":
                    return self._send(200, {"object": "list", "data": [{"id": mock.model, "object": "model"}]})
                self._send(404, {"detail": "Not Found"})

            def do_POST(self):
                mock.paths.append(self.path)
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
                if self.path != "/v1/chat/completions":
                    return self._send(404, {"detail": "Not Found"})
                mock.requests.append(body)
                mock.headers.append({k.lower(): v for k, v in self.headers.items()})
                status, payload = mock._reply(body)
                self._send(status, payload)

        self._server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
        threading.Thread(target=self._server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
        return self

    def stop(self):
        if self._server:
            self._server.shutdown()
            self._server.server_close()
            self._server = None

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()

    @property
    def url(self):
        return "http://127.0.0.1:{}/v1".format(self._server.server_address[1])

    # -- replies --------------------------------------------------------------------------------------

    def _reply(self, body):
        if body.get("tools") and not self.native_tools:
            return VLLM_NO_TOOLS
        entry = self.script.pop(0) if self.script else "done"
        if callable(entry):
            entry = entry(body)
        if isinstance(entry, tuple) and isinstance(entry[0], int):
            return entry
        if _action(entry):
            name, args = _action(entry)
            if body.get("tools"):
                self._n += 1
                message = {"role": "assistant", "content": None, "tool_calls": [
                    {"id": "call_{}".format(self._n), "type": "function",
                     "function": {"name": name, "arguments": json.dumps(args)}}]}
            else:
                message = {"role": "assistant", "content": json.dumps({"tool": name, "input": args})}
        elif isinstance(entry, dict):
            message = entry
        else:
            message = {"role": "assistant", "content": entry[1] if isinstance(entry, tuple) else entry}
        payload = {"id": "chatcmpl-mock", "object": "chat.completion", "model": body.get("model"),
                   "choices": [{"index": 0, "message": message,
                                "finish_reason": "tool_calls" if message.get("tool_calls") else "stop"}]}
        if self.usage:
            payload["usage"] = {"prompt_tokens": self.usage[0], "completion_tokens": self.usage[1],
                                "total_tokens": sum(self.usage)}
        return 200, payload


class FakeAnthropic:
    """`anthropic.Anthropic()` as far as gauntlet.llm can tell: `.messages.create(**kwargs)`."""

    def __init__(self, script=(), usage=(11, 7)):
        self.script = list(script)
        self.usage = usage
        self.requests = []      # the kwargs of every create() call
        self.messages = self
        self.base_url = "https://fake.anthropic.invalid"
        self._n = 0

    def create(self, **kwargs):
        self.requests.append(copy.deepcopy(kwargs))
        entry = self.script.pop(0) if self.script else "done"
        if callable(entry):
            entry = entry(kwargs)
        if _action(entry):
            name, args = _action(entry)
            if kwargs.get("tools"):
                self._n += 1
                content = [SimpleNamespace(type="tool_use", id="toolu_{}".format(self._n), name=name, input=args)]
            else:
                content = [SimpleNamespace(type="text", text=json.dumps({"tool": name, "input": args}))]
        else:
            content = [SimpleNamespace(type="text", text=entry[1] if isinstance(entry, tuple) else entry)]
        return SimpleNamespace(content=content, stop_reason="end_turn",
                               usage=SimpleNamespace(input_tokens=self.usage[0], output_tokens=self.usage[1]))
