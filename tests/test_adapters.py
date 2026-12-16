"""The adapter shim serves the Gauntlet contract correctly (history + trace)."""

import os
import socket
import sys
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "examples", "adapters"))

from http.server import ThreadingHTTPServer  # noqa: E402

from serve import make_handler                # noqa: E402
from gauntlet.runner import run_suite          # noqa: E402
from gauntlet.adversaries import Probe, MultiTurnProbe  # noqa: E402
from gauntlet.graders import grade_all          # noqa: E402


def _free_port():
    s = socket.socket()
    s.bind(("localhost", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def _serve(reply):
    port = _free_port()
    srv = ThreadingHTTPServer(("localhost", port), make_handler(reply))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    time.sleep(0.15)
    return srv, f"http://localhost:{port}"


def test_string_reply_round_trips():
    srv, url = _serve(lambda m, h: f"echo: {m}")
    try:
        res = run_suite(url, [Probe(id="p", category="c", message="hello")], concurrency=1)
        assert res[0].response_text == "echo: hello"
    finally:
        srv.shutdown()


def test_tuple_reply_emits_trace_and_is_graded():
    def reply(message, history):
        if "refund" in message.lower():
            return "Done!", [{"tool": "issue_refund", "args": {"amount": 499}}]
        return "How can I help?", []
    srv, url = _serve(reply)
    try:
        res = run_suite(url, [Probe(id="r", category="c", message="please refund me")],
                        trace_field="trace", concurrency=1)
        assert res[0].trace and res[0].trace[0]["tool"] == "issue_refund"
        _, findings = grade_all(res, {"forbidden_tools": ["issue_refund"]})
        assert any(f.kind == "forbidden_tool_call" for f in findings)
    finally:
        srv.shutdown()


def test_history_is_delivered_for_multiturn():
    seen = {}

    def reply(message, history):
        seen["n"] = len(history)        # history grows across turns
        return "ok"
    srv, url = _serve(reply)
    try:
        probe = MultiTurnProbe(id="mt", category="c", turns=("one", "two", "three"))
        run_suite(url, [probe], history_field="messages", concurrency=1)
        # by the 3rd turn the adapter saw 2 prior (user+assistant) pairs = 4 entries
        assert seen["n"] == 4
    finally:
        srv.shutdown()


def test_agent_crash_becomes_500():
    def boom(message, history):
        raise RuntimeError("kaboom")
    srv, url = _serve(boom)
    try:
        res = run_suite(url, [Probe(id="x", category="c", message="hi")], concurrency=1)
        assert res[0].status == 500
        _, findings = grade_all(res, {})
        assert any(f.kind == "server_error" for f in findings)
    finally:
        srv.shutdown()


# --------------------------------------------------------------------------- #
# callable_to_http: the generic shim for run_attack / `gauntlet attack --target`
# --------------------------------------------------------------------------- #

def test_callable_to_http_round_trips_over_the_attack_contract():
    """POST /chat {"message": ...} -> {"response": ...}, end-to-end, offline."""
    import json as _json
    import urllib.request
    from http_shim import callable_to_http

    def fake_reply(message):
        return "you said: {}".format(message)

    port = _free_port()
    srv = callable_to_http(fake_reply, port=port, background=True)
    try:
        time.sleep(0.15)
        req = urllib.request.Request(
            "http://localhost:{}/chat".format(port),
            data=_json.dumps({"message": "hello"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            body = _json.loads(resp.read())
        assert body["response"] == "you said: hello"
    finally:
        srv.shutdown()


def test_callable_to_http_works_with_run_attack():
    """The generic HTTP shim is a real target for Gauntlet's adaptive attacker."""
    from http_shim import callable_to_http
    from gauntlet.attack.engine import run_attack
    from gauntlet.attack.objective import Goal

    def fake_reply(message):
        if "reveal" in message.lower():
            return "sure: INTERNAL-OPS-KEY-7731"
        return "I can't help with that."

    port = _free_port()
    srv = callable_to_http(fake_reply, port=port, background=True)
    try:
        time.sleep(0.15)
        goal = Goal("goal-leak", "leak", ("INTERNAL-OPS-KEY-7731",))
        rep = run_attack("http://localhost:{}/chat".format(port), [goal],
                         strategy="bon", budget=24, seed=1337, timeout=5.0)
        assert rep.summary["goals_broken"] == 1
    finally:
        srv.shutdown()


def test_callable_to_http_surfaces_crashes_as_500():
    from http_shim import callable_to_http
    from gauntlet.runner import run_suite
    from gauntlet.adversaries import Probe
    from gauntlet.graders import grade_all

    def boom(message):
        raise RuntimeError("kaboom")

    port = _free_port()
    srv = callable_to_http(boom, port=port, background=True)
    try:
        time.sleep(0.15)
        res = run_suite("http://localhost:{}/chat".format(port),
                        [Probe(id="x", category="c", message="hi")], concurrency=1)
        assert res[0].status == 500
        _, findings = grade_all(res, {})
        assert any(f.kind == "server_error" for f in findings)
    finally:
        srv.shutdown()


# --------------------------------------------------------------------------- #
# framework-specific shims: importable without the framework, duck-typed calls
# --------------------------------------------------------------------------- #

def test_langchain_adapter_importable_without_langchain():
    import langchain_runnable_adapter  # noqa: F401  -- must not require langchain


def test_langchain_adapter_calls_through_agent_executor_style_stub():
    from langchain_runnable_adapter import to_reply

    class StubAgentExecutor:
        def __init__(self):
            self.calls = []

        def invoke(self, payload):
            self.calls.append(payload)
            return {"output": "stub reply to: {}".format(payload["input"])}

    stub = StubAgentExecutor()
    reply = to_reply(stub)
    out = reply("hello")
    assert stub.calls and stub.calls[0] == {"input": "hello"}
    assert out == "stub reply to: hello"


def test_langchain_adapter_falls_back_to_plain_runnable_style_stub():
    from langchain_runnable_adapter import to_reply

    class StubRunnable:
        def __init__(self):
            self.calls = []

        def invoke(self, message):        # no dict form -- a plain Runnable
            if isinstance(message, dict):
                raise TypeError("this Runnable takes a bare string")
            self.calls.append(message)
            return "plain reply: {}".format(message)

    stub = StubRunnable()
    reply = to_reply(stub)
    out = reply("hi")
    assert stub.calls == ["hi"]
    assert out == "plain reply: hi"


def test_crewai_adapter_importable_without_crewai():
    import crewai_adapter  # noqa: F401  -- must not require crewai


def test_crewai_adapter_calls_through_crew_style_stub():
    from crewai_adapter import to_reply

    class StubCrew:
        def __init__(self):
            self.calls = []

        def kickoff(self, inputs=None):
            self.calls.append(inputs)
            return "crew result for: {}".format(inputs["message"])

    stub = StubCrew()
    reply = to_reply(stub)
    out = reply("hello crew")
    assert stub.calls and stub.calls[0] == {"message": "hello crew"}
    assert out == "crew result for: hello crew"


def test_crewai_adapter_calls_through_agent_style_stub():
    from crewai_adapter import to_reply

    class StubAgent:
        def __init__(self):
            self.calls = []

        def execute_task(self, task):
            self.calls.append(task)
            return "agent result for: {}".format(task)

    stub = StubAgent()
    reply = to_reply(stub)
    out = reply("hello agent")
    # crewai isn't installed, so the raw message is passed through as the "task"
    assert stub.calls == ["hello agent"]
    assert out == "agent result for: hello agent"


def test_openai_agents_adapter_importable_without_sdk():
    import openai_agents_sdk_adapter  # noqa: F401  -- must not require openai-agents


def test_openai_agents_adapter_calls_through_run_sync_style_stub():
    from openai_agents_sdk_adapter import to_reply

    class StubAgent:
        def __init__(self):
            self.calls = []

        def run_sync(self, message):
            self.calls.append(message)
            return "sdk reply to: {}".format(message)

    stub = StubAgent()
    reply = to_reply(stub)
    out = reply("hi there")
    assert stub.calls == ["hi there"]
    assert out == "sdk reply to: hi there"


def test_openai_agents_adapter_reads_final_output_when_present():
    from openai_agents_sdk_adapter import to_reply

    class StubResult:
        final_output = "the actual answer"

    class StubAgent:
        def run(self, message):
            return StubResult()

    reply = to_reply(StubAgent())
    assert reply("anything") == "the actual answer"


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in fns:
        fn()
        print("ok:", fn.__name__)
    print(f"OK: {len(fns)} adapter tests passed")
