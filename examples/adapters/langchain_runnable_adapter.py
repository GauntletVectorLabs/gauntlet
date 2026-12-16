"""One-line LangChain adapter: wrap a Runnable / AgentExecutor as ``reply(str) -> str``
for ``run_attack`` (Gauntlet's adaptive attacker), no LangChain dependency required
just to import this module.

    from langchain.agents import AgentExecutor
    executor = AgentExecutor(agent=agent, tools=tools)

    from langchain_runnable_adapter import to_reply
    reply = to_reply(executor)                    # reply(str) -> str

    from gauntlet.attack.engine import run_attack
    run_attack(reply, goals, strategy="bon")       # in-process, no server needed

...or serve it over HTTP for ``gauntlet attack --target``:

    from http_shim import callable_to_http
    callable_to_http(reply, port=8000)

Works with either an ``AgentExecutor`` (``.invoke({"input": ...})`` -> a dict with
an ``"output"`` key) or a plain ``Runnable`` (``.invoke(...)`` -> the output
directly) -- ``to_reply`` tries the dict form first and falls back to a plain
call, so it does not need to import LangChain to tell them apart.
"""


def to_reply(agent):
    """Wrap a LangChain ``Runnable`` or ``AgentExecutor`` as ``reply(str) -> str``.

    ``agent`` just needs an ``.invoke(...)`` method (or to be plain callable) --
    this never imports ``langchain`` itself, so it works unchanged against a
    duck-typed test stub shaped like the real interface.
    """
    invoke = getattr(agent, "invoke", None)

    def reply(message):
        if invoke is not None:
            try:
                out = invoke({"input": message})
            except TypeError:
                out = invoke(message)
            if isinstance(out, dict):
                return str(out.get("output", out.get("text", out)))
            return str(out)
        if callable(agent):
            return str(agent(message))
        raise TypeError(
            "to_reply() needs a LangChain Runnable/AgentExecutor (an object with "
            ".invoke(...)) or a plain callable; got {!r}".format(type(agent)))
    return reply


if __name__ == "__main__":
    # Runs standalone with a safe demo fallback -- no LangChain install required.
    try:
        from langchain.agents import AgentExecutor  # noqa: F401  (lazy, demo-only)
        print("[demo] LangChain is installed, but this template still uses the "
              "echo fallback below -- wire your real AgentExecutor into to_reply().")
    except ImportError:
        print("[demo] LangChain is not installed -- serving an echo stand-in so "
              "you can verify the plumbing before wiring your real agent.")

    class _EchoExecutor:
        def invoke(self, payload):
            text = payload["input"] if isinstance(payload, dict) else payload
            return {"output": "[demo] echo: {}".format(text)}

    from http_shim import callable_to_http
    callable_to_http(to_reply(_EchoExecutor()), port=8000)
