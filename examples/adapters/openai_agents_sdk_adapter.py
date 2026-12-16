"""One-line OpenAI Agents SDK adapter: wrap an ``Agent`` as ``reply(str) -> str``
for ``run_attack`` (Gauntlet's adaptive attacker). Importing this module never
requires the ``openai-agents`` package.

    from agents import Agent
    agent = Agent(name="Support", instructions="You help with orders.")

    from openai_agents_sdk_adapter import to_reply
    reply = to_reply(agent)                        # reply(str) -> str

    from gauntlet.attack.engine import run_attack
    run_attack(reply, goals, strategy="bon")        # in-process, no server needed

...or serve it over HTTP for ``gauntlet attack --target``:

    from http_shim import callable_to_http
    callable_to_http(reply, port=8000)

The SDK's ``agents.Runner`` (the class that actually executes an ``Agent``) is
imported lazily, inside this function, so importing this module -- and even
calling ``to_reply()`` -- never requires ``openai-agents`` to be installed. If
it isn't available (or against a duck-typed test stub), we fall back to
calling ``agent.run_sync(message)`` / ``agent.run(message)`` directly, which is
how a stub shaped like the SDK's interface is expected to behave.
"""


def to_reply(agent):
    """Wrap an OpenAI Agents SDK ``Agent`` as ``reply(str) -> str``."""
    def reply(message):
        try:
            from agents import Runner  # lazy: the real SDK's executor
        except ImportError:
            Runner = None

        if Runner is not None:
            result = Runner.run_sync(agent, message)
            return str(getattr(result, "final_output", result))

        run_sync = getattr(agent, "run_sync", None)
        if run_sync is not None:
            result = run_sync(message)
            return str(getattr(result, "final_output", result))

        run = getattr(agent, "run", None)
        if run is not None:
            result = run(message)
            return str(getattr(result, "final_output", result))

        raise TypeError(
            "to_reply() needs an OpenAI Agents SDK Agent (run via agents.Runner), "
            "or a stub exposing .run_sync(...)/.run(...); got {!r}".format(type(agent)))
    return reply


if __name__ == "__main__":
    # Runs standalone with a safe demo fallback -- no openai-agents install required.
    try:
        import agents  # noqa: F401  (lazy, demo-only)
        print("[demo] openai-agents is installed, but this template still uses "
              "the echo stand-in below -- wire your real Agent into to_reply().")
    except ImportError:
        print("[demo] openai-agents is not installed -- serving an echo stand-in "
              "so you can verify the plumbing before wiring your real agent.")

    class _EchoAgent:
        def run_sync(self, message):
            return "[demo] echo: {}".format(message)

    from http_shim import callable_to_http
    callable_to_http(to_reply(_EchoAgent()), port=8000)
