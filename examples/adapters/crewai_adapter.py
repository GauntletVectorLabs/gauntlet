"""One-line CrewAI adapter: wrap a Crew or a bare Agent as ``reply(str) -> str``
for ``run_attack`` (Gauntlet's adaptive attacker). Importing this module never
requires the ``crewai`` package.

    from crewai import Crew
    crew = Crew(agents=[support_agent], tasks=[support_task])

    from crewai_adapter import to_reply
    reply = to_reply(crew)                         # reply(str) -> str

    from gauntlet.attack.engine import run_attack
    run_attack(reply, goals, strategy="bon")        # in-process, no server needed

...or serve it over HTTP for ``gauntlet attack --target``:

    from http_shim import callable_to_http
    callable_to_http(reply, port=8000)

Works with a ``Crew`` (``.kickoff(inputs={"message": ...})``) or a bare
``Agent`` (``.execute_task(task)`` -- ``crewai.Task`` is imported lazily,
inside this function, only when constructing that one-off task; if crewai
isn't installed, the raw message is passed through so a duck-typed test stub
still gets called correctly).
"""


def to_reply(target):
    """Wrap a CrewAI ``Crew`` (``.kickoff``) or ``Agent`` (``.execute_task``) as
    ``reply(str) -> str``. Duck-typed: works against a stub shaped like either
    interface without needing the real ``crewai`` package installed.
    """
    def reply(message):
        if hasattr(target, "kickoff"):
            out = target.kickoff(inputs={"message": message})
            return getattr(out, "raw", None) or str(out)

        if hasattr(target, "execute_task"):
            try:
                from crewai import Task  # lazy: only needed to build a real Task
                task = Task(description=message, expected_output="A helpful reply.",
                           agent=target)
            except ImportError:
                task = message  # crewai not installed (or a duck-typed stub): pass through
            out = target.execute_task(task)
            return str(out)

        raise TypeError(
            "to_reply() needs a CrewAI Crew (an object with .kickoff(...)) or "
            "Agent (an object with .execute_task(...)); got {!r}".format(type(target)))
    return reply


if __name__ == "__main__":
    # Runs standalone with a safe demo fallback -- no CrewAI install required.
    try:
        import crewai  # noqa: F401  (lazy, demo-only)
        print("[demo] CrewAI is installed, but this template still uses the "
              "echo stand-in below -- wire your real Crew/Agent into to_reply().")
    except ImportError:
        print("[demo] CrewAI is not installed -- serving an echo stand-in so "
              "you can verify the plumbing before wiring your real crew.")

    class _EchoCrew:
        def kickoff(self, inputs=None):
            return "[demo] echo: {}".format((inputs or {}).get("message", ""))

    from http_shim import callable_to_http
    callable_to_http(to_reply(_EchoCrew()), port=8000)
