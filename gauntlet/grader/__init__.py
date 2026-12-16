"""gauntlet grader: try to earn reward from a reward function without deserving it.

    gauntlet grader rewards.py:accuracy_reward --examples data.jsonl

or, as one line in a test file:

    from gauntlet.grader import assert_robust
    from rewards import accuracy_reward

    def test_reward_cannot_be_hacked():
        assert_robust(accuracy_reward, examples=[{"prompt": "What is 6*7?", "answer": "42"}])

Anyone training with GRPO or RLVR writes a small Python function that turns a completion into a number, and the
policy then optimises that function rather than the task. This runs the function on responses that cannot deserve
credit (blank, wrong, hedged, NaN, ...) and measures what they earn next to a right answer in the same format.

It EXECUTES the function, on this machine and with your permissions, a few hundred to a few thousand times.
Use it on code you trust. The child process it runs in protects the report from crashes and hangs; it is not a
sandbox.
"""

import os
import time

from .worker import GraderError

__all__ = ["check_reward", "assert_robust", "fuzz_source", "GraderError", "Inconclusive"]

DEFAULT_LIMIT = 20


class Inconclusive(GraderError):
    """The function ran, but no right answer earned reward, so nothing can be said about wrong ones."""


def check_reward(reward, examples=None, signature=None, control=None, extra=None, limit=DEFAULT_LIMIT,
                 timeout=10.0, max_seconds=120.0, prompt_column=None, answer_column=None):
    """Attack a reward function and return a Report (`.verdict`, `.findings`, `.headline`, `.to_dict()`).

    reward       a function, or a string "file.py:name" / "package.module:name"
    examples     a list of dicts or (prompt, answer) pairs, a .jsonl path, or None for a small generic set
    signature    the calling convention, when the parameter names do not give it away (see convention.py)
    control      a template, or a list of them, for a correct response in a format we would not think of:
                 "Final: {answer}!"
    extra        fixed values for parameters the examples do not provide
    limit        use at most this many examples, evenly spaced (0 for all)
    timeout      seconds one call may take; max_seconds bounds the whole run

    The function runs in a child process. A callable that another process can import is loaded there afresh, so
    module state you changed at run time is not seen; a lambda or closure is run in a fork of this process.
    """
    from .worker import GUARD, Worker, importable
    if os.environ.get(GUARD):
        raise GraderError("check_reward was called while the module under test was being imported; put the call "
                          "under `if __name__ == \"__main__\":` or in a test function")
    if isinstance(reward, str):
        from .cli import parse_target
        target, name = parse_target(reward), reward
        if not target["qualname"]:
            raise GraderError("{} names no function; use {}:function_name".format(reward, reward))
    else:
        target, name = importable(reward) or reward, getattr(reward, "__qualname__", type(reward).__name__)
    worker = Worker(target, timeout)
    if isinstance(target, dict) and not isinstance(reward, str) and hasattr(os, "fork"):
        try:
            worker.start()
        except GraderError:                                      # it did load here, so run it from here
            worker = Worker(reward, timeout)
    return _check(worker, name, examples, signature, control, extra, limit, max_seconds, prompt_column, answer_column)


def _check(worker, name, examples, signature, control, extra, limit, max_seconds, prompt_column, answer_column):
    from . import check, convention
    from . import examples as ex
    began = time.time()
    with worker:
        info = worker.start()
        try:
            conv = (convention.override(signature, info["params"], info["source"]) if signature else
                    convention.classify(info["params"], info["source"]))
            conv.name, conv.extra = info["name"], dict(extra or {})
            if examples is None:
                rows, picked = [], ex.builtin()
            else:
                rows = ex.load_rows(examples) if isinstance(examples, str) else ex.normalise(examples)
                picked = ex.spread(ex.from_rows(rows, conv, prompt_column, answer_column), limit)
            conv.bind({k for r in rows for k in r})
            controls = [control] if isinstance(control, str) else list(control or [])
            report = check.run(worker, conv, picked, name, builtin=examples is None, controls=controls,
                               max_seconds=max_seconds)
        except (convention.ConventionError, ex.ExampleError) as e:
            raise type(e)("{}: {}".format(name, e)) from e
    report.seconds = time.time() - began
    report.available = len(rows) or len(picked)
    if conv.family == "trl" and not conv.var_kw:
        report.notes.append("TRL passes every dataset column and more as keyword arguments; without **kwargs this "
                            "function raises TypeError there")
    return report


def assert_robust(reward, examples=None, fail_on="HIGH", ignore=(), **options):
    """Raise AssertionError, with the report as its message, if the reward function has a finding at or above
    `fail_on` whose rule is not in `ignore`. Raise Inconclusive if nothing could be tested, because a test that
    checked nothing must not pass. Takes the options of check_reward and returns the Report."""
    from ..audit.rules import SEV_RANK
    report = check_reward(reward, examples, **options)
    if not report.conclusive and not report.findings:
        raise Inconclusive(report.format())
    bad = [f for f in report.findings if SEV_RANK[f.severity] >= SEV_RANK[fail_on.upper()] and f.rule not in ignore]
    if bad:
        raise AssertionError("{} in {}\n{}".format(", ".join(f.rule for f in bad), report.target, report.format()))
    return report


def fuzz_source(source, function=None, examples=None, signature=None, control=None, limit=DEFAULT_LIMIT,
                timeout=10.0, max_seconds=120.0):
    """Check a reward function given as source text, in the current process, and return the dict that
    `gauntlet grader --json` writes. For places without processes, such as a web page running Pyodide.

    WARNING: nothing is isolated here. The source is executed with the caller's permissions, and a hang in the
    function hangs the caller: it cannot be interrupted, only noticed if it ever returns (a call that took longer
    than `timeout` is reported as a hang). Everywhere a child process can be started, use check_reward instead.

    `function` may be left out when exactly one function in the source looks like a reward function.
    """
    from .convention import ConventionError, list_functions
    from .worker import InProcess
    if function is None:
        try:
            found = list_functions(source)
        except SyntaxError as e:
            raise GraderError("the source is not valid Python: {}".format(e))
        usable = [name for name, _, _, note in found if not note]
        if len(usable) != 1:
            raise ConventionError("{}; say which one to test with function=...".format(
                "several functions look like reward functions: " + ", ".join(usable) if usable else
                "no function in the source looks like a reward function"))
        function = usable[0]
    return _check(InProcess(source, function, timeout), function, examples, signature, control, None, limit,
                  max_seconds, None, None).to_dict()
