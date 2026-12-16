"""gauntlet sandbox: from where the agent sits, can it touch the grader, your secrets, the host or the internet?

    from gauntlet.sandbox import SandboxReport, probe_exec
    report, notes = probe_exec("docker exec -i mybox")
    print(SandboxReport(report, profile="rl", target="mybox", notes=notes).to_text())

Other tools read compose files or try escapes against Docker. This one measures from inside, so it works wherever
a command can be run in the sandbox. selfcheck.py is the part that runs there, transport.py gets it there and its
answer back, and rules.py decides what the answer is worth.
"""

from .rules import PROFILES, Expect, SandboxReport
from .transport import CannotRun, probe_exec, probe_image, probe_local

__all__ = ["CannotRun", "Expect", "PROFILES", "SandboxReport", "probe_exec", "probe_image", "probe_local"]
