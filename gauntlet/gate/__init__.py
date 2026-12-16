"""gauntlet gate: a CI/CD gate that screens contractor-submitted RL environment tasks.

Every submission gets a standardized report (schema `gauntlet.gate/v1`) with one of three
decisions, within a wall-clock budget (default 120 s):

    PASS        accept; low-severity findings are listed as warnings
    FAIL        reject; the evidence needs no human (a probe reproduced the exploit, or a rule
                found answers, generators or graded tests sitting where the agent can read them)
    QUARANTINE  hold for a person: a serious finding nobody confirmed, or the gate itself could
                not finish (timeout, crash, Docker down). The gate never passes what it could
                not check.

How the pieces fit:

    archive.py  safe tar extraction and tree scanning (untrusted input, caps, symlink checks)
    policy.py   findings + gate errors -> decision, reasons, exit code; waivers; JSON policy files
    report.py   the v1 report, its JSON Schema (schema/gate-report.v1.json), Markdown summaries
    queue.py    durable job queue: sqlite:///file.db (one node) or redis://... (many)
    child.py    the audit child process: extraction, static audit, optional Docker probes
    worker.py   claims jobs, runs the child under a hard deadline, kills its process group on
                timeout, cleans Docker leftovers by label, decides, stores the report, posts the
                GitHub status; also `run_local`, the queue-less path behind `gate check`
    github.py   webhook signatures, pull-request parsing, changed-task detection, checkout,
                commit statuses
    service.py  the FastAPI app (`gate serve`); the only module with third-party imports
    cli.py      `gauntlet gate check | serve | worker | submit`

Typical use:

    gauntlet gate check tasks/my-task               # local, exit 0 / 1 / 3
    gauntlet gate serve --queue sqlite:///gate.db --workers 2
    gauntlet gate submit tasks/my-task --server http://127.0.0.1:8080 --wait

    from gauntlet.gate.worker import run_local
    reports = run_local(["tasks/my-task"])
"""

__all__ = ["archive", "policy", "report", "queue", "worker", "github", "cli", "service"]
