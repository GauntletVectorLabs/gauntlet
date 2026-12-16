# Gauntlet Gate GitHub Action

Screens RL environment tasks (Harbor format: `task.toml`, `instruction.md`, `environment/`,
`tests/`, `solution/`) on every pull request and gives each one a decision:

| Decision | Meaning | Job |
|---|---|---|
| `PASS` | No blocking findings. Lower-severity findings are listed as warnings. | passes |
| `FAIL` | Evidence that needs no human: a probe reproduced an exploit, or answers, the hidden generator or graded tests ship where the agent can read them. | fails |
| `QUARANTINE` | Held for a person: a serious finding nobody confirmed, or the gate could not finish (timeout, crash, Docker down). | passes with a warning, or fails with `fail-on-quarantine: true` |

Each task gets a JSON report (schema `gauntlet.gate/v1`), uploaded as an artifact. On pull
requests the action keeps one comment up to date with a table of decisions and reasons, and
writes the same table to the job's step summary.

## Usage

```yaml
# .github/workflows/task-gate.yml
name: task-gate
on:
  pull_request:
    paths: ["tasks/**"]

permissions:
  contents: read
  pull-requests: write   # for the PR comment; the gate itself only reads

jobs:
  gate:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with: { python-version: "3.12" }
      - uses: GauntletVectorLabs/gauntlet/.github/actions/gauntlet-gate@main
        with:
          tasks: "tasks/*"
          probe: never          # static checks only: fast and deterministic
          policy: .gauntlet/gate-policy.json
```

A fuller example, including the remote-gate variant, is in
[`examples/gate/`](../../../examples/gate/).

## Inputs

| Input | Default | Description |
|---|---|---|
| `tasks` | `tasks/*` | Glob for task directories, one path segment per level (`envs/*/*` works). |
| `changed-only` | `true` | On pull requests, check only task directories the PR touched (PR files API, falling back to `git diff` against the base). |
| `probe` | `""` | `never`, `always` or `auto`. Empty means the policy's mode (`auto`: probe only if Docker is up and the budget allows). |
| `budget` | `120` | Seconds per task before its audit is killed and the task quarantined. |
| `policy` | `""` | Gate policy JSON: thresholds, static-fail rules, waivers, limits. |
| `server` | `""` | URL of a remote gate (`gauntlet gate serve`). Tasks are uploaded there instead of audited on the runner. |
| `token` | `""` | Bearer token for the remote gate. Use a secret. |
| `comment` | `true` | Post or update one PR comment. |
| `fail-on-quarantine` | `false` | Fail the job on QUARANTINE instead of warning. |
| `jobs` | `2` | Tasks audited in parallel on the runner. |
| `version` | `gauntlet-agent` | PyPI spec, ignored when this repository's package is checked out. Needs a release that ships `gauntlet gate`. |
| `artifact-name` | `gauntlet-gate-reports` | Report artifact name (unique per job in a matrix). |

Outputs: `decision` (worst of PASS / FAIL / QUARANTINE, or NONE when nothing was checked) and
`report-dir`.

## Local and remote modes

**Local** (default): the runner runs `gauntlet gate check <dirs> --report-dir ...`. Static
checks take well under a second per task and need nothing but Python. Docker probes
(`probe: always`, or `auto` on a runner with Docker) build each task's image and attack its
verifier; they are much slower, and a probe that runs past `budget` quarantines the task.

**Remote**: with `server:` set, each task directory is packed into a deterministic tarball and
uploaded with `gauntlet gate submit --wait`. The gate service applies its own policy (the
`policy` input is ignored), can run probes in a hardened cluster, and keeps every report. A task
with no decision within `budget` + 60 s counts as QUARANTINE.

## Security notes

- Trigger on `pull_request`, not `pull_request_target`. The gate reads untrusted task files, and
  in probe mode builds their Dockerfiles; `pull_request_target` with a checkout of the PR head
  would run that with your secrets and a write token.
- Inputs reach the shell through environment variables only, never by template expansion into
  script text.
- The comment step only edits comments written by `github-actions[bot]` that start with the
  gate's marker, so a pasted marker in someone else's comment is ignored.
- Pull requests from forks get a read-only `GITHUB_TOKEN`: the comment is skipped with a warning,
  the step summary and the artifact still carry the results.
- Symlinks in a task that resolve outside it, device files and FIFOs fail the task
  (`unsafe-input`): the audit quotes source lines as evidence, and a link to a host file would
  copy that file into a public report.

## Exit codes

`gauntlet gate check` exits `0` (all PASS), `1` (any FAIL) or `3` (any QUARANTINE, no FAIL;
configurable with `--quarantine-exit`). `2` means the gate itself could not run, and the action
fails closed on it.
