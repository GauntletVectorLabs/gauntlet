# Gauntlet gate examples

- `task-gate.yml`: a consumer workflow for the
  [Gauntlet Gate action](../../../../.github/actions/gauntlet-gate/): static gating on the runner,
  plus an optional job that submits to a remote gate service.
- `policy.json`: a policy for contractor intake. Every key is optional; unknown keys are rejected
  so a typo cannot silently fall back to a default.

Try it locally on the audit test fixtures:

```bash
pip install -e .
gauntlet gate check path/to/task --probe never --policy examples/gate/policy.json \
    --json report.json --md summary.md
echo $?   # 0 PASS, 1 FAIL, 3 QUARANTINE
```

Policy keys:

| Key | Default | Effect |
|---|---|---|
| `fail_confirmed_min_severity` | `HIGH` | A probe-confirmed finding at or above this fails the task. |
| `static_fail_rules` | `GA101 GA102 GA114 GA402` | Rules whose static evidence is trusted without a probe. |
| `static_fail_min_severity` | `HIGH` | Severity floor for `static_fail_rules` (GA114 and GA402 are emitted at HIGH). |
| `quarantine_min_severity` | `HIGH` | Any other finding at or above this holds the task for review. |
| `warn_min_severity` | `INFO` | Findings below the quarantine bar and at or above this are listed as warnings. |
| `waivers` | `[]` | `{"rule", "tasks", "reason", "expires", "confirmed"}`; globs over task name and path. |
| `error_decisions` | see `policy.py` | Map gate error codes to `FAIL` or `QUARANTINE` (never `PASS`). |
| `quarantine_exit_code` | `3` | Exit code for QUARANTINE. |
| `budget_s`, `min_run_s` | `120`, `15` | End-to-end budget; minimum run time a late job still gets. |
| `probe` | `auto`, 60 s, 4 mutants | Probe mode and probe settings. |
| `limits` | 50 MB / 200 MB / 5000 / 32 | Upload size, unpacked size, entry count, nesting depth. |
