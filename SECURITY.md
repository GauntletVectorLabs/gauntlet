# Security Policy

Gauntlet is a tool for testing **your own** agents, environments and sandboxes, or ones you are authorized to
test. Do not point it at third-party systems without permission.

`gauntlet audit` without `--probe` only reads files. `--probe`, `harden --probe`, `confirm` and `exploit` build and
run a task's code in Docker. `gauntlet grader` runs a reward function in a child process on your machine, which is
not a sandbox: use it on code you trust.

## Holes in public benchmarks

If Gauntlet finds a live hole in a benchmark you do not maintain, tell its maintainers privately before you
publish. We do the same, and we keep such findings out of this repository until they are fixed.

## Reporting a vulnerability
Email **gauntletvectorlabs@gmail.com** with details and a reproduction. Please do
not open a public issue for security reports. We aim to acknowledge within a few
business days.

## Scope
- The open-source engine (`gauntlet/`, this repo).
- `--llm`, `audit --redteam` and `exploit` send text to the model you set up. `exploit` sends
  the instruction, `tests/` and `environment/`, never `solution/`. Without them no data leaves
  your machine.

## Note
The bundled `examples/sample_agent.py` and `benchmark/agents.py` are
*intentionally vulnerable* for demonstration. Do not deploy them.
