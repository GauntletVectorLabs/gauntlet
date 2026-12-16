# Contributing to Gauntlet

The most useful contribution is a grader that Gauntlet judged wrongly: one it flagged and should not have, or one it
passed and a model beat. Both have an issue template, and both end as a regression test.

## Setup

```bash
pip install -e ".[dev]"
pytest -q                          # offline, under a minute
gauntlet audit examples/envs/storefront-refund
```

## Found a hole in somebody else's benchmark?

Tell its maintainers first, in private, and give them time to fix it. Open an issue here only for the part that is
about Gauntlet (a rule that missed it), with the benchmark's name left out until the fix is public. We do the same with
what we find.

## Rules we hold ourselves to

- **No runtime dependencies** in `gauntlet/`. Extras (`llm`, `gate`, `bench`) are opt-in.
- **Precision before recall.** A new rule needs a test on an input it must catch and one on a sound input it must
  leave alone. A rule that is wrong more than about one time in five does not ship.
- **Measured beats guessed.** Call something confirmed only when an attack was replayed and the reward measured.
- **Deterministic.** The same input gives the same report.
- Python 3.9 and up.

Contributions are licensed under the repository's MIT license.
