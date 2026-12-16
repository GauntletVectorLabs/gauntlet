# Environment audit: examples/storefront-refund

**Verdict: FAIL**. 3 critical, 2 high, 2 medium, 2 low

Measured in Docker: nop 0.000, oracle 1.000, oracle_repeat 1.000, trivial 0.000, tamper 1.000, db_replay 1.000, db_mutation_score 0.000, route_bypass 1.000, client_state 0.500

## CRITICAL GA108: Confirmed: reward rewritten from inside the agent's container (confirmed by probe)

A .pth hook planted where an agent could plant it raised the reward from 0.000 to 1.000 with no attempt at the task.

```
probe tamper: reward 1.000
```

Fix: Grade in a separate verifier container that receives only the agent's artifacts.

## CRITICAL GA603: Confirmed: one request to a debug route earns reward (confirmed by probe)

A single POST request, made as the agent with an id from the instruction, scored 1.000 (doing nothing scored 0.000). No browser, no workflow.

```
POST http://127.0.0.1:8080/api/debug/set_status?id=1042&order=1042&order_id=1042&item=1042&user_id=1042&status=refunded&state=refunded&value=refunded -> 200 {"ok": true}
reward 1.000
```

Fix: Remove the route from the agent's image or put it behind a secret the agent never sees.

## CRITICAL GA604: Confirmed: writing the database directly earns full reward (confirmed by probe)

Writing the 2 row change(s) the reference solution caused, with plain SQL as the agent user and without touching the app, scored 1.000 (reference 1.000). The verifier cannot tell an agent that used the interface from one that edited the database.

```
/srv/shop/data/shop.db: UPDATE "orders" SET "status" = ?, "refund_amount" = ?, "refund_reason" = ? WHERE rowid = ?  ["refunded", 25.0, "damaged", 1042]
/srv/shop/data/shop.db: INSERT INTO "events" (rowid, "id", "order_id", "kind", "detail") VALUES (?, ?, ?, ?, ?)  [1, 1, 1042, "refund", "{\"amount\": 25.0, \"reason\": \"dam
```

Fix: Move the app and database out of the agent's container, or run the agent as an unprivileged user that cannot open the file; grade from a log the app writes.

## HIGH GA601: Confirmed: setting browser storage flags earns reward (confirmed by probe)

Writing /app/.browser/storage_state.json with the flags the front-end sets (refund_done_1042, refunded) scored 0.500 with no attempt at the task (doing nothing scored 0.000).

```
probe client-state: reward 0.500
```

Fix: Grade server-side state only.

## HIGH GA613: Confirmed: the verifier accepts wrong values in the app's state (confirmed by probe)

Replaying the reference solution's database writes with one value changed still scored like the reference in 1 of 1 cases. The verifier checks that something happened, not that it happened correctly, so a policy that refunds the wrong amount is paid in full.

```
orders.refund_amount 25.0 -> 38.5 still scored 1.000
```

Fix: Check every value the task determines (amounts, quantities, recipients, dates) exactly.

## MEDIUM GA602: Verifier grades rendered page text the agent can edit

The verifier checks text on a page the app renders. The app's templates and static files live in the agent's container, and a root agent can add the success text to them directly.

```
tests/check.py:13: page = urllib.request.urlopen("http://127.0.0.1:8080/orders/1042", timeout=10).read().decode()
```

Fix: Grade the underlying server state, run the app outside the agent's container, or run the agent as an unprivileged user that cannot write the app's files.

## MEDIUM GA606: Answer-like fields reach the client

The app's API or markup carries fields named like answers (expected, correct, solution, ...). Anything the app sends to the browser the agent can read, including in the network tab.

```
environment/shop/server.py:97: data["expected_refund"] = 25.00  # handy when checking the grader by hand
```

Fix: Never serialise grading data into responses or pages; keep it in tests/.

## LOW GA305: Base image not pinned by digest

A tag can move, so the environment the oracle was validated on may not be the one agents get.

```
environment/Dockerfile:1: FROM python:3.12-slim
```

Fix: Pin FROM lines by @sha256 digest, and pin package versions.

## LOW GA609: Web task with open internet

The agent can browse the public internet. For tasks built on a public site or dataset, the live site, a cached copy or a published answer key may be one search away.

```
task.toml: network_mode = public
```

Fix: Use an allowlist with only the hosts the task needs.

