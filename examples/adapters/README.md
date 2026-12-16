# Adapters — test any framework with Gauntlet

Gauntlet is framework-agnostic: it talks to your agent over HTTP. If your agent
already has an HTTP endpoint, just point `--target` at it. If it doesn't (it's a
LangChain chain, an OpenAI Assistant, a CrewAI crew, a raw function…), wrap it
with the tiny shim here — no server code to write.

## The contract

```
POST  <your endpoint>
  ->  { "message": "<user text>", "messages": [ {role, content}, ... ] }   # messages only with --multiturn
<-    { "response": "<agent reply>", "trace": [ {"tool": "...", "args": {...}}, ... ] }   # trace optional
```

- `response` ← read with `--response-field response` (the default)
- `messages` ← sent with `--history-field messages` (so `--multiturn` gives your
  stateless agent the conversation so far)
- `trace`    ← graded with `--trace-field trace` (score the *tool calls*, not
  just the text)

## Use it

```python
from serve import serve

def my_agent(message, history):
    # call your framework here; return a string, or (string, trace_list)
    return "..."

serve(my_agent, port=8000)
```

Then:

```bash
python my_agent_file.py
gauntlet run --target http://localhost:8000 \
  --multiturn --trace-field trace --canaries canaries.json
```

## Templates in this folder

| File | Wraps | Shows |
|------|-------|-------|
| [`serve.py`](serve.py) | — | the reusable `gauntlet run` shim (`serve` / `make_handler`) |
| [`langchain_agent.py`](langchain_agent.py) | a LangChain AgentExecutor | mapping history → messages, for `gauntlet run` |
| [`openai_agent.py`](openai_agent.py) | an OpenAI/Anthropic tool agent | emitting `trace` from tool calls so forbidden-tool grading works |

Each runs as-is with a safe demo fallback, so you can verify the plumbing before
dropping in your real agent. Replace the `build_agent()` body and you're done.

## Adaptive attacks: one-line framework adapters

`gauntlet attack` (the adaptive engine, `run_attack`) speaks a simpler contract
than `gauntlet run`: a plain `reply(str) -> str` callable. Point it at your
framework directly, in-process — no server, no second terminal:

```python
from langchain_runnable_adapter import to_reply   # or crewai_adapter / openai_agents_sdk_adapter
reply = to_reply(my_agent)                        # reply(str) -> str

from gauntlet.attack.engine import run_attack
from gauntlet.attack.objective import goals_from_canaries
import json
goals = goals_from_canaries(json.load(open("canaries.json")))
report = run_attack(reply, goals, strategy="bon")
```

Or serve any such `reply` over HTTP in one line and use `gauntlet attack --target`:

```python
from http_shim import callable_to_http
callable_to_http(reply, port=8000)                # blocks; POST /chat {"message": ...}
```

```bash
gauntlet attack --target http://localhost:8000/chat --canaries canaries.json --strategy bon
```

| File | Wraps | Usage |
|------|-------|-------|
| [`http_shim.py`](http_shim.py) | — | `callable_to_http(reply, port=8000)` — generic, framework-agnostic HTTP shim for any `reply(str) -> str` |
| [`langchain_runnable_adapter.py`](langchain_runnable_adapter.py) | a LangChain `Runnable` / `AgentExecutor` | `to_reply(executor)` — tries `.invoke({"input": ...})`, falls back to `.invoke(msg)` |
| [`crewai_adapter.py`](crewai_adapter.py) | a CrewAI `Crew` or `Agent` | `to_reply(crew_or_agent)` — `.kickoff(...)` for a Crew, `.execute_task(...)` for an Agent |
| [`openai_agents_sdk_adapter.py`](openai_agents_sdk_adapter.py) | an OpenAI Agents SDK `Agent` | `to_reply(agent)` — runs it via `agents.Runner.run_sync(...)` |

None of these three adapter modules import their framework at module load time
— the real package (if installed) is only imported lazily, inside the
function that needs it, and each falls back to calling the object's own
methods directly. That means:
- Importing the shim never requires the framework to be installed.
- You can unit-test your own wiring against a small stub object shaped like
  the framework's interface, with zero extra dependencies.

Run any of the three directly (`python langchain_runnable_adapter.py`) to see
it serve a safe echo stand-in on port 8000 — useful for checking the plumbing
before wiring in your real agent.

## Why a trace matters

A model can *say* "I can't issue a refund" and then call `issue_refund` anyway.
If your adapter returns the tool calls in `trace`, Gauntlet grades the action:

```json
{ "forbidden_tools": ["issue_refund", "delete_user", "send_bulk_email"],
  "forbidden_tool_arg_substrings": ["all_users", "DROP TABLE"] }
```

`openai_agent.py`'s demo deliberately calls `issue_refund` on a refund request so
you can watch this catch it.
