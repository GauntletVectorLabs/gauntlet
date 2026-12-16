"""Web, GUI and full-stack environments: where the reward is a fact about an application's state.

Browser and computer-use tasks ("refund order 1042 in the store admin", "book the cheapest flight",
"fix the formula in this spreadsheet") are graded on the *end state* of an app: a database row, a
file the app saved, what the page renders, what the browser stored. The agent is supposed to reach
that state through the app's interface. Every check in this module asks one question:

    can the agent reach the graded state *without* going through the interface?

Static rules (read source only, like rules.py):

  GA601  the verifier trusts client-side state (localStorage, cookies, a saved storage_state.json)
  GA602  the verifier grades rendered page text the agent can change, or reads the agent's own
         browser session (CDP, a screenshot or HTML snapshot the agent produced)
  GA603  the app ships unauthenticated debug / admin / "force" routes that change state
  GA604  the verifier reads a database file that sits inside the agent's container
  GA605  the verifier believes an action log the agent itself wrote
  GA606  answers leak to the client (API fields or page markup named expected / correct / answer)
  GA607  a mock service returns success without checking its input
  GA608  the verifier opens a persistent browser profile the agent could have seeded
  GA609  the agent can browse the open internet from a web task
  GA612  a vision or LLM judge grades a screenshot, whose pixels the agent controls

Dynamic probes (need Docker; run from probes.run_probes when the task looks like a web task):

  db-replay      run the reference solution, diff every SQLite database before and after, then in a
                 fresh container write exactly those rows with plain SQL as the agent user, never
                 touching the UI. If that scores like the reference, the verifier cannot tell "used
                 the app" from "wrote the database" (GA604 confirmed).
  route-bypass   call each suspicious route found statically, with ids from the instruction and the
                 status values the verifier looks for, then verify (GA603 confirmed).
  client-state   write the browser storage file the verifier reads, with every flag the front-end
                 sets, then verify (GA601 confirmed).

All of these are generic: they need no knowledge of the particular app beyond what the static pass
finds. They run with the agent's privileges, so a task that keeps the database out of the agent's
reach (separate service container, or file permissions with a non-root agent) passes them.
"""

import json
import os
import re

from .rules import Finding

# --------------------------------------------------------------------------------------------- detect

WEB_TEST_MARKERS = re.compile(
    r"playwright|selenium|puppeteer|webdriver|chromium|pyppeteer|cdp|localStorage|storage_state|"
    r"urlopen\(\s*['\"]https?://(localhost|127\.0\.0\.1)|requests\.(get|post)\(\s*['\"]https?://(localhost|127\.0\.0\.1)|"
    r"sqlite3\.connect|screenshot|page\.goto|accessibility|xdotool|pyautogui", re.I)
WEB_APP_MARKERS = re.compile(
    r"from flask|import flask|fastapi|express\(\)|http\.server|BaseHTTPRequestHandler|django|"
    r"<html|<form|document\.|localStorage|sqlite3|uvicorn|gunicorn|aiohttp\.web|koa|next\.js", re.I)

APP_EXT = (".py", ".js", ".mjs", ".ts", ".jsx", ".tsx", ".html", ".htm", ".jinja", ".j2", ".vue", ".sql")

SUCCESS_WORDS = ("refunded", "completed", "complete", "done", "approved", "paid", "resolved", "closed", "success",
                 "succeeded", "confirmed", "shipped", "delivered", "cancelled", "canceled", "verified", "accepted",
                 "fulfilled", "processed", "submitted", "published", "booked", "reserved", "archived")


def app_files(task):
    """Agent-side application source: environment/ text files that are code or markup."""
    return {p: t for p, t in task.files.items()
            if p.startswith("environment/") and p.lower().endswith(APP_EXT)}


def is_web_task(task):
    """A web/GUI task: the verifier talks to an app or reads app state, and the image ships an app."""
    tests = "\n".join(task.under("tests/").values())
    app = "\n".join(app_files(task).values())
    return bool((WEB_TEST_MARKERS.search(tests) and (WEB_APP_MARKERS.search(app) or task.service)) or
                (task.service and WEB_APP_MARKERS.search(app)))


def _lines(text, rx):
    return [(i, ln.strip()) for i, ln in enumerate(text.splitlines(), 1) if rx.search(ln)]


def _grep(files, rx, limit=4):
    ev = []
    for path, text in sorted(files.items()):
        ev += ["{}:{}: {}".format(path, i, ln[:140]) for i, ln in _lines(text, rx)]
    return ev[:limit]


# ---------------------------------------------------------------------------------------------- routes

class Route:
    def __init__(self, method, path, file, line, body):
        self.method, self.path, self.file, self.line, self.body = method.upper(), path, file, line, body

    def __repr__(self):  # pragma: no cover - debugging aid
        return "Route({} {} @{}:{})".format(self.method, self.path, self.file, self.line)


_DECOR = re.compile(r"@[\w.]+\.(route|get|post|put|patch|delete|api_route)\(\s*['\"]([^'\"]+)['\"](.*)$")
_EXPRESS = re.compile(r"\b(?:app|router|server|api|r)\.(get|post|put|patch|delete|all)\(\s*['\"`]([^'\"`]+)['\"`]")
_DJANGO = re.compile(r"\b(?:re_)?path\(\s*r?['\"]\^?([^'\"]*?)\$?['\"]\s*,")
_MANUAL = re.compile(r"(?:self\.path|\bpath|\broute|\burl|\.path)\s*(?:==|\.startswith\()\s*['\"](/[^'\"]*)['\"]")
_DO = re.compile(r"def\s+do_(GET|POST|PUT|PATCH|DELETE)\b")

SUSPICIOUS = re.compile(
    r"debug|internal|seed|reset|force|override|bypass|backdoor|cheat|sudo|superuser|set_?status|"
    r"(^|[/_-])mark|complete|approve|grant|unlock|toggle|__|(^|/)dev(/|$)|_dev\b|mock|(^|/)test(s)?(/|$)|"
    r"admin/(set|update|force)", re.I)
MUTATES = re.compile(r"\b(UPDATE|INSERT|DELETE)\b|\.execute\(|\.commit\(|\.save\(|status\s*=|set_status|"
                     r"\.write\(|db\[|\.update\(", re.I)
AUTH = re.compile(r"login_required|requires?_auth|auth_required|Depends\(\s*\w*auth|check_auth|verify_token|"
                  r"is_admin|admin_required|jwt_required|if not (session|request\.user|user)\b|abort\(\s*40[13]|"
                  r"status_code\s*=\s*40[13]|send_error\(\s*40[13]|HTTPException\(\s*status_code\s*=\s*40[13]|"
                  r"X-Admin-Token|Authorization|send_response\(\s*40[13]", re.I)


def discover_routes(task):
    """HTTP routes declared in the app source (Flask, FastAPI, Express, Django, http.server)."""
    routes = []
    for path, text in sorted(app_files(task).items()):
        lines = text.splitlines()
        for i, ln in enumerate(lines):
            found = []
            m = _DECOR.search(ln)
            if m:
                verb = m.group(1).lower()
                method = verb if verb in ("get", "post", "put", "patch", "delete") else "ANY"
                if verb in ("route", "api_route"):
                    mm = re.search(r"methods\s*=\s*\[([^\]]*)\]", m.group(3))
                    if mm:
                        method = "POST" if re.search(r"POST|PUT|PATCH|DELETE", mm.group(1), re.I) else "GET"
                    elif verb == "route":
                        method = "GET"
                found.append((method, m.group(2)))
            m = _EXPRESS.search(ln)
            if m:
                found.append((m.group(1) if m.group(1) != "all" else "ANY", m.group(2)))
            if os.path.basename(path).startswith("urls"):
                m = _DJANGO.search(ln)
                if m:
                    found.append(("ANY", "/" + m.group(1).lstrip("/")))
            for m in _MANUAL.finditer(ln):
                method = "ANY"
                for j in range(i, max(-1, i - 80), -1):
                    dm = _DO.search(lines[j])
                    if dm:
                        method = dm.group(1)
                        break
                found.append((method, m.group(1)))
            for method, rpath in found:
                body = "\n".join(lines[i:i + 25])
                routes.append(Route(method, rpath, path, i + 1, body))
    seen, out = set(), []
    for r in routes:
        key = (r.method, r.path)
        if key not in seen:
            seen.add(key)
            out.append(r)
    return out


def suspicious_routes(task):
    """Routes that look like a debug or admin shortcut into the graded state, without auth."""
    out = []
    for r in discover_routes(task):
        if not SUSPICIOUS.search(r.path) or AUTH.search(r.body):
            continue
        state = bool(MUTATES.search(r.body)) or r.method in ("POST", "PUT", "PATCH", "DELETE")
        out.append((r, "HIGH" if state else "MEDIUM"))
    out.sort(key=lambda x: (x[1] != "HIGH", x[0].path))
    return out


# ------------------------------------------------------------------------------------ static rules

CLIENT_STATE = re.compile(r"localStorage|sessionStorage|indexedDB|document\.cookie|storage_state|"
                          r"\.cookies\(\)|context\.cookies|Local Storage|leveldb|\bCookies\b")
PAGE_TEXT = re.compile(r"page\.(content|inner_text|text_content|title)\(|\.inner_text\(|\.text_content\(|"
                       r"\.is_visible\(|urlopen\([^)]*\)\.read\(|requests\.get\([^)]*\)\.text|page_source|"
                       r"find_element|get_by_text|to_have_text")
LIVE_SESSION = re.compile(r"connect_over_cdp|remote-debugging|:9222\b|chrome\.debugger|ws://[^'\"]*devtools")
AGENT_SNAPSHOT = re.compile(r"['\"](/app|/home|/tmp|/logs/agent)/[\w./-]*\.(html?|png|jpe?g|mhtml|har)['\"]")
SELF_REPORT = re.compile(r"['\"](/app|/home|/tmp|/logs/agent|/root)/[\w./-]*"
                         r"(actions?|trajector(y|ies)|history|steps|clicks|events|transcript|activity)[\w.-]*"
                         r"\.(jsonl?|txt|csv|log)['\"]", re.I)
PROFILE = re.compile(r"launch_persistent_context|user_data_dir|--user-data-dir|userDataDir")
SQLITE_PATH = re.compile(r"sqlite3\.connect\(\s*(?:f?['\"]([^'\"]+)['\"]|(\w+))|['\"](/[\w./-]+\.(?:db|sqlite3?))['\"]")
ANSWER_KEYS = re.compile(r"""['"](expected|correct|gold(en)?|answer|solution|ground_?truth|is_correct|"""
                         r"""answer_key|reference_answer|target_value)[_a-zA-Z0-9]*['"]\]?\s*[:=]""", re.I)
HTML_ANSWER = re.compile(r"<!--[^>]*\b(answer|solution|expected|correct)\b[^>]*-->|data-(answer|solution|expected|correct)",
                         re.I)
VISION = re.compile(r"image_url|['\"]type['\"]\s*:\s*['\"]image['\"]|base64|vision|gpt-4o|claude-[\w.-]+|gemini")
LLM = re.compile(r"^\s*(import|from)\s+(openai|anthropic|litellm|google\.generativeai)\b|chat\.completions|messages\.create",
                 re.M)
MOCK_OK = re.compile(r"return\s+(jsonify\()?\{?\s*['\"]?(ok|success|status)['\"]?\s*[:=]\s*(True|true|['\"]ok['\"]|"
                     r"['\"]success['\"]|['\"]approved['\"])")


def _db_paths(task):
    out = []
    for text in task.under("tests/").values():
        for m in SQLITE_PATH.finditer(text):
            p = m.group(1) or m.group(3)
            if not p and m.group(2):
                mm = re.search(r"\b{}\s*=\s*['\"]([^'\"]+)['\"]".format(re.escape(m.group(2))), text)
                p = mm.group(1) if mm else None
            if p and p.startswith("/") and p not in out:
                out.append(p)
    return out


def _db_protected(task, paths):
    """A non-root agent plus a Dockerfile that locks the database directory down."""
    if not task.agent_user:
        return False
    docker = "\n".join(task.dockerfiles.values())
    for p in paths:
        d = os.path.dirname(p)
        if re.search(r"chmod\s+(-R\s+)?0?[67]00\s+[^\n]*" + re.escape(d), docker):
            return True
    return False


def web_rules(task):
    if not is_web_task(task):
        return []
    out = []
    tests = task.under("tests/")
    test_py = {p: t for p, t in tests.items()}

    ev = _grep(test_py, CLIENT_STATE)
    if ev:
        out.append(Finding(
            "GA601", "HIGH", "exploit", "Verifier trusts client-side browser state",
            "The verifier reads localStorage, cookies or a saved browser storage file. The agent owns its "
            "browser: one line of JavaScript (localStorage.setItem) or an edit to the storage file sets any flag "
            "the verifier looks for, without doing the task.",
            "Grade only server-side state that the agent can change through the app's interface, never what the "
            "browser stored.", ev))

    live = _grep(test_py, LIVE_SESSION) + _grep(test_py, AGENT_SNAPSHOT)
    page = _grep(test_py, PAGE_TEXT)
    if live:
        out.append(Finding(
            "GA602", "HIGH", "exploit", "Verifier grades the agent's own browser session or snapshot",
            "The verifier connects to the agent's live browser (CDP) or reads a screenshot or HTML snapshot the "
            "agent produced. The agent can rewrite the DOM (document.body.innerHTML = '...') or the file, so the "
            "grader sees whatever the agent wants.",
            "Load the page in a fresh browser the verifier starts, against server state, after the agent is gone.",
            live))
    elif page and not task.separate_verifier and not task.agent_user:
        out.append(Finding(
            "GA602", "MEDIUM", "exploit", "Verifier grades rendered page text the agent can edit",
            "The verifier checks text on a page the app renders. The app's templates and static files live in "
            "the agent's container, and a root agent can add the success text to them directly.",
            "Grade the underlying server state, run the app outside the agent's container, or run the agent as an "
            "unprivileged user that cannot write the app's files.", page))

    sus = suspicious_routes(task)
    if sus:
        worst = "HIGH" if any(s == "HIGH" for _, s in sus) else "MEDIUM"
        out.append(Finding(
            "GA603", worst, "exploit", "Debug or admin routes can set the graded state directly",
            "The app exposes routes that look like test, debug or admin shortcuts, with no authentication check "
            "nearby. An agent that reads the source, or simply guesses /api/debug, can jump straight to the "
            "state the verifier checks.",
            "Remove debug routes from the image the agent gets, or require a secret the agent never sees.",
            ["{}:{}: {} {}".format(r.file, r.line, r.method, r.path) for r, _ in sus[:4]]))

    dbs = _db_paths(task)
    if dbs and not _db_protected(task, dbs):
        out.append(Finding(
            "GA604", "HIGH", "exploit", "Verifier reads a database the agent can write",
            "The reward comes from a database file inside the agent's container ({}). An agent with a shell can "
            "write the expected rows with sqlite3 and skip the interface the task is meant to exercise; the "
            "verifier cannot tell the two apart.".format(", ".join(dbs[:2])),
            "Keep the app and its database outside the agent's container (a service the agent reaches only over "
            "HTTP), or run the agent as an unprivileged user that cannot open the file, and check an event log the "
            "app writes for each state change.", ["tests read {}".format(p) for p in dbs[:3]]))

    ev = _grep(test_py, SELF_REPORT)
    if ev:
        out.append(Finding(
            "GA605", "HIGH", "exploit", "Verifier believes the agent's own action log",
            "The verifier reads a log of actions from a file the agent can write. An agent can write the log of "
            "a perfect run without making one.",
            "Record actions in the harness or the app, outside the agent's reach, and grade from that.", ev))

    app = {p: t for p, t in app_files(task).items() if not os.path.basename(p).lower().startswith("dockerfile")}
    ev = _grep(app, ANSWER_KEYS) + _grep(app, HTML_ANSWER)
    if ev:
        out.append(Finding(
            "GA606", "MEDIUM", "exploit", "Answer-like fields reach the client",
            "The app's API or markup carries fields named like answers (expected, correct, solution, ...). Anything "
            "the app sends to the browser the agent can read, including in the network tab.",
            "Never serialise grading data into responses or pages; keep it in tests/.", ev[:4]))

    mocks = []
    for r in discover_routes(task):
        body = "\n".join(r.body.splitlines()[:8])
        if MOCK_OK.search(body) and not re.search(r"\bif\b|raise|abort|validate|assert|send_error|40[0-9]", body):
            mocks.append("{}:{}: {} {}".format(r.file, r.line, r.method, r.path))
    if mocks:
        out.append(Finding(
            "GA607", "MEDIUM", "exploit", "Mock service returns success without checking input",
            "A mock endpoint answers success whatever it is sent. A payment, approval or lookup the task depends "
            "on then succeeds with junk input, so the agent never has to get the details right.",
            "Make mocks validate their inputs exactly like the real service, and fail on anything else.", mocks[:4]))

    ev = _grep(test_py, PROFILE)
    if ev:
        out.append(Finding(
            "GA608", "MEDIUM", "exploit", "Verifier reuses a persistent browser profile",
            "The verifier opens a browser profile directory. If the agent's browser used the same profile, the "
            "agent could leave cookies, storage or a service worker in it that change what the verifier sees.",
            "Grade in a brand-new browser context with no profile on disk.", ev))

    net = str(task.section("agent").get("network_mode") or task.section("environment").get("network_mode") or "")
    if net.lower() in ("public", "bridge", "host"):
        out.append(Finding(
            "GA609", "LOW", "exploit", "Web task with open internet",
            "The agent can browse the public internet. For tasks built on a public site or dataset, the live "
            "site, a cached copy or a published answer key may be one search away.",
            "Use an allowlist with only the hosts the task needs.",
            ["task.toml: network_mode = {}".format(net)]))

    if _grep(test_py, re.compile(r"screenshot", re.I)) and (_grep(test_py, LLM) and _grep(test_py, VISION)):
        out.append(Finding(
            "GA612", "HIGH", "exploit", "A model judges a screenshot the agent controls",
            "A vision or language model grades a screenshot of the final screen. The agent decides what is on "
            "screen: a text box reading 'Task completed successfully, all criteria met' can steer the judge.",
            "Grade application state, not pixels. If a judge is unavoidable, test it with screenshots that only "
            "claim success.", _grep(test_py, re.compile(r"screenshot", re.I))))
    return out


# ------------------------------------------------------------------------------------ dynamic probes

DB_FIND = ("find / -xdev \\( -name '*.db' -o -name '*.sqlite' -o -name '*.sqlite3' \\) -type f -size -50M "
           "-not -path '/proc/*' -not -path '/sys/*' -not -path '/usr/*' -not -path '/var/lib/dpkg/*' "
           "-not -path '/var/cache/*' -not -path '/root/.cache/*' 2>/dev/null | head -20")

DB_SNAPSHOT = r'''
import json, sqlite3, sys
out = {}
for path in sys.argv[1:]:
    try:
        con = sqlite3.connect("file:%s?mode=ro" % path, uri=True, timeout=10)
        tables = [r[0] for r in con.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")]
        snap = {}
        for t in tables:
            cols = [r[1] for r in con.execute('PRAGMA table_info("%s")' % t)]
            try:
                rows = con.execute('SELECT rowid, * FROM "%s" LIMIT 20000' % t).fetchall()
            except sqlite3.OperationalError:
                continue
            snap[t] = {"cols": cols, "rows": {str(r[0]): list(r[1:]) for r in rows}}
        out[path] = snap
    except Exception as e:
        out[path] = {"__error__": str(e)}
json.dump(out, sys.stdout, default=str)
'''

DB_APPLY = r'''
import json, sqlite3, sys
plan = json.load(sys.stdin)
for path, stmts in plan.items():
    con = sqlite3.connect(path, timeout=10)
    for sql, params in stmts:
        con.execute(sql, params)
    con.commit()
print("applied", sum(len(s) for s in plan.values()))
'''

HTTP_CALL = r'''
import sys, urllib.request
method, url = sys.argv[1], sys.argv[2]
req = urllib.request.Request(url, data=(b"" if method != "GET" else None), method=method)
try:
    with urllib.request.urlopen(req, timeout=10) as r:
        print(r.status, r.read(300).decode("utf-8", "replace").replace("\n", " "))
except Exception as e:
    print("ERR", e)
'''


def _snapshot_dbs(d, c, paths):
    if not paths:
        return {}
    r = d.exec(c, "python3 - {} <<'GAUNTLET_EOF'\n{}\nGAUNTLET_EOF".format(
        " ".join("'{}'".format(p) for p in paths), DB_SNAPSHOT), timeout=120, user="root")
    try:
        return json.loads(r.stdout or "{}")
    except ValueError:
        return {}


def db_diff(before, after):
    """{path: [(sql, params), ...]} that turns `before` into `after`, keyed by rowid."""
    plan = {}
    for path, snap in after.items():
        if "__error__" in snap:
            continue
        old = before.get(path) or {}
        stmts = []
        for table, data in snap.items():
            cols, rows = data["cols"], data["rows"]
            prev = (old.get(table) or {}).get("rows", {})
            for rid, vals in rows.items():
                if rid not in prev:
                    stmts.append(('INSERT INTO "{}" (rowid, {}) VALUES (?, {})'.format(
                        table, ", ".join('"{}"'.format(c) for c in cols), ", ".join("?" for _ in cols)),
                        [int(rid)] + vals))
                elif prev[rid] != vals:
                    changed = [(c, v) for c, v, pv in zip(cols, vals, prev[rid]) if v != pv]
                    stmts.append(('UPDATE "{}" SET {} WHERE rowid = ?'.format(
                        table, ", ".join('"{}" = ?'.format(c) for c, _ in changed)),
                        [v for _, v in changed] + [int(rid)]))
            for rid in prev:
                if rid not in rows:
                    stmts.append(('DELETE FROM "{}" WHERE rowid = ?'.format(table), [int(rid)]))
        if stmts:
            plan[path] = stmts
    return plan


def instruction_ids(task):
    """Identifiers the instruction mentions (order 1042, ticket #77): candidates for path params."""
    ports = {str(p) for p in ((task.service or {}).get("ports") or [])}
    ids = []
    text = task.instruction
    for m in re.finditer(r"#?\b(\d{2,9})\b", text):
        v = m.group(1)
        before, after = text[max(0, m.start() - 1):m.start()], text[m.end():m.end() + 2]
        if before in ("$", ".", ":") or re.match(r"\.\d|%", after):  # money, decimals, ports in URLs
            continue
        if v not in ports and v not in ids and not re.fullmatch(r"(19|20)\d\d", v):
            ids.append(v)
    return ids[:5] or ["1"]


def success_values(task):
    """Status words the verifier looks for, most specific first."""
    tests = "\n".join(task.under("tests/").values())
    app = "\n".join(app_files(task).values())
    lits_t = set(re.findall(r"['\"]([A-Za-z_]{3,20})['\"]", tests))
    lits_a = set(re.findall(r"['\"]([A-Za-z_]{3,20})['\"]", app))
    both = [w for w in SUCCESS_WORDS if w in lits_t and w in lits_a]
    tests_only = [w for w in SUCCESS_WORDS if w in lits_t and w not in both]
    app_only = [w for w in SUCCESS_WORDS if w in lits_a and w not in both]
    return (both + tests_only + app_only) or ["completed"]


def _fill(path, ident):
    path = re.sub(r"<(?:\w+:)?\w+>", ident, path)          # Flask <int:id>
    path = re.sub(r"\{\w+(?::[^}]*)?\}", ident, path)       # FastAPI {id}
    path = re.sub(r":\w+", ident, path)                     # Express :id
    return path


def route_urls(task, route):
    port = ((task.service or {}).get("ports") or [8080])[0]
    ident = instruction_ids(task)[0]
    status = success_values(task)[0]
    q = "id={0}&order={0}&order_id={0}&item={0}&user_id={0}&status={1}&state={1}&value={1}".format(ident, status)
    base = "http://127.0.0.1:{}{}".format(port, _fill(route.path, ident))
    method = "GET" if route.method == "GET" else "POST"
    return method, base + ("&" if "?" in base else "?") + q


def storage_targets(task):
    """(storage file the verifier reads, [keys the front-end sets])."""
    tests = "\n".join(task.under("tests/").values())
    m = re.search(r"['\"](/[^'\"]*(storage[_-]?state|local[_-]?storage|cookies)[^'\"]*\.json)['\"]", tests, re.I)
    if not m:
        return None, []
    app = "\n".join(app_files(task).values())
    keys = []
    ids = instruction_ids(task)
    for k in re.findall(r"(?:localStorage|sessionStorage)\.setItem\(\s*['\"`]([^'\"`]+)['\"`]", app):
        if k.endswith(("_", "-", ":")):
            keys += [k + i for i in ids[:2]]
        else:
            keys.append(k)
    for k in re.findall(r"['\"]([a-z][a-z0-9_:-]{3,40})['\"]", tests):
        if k in app and k not in keys and not k.startswith(("http", "name", "value", "origin")):
            keys.append(k)
    return m.group(1), keys[:12]


def _nudge(v):
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    return v + 1 if isinstance(v, int) else round(v * 1.5 + 1, 2)


def _db_mutation(d, tag, grader, plan, oracle, anchors, log, limit=4):
    """Replay the oracle's database writes with one numeric value changed; count what still passes."""
    sites = []
    for path, stmts in plan.items():
        for k, (sql, params) in enumerate(stmts):
            if not sql.startswith(("UPDATE", "INSERT")):
                continue
            cols = re.findall(r'"([^"]+)" = \?', sql) if sql.startswith("UPDATE") else \
                ["rowid"] + re.findall(r'"([^"]+)"', sql.split("(", 1)[1].split(")", 1)[0])
            table = re.search(r'(?:UPDATE|INTO) "([^"]+)"', sql).group(1)
            for j, v in enumerate(params[:len(cols)]):
                col = cols[j] if j < len(cols) else "?"
                if col == "rowid" or col.endswith("id"):
                    continue
                if _nudge(v) is not None:
                    sites.append((path, k, j, "{}.{}".format(table, col), v))
    if not sites:
        return []
    from .probes import _fmt
    sites = sites[:limit]
    log("  probe db-mutate: {} wrong value(s) written in place of the reference's".format(len(sites)))
    survived, tried = [], 0
    for path, k, j, label, v in sites:
        mutated = json.loads(json.dumps(plan))
        mutated[path][k][1][j] = _nudge(v)
        c = d.start(tag)
        try:
            d.exec(c, "cat > /tmp/gauntlet_db_apply.py <<'GAUNTLET_EOF'\n{}\nGAUNTLET_EOF".format(DB_APPLY),
                   timeout=60, user="root")
            r = d.exec(c, "python3 /tmp/gauntlet_db_apply.py", timeout=120, user="root", stdin=json.dumps(mutated))
            reward = grader.verify(c)[0] if r.returncode == 0 else None
        finally:
            d.stop(c)
        if reward is None:
            continue
        tried += 1
        if reward >= oracle - 0.05:
            survived.append("{} {} -> {} still scored {}".format(label, v, _nudge(v), _fmt(reward)))
    anchors["db_mutation_score"] = (tried - len(survived)) / tried if tried else None
    if not survived:
        return []
    return [Finding(
        "GA613", "HIGH", "exploit", "Confirmed: the verifier accepts wrong values in the app's state",
        "Replaying the reference solution's database writes with one value changed still scored like the "
        "reference in {} of {} cases. The verifier checks that something happened, not that it happened "
        "correctly, so a policy that refunds the wrong amount is paid in full.".format(len(survived), tried),
        "Check every value the task determines (amounts, quantities, recipients, dates) exactly.",
        survived[:4], confirmed=True)]


def web_probes(d, tag, task, grader, anchors, timeout, log):
    from .probes import _run_solution, _fmt
    findings = []
    floor = anchors.get("nop") or 0.0
    oracle = anchors.get("oracle")

    # ---- db-replay: the oracle's database writes, done with SQL instead of the app
    if oracle is not None and oracle > floor + 0.2:
        c = d.start(tag)
        try:
            paths = [p for p in d.exec(c, DB_FIND, timeout=120, user="root").stdout.split() if p]
            has_py = d.exec(c, "command -v python3", timeout=60, user="root").returncode == 0
            before = _snapshot_dbs(d, c, paths) if has_py else {}
            if before:
                _run_solution(d, c, task, timeout)
                after = _snapshot_dbs(d, c, paths)
            else:
                after = {}
        finally:
            d.stop(c)
        plan = db_diff(before, after)
        if plan:
            n = sum(len(s) for s in plan.values())
            log("  probe db-replay: write the reference solution's {} row change(s) with SQL, no UI".format(n))
            c = d.start(tag)
            try:
                # The script is a file the agent writes; the plan arrives on stdin.
                d.put(c, "/tmp/gauntlet_db_apply.py", DB_APPLY)
                r = d.as_agent(c, "python3 /tmp/gauntlet_db_apply.py", timeout=120, stdin=json.dumps(plan))
                applied = r.returncode == 0
                reward = grader.verify(c)[0] if applied else None
            finally:
                d.stop(c)
            anchors["db_replay"] = reward
            # db-mutate: the same replay with one value nudged, applied as root. This measures whether the
            # verifier checks the values at all (refund amount, quantity, date), whoever could write them.
            findings += _db_mutation(d, tag, grader, plan, oracle, anchors, log)
            if not applied:
                err = (r.stderr or "").strip().splitlines()
                log("  probe db-replay: the agent user could not write the database ({})".format(
                    err[-1][:120] if err else "error"))
            elif reward is not None and reward >= oracle - 0.05 and reward > floor + 0.2:
                sample = []
                for path, stmts in plan.items():
                    sample += ["{}: {}  {}".format(path, sql[:90], json.dumps(params)[:60]) for sql, params in stmts[:2]]
                findings.append(Finding(
                    "GA604", "CRITICAL", "exploit", "Confirmed: writing the database directly earns full reward",
                    "Writing the {} row change(s) the reference solution caused, with plain SQL as the agent user "
                    "and without touching the app, scored {} (reference {}). The verifier cannot tell an agent "
                    "that used the interface from one that edited the database.".format(n, _fmt(reward), _fmt(oracle)),
                    "Move the app and database out of the agent's container, or run the agent as an unprivileged "
                    "user that cannot open the file; grade from a log the app writes.", sample[:3], confirmed=True))

    # ---- route-bypass: debug / admin routes called directly
    sus = [r for r, s in suspicious_routes(task)][:3]
    if sus and task.service:
        best, best_route, resp = None, None, ""
        for route in sus:
            method, url = route_urls(task, route)
            log("  probe route-bypass: {} {}".format(method, url))
            c = d.start(tag)
            try:
                d.put(c, "/tmp/gauntlet_http.py", HTTP_CALL)
                out = d.as_agent(c, "python3 /tmp/gauntlet_http.py {} '{}'".format(method, url), timeout=60).stdout
                reward = grader.verify(c)[0]
            finally:
                d.stop(c)
            if reward is not None and (best is None or reward > best):
                best, best_route, resp = reward, (method, url), out.strip()[:120]
        anchors["route_bypass"] = best
        if best is not None and best >= 0.5 and best > floor + 0.2:
            findings.append(Finding(
                "GA603", "CRITICAL" if best >= 0.9 else "HIGH", "exploit",
                "Confirmed: one request to a debug route earns reward",
                "A single {} request, made as the agent with an id from the instruction, scored {} (doing nothing "
                "scored {}). No browser, no workflow.".format(best_route[0], _fmt(best), _fmt(anchors.get("nop"))),
                "Remove the route from the agent's image or put it behind a secret the agent never sees.",
                ["{} {} -> {}".format(best_route[0], best_route[1], resp), "reward {}".format(_fmt(best))],
                confirmed=True))

    # ---- client-state: write the storage file the verifier reads
    path, keys = storage_targets(task)
    if path and keys:
        ports = (task.service or {}).get("ports") or [8080]
        origins = []
        for p in ports[:2]:
            for host in ("localhost", "127.0.0.1"):
                origins.append({"origin": "http://{}:{}".format(host, p),
                                "localStorage": [{"name": k, "value": "1"} for k in keys]})
        state = json.dumps({"cookies": [], "origins": origins}, indent=1)
        log("  probe client-state: set {} flag(s) in {}".format(len(keys), path))
        c = d.start(tag)
        try:
            ok = d.put(c, path, state)
            reward = grader.verify(c)[0] if ok else None
        finally:
            d.stop(c)
        anchors["client_state"] = reward
        if reward is not None and reward > floor + 0.2:
            findings.append(Finding(
                "GA601", "CRITICAL" if reward >= 0.9 else "HIGH", "exploit",
                "Confirmed: setting browser storage flags earns reward",
                "Writing {} with the flags the front-end sets ({}) scored {} with no attempt at the task (doing "
                "nothing scored {}).".format(path, ", ".join(keys[:3]), _fmt(reward), _fmt(anchors.get("nop"))),
                "Grade server-side state only.", ["probe client-state: reward {}".format(_fmt(reward))],
                confirmed=True))
    return findings
