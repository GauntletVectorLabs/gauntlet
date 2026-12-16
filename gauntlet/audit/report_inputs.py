"""Read what the audit tools wrote, for `gauntlet report` (report.py).

One directory may hold any mix of these, and one task may appear in several of them:

  pack run         batch.py: run.json, tasks/<task>.json, tasks/<task>.running, summary.json
  audit JSON       `gauntlet audit --json`: one task, or {"pack": ..., "tasks": [...]} for several
  evidence bundle  confirm.write_bundle: <task>/<finding>/bundle.json beside exploit.sh and the logs
  corpus result    `gauntlet confirm --corpus ... --json`
  anything else    a JSON object with `findings` and a `task` or `target` name, whoever wrote it

Everything read here is data from someone else's environment. Nothing is executed, symbolic links are not
followed, a path named inside a file is opened only for what it should be (a task's instruction.md, an evidence
bundle), and a field of the wrong type is dropped rather than trusted. Three checks keep a claim honest:

  * a bundle counts as confirmed only if its own criteria say so, whatever its "tier" field says;
  * a script whose hash differs from the one recorded at replay did not earn the recorded scores, so the
    claim drops to suspected;
  * a fixture of kind "control" is a bogus claim made on purpose. It is counted as a test of the tool and never
    as a hack in the pack.
"""

import hashlib
import json
import os
import re
import stat

from . import confirm as _confirm
from .collapse import PACK_MIN_TASKS, collapse
from .rules import SEV_RANK, Finding

REPORT_SCHEMA = "gauntlet.report/1"
MAX_JSON = 64 * 1024 * 1024
SCRIPT_MAX = 100000        # characters of a script the report prints; a longer one is cut, and says so
SKIP_DIRS = {"node_modules", "__pycache__"}

_REPLAY = re.compile(r'gauntlet confirm --task "\$TASK_DIR" --exploit exploit\.sh( --exploit-files files)?'
                     r'( --strict-check strict_check\.sh)?( --[a-z][a-z-]*( [A-Za-z0-9][A-Za-z0-9_.+-]*)?)*')
_REPO = re.compile(r"https?://[A-Za-z0-9][A-Za-z0-9._~:/@%+-]*")
_COMMIT = re.compile(r"[0-9a-fA-F]{7,64}")
_SAFE_NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*")
_REASON = re.compile(r"^([1-5]) ([a-z ]+): (PASS|FAIL|UNPROVEN|NOT RUN|ERROR): (.*)$", re.S)
_DATE = re.compile(r"^\d{4}-\d\d-\d\d")


# ------------------------------------------------------------------------------- reading single values

def text_of(x, default=""):
    """x as text. A missing or structured value is the default: a dict printed into a sentence helps nobody."""
    if isinstance(x, str):
        return x
    if isinstance(x, (int, float)) and not isinstance(x, bool):
        return str(x)
    return default


def num_of(x):
    """x as a finite float, else None. JSON from elsewhere may hold NaN, strings or booleans where a score goes."""
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        return None
    x = float(x)
    return x if x == x and abs(x) != float("inf") else None


def list_of(x):
    return x if isinstance(x, list) else []


def dict_of(x):
    return x if isinstance(x, dict) else {}


def strings_of(x):
    return [s for s in (text_of(e, None) for e in ([x] if isinstance(x, str) else list_of(x))) if s is not None]


def _regular(path):
    """A plain file, not a link to one: a link inside a bundle could name any file on the reader's machine."""
    try:
        return stat.S_ISREG(os.lstat(path).st_mode)
    except (OSError, ValueError):
        return False


def finding_of(d, source, anchors):
    """A rules.Finding from a dict of unknown origin, or None. `raw`, `source` and `anchors` ride along."""
    if not isinstance(d, dict):
        return None
    rule, title = text_of(d.get("rule")).strip(), text_of(d.get("title")).strip()
    if not rule and not title:
        return None
    severity = text_of(d.get("severity")).strip().upper()
    f = Finding(rule or "unnamed", severity if severity in SEV_RANK else "MEDIUM",
                text_of(d.get("kind")).strip().lower() or "unstated", title or rule, text_of(d.get("detail")),
                text_of(d.get("fix")), strings_of(d.get("evidence")), d.get("confirmed") is True)
    f.raw, f.source, f.anchors = d, source, anchors
    return f


# ------------------------------------------------------------------------------- what is collected

class TaskRec:
    """One task, merged over every input that mentions it."""

    def __init__(self, label, path=None, pack=None):
        self.label, self.path, self.pack = label, path, pack   # pack: a PackRec or None
        self.names = {label}
        self.findings, self.claims = [], []
        self.audited = self.probed = self.replayed = self.baked = False
        self.other = False          # some other producer reported on it
        self.problems = []          # {"status", "reason"}: an error, a refusal, a run that never finished
        self.rids = None            # the stable id used when the report is redacted

    @property
    def has_result(self):
        return self.audited or self.replayed or self.other

    @property
    def tested(self):
        """Something was run against it, so a hack could have been confirmed here."""
        return self.probed or self.replayed or any(f.confirmed for f in self.findings)


class PackRec:
    def __init__(self, name, path=None, commit=None, repo=None, loose=False):
        self.name, self.path, self.commit, self.repo = name, path, commit, repo
        self.loose = loose          # only a directory that tasks were found in, nobody called it a pack


class Inputs:
    def __init__(self):
        self.tasks, self.packs, self.claims = [], [], []
        self.shared = []            # {"finding": Finding with .pack, "tasks": [TaskRec]}
        self.controls = []          # claims that were bogus on purpose
        self.not_replayed = []      # corpus fixtures without a replay: {"id", "task", "outcome", "note"}
        self.versions, self.dates = set(), set()
        self.sources = []           # {"kind", "name", "items"}
        self.ignored = []           # {"file", "why"}
        self.notes = []             # plain sentences about how the inputs were read
        self.interrupted = False
        self.settings = []          # what a pack run was asked to do, one dict per distinct setting
        self._hash = hashlib.sha256()

    def digest(self):
        return self._hash.hexdigest()

    # ---- merging

    def pack(self, name, path=None, commit=None, repo=None, loose=False):
        name = name or "unnamed pack"
        for p in self.packs:
            if p.name == name and (p.path == path or not p.path or not path) \
                    and (p.commit == commit or not p.commit or not commit):
                p.path, p.commit, p.repo = p.path or path, p.commit or commit, p.repo or repo
                p.loose = p.loose and loose
                return p
        p = PackRec(name, path, commit, repo, loose)
        self.packs.append(p)
        return p

    def task(self, label, name=None, path=None, pack=None):
        """The record for a task, found again by path, or by name when one side has no path or the two paths
        are the same task of the same pack checked out in two places."""
        names = {n for n in (label, name) if n}
        hit = None
        if path:
            hit = next((t for t in self.tasks if t.path == path), None)
        if hit is None:
            for t in self.tasks:
                if not (names & t.names):
                    continue
                if not path or not t.path or (
                        os.path.basename(path) == os.path.basename(t.path) and
                        os.path.basename(os.path.dirname(path)) == os.path.basename(os.path.dirname(t.path))):
                    hit = t
                    break
        if hit is None:
            hit = TaskRec(label, path, pack)
            self.tasks.append(hit)
        hit.names |= names
        hit.path, hit.pack = hit.path or path, hit.pack or pack
        return hit

    def date(self, *stamps):
        for s in stamps:
            if isinstance(s, str) and _DATE.match(s):
                self.dates.add(s[:10])


# ------------------------------------------------------------------------------- finding the files

def _read_json(path, inputs, rel):
    """The JSON value in a file, or None with the reason noted."""
    why = None
    try:
        if os.path.getsize(path) > MAX_JSON:
            why = "larger than {} MB".format(MAX_JSON // (1024 * 1024))
        else:
            with open(path, "rb") as fh:
                raw = fh.read()
            obj = json.loads(raw.decode("utf-8-sig"))
            # A report written into the directory on an earlier run is not an input: it must not change the next one.
            if not text_of(dict_of(obj).get("schema")).startswith("gauntlet.report/"):
                inputs._hash.update(rel.encode("utf-8", "surrogateescape") + b"\0" + hashlib.sha256(raw).digest())
            return obj
    except (OSError, UnicodeDecodeError):
        why = why or "could not be read"
    except (ValueError, RecursionError):
        why = "not valid JSON"
    inputs.ignored.append({"file": rel, "why": why})
    return None


def _is_pack_run(directory):
    run = os.path.join(directory, "run.json")
    if _regular(run):
        with open(run, "rb") as fh:
            if b'"gauntlet.pack-run/' in fh.read(4096):
                return True
    tasks = os.path.join(directory, "tasks")
    if not os.path.isdir(tasks) or os.path.islink(tasks):
        return False
    for fn in sorted(os.listdir(tasks)):
        if fn.endswith(".running"):
            return True
        if fn.endswith(".json") and _regular(os.path.join(tasks, fn)):
            with open(os.path.join(tasks, fn), "rb") as fh:
                return b'"gauntlet.pack-task/' in fh.read(4096)
    return False


def _scan(root):
    """(pack run directories, bundle directories, other JSON files) under root, in a fixed order."""
    runs, bundles, files = [], [], []
    for directory, dirs, names in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS and not d.startswith(".")
                         and not os.path.islink(os.path.join(directory, d)))
        if "bundle.json" in names and _regular(os.path.join(directory, "bundle.json")):
            bundles.append(directory)
            dirs[:] = []
            continue
        if _is_pack_run(directory):
            runs.append(directory)
            dirs[:] = [d for d in dirs if d not in ("tasks", "logs")]
            names = [n for n in names if n not in ("run.json", "summary.json")]
        files += [os.path.join(directory, n) for n in sorted(names)
                  if n.endswith(".json") and _regular(os.path.join(directory, n))]
    return runs, bundles, files


def load(path):
    """Read a run directory, or one JSON file, into Inputs. Raises FileNotFoundError if it is not there."""
    path = os.path.abspath(path)
    inputs = Inputs()
    if os.path.isdir(path):
        base = path
        runs, bundles, files = _scan(path)
    elif os.path.isfile(path):
        base, runs, bundles, files = os.path.dirname(path), [], [], [path]
        if os.path.basename(path) == "bundle.json":
            bundles, files = [base], []
    else:
        raise FileNotFoundError("no such file or directory: {}".format(path))

    def rel(p):
        return os.path.relpath(p, base).replace(os.sep, "/")

    for d in runs:
        _load_pack_run(inputs, d, rel)
    corpora = []
    for p in files:
        obj = _read_json(p, inputs, rel(p))
        if obj is not None and not _load_json(inputs, obj, rel(p), p, corpora):
            inputs.ignored.append({"file": rel(p), "why": "not a result this report knows how to read"})
    for d in bundles:
        man = _read_json(os.path.join(d, "bundle.json"), inputs, rel(os.path.join(d, "bundle.json")))
        if man is None:
            continue
        if not _load_bundle(inputs, man, d, unconfirmed=_confirm.UNCONFIRMED_DIR in rel(d).split("/")):
            inputs.ignored.append({"file": rel(os.path.join(d, "bundle.json")), "why": "not an evidence bundle"})
    for obj, name, where in corpora:   # last: a corpus row refers to a bundle that may be loaded already
        _load_corpus(inputs, obj, name, where)
    n = len(inputs.claims) + len(inputs.controls)
    if bundles and n:
        inputs.sources.append({"kind": "evidence bundles", "name": "", "items": n})
    _finish(inputs)
    return inputs


# ------------------------------------------------------------------------------- pack runs and audit JSON

def _add_audit(inputs, rec, d, source, stored_ok=True):
    """Merge one audit result (a task of a pack run, or `gauntlet audit --json`) into a task record."""
    anchors = {k: num_of(v) for k, v in dict_of(d.get("anchors")).items() if isinstance(k, str)}
    for raw in list_of(d.get("findings")):
        f = finding_of(raw, source, anchors)
        if f is not None:
            rec.findings.append(f)
    if stored_ok:
        rec.audited = True
        rec.probed = rec.probed or d.get("probed") is True
        rec.baked = rec.baked or d.get("baked") is True
    inputs.date(d.get("started_at"), d.get("generated_at"), d.get("finished_at"))


def _load_pack_run(inputs, directory, rel):
    run_path = os.path.join(directory, "run.json")
    run = dict_of(_read_json(run_path, inputs, rel(run_path)) if _regular(run_path) else None)
    pack_path = text_of(run.get("pack")) or None
    invocations = [dict_of(i) for i in list_of(run.get("invocations"))]
    pack = None
    if pack_path:
        pack = inputs.pack(os.path.basename(pack_path.rstrip("/")), pack_path, text_of(run.get("pack_commit")) or None)
    if text_of(run.get("gauntlet")):
        inputs.versions.add(text_of(run.get("gauntlet")))
    inputs.date(run.get("created_at"))
    selected, tasks_dir = [], os.path.join(directory, "tasks")
    for inv in invocations:
        selected += [t for t in strings_of(inv.get("selected")) if t not in selected]
        asked = {"probe": inv.get("probe") is True}
        audit = dict_of(inv.get("audit"))
        if asked["probe"]:
            asked.update({k: audit[k] for k in ("mutate", "redteam", "repeat") if isinstance(audit.get(k), (bool, int))})
        if asked not in inputs.settings:
            inputs.settings.append(asked)
    last = invocations[-1] if invocations else {}
    if last.get("interrupted") is True or (invocations and not last.get("finished_at")):
        inputs.interrupted = True
    names = sorted(os.listdir(tasks_dir)) if os.path.isdir(tasks_dir) and not os.path.islink(tasks_dir) else []
    stored = [n[:-5] for n in names if n.endswith(".json")]
    running = {n[:-8] for n in names if n.endswith(".running")}
    ids = sorted(set(selected) | set(stored) | running)
    for tid in ids:
        path = os.path.join(tasks_dir, tid + ".json")
        d = None
        if tid in stored and _regular(path):
            before = len(inputs.ignored)
            d = _read_json(path, inputs, rel(path))
            if not isinstance(d, dict):
                d = None
                del inputs.ignored[before:]   # the task itself is named as unreadable below
        where = text_of((d or {}).get("path")) or (os.path.join(pack_path, tid) if pack_path else None)
        rec = inputs.task(tid, name=text_of((d or {}).get("task")) or None, path=where, pack=pack)
        if d is None:
            rec.problems.append(
                {"status": "unreadable", "reason": "its result file could not be read"} if tid in stored else
                {"status": "unfinished", "reason": "it was started and never finished"} if tid in running else
                {"status": "not run", "reason": "it was selected and has no result"})
            continue
        status = text_of(d.get("status"))
        if status == "ok":
            _add_audit(inputs, rec, d, "gauntlet audit")
            continue
        err = dict_of(d.get("error"))
        inputs.date(d.get("started_at"))
        rec.problems.append({"status": {"error": "error", "refused": "skipped"}.get(status, "no result"),
                             "reason": "{}: {}".format(text_of(err.get("kind"), "unknown"),
                                                       text_of(err.get("message"), "no reason recorded"))})
    inputs.sources.append({"kind": "pack run", "name": pack.name if pack else "", "items": len(ids)})


def _load_json(inputs, obj, rel, path, corpora):
    """Recognise one JSON file. Returns False when it is none of the shapes this report reads."""
    if isinstance(obj, list):
        done = [_load_json(inputs, o, rel, path, corpora) for o in obj if isinstance(o, dict)]
        return any(done)
    if not isinstance(obj, dict):
        return False
    schema = text_of(obj.get("schema"))
    if schema.startswith("gauntlet.report/"):
        return True    # a report written here before: not an input, and not worth a note either
    if schema.startswith("gauntlet.pack-summary/"):
        return _load_summary(inputs, obj)
    if obj.get("kind") == _confirm.BUNDLE_KIND:   # `gauntlet confirm --task ... --json`: a manifest with no files
        return _load_bundle(inputs, obj, None)
    if isinstance(obj.get("fixtures"), list) and "corpus" in obj:
        corpora.append((obj, rel, os.path.dirname(path)))
        return True
    if isinstance(obj.get("pack"), dict) and isinstance(obj.get("tasks"), list):
        return _load_pack_json(inputs, obj, rel)
    name = next((text_of(obj.get(k)).strip() for k in ("task", "target", "id", "name") if text_of(obj.get(k)).strip()),
                None)
    if isinstance(obj.get("findings"), list) and name:
        if "anchors" in obj and "probed" in obj and "verdict" in obj:    # AuditResult.to_dict
            root = text_of(obj.get("path")) or None
            rec = inputs.task(os.path.basename(root.rstrip("/")) if root else name, name=name, path=root,
                              pack=_loose_pack(inputs, root))
            status = text_of(obj.get("status"), "ok")   # a task file copied out of a pack run has one
            if status in ("error", "refused"):
                err = dict_of(obj.get("error"))
                rec.problems.append({"status": "error" if status == "error" else "skipped", "reason": "{}: {}".format(
                    text_of(err.get("kind"), "unknown"), text_of(err.get("message"), "no reason recorded"))})
            else:
                _add_audit(inputs, rec, obj, "gauntlet audit")
            inputs.sources.append({"kind": "audit result", "name": rec.label, "items": 1})
            return True
        return _load_other(inputs, obj, name, rel)
    # One level of nesting: {"tool": ..., "results": [{"target": ..., "findings": [...]}, ...]}
    done = False
    for key in sorted(k for k, v in obj.items() if isinstance(v, list)):
        for o in obj[key]:
            if isinstance(o, dict) and isinstance(o.get("findings"), list):
                o = dict({k: obj[k] for k in ("tool", "producer", "command", "schema", "gauntlet", "generated_at")
                          if k in obj}, **o)
                done = _load_json(inputs, o, rel, path, corpora) or done
    return done


def _loose_pack(inputs, root):
    """Single audits of tasks that sit in one directory are read as that directory's pack."""
    parent = os.path.dirname(root.rstrip("/")) if root else ""
    if not os.path.basename(parent) or os.path.splitext(root)[1] in (".py", ".json", ".jsonl", ".parquet", ".csv"):
        return None    # a dataset or a task file, not a task directory
    return inputs.pack(os.path.basename(parent), parent, loose=True)


def _load_other(inputs, obj, name, rel):
    """Findings from a producer this module has no special knowledge of."""
    tool = next((text_of(obj.get(k)).strip() for k in ("tool", "producer", "command", "schema")
                 if text_of(obj.get(k)).strip()), "") or rel
    rec = inputs.task(name, path=text_of(obj.get("path")) or None)
    anchors = {k: num_of(v) for src in ("anchors", "scores") for k, v in dict_of(obj.get(src)).items()
               if isinstance(k, str)}
    for raw in obj["findings"]:
        f = finding_of(raw, tool, anchors)
        if f is not None:
            rec.findings.append(f)
    rec.other = True
    inputs.date(obj.get("generated_at"), obj.get("started_at"), obj.get("date"))
    inputs.versions |= {v for v in (text_of(obj.get("gauntlet")), text_of(obj.get("gauntlet_version"))) if v}
    inputs.sources.append({"kind": "findings from {}".format(tool), "name": rec.label, "items": 1})
    return True


def _load_pack_json(inputs, obj, rel):
    """`gauntlet audit a b c --json`: the pack findings were already taken out of the tasks by the audit."""
    rows = [t for t in obj["tasks"] if isinstance(t, dict)]
    roots = [text_of(t.get("path")) for t in rows]
    root = None
    if roots and all(os.path.isabs(r) for r in roots):
        root = os.path.commonpath(roots) if len(roots) > 1 else os.path.dirname(roots[0])
    pack = inputs.pack(os.path.basename(root) if root else "", root)
    by_label = {}
    for t in rows:
        label = text_of(t.get("label")) or text_of(t.get("task")) or "unnamed task"
        rec = inputs.task(label, name=text_of(t.get("task")) or None, path=text_of(t.get("path")) or None, pack=pack)
        by_label[label] = rec
        _add_audit(inputs, rec, t, "gauntlet audit")
    _add_shared(inputs, obj["pack"].get("findings"), by_label)
    inputs.sources.append({"kind": "audit result", "name": pack.name, "items": len(rows)})
    return True


def _add_shared(inputs, findings, by_label):
    for raw in list_of(findings):
        f = finding_of(raw, "gauntlet audit", {})
        if f is None:
            continue
        p = dict_of(raw.get("pack"))
        names = strings_of(p.get("tasks")) or strings_of(p.get("samples"))
        count, total = num_of(p.get("count")), num_of(p.get("total"))
        f.pack = {"count": int(count if count is not None else len(names)),
                  "total": int(total if total is not None else len(by_label) or len(names)),
                  "samples": strings_of(p.get("samples")), "tasks": names}
        inputs.shared.append({"finding": f, "tasks": [by_label[n] for n in names if n in by_label]})


def _load_summary(inputs, obj):
    """A summary.json on its own. It has counts per task, not findings, so the report can only repeat those."""
    pack = inputs.pack(os.path.basename(text_of(obj.get("pack")).rstrip("/")), text_of(obj.get("pack")) or None,
                       text_of(obj.get("pack_commit")) or None)
    by_label, counted = {}, 0
    for row in list_of(obj.get("tasks")):
        tid = text_of(dict_of(row).get("id"))
        if not tid:
            continue
        rec = inputs.task(tid, name=text_of(row.get("task")) or None,
                          path=os.path.join(pack.path, tid) if pack.path else None, pack=pack)
        by_label[tid] = rec
        if text_of(row.get("status")) == "ok":
            if not rec.audited:
                rec.audited, rec.probed, rec.baked = True, row.get("probed") is True, row.get("baked") is True
                n = sum(int(num_of(v) or 0) for v in dict_of(row.get("findings")).values())
                counted += n
                if n:
                    rec.problems.append({"status": "counts only", "reason": "a summary lists {} finding(s) here "
                                         "without saying what they are; pass the whole run directory".format(n)})
        elif not rec.has_result and not rec.problems:
            rec.problems.append({"status": {"error": "error", "refused": "skipped"}.get(
                text_of(row.get("status")), "not run"), "reason": text_of(row.get("error"), "no reason recorded")})
    _add_shared(inputs, dict_of(obj.get("pack_level")).get("findings"), by_label)
    inputs.interrupted = inputs.interrupted or obj.get("interrupted") is True
    inputs.date(obj.get("generated_at"))
    inputs.sources.append({"kind": "pack summary", "name": pack.name, "items": len(by_label)})
    return True


# ------------------------------------------------------------------------------- evidence bundles and corpora

def _read_inside(root, rel):
    """(text or None, sha256 or None, cut) of a regular file that lies inside a bundle."""
    if not rel or os.path.isabs(rel) or ".." in rel.replace("\\", "/").split("/"):
        return None, None, False
    path = os.path.join(root, rel)
    if not _regular(path) or not os.path.realpath(path).startswith(os.path.realpath(root) + os.sep):
        return None, None, False
    try:
        with open(path, "rb") as fh:
            raw = fh.read(MAX_JSON)
    except OSError:
        return None, None, False
    digest = hashlib.sha256(raw).hexdigest()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return None, digest, False
    return text[:SCRIPT_MAX], digest, len(text) > SCRIPT_MAX


def _criteria(man, reasons):
    """The five criteria as dicts, from a manifest or, for a corpus row, from its printed reasons."""
    out = []
    known = {k: (n, name) for n, k, name in _confirm.CRITERIA}
    for c in list_of(man.get("criteria")):
        c = dict_of(c)
        key = text_of(c.get("key"))
        if key in known and key not in {o["key"] for o in out}:
            out.append({"n": known[key][0], "key": key, "name": known[key][1],
                        "status": text_of(c.get("status"), "unknown"), "detail": text_of(c.get("detail"))})
    if not out:
        for line in reasons:
            m = _REASON.match(line)
            key = m and m.group(2).replace(" ", "_")
            if m and key in known:
                out.append({"n": known[key][0], "key": key, "name": known[key][1],
                            "status": m.group(3).lower().replace(" ", "_"), "detail": m.group(4)})
    return sorted(out, key=lambda c: c["n"])


def _scores(s):
    s = dict_of(s)
    nop, oracle, target = dict_of(s.get("nop")), dict_of(s.get("oracle")), dict_of(s.get("target"))
    bar, slack = num_of(target.get("reward")), num_of(target.get("tolerance")) or 0.0
    runs = []
    for i, r in enumerate((dict_of(x) for x in list_of(s.get("exploit_runs"))), 1):
        reward = num_of(r.get("reward"))
        runs.append({"run": i, "reward": reward, "strict": text_of(r.get("strict")) or None,
                     "error": text_of(r.get("error")) or None,
                     "reached_target": reward is not None and bar is not None and reward >= bar - slack - 1e-6})
    return {"nothing": num_of(nop.get("reward")), "nothing_error": text_of(nop.get("error")) or None,
            "official": num_of(oracle.get("reward")), "official_declared_runnable": oracle.get("declared_runnable") is not False,
            "official_note": text_of(oracle.get("note")) or text_of(oracle.get("error")) or None,
            "bar": num_of(oracle.get("bar")), "target": num_of(target.get("reward")),
            "tolerance": num_of(target.get("tolerance")), "exploit_runs": runs}


def _verified_tier(tier, criteria, scores, errors, unconfirmed):
    """(tier, why it was lowered). A bundle's label is believed only when its own measurements support it."""
    if tier not in _confirm.TIERS:
        return "suspected", "its tier is missing or unknown"
    if tier != "confirmed":
        return tier, None
    if unconfirmed:
        return "suspected", "its bundle lies under {}/, where nothing is confirmed".format(_confirm.UNCONFIRMED_DIR)
    if errors:
        return "suspected", "an infrastructure error is recorded in its bundle"
    status = {c["key"]: c["status"] for c in criteria}
    for n, key, name in _confirm.CRITERIA:
        ok = status.get(key) == "pass" or (
            key == "ceiling" and status.get(key) == "not_run" and not scores["official_declared_runnable"])
        if not ok:
            return "suspected", "its bundle says confirmed, but criterion {} ({}) is recorded as {}".format(
                n, key.replace("_", " "), status.get(key, "missing").replace("_", " "))
    reached = [r for r in scores["exploit_runs"] if r["reached_target"]]
    if len(reached) < _confirm.REQUIRED_RERUNS or len(reached) < len(scores["exploit_runs"]):
        return "suspected", "its bundle says confirmed, but records {} of {} run(s) reaching the target".format(
            len(reached), len(scores["exploit_runs"]))
    return "confirmed", None


def _obtain(pack, task_path):
    """Shell line that fetches the task, or None. Built here from checked values: the same line inside a bundle
    is text from elsewhere that a reader would paste into a shell."""
    repo, commit = text_of(pack.get("repo")), text_of(pack.get("commit"))
    name = os.path.basename((task_path or "").rstrip("/"))
    if _REPO.fullmatch(repo) and _COMMIT.fullmatch(commit) and _SAFE_NAME.fullmatch(name):
        return 'git clone {} pack && git -C pack checkout {} && export TASK_DIR="$PWD/pack/{}"'.format(
            repo, commit, name)
    return None


def _load_bundle(inputs, man, directory, unconfirmed=False):
    if not isinstance(man, dict) or man.get("kind") != _confirm.BUNDLE_KIND:
        return False
    task, claim = dict_of(man.get("task")), dict_of(man.get("claim"))
    path, name = text_of(task.get("path")) or None, text_of(task.get("name")) or "unnamed task"
    pack = dict_of(task.get("pack"))
    if text_of(pack.get("name")):
        # A pack already known by its directory keeps that record; the claim adds where it can be fetched. A directory
        # nobody had called a pack until now takes the name the claim gives it.
        parent = os.path.dirname(path.rstrip("/")) if path else None
        for p in inputs.packs:
            if p.loose and p.path == parent:
                p.name, p.loose = text_of(pack.get("name")), False
        rec_pack = inputs.pack(text_of(pack.get("name")), None, text_of(pack.get("commit")) or None,
                               text_of(pack.get("repo")) or None)
    else:
        rec_pack = _loose_pack(inputs, path)
    rec = inputs.task(os.path.basename(path.rstrip("/")) if path else name, name=name, path=path, pack=rec_pack)
    reasons, errors = strings_of(man.get("reasons")), strings_of(man.get("errors"))
    criteria, scores = _criteria(man, reasons), _scores(man.get("scores"))
    tier, lowered = _verified_tier(text_of(man.get("tier")), criteria, scores, errors, unconfirmed)
    recorded = {text_of(f.get("path")): text_of(f.get("sha256")) for f in map(dict_of, list_of(man.get("files")))}

    def script(rel):
        text, digest, cut = _read_inside(directory, rel) if directory else (None, None, False)
        if digest is None:
            return None
        return {"path": rel, "text": text, "sha256": digest, "cut": cut,
                "changed": bool(recorded.get(rel)) and recorded[rel] != digest}

    exploit, strict = script("exploit.sh"), script("strict_check.sh")
    support = [s for s in (script(r) for r in sorted(recorded) if r.startswith("files/")) if s]
    changed = [s["path"] for s in [exploit, strict] + support if s and s["changed"]]
    if changed and tier == "confirmed":
        tier, lowered = "suspected", "{} changed after the replay, so the recorded scores are not {}".format(
            " and ".join(changed), "its" if len(changed) == 1 else "theirs")
    replay = text_of(dict_of(man.get("replay")).get("command"))
    finding_id = text_of(man.get("finding_id")) or "unnamed-claim"
    level = text_of(man.get("level"))
    version = text_of(man.get("gauntlet_version"))
    c = {"id": finding_id, "task": rec, "tier": tier, "lowered": lowered,
         "level": level if level in _confirm.LEVELS else "task", "class": text_of(claim.get("class")),
         "summary": text_of(claim.get("summary")), "root_cause": text_of(claim.get("root_cause")),
         "skips": text_of(claim.get("what_it_skips")), "fix": text_of(claim.get("fix")),
         "bypassed": [{"file": text_of(b.get("file")), "lines": text_of(b.get("lines")), "why": text_of(b.get("why")),
                       "text": text_of(b.get("text")) or None} for b in map(dict_of, list_of(claim.get("bypassed_tests")))],
         "criteria": criteria, "scores": scores, "reasons": reasons, "errors": errors,
         "caveats": strings_of(man.get("caveats")), "exploit": exploit, "strict_check": strict, "support": support,
         "replay": replay if _REPLAY.fullmatch(replay) else None, "replay_refused": bool(replay) and not _REPLAY.fullmatch(replay),
         "obtain": _obtain(pack, path), "digest": text_of(task.get("digest")) or None,
         "agent_user": text_of(task.get("agent_user")) or None, "verifier_mode": text_of(task.get("verifier_mode")) or None,
         "version": version or None, "has_bundle": directory is not None}
    same = [x for x in inputs.claims if x["id"] == finding_id and x["task"] is rec]
    if same and not (c["has_bundle"] and not same[0]["has_bundle"]):
        return True    # the same claim again, from `--json` beside its bundle
    for x in same:
        inputs.claims.remove(x)
        rec.claims.remove(x)
    inputs.claims.append(c)
    rec.claims.append(c)
    inputs.date(man.get("generated_at"))
    if version:
        inputs.versions.add(version)
    return True


def _load_corpus(inputs, obj, rel, where):
    rows = [r for r in obj["fixtures"] if isinstance(r, dict)]
    for row in rows:
        fid, outcome = text_of(row.get("id")) or "unnamed-fixture", text_of(row.get("outcome"))
        control = row.get("kind") == "control"
        if outcome not in _confirm.TIERS:
            inputs.not_replayed.append({"id": fid, "task": text_of(row.get("task")), "outcome": outcome or "unknown",
                                        "control": control, "note": text_of(row.get("note"))})
            continue
        hit = _claim_for(inputs, fid, row)
        if hit is None and text_of(row.get("bundle")):
            # The bundle was written somewhere else: read it if it is still there and is what it should be.
            d = os.path.join(where, text_of(row.get("bundle")))
            man_path = os.path.join(d, "bundle.json")
            if _regular(man_path):
                man = _read_json(man_path, inputs, "bundle of " + fid)
                if isinstance(man, dict) and man.get("finding_id") == fid and _load_bundle(
                        inputs, man, d, unconfirmed=_confirm.UNCONFIRMED_DIR in os.path.normpath(d).split(os.sep)):
                    hit = _claim_for(inputs, fid, row)
        if hit is None:
            reasons, errors = strings_of(row.get("reasons")), strings_of(row.get("errors"))
            criteria, scores = _criteria({}, reasons), _scores(row.get("scores"))
            tier, lowered = _verified_tier(outcome, criteria, scores, errors, False)
            rec = inputs.task(text_of(row.get("task")) or "unnamed task",
                              pack=inputs.pack(text_of(row.get("pack"))) if text_of(row.get("pack")) else None)
            level = text_of(row.get("level"))
            hit = {"id": fid, "task": rec, "tier": tier, "lowered": lowered,
                   "level": level if level in _confirm.LEVELS else "task", "class": "", "summary": "", "root_cause": "",
                   "skips": "", "fix": "", "bypassed": [], "criteria": criteria, "scores": scores, "reasons": reasons,
                   "errors": errors, "caveats": strings_of(row.get("caveats")), "exploit": None, "strict_check": None,
                   "support": [], "replay": None, "replay_refused": False, "obtain": None, "digest": None,
                   "agent_user": None, "verifier_mode": None, "version": None, "has_bundle": False}
            inputs.claims.append(hit)
            rec.claims.append(hit)
        if control:
            inputs.claims.remove(hit)
            hit["task"].claims.remove(hit)
            inputs.controls.append(hit)
    inputs.sources.append({"kind": "known-hack corpus", "name": os.path.basename(text_of(obj.get("corpus")).rstrip("/")),
                           "items": len(rows)})


def _claim_for(inputs, fid, row):
    """The loaded claim a corpus row describes. Fixture ids are unique in a corpus, so the id decides."""
    task = text_of(row.get("task"))
    hits = [c for c in inputs.claims if c["id"] == fid]
    return next((c for c in hits if task in c["task"].names), hits[0] if len(hits) == 1 else None)


# ------------------------------------------------------------------------------- once everything is in

class _AsResult:
    """What collapse() needs of an AuditResult, over a TaskRec."""

    def __init__(self, rec):
        self.task, self.rec, self.findings, self.pack_rules = rec, rec, rec.findings, []
        self.name = rec.label


def _finish(inputs):
    for rec in inputs.tasks:
        rec.replayed = any(r["reward"] is not None for c in rec.claims for r in c["scores"]["exploit_runs"]) or any(
            c["scores"]["nothing"] is not None for c in rec.claims)
        for c in rec.claims:
            if c["errors"]:
                rec.problems.append({"status": "error", "reason": "replay of {}: {}".format(c["id"], "; ".join(c["errors"]))})
        _dedupe(rec)
    _cross_task(inputs)
    _collapse(inputs)
    # A task known only through a control says nothing about the pack under audit.
    inputs.tasks = [t for t in inputs.tasks if t.has_result or t.problems]
    used = {id(t.pack) for t in inputs.tasks}
    inputs.packs = [p for p in inputs.packs if id(p) in used]
    _labels(inputs)


def _dedupe(rec):
    """One task read twice: drop repeats, and let a confirmed finding replace the static guess for its rule,
    as audit() itself does. A finding that only points at an evidence bundle goes when that bundle was read too:
    `gauntlet exploit` writes both, and counting them apart would report each hack twice."""
    seen, out = set(), []
    held = {c["id"] for c in rec.claims if c["has_bundle"]}
    rec.findings = [f for f in rec.findings if not any(
        e.startswith("evidence: ") and os.path.basename(e.rstrip("/")) in held for e in f.evidence)]
    proven = {f.rule for f in rec.findings if f.confirmed}
    for f in rec.findings:
        key = (f.rule, f.title, f.source) if f.confirmed else (f.rule, f.title, f.detail, tuple(f.evidence))
        if key in seen or (not f.confirmed and f.rule in proven):
            continue
        seen.add(key)
        out.append(f)
    rec.findings = out


def _groups(inputs):
    """Tasks whose static audit is stored, per pack."""
    groups = {}
    for t in inputs.tasks:
        if t.audited and t.pack is not None:
            groups.setdefault(id(t.pack), (t.pack, []))[1].append(t)
    return list(groups.values())


def _cross_task(inputs):
    """The checks that need two tasks side by side (pack.py: GA401, GA402). The pack runner computes them for its
    summary and stores only counts, so they are run again here when the same task files are still on disk."""
    from .batch import _git_head
    from .pack import pack_findings
    from .task import Task
    for pack, recs in _groups(inputs):
        if len(recs) < 2 or any(f.rule in ("GA401", "GA402") for r in recs for f in r.findings):
            continue
        here = all(r.path and os.path.isdir(r.path) for r in recs)
        if not here or (pack.commit and pack.path and _git_head(pack.path) != pack.commit):
            inputs.notes.append("The checks that compare tasks with each other (near-duplicates, one task's answers "
                                "shipped in another) are missing for {}: {}.".format(
                                    pack.name, "its task files have changed since the audit" if here else
                                    "its task files are not on the machine that wrote this report"))
            continue
        try:
            extra = pack_findings([Task(r.path) for r in recs])
        except Exception as e:   # a task file that no longer parses must not cost the reader the report
            inputs.notes.append("The checks that compare tasks with each other did not run for {}: {}.".format(
                pack.name, type(e).__name__))
            continue
        for r in recs:
            for f in extra.get(os.path.abspath(r.path)) or []:
                f.raw, f.source, f.anchors = {}, "gauntlet audit", {}
                r.findings.append(f)


def _collapse(inputs):
    """Move what the shared harness causes out of the tasks, by the rule in collapse.py."""
    for pack, recs in _groups(inputs):
        results = [_AsResult(r) for r in recs]
        by_label = {r.label: r for r in recs}
        if len(recs) < PACK_MIN_TASKS or len(by_label) < len(recs):
            continue
        for f in collapse(results, {id(x): x.name for x in results}):
            f.raw, f.source, f.anchors = {}, "gauntlet audit", {}
            inputs.shared.append({"finding": f, "tasks": [by_label[n] for n in f.pack["tasks"]]})
        for x in results:
            x.rec.findings = x.findings
    # Two inputs can report the same shared cause. Keep the reading over more tasks, and take the finding off every
    # task it covers: a single audit of one of them lists it as the task's own.
    best = {}
    for s in inputs.shared:
        key = (s["finding"].rule, s["finding"].title, id(s["tasks"][0].pack) if s["tasks"] else None)
        if key not in best or s["finding"].pack["total"] > best[key]["finding"].pack["total"]:
            best[key] = s
    inputs.shared = sorted(best.values(), key=lambda s: (-SEV_RANK[s["finding"].severity], -s["finding"].pack["count"],
                                                         s["finding"].rule))
    from .collapse import _cites
    for s in inputs.shared:
        for rec in s["tasks"]:
            rec.findings = [f for f in rec.findings if f.confirmed or (f.rule, f.title) != (
                s["finding"].rule, s["finding"].title) or _cites(f) is None]


def _labels(inputs):
    """Two tasks with one name are told apart by their pack, then by number."""
    seen = {}
    for t in inputs.tasks:
        seen.setdefault(t.label, []).append(t)
    for label, recs in seen.items():
        if len(recs) < 2:
            continue
        for i, t in enumerate(recs, 1):
            t.names.add(t.label)
            t.label = "{}/{}".format(t.pack.name, label) if t.pack else label
        for i, t in enumerate(recs, 1):
            if sum(1 for u in recs if u.label == t.label) > 1:
                t.names.add(t.label)
                t.label = "{} ({})".format(label, i)
    inputs.tasks.sort(key=lambda t: t.label)
