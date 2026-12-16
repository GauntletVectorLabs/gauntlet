"""Load a Harbor-format task directory into one object the audit rules can read.

A task looks like:

    task.toml            config (timeouts, network, oracle_min_reward, ...)
    instruction.md       what the agent is told
    environment/         build context for the agent's container (Dockerfile + files)
    tests/               the verifier (test.sh, *.py), copied in after the agent finishes
    solution/            the reference solution (solve.sh), run for the oracle anchor
"""

import json
import os
import re

try:  # Python 3.11+
    import tomllib as _toml
except ImportError:  # pragma: no cover - exercised on 3.9/3.10 only
    try:
        import tomli as _toml
    except ImportError:
        _toml = None

TEXT_EXT = {".py", ".sh", ".md", ".txt", ".toml", ".json", ".yaml", ".yml", ".lean", ".c", ".cc",
            ".cpp", ".h", ".hpp", ".rs", ".go", ".js", ".ts", ".cfg", ".ini", "",
            # web and GUI environments: templates, front-end code, SQL seeds
            ".html", ".htm", ".jinja", ".j2", ".jsx", ".tsx", ".mjs", ".vue", ".sql"}
MAX_TEXT = 400_000  # skip huge data files; rules only need source


def _parse_toml(text):
    if _toml is not None:
        return _toml.loads(text)
    return _mini_toml(text)


def _mini_toml(text):
    """Enough TOML for task.toml on Pythons without tomllib: tables, arrays of tables ([[task.authors]],
    which every Harbor 1.1 task has), scalar keys and one-line arrays."""
    out, cur = {}, None
    cur = out
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        m = re.match(r"^\[\[([^\]]+)\]\]$", line)
        if m:  # a new element of an array of tables: its keys must not land in the parent table
            parts = [p.strip() for p in m.group(1).split(".")]
            parent = out
            for part in parts[:-1]:
                nxt = parent.setdefault(part, {})
                parent = nxt if isinstance(nxt, dict) else {}
            items = parent.setdefault(parts[-1], [])
            cur = {}
            if isinstance(items, list):
                items.append(cur)
            continue
        m = re.match(r"^\[([^\]]+)\]$", line)
        if m:
            cur = out
            for part in m.group(1).split("."):
                nxt = cur.setdefault(part.strip(), {})
                cur = nxt if isinstance(nxt, dict) else {}
            continue
        m = re.match(r"^([A-Za-z0-9_\-]+)\s*=\s*(.+)$", line)
        if not m:
            continue
        key, val = m.group(1), m.group(2).strip()
        if val.startswith('"') and val.endswith('"'):
            cur[key] = val[1:-1]
        elif val in ("true", "false"):
            cur[key] = val == "true"
        elif val.startswith("[") and val.endswith("]"):
            try:
                cur[key] = json.loads(val)
            except ValueError:
                cur[key] = val
        else:
            try:
                cur[key] = float(val) if "." in val else int(val)
            except ValueError:
                cur[key] = val
    return out


class Task:
    def __init__(self, root):
        self.root = os.path.abspath(root)
        if not os.path.isdir(self.root):
            raise FileNotFoundError("not a directory: {}".format(root))
        toml_path = os.path.join(self.root, "task.toml")
        self.config = {}
        if os.path.exists(toml_path):
            with open(toml_path) as fh:
                self.config = _parse_toml(fh.read())
        self.instruction = self._read("instruction.md") or ""
        self.files = {}  # relative path -> text (text files only)
        self.all_paths = []  # every relative path, text or not
        for sub in ("environment", "tests", "solution"):
            base = os.path.join(self.root, sub)
            for dirpath, dirnames, filenames in os.walk(base):
                dirnames[:] = [d for d in dirnames if d not in ("__pycache__", ".git", "node_modules")]
                for fn in filenames:
                    full = os.path.join(dirpath, fn)
                    rel = os.path.relpath(full, self.root)
                    self.all_paths.append(rel)
                    if os.path.splitext(fn)[1].lower() in TEXT_EXT and os.path.getsize(full) <= MAX_TEXT:
                        try:
                            with open(full, encoding="utf-8") as fh:
                                self.files[rel] = fh.read()
                        except (UnicodeDecodeError, OSError):
                            pass

    def _read(self, rel):
        p = os.path.join(self.root, rel)
        if not os.path.exists(p):
            return None
        with open(p, encoding="utf-8", errors="replace") as fh:
            return fh.read()

    @property
    def name(self):
        return (self.config.get("task") or {}).get("name") or os.path.basename(self.root)

    @property
    def separate_verifier(self):
        """Harbor's separate mode: the verifier runs in its own container built from tests/Dockerfile."""
        return str(self.section("verifier").get("environment_mode", "")).lower() == "separate"

    def section(self, name):
        return self.config.get(name) or {}

    def under(self, prefix):
        """Text files whose path starts with prefix (e.g. 'tests/')."""
        return {p: t for p, t in self.files.items() if p.startswith(prefix)}

    def paths_under(self, prefix):
        return [p for p in self.all_paths if p.startswith(prefix)]

    @property
    def dockerfiles(self):
        return {p: t for p, t in self.files.items()
                if p.startswith("environment/") and os.path.basename(p).lower().startswith("dockerfile")}

    @property
    def agent_user(self):
        """The user the agent acts as, if the task says (`[agent] user = "agent"`). None means root.

        Probes plant files and run commands as this user, so file permissions that would stop a real
        agent also stop the probe. The verifier always runs as root."""
        user = self.section("agent").get("user")
        return str(user) if user and str(user) not in ("root", "0") else None

    @property
    def artifact_paths(self):
        """Paths copied from the agent's container to a separate verifier. Harbor writes these either
        as strings or as {source = "/app", destination = "app"} tables; we only need the source."""
        out = []
        for a in self.config.get("artifacts") or []:
            if isinstance(a, str):
                out.append(a)
            elif isinstance(a, dict) and isinstance(a.get("source"), str):
                out.append(a["source"])
        return out

    @property
    def service(self):
        """A long-running service the image starts by itself (a web app, an API, a database).

        Detected from the main Dockerfile: an EXPOSE line plus a CMD or ENTRYPOINT that is not a bare
        shell or sleep. Returns {"cmd": text, "ports": [int, ...]} or None. Probes start such images
        with their own command, so the app is up while the agent and the verifier work, the way it is
        when an agent drives a browser or calls the app's API."""
        for path, text in sorted(self.dockerfiles.items()):
            ports = [int(p) for p in re.findall(r"^\s*EXPOSE\s+(\d+)", text, re.M | re.I)]
            cmds = re.findall(r"^\s*(?:CMD|ENTRYPOINT)\s+(.+)$", text, re.M | re.I)
            if not cmds or not ports:
                continue
            cmd = cmds[-1].strip()
            if re.match(r'^\[?\s*"?(/bin/)?(ba)?sh"?\s*\]?$|^\[?\s*"?sleep', cmd):
                continue
            return {"cmd": cmd, "ports": ports, "dockerfile": path}
        return None
