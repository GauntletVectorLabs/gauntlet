"""GitHub integration: verify webhooks, find the tasks a pull request touched, check them out,
and report the decision back as a commit status. Standard library only (urllib, hmac, git).

Flow for a pull request (opened / synchronize / reopened):

  1. The API verifies `X-Hub-Signature-256`, an HMAC-SHA256 of the raw body under the shared
     webhook secret, compared in constant time. Unsigned or mis-signed requests are rejected.
  2. It enqueues one *fan-out* job for (repo, PR, head sha) and answers 202 at once: GitHub
     gives a webhook 10 seconds, a checkout can take longer.
  3. A worker runs the fan-out: lists the PR's changed files (PR files API, when a token is
     configured) or, with no token, takes every directory matching the tasks glob (default
     `tasks/*`) that contains a task.toml; shallow-fetches the head sha (sparse when the changed
     directories are known); packs each task directory into a deterministic tarball; enqueues one
     audit job per task; and posts a `pending` status for each.
  4. Each audit job posts its own status (context `gauntlet-gate/<task path>`), and the last one
     to finish posts the aggregate status (context `gauntlet-gate`) that branch protection can
     require.

Security notes. The clone URL must be https on an allowed host (default github.com): git's
`ext::` and `file://` transports run commands or read local files, so GIT_ALLOW_PROTOCOL pins
https. The token reaches git through GIT_CONFIG_* environment variables (git >= 2.31), never
the command line or the remote URL, so it cannot show up in `ps` or in git's error messages.
Global and system git config are ignored, LFS smudging is off, prompts are disabled. Paths
from the PR files API are attacker-chosen file names; they are validated before use and every
git call takes an argument list (no shell). A checked-out task still goes through the same
tarball extraction and symlink checks as an upload.
"""

import base64
import fnmatch
import glob
import hashlib
import hmac
import json
import logging
import os
import re
import subprocess
import urllib.error
import urllib.request

log = logging.getLogger("gauntlet.gate")

PR_ACTIONS = ("opened", "synchronize", "reopened")
STATES = ("success", "failure", "error", "pending")
DEFAULT_STATUS_MAP = {"PASS": "success", "FAIL": "failure", "QUARANTINE": "failure"}
_SHA = re.compile(r"^[0-9a-f]{40}([0-9a-f]{24})?$")
_REPO = re.compile(r"^[A-Za-z0-9_.-]{1,100}/[A-Za-z0-9_.-]{1,100}$")
_PATH = re.compile(r"^[A-Za-z0-9_.@+=,-]+(/[A-Za-z0-9_.@+=,-]+)*$")


class GitHubError(Exception):
    pass


class CheckoutError(GitHubError):
    pass


def safe_rel_path(path):
    """True for a plain relative path: no absolute paths, no '..', no odd characters."""
    return bool(path) and len(path) <= 512 and bool(_PATH.match(path)) and ".." not in path.split("/")


class GitHubConfig:
    """Deployment settings, usually from the environment:

    GAUNTLET_GITHUB_TOKEN       token for the PR files API, private checkouts and commit statuses
    GAUNTLET_GITHUB_API         API base URL (default https://api.github.com; GHES: https://HOST/api/v3)
    GAUNTLET_GITHUB_HOSTS       comma-separated hosts clone URLs may use (default github.com)
    GAUNTLET_GATE_TASKS_GLOB    which directories are tasks (default tasks/*)
    GAUNTLET_GITHUB_CONTEXT     commit status context prefix (default gauntlet-gate)
    GAUNTLET_GITHUB_STATUS_MAP  JSON, e.g. {"QUARANTINE": "pending"}; FAIL and QUARANTINE can never
                                map to success
    GAUNTLET_GATE_PUBLIC_URL    base URL for links from a status to the report (optional)
    """

    def __init__(self, token=None, api_url="https://api.github.com", hosts=("github.com",), tasks_glob="tasks/*",
                 context="gauntlet-gate", status_map=None, public_url=None, timeout=10.0):
        self.token = token or None
        self.api_url = api_url.rstrip("/")
        self.hosts = tuple(h.lower() for h in hosts)
        self.tasks_glob = tasks_glob.strip("/")
        self.context = context
        self.status_map = dict(DEFAULT_STATUS_MAP)
        self.status_map.update(status_map or {})
        for decision, state in self.status_map.items():
            if decision not in DEFAULT_STATUS_MAP or state not in STATES:
                raise ValueError("bad status map entry {}: {}".format(decision, state))
            if decision != "PASS" and state == "success":
                raise ValueError("{} cannot map to success: only PASS may turn a check green".format(decision))
        self.public_url = public_url.rstrip("/") if public_url else None
        self.timeout = timeout
        if not self.api_url.startswith("https://"):
            raise ValueError("GAUNTLET_GITHUB_API must be an https URL")

    @classmethod
    def from_env(cls, env=None):
        env = os.environ if env is None else env
        raw_map = env.get("GAUNTLET_GITHUB_STATUS_MAP")
        return cls(token=env.get("GAUNTLET_GITHUB_TOKEN"),
                   api_url=env.get("GAUNTLET_GITHUB_API") or "https://api.github.com",
                   hosts=[h.strip() for h in (env.get("GAUNTLET_GITHUB_HOSTS") or "github.com").split(",")
                          if h.strip()],
                   tasks_glob=env.get("GAUNTLET_GATE_TASKS_GLOB") or "tasks/*",
                   context=env.get("GAUNTLET_GITHUB_CONTEXT") or "gauntlet-gate",
                   status_map=json.loads(raw_map) if raw_map else None,
                   public_url=env.get("GAUNTLET_GATE_PUBLIC_URL"))


# ---------------------------------------------------------------------------- webhooks

def verify_signature(secret, body, header):
    """Check GitHub's X-Hub-Signature-256 header ("sha256=<hex>") in constant time."""
    if not secret or not header or not isinstance(header, str) or not header.startswith("sha256="):
        return False
    key = secret.encode() if isinstance(secret, str) else secret
    expected = "sha256=" + hmac.new(key, body, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected.encode(), header.strip().encode())


def sign(secret, body):
    """The header value GitHub would send (for tests and local replays)."""
    key = secret.encode() if isinstance(secret, str) else secret
    return "sha256=" + hmac.new(key, body, hashlib.sha256).hexdigest()


class PullRequestEvent:
    def __init__(self, action, repo, clone_url, number, head_sha, head_ref, base_sha, base_ref):
        self.action, self.repo, self.clone_url, self.number = action, repo, clone_url, number
        self.head_sha, self.head_ref, self.base_sha, self.base_ref = head_sha, head_ref, base_sha, base_ref

    def job_id(self):
        """Deterministic: a redelivered webhook maps to the job it already created."""
        key = "{}#{}@{}".format(self.repo, self.number, self.head_sha)
        return "ghpr-" + hashlib.sha256(key.encode()).hexdigest()[:40]

    def to_payload(self):
        return {"kind": "github-pr", "repo": self.repo, "clone_url": self.clone_url, "pr": self.number,
                "sha": self.head_sha, "ref": self.head_ref, "base_sha": self.base_sha, "base_ref": self.base_ref}


def parse_pull_request(payload, actions=PR_ACTIONS):
    """A PullRequestEvent for the actions we gate on, else None. Raises ValueError if malformed."""
    if not isinstance(payload, dict) or payload.get("action") not in actions:
        return None
    pr = payload.get("pull_request") or {}
    repo = payload.get("repository") or {}
    head, base = pr.get("head") or {}, pr.get("base") or {}
    full_name, clone_url = repo.get("full_name"), repo.get("clone_url")
    number, sha = pr.get("number", payload.get("number")), head.get("sha")
    if not isinstance(full_name, str) or not _REPO.match(full_name):
        raise ValueError("pull_request event without a valid repository.full_name")
    if not isinstance(sha, str) or not _SHA.match(sha):
        raise ValueError("pull_request event without a valid head sha")
    if isinstance(number, bool) or not isinstance(number, int) or number < 1:
        raise ValueError("pull_request event without a valid number")
    if not isinstance(clone_url, str):
        raise ValueError("pull_request event without repository.clone_url")
    base_sha = base.get("sha") if isinstance(base.get("sha"), str) and _SHA.match(base.get("sha")) else None
    head_ref = str(head.get("ref") or "")[:255] or None
    base_ref = str(base.get("ref") or "")[:255] or None
    return PullRequestEvent(payload["action"], full_name, clone_url, number, sha, head_ref, base_sha, base_ref)


def clone_url_allowed(url, hosts, allow_file=False):
    if allow_file and isinstance(url, str) and url.startswith("file://"):
        return True
    m = re.match(r"^https://([A-Za-z0-9.-]+)(:\d+)?/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+?(\.git)?/?$", url or "")
    return bool(m) and m.group(1).lower() in hosts


# ---------------------------------------------------------------------------- task directories

def task_dirs_from_files(files, pattern="tasks/*"):
    """Map changed file paths to the task directories (matching `pattern`) that contain them.

    The glob has one path segment per level and is matched against the first that many
    segments of each path ("tasks/*" -> tasks/foo for tasks/foo/tests/test.sh).
    """
    pattern = pattern.strip("/")
    depth = len(pattern.split("/"))
    out = set()
    for f in files:
        parts = str(f).strip("/").split("/")
        if len(parts) <= depth:
            continue
        cand = "/".join(parts[:depth])
        if fnmatch.fnmatchcase(cand, pattern) and safe_rel_path(cand):
            out.add(cand)
    return sorted(out)


def is_task_dir(root, rel):
    full = os.path.join(root, *rel.split("/"))
    toml = os.path.join(full, "task.toml")
    real_root = os.path.realpath(root)
    return (os.path.isdir(full) and not os.path.islink(full) and os.path.isfile(toml) and not os.path.islink(toml)
            and os.path.realpath(full).startswith(real_root + os.sep))


def find_task_dirs(root, pattern="tasks/*"):
    """Every directory under root matching the glob that holds a task.toml (relative, sorted)."""
    out = []
    for full in glob.glob(os.path.join(root, *pattern.strip("/").split("/"))):
        rel = os.path.relpath(full, root).replace(os.sep, "/")
        if safe_rel_path(rel) and is_task_dir(root, rel):
            out.append(rel)
    return sorted(out)


# ---------------------------------------------------------------------------- REST calls

def _request(cfg, method, url, body=None, urlopen=None):
    if not cfg.token:
        raise GitHubError("no GitHub token configured")
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method, headers={
        "Authorization": "Bearer " + cfg.token, "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28", "User-Agent": "gauntlet-gate",
        "Content-Type": "application/json"})
    opener = urlopen or urllib.request.urlopen
    try:
        with opener(req, timeout=cfg.timeout) as resp:
            raw = resp.read()
            return json.loads(raw) if raw else None
    except urllib.error.HTTPError as e:
        raise GitHubError("GitHub API {} {} returned HTTP {}".format(method, url.split("?")[0], e.code))
    except (urllib.error.URLError, OSError, ValueError) as e:
        raise GitHubError("GitHub API {} {} failed: {}".format(method, url.split("?")[0], type(e).__name__))


def list_pr_files(cfg, repo, number, urlopen=None, max_pages=30):
    """Changed file names in a PR (GitHub returns at most 3000). Renames include the old name."""
    if not _REPO.match(repo):
        raise GitHubError("bad repository name")
    files = []
    for page in range(1, max_pages + 1):
        batch = _request(cfg, "GET", "{}/repos/{}/pulls/{}/files?per_page=100&page={}".format(
            cfg.api_url, repo, int(number), page), urlopen=urlopen) or []
        for f in batch:
            for key in ("filename", "previous_filename"):
                if isinstance(f.get(key), str):
                    files.append(f[key])
        if len(batch) < 100:
            break
    return files


def status_description(decision, summary):
    prefix = {"PASS": "Passed", "FAIL": "Rejected", "QUARANTINE": "Held for human review"}.get(decision, decision)
    text = "{}: {}".format(prefix, " ".join(str(summary or "").split()))
    return text if len(text) <= 140 else text[:137] + "..."


def post_status(cfg, repo, sha, decision, summary, context, target_url=None, urlopen=None, state=None):
    """POST a commit status. Best effort: logs and returns False on failure, never raises."""
    if not cfg.token:
        return False
    if not _REPO.match(repo or "") or not _SHA.match(sha or ""):
        log.warning("not posting a status: bad repo or sha")
        return False
    state = state or cfg.status_map.get(decision, "failure")
    description = "Audit queued" if state == "pending" and decision == "PASS" else status_description(decision, summary)
    body = {"state": state, "description": description, "context": context[:255]}
    if target_url:
        body["target_url"] = target_url
    try:
        _request(cfg, "POST", "{}/repos/{}/statuses/{}".format(cfg.api_url, repo, sha), body, urlopen=urlopen)
        return True
    except GitHubError as e:
        log.warning("commit status not posted: %s", e)
        return False


# ---------------------------------------------------------------------------- checkout

def git_env(token=None, host="github.com", allow_file=False):
    keep = ("PATH", "HOME", "LANG", "LC_ALL", "TMPDIR", "SYSTEMROOT", "SSL_CERT_FILE", "SSL_CERT_DIR",
            "HTTPS_PROXY", "https_proxy", "NO_PROXY", "no_proxy")
    env = {k: os.environ[k] for k in keep if k in os.environ}
    env.update({"GIT_TERMINAL_PROMPT": "0", "GIT_ASKPASS": "", "GIT_CONFIG_NOSYSTEM": "1",
                "GIT_CONFIG_GLOBAL": os.devnull, "GIT_ALLOW_PROTOCOL": "https:file" if allow_file else "https",
                "GIT_LFS_SKIP_SMUDGE": "1"})
    if token:
        basic = base64.b64encode("x-access-token:{}".format(token).encode()).decode()
        env.update({"GIT_CONFIG_COUNT": "1", "GIT_CONFIG_KEY_0": "http.https://{}/.extraheader".format(host),
                    "GIT_CONFIG_VALUE_0": "Authorization: Basic " + basic})
    return env


def checkout(clone_url, sha, dest, token=None, paths=None, pr=None, hosts=("github.com",), allow_file=False,
             timeout=180, run=subprocess.run):
    """Shallow-fetch one commit into `dest` (sparse to `paths` when given) and check it out."""
    if not clone_url_allowed(clone_url, hosts, allow_file):
        raise CheckoutError("clone URL not allowed (https on {} only)".format(", ".join(hosts)))
    if not _SHA.match(sha or ""):
        raise CheckoutError("head sha must be a full hex commit id")
    for p in paths or []:
        if not safe_rel_path(p):
            raise CheckoutError("refusing unsafe path {!r}".format(p[:80]))
    host = re.match(r"^https://([^/:]+)", clone_url)
    env = git_env(token, host.group(1) if host else "github.com", allow_file)

    def git(*args):
        try:
            r = run(["git"] + list(args), cwd=dest, env=env, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            raise CheckoutError("git {} timed out after {}s".format(args[0], timeout))
        if r.returncode != 0:
            err = (r.stderr or "").strip()
            if token:
                err = err.replace(token, "***")
            raise CheckoutError("git {} failed: {}".format(args[0], err[-300:]))
        return (r.stdout or "").strip()

    os.makedirs(dest, exist_ok=True)
    git("init", "-q")
    git("remote", "add", "origin", clone_url)
    if paths:
        git("config", "core.sparseCheckout", "true")
        with open(os.path.join(dest, ".git", "info", "sparse-checkout"), "w") as fh:
            fh.write("".join("/{}/\n".format(p) for p in paths))
    try:
        git("fetch", "--depth", "1", "--no-tags", "origin", sha)
    except CheckoutError:
        if not pr:
            raise
        git("fetch", "--depth", "1", "--no-tags", "origin", "refs/pull/{}/head".format(int(pr)))
    git("-c", "advice.detachedHead=false", "checkout", "-q", "--detach", "FETCH_HEAD")
    head = git("rev-parse", "HEAD")
    if head != sha:
        raise CheckoutError("fetched {} but the event named {}".format(head[:12], sha[:12]))
    return dest
