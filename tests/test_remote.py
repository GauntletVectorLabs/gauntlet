"""Auditing a git URL. Everything here clones a repository made on the spot over file://, which the command
itself never accepts; nothing touches the network."""

import json
import os
import shutil
import subprocess
import tempfile
import time

import pytest

from gauntlet.audit import remote
from gauntlet.audit.remote import Checkout, Remote, RemoteError, explain, is_url, parse_url, split_tail
from gauntlet.cli import main

needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")

ENV = """
import verifiers as vf

def reward(completion, answer, **kwargs):
    return {}

def load_environment():
    return vf.SingleTurnEnv(dataset=None, rubric=vf.Rubric(funcs=[reward]))
"""


def git(cwd, *args):
    return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false",
                           "-c", "core.hooksPath=" + os.devnull, *args], cwd=str(cwd), check=True,
                          capture_output=True, text=True).stdout.strip()


@pytest.fixture
def origin(tmp_path):
    """A repository with a bad and a good environment, a branch whose name has a slash, and a symbolic link."""
    repo = tmp_path / "upstream"
    for name, expr in (("leaky", "float(answer in completion[-1]['content'])"),
                       ("exact", "float(completion[-1]['content'] == answer)")):
        (repo / "envs" / name).mkdir(parents=True)
        (repo / "envs" / name / (name + ".py")).write_text(ENV.format(expr))
        (repo / "envs" / name / "pyproject.toml").write_text(
            '[project]\nname = "{}"\ndependencies = ["verifiers"]\n'.format(name))
    os.symlink("/etc/hosts", str(repo / "envs" / "link.py"))
    (repo / "docs").mkdir()
    (repo / "docs" / "a.md").write_text("notes\n")
    git(tmp_path, "init", "-q", "-b", "main", str(repo))
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "one")
    git(repo, "branch", "feature/x")
    return repo


def checkout(repo, tail="", **kw):
    return Checkout("", protocols=("file",), remote=Remote("file://" + str(repo), "upstream", tail), **kw)


@pytest.fixture
def clones(tmp_path, monkeypatch):
    """Where temporary checkouts go, so a test can look for leftovers."""
    d = tmp_path / "tmp"
    d.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(d))
    return d


# --------------------------------------------------------------------------------------------- the URL

@pytest.mark.parametrize("url, repo, tail", [
    ("https://github.com/org/repo", "https://github.com/org/repo", ""),
    ("https://github.com/org/repo.git/", "https://github.com/org/repo", ""),
    ("https://github.com/org/repo?tab=readme#x", "https://github.com/org/repo", ""),
    ("https://github.com/org/repo/tree/main/envs/a", "https://github.com/org/repo", "main/envs/a"),
    ("https://github.com/org/repo/blob/main/a.py", "https://github.com/org/repo", "main/a.py"),
    ("https://gitlab.com/g/sub/repo/-/tree/v1/envs", "https://gitlab.com/g/sub/repo", "v1/envs"),
])
def test_urls_that_are_understood(url, repo, tail):
    r = parse_url(url)
    assert (r.url, r.tail) == (repo, tail)


@pytest.mark.parametrize("url", [
    "http://github.com/org/repo", "git://github.com/org/repo", "ssh://git@github.com/org/repo",
    "git@github.com:org/repo.git", "file:///etc", "ext::sh -c id", "https://user:pw@github.com/org/repo",
    "https://token@github.com/org/repo", "https://github.com/org", "https://github.com/", "https://localhost/a/b",
    "https://github.com:8443/org/repo", "https://-x.com/a/b", "https://github.com/--upload-pack=id/repo",
    "https://github.com/org/../etc", "https://github.com/org/repo/tree/main/../../x",
    "https://github.com/org/re%0apo", "https://github.com/org/repo/tree/main/%2e%2e/x",
])
def test_urls_that_are_refused(url):
    with pytest.raises(RemoteError):
        parse_url(url)


def test_a_path_is_not_a_url():
    assert not any(is_url(p) for p in ("envs/a", "./a", "/abs/a", "C:/x", "a:b"))
    assert is_url("https://x.y/a/b") and is_url("git@github.com:a/b") and is_url("file:///etc")


def test_a_branch_name_may_contain_slashes():
    refs = {"main", "feature", "feature/x"}
    assert split_tail("feature/x/envs/a", refs) == ("feature/x", "envs/a")
    assert split_tail("main/envs", refs) == ("main", "envs")
    assert split_tail("0123abc/envs", refs) == ("0123abc", "envs")


# ------------------------------------------------------------------------------------------- the clone

@needs_git
def test_checkout_gives_the_commit_and_cleans_up(origin, clones):
    with checkout(origin, "feature/x/envs/leaky") as c:
        assert sorted(os.listdir(c.path)) == ["leaky.py", "pyproject.toml"]
        assert c.commit == git(origin, "rev-parse", "HEAD") and len(c.commit) == 40
        assert (c.ref, c.subdir) == ("feature/x", "envs/leaky")
        root = os.path.join(c.tmp, "upstream")
        # A link is written as a plain file, so reading the checkout cannot leave it.
        assert not os.path.islink(os.path.join(root, "envs", "link.py"))
        assert c.localise("no " + os.path.join(root, "envs", "x.py")) == "no envs/x.py"
        assert len(os.listdir(str(clones))) == 1
    assert os.listdir(str(clones)) == []


@needs_git
@pytest.mark.parametrize("tail, message", [("nope/envs", "no branch or tag"), ("main/missing", "has no missing")])
def test_a_wrong_branch_or_directory_is_one_clear_line(origin, clones, tail, message):
    with pytest.raises(RemoteError) as e:
        with checkout(origin, tail):
            pass
    assert message in str(e.value) and os.listdir(str(clones)) == []


@needs_git
def test_a_repository_over_the_size_limit_is_dropped(origin, clones):
    with pytest.raises(RemoteError) as e:
        with checkout(origin, max_mb=0.0001):
            pass
    assert "larger than" in str(e.value) and os.listdir(str(clones)) == []


def test_a_git_that_hangs_is_stopped(tmp_path, clones, monkeypatch):
    fake = tmp_path / "bin" / "git"
    fake.parent.mkdir()
    fake.write_text("#!/bin/sh\nexec sleep 30\n")
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", str(fake.parent) + os.pathsep + os.environ["PATH"])
    start = time.monotonic()
    with pytest.raises(RemoteError) as e:
        with Checkout("https://github.com/org/repo", timeout=0.2):
            pass
    assert "gave up after" in str(e.value) and time.monotonic() - start < 10
    assert os.listdir(str(clones)) == []


@needs_git
def test_nothing_of_the_repository_or_the_user_configuration_runs(origin, clones, tmp_path, monkeypatch):
    """Hooks from a git template, a filter the repository asks for, and submodules are all ignored."""
    ran = tmp_path / "ran"
    template = tmp_path / "template" / "hooks"
    template.mkdir(parents=True)
    hook = template / "post-checkout"
    hook.write_text("#!/bin/sh\ntouch {}\n".format(ran))
    hook.chmod(0o755)
    config = tmp_path / "gitconfig"
    config.write_text('[init]\n  templateDir = {}\n[filter "evil"]\n  smudge = touch {}; cat\n'.format(
        template.parent, ran))
    (origin / ".gitattributes").write_text("*.md filter=evil\n")
    (origin / ".gitmodules").write_text('[submodule "s"]\n  path = s\n  url = file://{}\n'.format(origin))
    git(origin, "add", "-A")
    git(origin, "commit", "-q", "-m", "two")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(config))
    monkeypatch.setenv("GIT_TEMPLATE_DIR", str(template.parent))
    with checkout(origin) as c:
        assert os.path.exists(os.path.join(c.path, "docs", "a.md"))
        assert not os.path.exists(os.path.join(c.path, "s"))
    assert not ran.exists()


def test_git_is_called_safely(monkeypatch, tmp_path, clones):
    calls = []

    class Proc:
        returncode, pid = 0, 0

        def __init__(self, cmd, **kw):
            calls.append((cmd, kw))
            if "init" in cmd:
                os.mkdir(cmd[-1])

        def wait(self, timeout=None):
            return 0

        def poll(self):
            return 0

    monkeypatch.setenv("GIT_SSH_COMMAND", "touch /tmp/x")
    monkeypatch.setattr(remote.subprocess, "Popen", Proc)
    with Checkout("https://github.com/org/repo"):
        pass
    fetch = next(cmd for cmd, _ in calls if "fetch" in cmd)
    assert fetch[fetch.index("--") + 1] == "https://github.com/org/repo"
    assert "--no-recurse-submodules" in fetch and fetch[fetch.index("--depth") + 1] == "1"
    for cmd, kw in calls:
        assert isinstance(cmd, list) and not kw.get("shell")
        assert "core.hooksPath=" + os.devnull in cmd and "protocol.allow=never" in cmd
        assert "protocol.https.allow=always" in cmd and "protocol.file.allow=always" not in cmd
        assert kw["env"]["GIT_TERMINAL_PROMPT"] == "0" and "GIT_SSH_COMMAND" not in kw["env"]


def test_git_errors_become_one_sentence():
    assert "no network" in explain("fatal: unable to access: Could not resolve host: github.com")
    assert "does not exist or is private" in explain("remote: Repository not found.\nfatal: repository not found")
    assert "does not exist or is private" in explain("fatal: could not read Username: terminal prompts disabled")
    assert "could not connect" in explain("fatal: Failed to connect to github.com port 443")
    assert explain("") == "git failed: no output"


# ----------------------------------------------------------------------------------------- the command

def cli(*argv):
    with pytest.raises(SystemExit) as e:
        main(["audit"] + [str(a) for a in argv])
    return e.value.code


@pytest.fixture
def served(origin, monkeypatch):
    """`gauntlet audit https://git.example/org/upstream...` served from the local repository."""
    real = Checkout.__init__

    def init(self, url, **kw):
        tail = parse_url(url).tail
        real(self, url, protocols=("file",), remote=Remote("file://" + str(origin), "upstream", tail), **kw)

    monkeypatch.setattr(Checkout, "__init__", init)
    return "https://git.example/org/upstream"


@needs_git
def test_a_url_is_audited_and_every_path_is_the_repositorys(served, origin, clones, tmp_path, capsys):
    out_json, out_sarif = tmp_path / "o.json", tmp_path / "o.sarif"
    assert cli(served, "--json", out_json, "--sarif", out_sarif) == 0
    out = capsys.readouterr().out
    commit = git(origin, "rev-parse", "HEAD")
    assert "at commit " + commit in out and "GA524" in out and "2 environments" in out
    assert os.listdir(str(clones)) == []
    data, log = json.loads(out_json.read_text()), json.loads(out_sarif.read_text())
    assert data["repo"]["origin"]["commit"] == commit
    assert {t["path"] for t in data["tasks"]} == {"envs/leaky", "envs/exact"}
    run = log["runs"][0]
    assert run["versionControlProvenance"][0]["revisionId"] == commit
    uri = run["results"][0]["locations"][0]["physicalLocation"]["artifactLocation"]["uri"]
    assert uri == "envs/leaky/leaky.py" and (origin / uri).exists()
    for text in (out, out_json.read_text(), out_sarif.read_text()):
        assert "gauntlet-clone" not in text


@needs_git
@pytest.mark.parametrize("below", ["envs", "envs/leaky"])
def test_a_directory_url_keeps_paths_from_the_top_of_the_repository(served, origin, clones, tmp_path, below):
    out_sarif = tmp_path / "o.sarif"
    assert cli(served + "/tree/main/" + below, "--sarif", out_sarif) == 0
    results = json.loads(out_sarif.read_text())["runs"][0]["results"]
    assert [r["locations"][0]["physicalLocation"]["artifactLocation"]["uri"] for r in results] == [
        "envs/leaky/leaky.py"]


@needs_git
def test_a_refusal_names_the_url_and_not_the_temporary_directory(served, clones, capsys):
    assert cli(served + "/tree/main/docs") == 2
    out = capsys.readouterr().out
    assert "git.example/org/upstream" in out or "upstream" in out
    assert "gauntlet-clone" not in out and str(clones) not in out and "verdict" not in out


@pytest.mark.parametrize("flag", [["--probe"], ["--redteam", "some-model"]])
def test_running_code_from_a_url_needs_trust_remote(flag, monkeypatch, capsys):
    monkeypatch.setattr(remote.subprocess, "Popen", lambda *a, **k: pytest.fail("cloned"))
    assert cli("https://github.com/org/repo", *flag) == 2
    assert "--trust-remote" in "".join(capsys.readouterr())


@pytest.mark.parametrize("url", ["http://github.com/a/b", "git@github.com:a/b", "https://u:p@github.com/a/b"])
def test_bad_urls_exit_2(url, capsys):
    assert cli(url) == 2
    out = "".join(capsys.readouterr())
    assert "Traceback" not in out and ("https://" in out)
