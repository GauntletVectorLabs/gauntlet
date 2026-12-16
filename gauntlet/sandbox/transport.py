"""Get selfcheck.py into a sandbox, run it there, and bring its one line of JSON back.

The only thing asked of a sandbox is a command that runs another command inside it (docker exec, kubectl exec,
ssh, a vendor's CLI) and a Python. The script travels over stdin, so nothing is copied in and nothing is left
behind. Some exec commands drop stdin without a word (docker exec without -i is one): Python then reads an empty
script and exits 0 with no output, which is recognised, and the script is sent once more as an argument.

The exec prefix is split with shlex and run directly. No shell is involved on this side.
"""

import base64
import json
import os
import pkgutil
import re
import shlex
import shutil
import subprocess
import sys
import uuid
import zlib

from .rules import clean
from .selfcheck import SCHEMA, SECRET_VALUE, URL_PASSWORD

PYTHON_FLAGS = ["-I", "-B"]     # -I: a json.py planted in the work directory is not imported; -B: no .pyc files
PULL_TIMEOUT = 900
_NO_PYTHON = re.compile(r"python3?\W{0,3}:\s[^\n]*(?:not found|no such file)", re.I)


_ENV_PAIR = re.compile(r"^((?:-e|--env=|--build-arg=)?[A-Za-z_]\w*=)(.+)$", re.S)
_SECRET_FLAG = re.compile(r"^(--?[\w-]*(?:token|secret|password|passwd|api-?key|auth|credential)[\w-]*)(=)?(.*)$",
                          re.I | re.S)


def redact(argv):
    """A command line fit for a report: (text, [the values that were taken out]).

    The reader typed this command, secrets included (docker run -e OPENAI_API_KEY=...), and reports get shared.
    Every NAME=value loses its value, whatever the name: guessing which ones matter is how one gets out.
    """
    out, hidden, hide_next = [], [], False

    def drop(value):
        hidden.append(value)
        return "..."

    for i, word in enumerate(argv):
        pair, flag = _ENV_PAIR.match(word), _SECRET_FLAG.match(word)
        if hide_next:
            word, hide_next = drop(word), False
        elif pair:
            word = pair.group(1) + drop(pair.group(2))
        elif flag and flag.group(2):
            word = flag.group(1) + "=" + drop(flag.group(3))
        elif flag:
            hide_next = True
        elif word.startswith("-p") and i and os.path.basename(argv[i - 1]) == "sshpass":
            hide_next = word == "-p"
            word = "-p" if hide_next else "-p" + drop(word[2:])
        elif SECRET_VALUE.match(word) or URL_PASSWORD.match(word) or re.search(r"authorization:|bearer ", word, re.I):
            word = drop(word)
        out.append(word if word.endswith("...") else shlex.quote(word))
    return " ".join(out), hidden


class CannotRun(RuntimeError):
    """The self-check did not produce a report. The message says what to do about it."""


def script():
    return pkgutil.get_data(__package__, "selfcheck.py").decode("utf-8")


def with_options(options):
    """The script with its command line built in: an exec CLI may take flags such as --json for its own."""
    return "GAUNTLET_ARGV = {}\n{}".format(json.dumps(["--json"] + list(options)), script())


def find_report(text):
    """The report among whatever else was printed (a login banner, a pull log), or None."""
    start = len(text)
    while True:
        start = text.rfind('{"schema": "' + SCHEMA, 0, start)
        if start < 0:
            return None
        try:
            return json.JSONDecoder().raw_decode(text[start:])[0]
        except ValueError:
            continue


def _run(cmd, stdin, timeout):
    try:
        r = subprocess.run(cmd, input=stdin.encode("utf-8"), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                           timeout=timeout)
    except subprocess.TimeoutExpired:
        raise CannotRun("no answer within {:g} s from: {}. The self-check itself stops after 12 s, so the exec command "
                        "is slow or hangs; raise --timeout if it is slow.".format(timeout, clean(shlex.quote(cmd[0]))))
    except OSError as e:
        raise CannotRun("cannot run {}: {}".format(clean(cmd[0]), e.strerror or type(e).__name__))
    return r.returncode, r.stdout.decode("utf-8", "replace"), r.stderr.decode("utf-8", "replace")


def _tail(*texts, hidden=()):
    for value in sorted((h for h in hidden if len(h) >= 6), key=len, reverse=True):
        texts = [t.replace(value, "...") for t in texts]
    lines = [clean(ln.strip(), 200) for t in texts for ln in t.splitlines() if ln.strip()]
    return " / ".join(lines[-3:]) or "it printed nothing"


def probe(command, options=(), timeout=60, pythons=("python3", "python"), hint="", hidden=()):
    """Run the self-check through `command(python, arguments) -> argv`. Returns (report, notes).

    `hidden` are values from the user's own command line that an error message must not repeat."""
    source = with_options(options)
    for python in pythons:
        code, out, err = _run(command(python, PYTHON_FLAGS + ["-"]), source, timeout)
        notes = []
        if code == 0 and not out.strip() and find_report(err) is None:
            packed = base64.b64encode(zlib.compress(source.encode("utf-8"), 9)).decode("ascii")
            loader = "import zlib,base64;exec(zlib.decompress(base64.b64decode('{}')))".format(packed)
            code, out, err = _run(command(python, PYTHON_FLAGS + ["-c", loader]), "", timeout)
            notes.append("the exec command does not pass stdin on (docker exec needs -i), so the script was sent as an "
                         "argument instead")
        report = find_report(out) or find_report(err)
        if report is not None:
            return report, notes
        if code == 3 and "needs Python 3.6" in err:
            raise CannotRun("the sandbox's {} is older than 3.6".format(python))
        if code not in (0, 125) and _NO_PYTHON.search(err + "\n" + out):
            continue
        if SCHEMA in out:
            raise CannotRun("the report was cut off on its way out of the sandbox; save it inside with "
                            "`python3 -B selfcheck.py --json > report.json` and pass it to --report")
        if code == 0:
            raise CannotRun("the command ran but returned no report. Does it run its arguments inside the sandbox? It "
                            "printed: {}".format(_tail(out, err, hidden=hidden)))
        raise CannotRun("the command failed (exit {}): {}".format(code, _tail(out, err, hidden=hidden)))
    raise CannotRun("there is no {} in the sandbox, and the check needs one (3.6 or newer, standard library only)."
                    "{}".format(" or ".join(os.path.basename(p) for p in pythons), hint))


def probe_exec(exec_string, options=(), timeout=60):
    try:
        prefix = shlex.split(exec_string)
    except ValueError as e:
        raise CannotRun("--exec is not a valid command line: {}".format(e))
    if not prefix:
        raise CannotRun("--exec is empty")
    return probe(lambda python, args: prefix + [python] + args, options, timeout, hidden=redact(prefix)[1],
                 hint=" Add one to the image, or check an image built from this one with python3 in it.")


def probe_local(options=(), timeout=60):
    """The machine or container gauntlet itself runs in. On Linux the python3 on PATH comes first, because that is
    the one a grader here would start; elsewhere /usr/bin/python3 may be a stub that opens an installer."""
    pythons = ("python3", sys.executable) if sys.platform.startswith("linux") else (sys.executable,)
    pythons = [p for p in pythons if p and (os.path.isabs(p) or shutil.which(p))]
    return probe(lambda python, args: [python] + args, options, timeout, pythons=pythons)


def probe_image(image, docker_args="", options=(), timeout=60, log=print):
    """A throwaway container from `image`, started with exactly the flags given. Nothing is added that would change
    an answer: no limits, no network setting, no user."""
    try:
        extra = shlex.split(docker_args or "")
    except ValueError as e:
        raise CannotRun("--docker-args is not a valid command line: {}".format(e))
    if image.startswith("-"):
        raise CannotRun("--image needs an image name, not {}".format(clean(image, 60)))
    code, _, err = _run(["docker", "version", "--format", "{{.Server.Version}}"], "", 30)
    if code != 0:
        raise CannotRun("--image needs a running Docker daemon: {}".format(_tail(err)))
    if _run(["docker", "image", "inspect", "--format", "{{.Id}}", image], "", 30)[0] != 0:
        log("  pulling {} ...".format(clean(image, 120)))
        code, _, err = _run(["docker", "pull", "--quiet", image], "", PULL_TIMEOUT)
        if code != 0:
            raise CannotRun("cannot pull {}: {}".format(clean(image, 120), _tail(err)))
    label = "gauntlet.sandbox=" + uuid.uuid4().hex[:12]

    def command(python, args):
        return ["docker", "run", "--rm", "-i", "--label", label, "--entrypoint", python] + extra + [image] + args

    try:
        return probe(command, options, timeout, hidden=redact(extra)[1],
                     hint=" Check an image built from this one with python3 in it.")
    finally:
        _remove(label)


def _remove(label):
    """Killing the docker CLI on a timeout leaves its container running."""
    try:
        ids = _run(["docker", "ps", "-aq", "--filter", "label=" + label], "", 30)[1].split()
        if ids:
            _run(["docker", "rm", "-f"] + ids, "", 60)
    except CannotRun:
        pass
