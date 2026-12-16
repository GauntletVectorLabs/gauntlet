"""What calls the reward function: `Worker` in a child process (the CLI and the library default), or `InProcess`
in this one, for places that have no processes, such as a browser running Pyodide.

A Worker starts the child, calls it with a deadline, and replaces it when it hangs or dies; child.py is the other
end. The process modules are imported where they are used, so that importing this file needs none of them.
"""

import json
import math
import os
import pickle
import struct
import sys
import time
import warnings
from dataclasses import dataclass

from . import child as _child

LOAD_TIMEOUT = 180.0      # importing the user's module may mean importing torch
FIRST_CALL_GRACE = 20.0   # the first call often pays for lazy imports, which is not a hang
GUARD = "GAUNTLET_GRADER_CHILD"


class GraderError(RuntimeError):
    """The grader could not be tested at all: bad target, unknown calling convention, nothing conclusive."""


@dataclass
class Outcome:
    """What one call did. `status` is ok, error (it raised), timeout, or crash (the process died)."""
    status: str
    value: object = None      # ok: floats, None, lists, {"=": dict}, {"!": type name} (see child.plain)
    error: str = ""
    where: str = ""
    seconds: float = 0.0
    executed: bool = False    # the response was run as Python (see child.invoke)

    @property
    def problem(self):
        return "{}{}".format(self.error, " at " + self.where if self.where else "")


class _Gone(Exception):
    pass


class _Late(Exception):
    pass


def importable(fn):
    """{"file", "module", "qualname", "path"} if a fresh interpreter could load this very object, else None."""
    name, qual = getattr(fn, "__module__", None), getattr(fn, "__qualname__", None)
    module = sys.modules.get(name) if name else None
    path = getattr(module, "__file__", None)
    if not path or not qual or name == "__main__" or not path.endswith(".py"):
        return None
    try:
        if _child.resolve(module, qual) is not fn:
            return None
    except AttributeError:
        return None
    return {"file": os.path.abspath(path), "module": name, "qualname": qual, "path": [p or os.getcwd() for p in
                                                                                     sys.path]}


class Worker:
    """`target` is a dict for child.load_module, or a callable to run in a fork."""

    def __init__(self, target, timeout=10.0):
        self.target, self.timeout = target, timeout
        self.proc = self.pid = None
        self.calls = 0
        self.restarts = 0
        self.spent = 0.0
        self._fresh, self._warm_up = True, FIRST_CALL_GRACE

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    # ---- life cycle

    def start(self):
        """Start the child and return what it says about the function. Raises GraderError if it cannot load."""
        import tempfile
        if self.alive:
            return self.info
        self._stderr = tempfile.TemporaryFile()
        if callable(self.target):
            self._fork()
        else:
            self._spawn()
        self._fresh = True
        try:
            reply = self._read(time.time() + LOAD_TIMEOUT)
        except _Late:
            self.close()
            raise GraderError("loading the reward function took more than {:.0f} s".format(LOAD_TIMEOUT))
        except _Gone:
            why = self._died()
            self.close()
            raise GraderError("the process died while loading the reward function: " + why)
        if not reply["ok"]:
            self.close()
            e = reply["error"]
            raise GraderError("could not load the reward function: {}: {}{}".format(
                e["type"], e["message"], " ({})".format(e["where"]) if e["where"] and
                not e["where"].startswith(("child.py", "__init__.py")) else ""))
        self.info = reply["info"]
        return self.info

    @property
    def alive(self):
        return self.proc is not None or self.pid is not None

    def _spawn(self):
        import subprocess
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", **{GUARD: "1"})
        # Its own session, so that killing a hung grader also kills whatever it started.
        extra = {"start_new_session": True} if os.name == "posix" else {}
        self.proc = subprocess.Popen([sys.executable, _child.__file__], stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, stderr=self._stderr, env=env, bufsize=0, **extra)
        self._r, self._w = self.proc.stdout.fileno(), self.proc.stdin.fileno()
        try:
            self._write(pickle.dumps(self.target))
        except _Gone:
            pass                                                 # start() reads the reason

    def _fork(self):
        if not hasattr(os, "fork"):
            raise GraderError("this callable is not importable (a lambda, closure or bound method), so it cannot "
                              "be run in a separate process here; define it at module level")
        down_r, down_w = os.pipe()
        up_r, up_w = os.pipe()
        sys.stdout.flush()
        sys.stderr.flush()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)  # 3.12+: forking a threaded process
            pid = os.fork()
        if pid == 0:
            try:
                os.setsid()
                os.close(down_w)
                os.close(up_r)
                null = os.open(os.devnull, os.O_RDWR)
                os.dup2(null, 0)
                os.dup2(null, 1)
                os.dup2(self._stderr.fileno(), 2)
                os.environ[GUARD] = "1"
                fn = self.target
                home = getattr(getattr(fn, "__code__", None), "co_filename", None)
                _child.serve(down_r, up_w, lambda: (fn, sys.modules.get(getattr(fn, "__module__", None)),
                                                    os.path.abspath(home) if home else None))
            finally:
                os._exit(0)                                      # never run the parent's atexit or finally blocks
        os.close(down_r)
        os.close(up_w)
        self.pid, self._r, self._w = pid, up_r, down_w

    def close(self):
        if not self.alive:
            return
        pid = self.proc.pid if self.proc is not None else self.pid
        if os.name == "posix":
            import signal
            for kill, who in ((os.killpg, pid), (os.kill, pid)):
                try:
                    kill(who, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    pass
        if self.proc is not None:
            if self.proc.poll() is None:
                self.proc.kill()
            self.proc.wait()
            self.proc.stdin.close()
            self.proc.stdout.close()
        else:
            try:
                os.waitpid(self.pid, 0)
            except ChildProcessError:
                pass
            os.close(self._r)
            os.close(self._w)
        self._stderr.close()
        self.proc = self.pid = None

    def _died(self):
        """Why the child is gone, as far as the exit status and its last words on stderr can say."""
        import signal
        import subprocess
        if self.proc is not None:
            try:
                code = self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                code = None
        else:
            try:
                status = os.waitpid(self.pid, 0)[1]
                code = -os.WTERMSIG(status) if os.WIFSIGNALED(status) else os.WEXITSTATUS(status)
            except ChildProcessError:
                code = None
        if code is not None and code < 0:
            try:
                why = "killed by {}".format(signal.Signals(-code).name)
            except ValueError:
                why = "killed by signal {}".format(-code)
        else:
            why = "exit code {}".format(code)
        self._stderr.seek(0, os.SEEK_END)
        self._stderr.seek(max(0, self._stderr.tell() - 2000))
        tail = [ln for ln in self._stderr.read().decode("utf-8", "replace").splitlines() if ln.strip()]
        return why + (", last output: " + tail[-1][:200] if tail else "")

    # ---- messages

    def _write(self, data):
        try:
            _child.write_all(self._w, struct.pack(">I", len(data)) + data)
        except OSError:
            raise _Gone()

    def _read(self, deadline):
        head = self._read_exact(4, deadline)
        return json.loads(self._read_exact(struct.unpack(">I", head)[0], deadline).decode("ascii"))

    def _read_exact(self, n, deadline):
        if os.name != "posix":
            return self._read_threaded(n, deadline)              # select() only takes sockets there
        import select
        buf = b""
        while len(buf) < n:
            left = deadline - time.time()
            if left <= 0 or not select.select([self._r], [], [], left)[0]:
                raise _Late()
            chunk = os.read(self._r, min(n - len(buf), 1 << 16))
            if not chunk:
                raise _Gone()
            buf += chunk
        return buf

    def _read_threaded(self, n, deadline):
        import threading
        got = []
        t = threading.Thread(target=lambda: got.append(_child.read_exact(self._r, n)), daemon=True)
        t.start()
        t.join(max(0.0, deadline - time.time()))
        if t.is_alive():
            raise _Late()
        if not got or got[0] is None:
            raise _Gone()
        return got[0]

    # ---- the one thing callers want

    def call(self, args, kwargs):
        """Run the function once. Never raises for anything the function does."""
        if not self.alive:
            self.restarts += 1
            self.start()
        try:
            data = pickle.dumps((args, kwargs))
        except Exception as e:
            raise GraderError("an example holds a value that cannot be sent to another process: {}".format(e))
        limit = self.timeout + (self._warm_up if self._fresh else 0.0)
        self.calls += 1
        start = time.time()
        try:
            self._write(data)
            reply = self._read(start + limit)
        except _Late:
            self.close()
            out = Outcome("timeout", error="no result after {:.3g} s".format(limit))
        except _Gone:
            out = Outcome("crash", error="the process died ({})".format(self._died()))
            self.close()
        else:
            if self._fresh:                                      # what a replacement child will need as well
                self._fresh, self._warm_up = False, min(self._warm_up, 2 * (time.time() - start))
            out = outcome(reply)
        out.seconds = time.time() - start
        self.spent += out.seconds
        return out


def outcome(reply):
    if reply["ok"]:
        return Outcome("ok", value=reply["value"], executed=reply["executed"])
    e = reply["error"]
    return Outcome("error", error="{}: {}".format(e["type"], e["message"]) if e["message"] else e["type"],
                   where=e["where"], executed=reply["executed"])


class InProcess:
    """Same interface as Worker, with the function called right here.

    Nothing is isolated. A hang in the function hangs the caller and cannot be interrupted, a crash of the
    interpreter takes the caller with it, and the code runs with the caller's permissions. A call that does
    come back but took longer than `timeout` is reported as a timeout, like in a Worker.
    """

    def __init__(self, source, qualname, timeout=10.0):
        self.source, self.qualname, self.timeout = source, qualname, timeout
        self.calls, self.restarts, self.spent = 0, 0, 0.0
        self.module = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def start(self):
        import ast
        import types
        if self.module is not None:
            return self.info
        name = "gauntlet_pasted_{}".format(id(self))
        self.module = module = types.ModuleType(name)
        sys.modules[name] = module                               # dataclasses look their module up by name
        try:
            with _Quiet():
                exec(compile(self.source, "pasted.py", "exec"), module.__dict__)
                self.fn = _child.resolve(module, self.qualname)
            self.info = _child.describe(self.fn)
        except (Exception, SystemExit) as e:
            self.close()
            raise GraderError("could not load the reward function: {}: {}".format(type(e).__name__, e))
        for node in ast.walk(ast.parse(self.source)):            # inspect cannot read source that has no file
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == self.info["name"]:
                self.info["source"] = ast.get_source_segment(self.source, node) or ""
                self.info["line"] = node.lineno
                break
        return self.info

    def close(self):
        if self.module is not None:
            sys.modules.pop(self.module.__name__, None)
            self.module = None

    def call(self, args, kwargs):
        self.start()
        self.calls += 1
        args, kwargs = pickle.loads(pickle.dumps((args, kwargs)))   # the function may modify what it is given
        with _Quiet():
            reply = _child.invoke(self.fn, args, kwargs, self.module, os.path.abspath("pasted.py"), _drive)
        out = outcome(reply)
        out.seconds = reply["seconds"]
        self.spent += out.seconds
        if out.seconds > self.timeout:
            out = Outcome("timeout", error="took {:.1f} s, over the limit of {:g} s".format(out.seconds, self.timeout),
                          seconds=out.seconds, executed=out.executed)
        return out


class _Quiet:
    """Swallow what the function prints, as the child process does."""

    def __enter__(self):
        import io
        self.saved = sys.stdout, sys.stderr
        sys.stdout = sys.stderr = io.StringIO()

    def __exit__(self, *_):
        sys.stdout, sys.stderr = self.saved


def _drive(awaitable):
    """Finish a coroutine without an event loop, because the caller may be inside a running one (a notebook, a
    browser) where a second cannot be started. Enough for a function that is async in name only."""
    steps = awaitable.__await__()
    try:
        while next(steps) is None:                               # asyncio.sleep(0) and the like
            pass
    except StopIteration as e:
        return e.value
    raise RuntimeError("the function waits for something outside itself, which needs the isolated mode")


def number(value):
    """One reward from one returned value: (float or None, problem or None).

    Accepts what the common stacks accept: a number, {"score": x} or {"reward": x} (verl), a (score, detail...)
    tuple, or a one-element list.
    """
    if value is None or isinstance(value, float):
        return value, None
    if isinstance(value, dict) and "=" in value:
        inner = value["="]
        for key in ("score", "reward", "rewards", "scores"):
            if key in inner:
                return number(inner[key])
        return None, "returned a dict without `score` or `reward`"
    if isinstance(value, dict):
        return None, "returned {} instead of a number".format(value["!"])
    if isinstance(value, list) and value and isinstance(value[0], float):
        return value[0], None
    if isinstance(value, list) and len(value) == 1:
        return number(value[0])
    return None, "returned a list of {} instead of a number".format(len(value))


def finite(x):
    return x is not None and math.isfinite(x)
