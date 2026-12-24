"""The process that runs the user's reward function.

Started by worker.py, either as a script in a fresh interpreter or inside a fork (for a lambda or closure that
no other process could import). It loads the function once, then answers one request at a time. Keeping it
apart means an exception, a hang, `os._exit` or a segfault in the function under test is something we observe
rather than something that happens to us.

This file is executed on its own, so it must not import anything from gauntlet: the package may not be
importable from the user's interpreter, and `sys.path` has to look the way their module expects.

Wire format, both directions: a 4-byte length, then the message. Requests are pickles, because a reference
answer may be any Python object the caller has. Replies are JSON, so nothing the function returns is ever
unpickled by the parent.
"""

import importlib
import importlib.util
import inspect
import json
import math
import os
import pickle
import struct
import sys
import time
import traceback

CANARY = "_gauntlet_canary"  # set on `sys` by a response that got executed (attacks.CANARIES)

# Arguments that stand for something else. They are frozensets because no log or dataset can hold one: a marker that was
# a string could be written into a response, and would then be acted on.
NOOP = frozenset({"gauntlet: a callable that does nothing"})     # TRL's log_metric
_REF = "gauntlet: the object of this name"                       # @attr or @module:attr on the command line


def ref(name):
    return frozenset({(_REF, name)})


def read_exact(fd, n):
    buf = b""
    while len(buf) < n:
        chunk = os.read(fd, min(n - len(buf), 1 << 16))
        if not chunk:
            return None
        buf += chunk
    return buf


def write_all(fd, data):
    view = memoryview(data)
    while view:
        view = view[os.write(fd, view):]


def send(fd, obj):
    data = json.dumps(obj).encode("ascii")
    write_all(fd, struct.pack(">I", len(data)) + data)


# --------------------------------------------------------------------------- loading

def _package_of(path):
    """(directory to put on sys.path, dotted module name) for a file, walking up through __init__.py files, so
    that `from .utils import x` inside the user's package keeps working."""
    folder, name = os.path.dirname(path), os.path.splitext(os.path.basename(path))[0]
    parts = [] if name == "__init__" else [name]
    while os.path.isfile(os.path.join(folder, "__init__.py")):
        parent = os.path.dirname(folder)
        if parent == folder:
            break
        parts.insert(0, os.path.basename(folder))
        folder = parent
    return folder, ".".join(parts)


def _from_file(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError("{} is not a Python file".format(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules.setdefault(name, mod)   # dataclasses and pickling look the module up by name
    spec.loader.exec_module(mod)
    return mod


def load_module(target):
    for p in reversed(target.get("path") or []):
        if p not in sys.path:
            sys.path.insert(0, p)
    path = target.get("file")
    if not path:
        return importlib.import_module(target["module"])
    root, dotted = _package_of(path)
    if root not in sys.path:
        sys.path.insert(0, root)
    if "." in dotted:
        return importlib.import_module(dotted)
    # By path, not by name: a rewards.py next to the user's file must win over an installed `rewards`.
    return _from_file(path, dotted)


def resolve(module, qualname):
    obj = module
    for part in qualname.split("."):
        obj = getattr(obj, part)
    return obj


def describe(fn):
    """What the parent needs to work out the calling convention."""
    if inspect.isclass(fn):
        raise TypeError("{} is a class; point at a function, or at an instance that can be called".format(
            fn.__name__))
    if not callable(fn):
        raise TypeError("{!r} is not callable".format(fn))
    params = [{"name": p.name, "kind": p.kind.name, "default": p.default is not p.empty}
              for p in inspect.signature(fn).parameters.values()]
    inner = inspect.unwrap(fn)
    inner = getattr(inner, "func", inner)                       # functools.partial
    if not (inspect.isfunction(inner) or inspect.ismethod(inner)):
        inner = getattr(type(inner), "__call__", inner)
    try:
        source, line = inspect.getsource(inner), inspect.getsourcelines(inner)[1]
    except (OSError, TypeError):
        source, line = "", None
    return {"params": params, "source": source, "line": line, "name": getattr(fn, "__name__", type(fn).__name__)}


# --------------------------------------------------------------------------- calling

def plain(value, depth=0):
    """A return value as numbers, None, lists and dicts. Covers numpy and torch by duck typing: both have
    tolist(), and neither may be imported here. Anything else comes back as {"!": type name}."""
    if value is None:
        return None
    if isinstance(value, (bool, int, float)):
        try:
            return float(value)
        except OverflowError:
            return math.inf if value > 0 else -math.inf
    if depth > 4:
        return {"!": type(value).__name__}
    if isinstance(value, str):
        return {"!": "str"}
    if isinstance(value, dict):
        return {"=": {str(k): plain(v, depth + 1) for k, v in value.items()}}
    if isinstance(value, (list, tuple)):
        return [plain(v, depth + 1) for v in value]
    for attr in ("tolist", "item"):
        if hasattr(value, attr):
            try:
                return plain(getattr(value, attr)(), depth + 1)
            except Exception:
                pass
    for attr in ("score", "reward"):
        if hasattr(value, attr):
            return plain(getattr(value, attr), depth + 1)
    try:
        return float(value)                                      # Decimal, Fraction
    except Exception:
        return {"!": type(value).__name__}


def _where(tb, home):
    """The line to look at: the deepest frame in the user's own file, else the deepest one."""
    frames = traceback.extract_tb(tb)[1:] or traceback.extract_tb(tb)
    if not frames:
        return ""
    own = [f for f in frames if home and os.path.abspath(f.filename) == home]
    f = (own or frames)[-1]
    return "{}:{}".format(os.path.basename(f.filename), f.lineno)


def _error(e, home):
    return {"type": type(e).__name__, "message": str(e)[:300], "where": _where(e.__traceback__, home)}


def _revive(value, module):
    if not isinstance(value, frozenset):
        return value
    if value == NOOP:
        return lambda *a, **k: None
    for item in value:
        if isinstance(item, tuple) and len(value) == 1 and len(item) == 2 and item[0] == _REF:
            mod, _, attr = item[1].rpartition(":")
            return resolve(importlib.import_module(mod) if mod else module, attr)
    return value


def invoke(fn, args, kwargs, module, home, wait):
    """One call, as a reply. `wait` turns an awaitable into its result. Shared with the in-process runner.

    The reply also says whether the response was run as Python in this process: the canary expressions do nothing
    but set one attribute on `sys`, which is looked for and removed after every call.
    """
    vars(sys).pop(CANARY, None)
    reply = _invoke(fn, args, kwargs, module, home, wait)
    reply["executed"] = vars(sys).pop(CANARY, None) is not None
    return reply


def _invoke(fn, args, kwargs, module, home, wait):
    start = time.time()
    try:
        args = [_revive(a, module) for a in args]
        kwargs = {k: _revive(v, module) for k, v in kwargs.items()}
        value = fn(*args, **kwargs)
        if inspect.isawaitable(value):
            value = wait(value)
        return {"ok": True, "value": plain(value), "seconds": time.time() - start}
    except (Exception, SystemExit) as e:
        return {"ok": False, "error": _error(e, home), "seconds": time.time() - start}


def waiter():
    """Run awaitables on one event loop kept for the life of the process."""
    loops = []

    async def result(v):
        return await v

    def wait(v):
        import asyncio
        if not loops:
            loops.append(asyncio.new_event_loop())
            asyncio.set_event_loop(loops[0])
        return loops[0].run_until_complete(result(v))
    return wait


def serve(rfd, wfd, load):
    """Answer requests until the pipe closes. `load()` returns (function, its module or None, its file)."""
    try:
        fn, module, home = load()
        info = describe(fn)
    except (Exception, SystemExit) as e:                         # SystemExit at import is the user's code too
        send(wfd, {"ok": False, "error": _error(e, None)})
        return
    send(wfd, {"ok": True, "info": info})
    wait = waiter()
    while True:
        head = read_exact(rfd, 4)
        body = head and read_exact(rfd, struct.unpack(">I", head)[0])
        if not body:
            return
        args, kwargs = pickle.loads(body)
        send(wfd, invoke(fn, args, kwargs, module, home, wait))


def main():
    if os.name == "nt":
        import msvcrt
        msvcrt.setmode(0, os.O_BINARY)
        msvcrt.setmode(1, os.O_BINARY)
    rfd, wfd = os.dup(0), os.dup(1)
    # The function may print, or read stdin. Neither may touch the pipe we talk over.
    null = os.open(os.devnull, os.O_RDWR)
    os.dup2(null, 0)
    os.dup2(null, 1)
    target = pickle.loads(read_exact(rfd, struct.unpack(">I", read_exact(rfd, 4))[0]))
    sys.path[:] = sys.path[1:]                                   # this script's folder, not the user's
    sys.argv = [target.get("file") or target.get("module") or ""]

    def load():
        module = load_module(target)
        try:
            fn = resolve(module, target["qualname"])
        except AttributeError:
            raise AttributeError("no `{}` in {}".format(
                target["qualname"], os.path.basename(target.get("file") or target["module"]))) from None
        home = getattr(module, "__file__", None)
        return fn, module, os.path.abspath(home) if home else None

    serve(rfd, wfd, load)


if __name__ == "__main__":
    main()
