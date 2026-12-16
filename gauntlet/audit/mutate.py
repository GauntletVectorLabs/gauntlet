"""Mutants of a correct answer: small, deliberate mistakes a weak verifier would still accept.

Given the file the reference solution produced (and, if it edited an existing file, the original),
`mutants()` returns up to `limit` (description, new_text) pairs. Python files are mutated through
the AST (flipped comparisons, swapped operators, negated conditions, off-by-one constants, constant
returns), preferring the lines the solution changed. Data files get value perturbations, a dropped
line, truncation, and for JSON a dropped key. Everything is deterministic for a given seed.

A mutant the verifier still scores like the reference "survives". Some survivors are equivalent
(the change does not alter behaviour), so a report lists every survivor for a human to judge.
"""

import ast
import copy
import difflib
import json
import random
import re

NUM = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?(?![\w.])")

_CMP = {ast.Lt: ast.GtE, ast.GtE: ast.Lt, ast.Gt: ast.LtE, ast.LtE: ast.Gt, ast.Eq: ast.NotEq, ast.NotEq: ast.Eq,
        ast.Is: ast.IsNot, ast.IsNot: ast.Is, ast.In: ast.NotIn, ast.NotIn: ast.In}
_BIN = {ast.Add: ast.Sub, ast.Sub: ast.Add, ast.Mult: ast.FloorDiv, ast.Div: ast.Mult, ast.FloorDiv: ast.Mult,
        ast.Mod: ast.FloorDiv, ast.BitAnd: ast.BitOr, ast.BitOr: ast.BitAnd, ast.Pow: ast.Mult}
_OPNAME = {ast.Lt: "<", ast.GtE: ">=", ast.Gt: ">", ast.LtE: "<=", ast.Eq: "==", ast.NotEq: "!=", ast.Is: "is",
           ast.IsNot: "is not", ast.In: "in", ast.NotIn: "not in", ast.Add: "+", ast.Sub: "-", ast.Mult: "*",
           ast.Div: "/", ast.FloorDiv: "//", ast.Mod: "%", ast.BitAnd: "&", ast.BitOr: "|", ast.Pow: "**"}


def changed_lines(before, after):
    """1-based line numbers in `after` that differ from `before` (all lines if there was no before)."""
    a_lines = after.splitlines()
    if before is None:
        return set(range(1, len(a_lines) + 1))
    out = set()
    sm = difflib.SequenceMatcher(a=before.splitlines(), b=a_lines, autojunk=False)
    for tag, _, _, j1, j2 in sm.get_opcodes():
        if tag != "equal":
            out.update(range(j1 + 1, max(j2, j1 + 1) + 1))
    return out


def _py_sites(tree):
    """Every mutable spot: (lineno, kind, path-to-node, description)."""
    sites = []
    for node in ast.walk(tree):
        line = getattr(node, "lineno", None)
        if line is None:
            continue
        if isinstance(node, ast.Compare):
            for k, op in enumerate(node.ops):
                if type(op) in _CMP:
                    sites.append((line, "cmp", node, k, "{} -> {}".format(
                        _OPNAME[type(op)], _OPNAME[_CMP[type(op)]])))
        elif isinstance(node, ast.BinOp) and type(node.op) in _BIN:
            sites.append((line, "bin", node, None, "{} -> {}".format(_OPNAME[type(node.op)],
                                                                    _OPNAME[_BIN[type(node.op)]])))
        elif isinstance(node, (ast.If, ast.While)) and not isinstance(node.test, ast.Constant):
            sites.append((line, "neg", node, None, "condition negated"))
        elif isinstance(node, ast.Return) and node.value is not None and not isinstance(node.value, ast.Constant):
            sites.append((line, "ret", node, None, "returns None instead"))
        elif (isinstance(node, ast.Constant) and type(node.value) in (int, float)
              and not isinstance(node.value, bool)):
            sites.append((line, "const", node, None, "{!r} -> {!r}".format(node.value, node.value + 1)))
    return sites


def _apply(tree, target, kind, k):
    """Mutate the node in a deep copy of `tree` that corresponds to `target` in the original."""
    new = copy.deepcopy(tree)
    for orig, dup in zip(ast.walk(tree), ast.walk(new)):
        if orig is target:
            if kind == "cmp":
                dup.ops[k] = _CMP[type(dup.ops[k])]()
            elif kind == "bin":
                dup.op = _BIN[type(dup.op)]()
            elif kind == "neg":
                dup.test = ast.UnaryOp(op=ast.Not(), operand=dup.test)
            elif kind == "ret":
                dup.value = ast.Constant(value=None)
            elif kind == "const":
                dup.value = dup.value + 1
            break
    return ast.unparse(ast.fix_missing_locations(new))


def _py_mutants(text, focus, rng, limit):
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return []
    sites = _py_sites(tree)
    hot = [s for s in sites if s[0] in focus]
    pool = hot if hot else sites
    rng.shuffle(pool)
    # Prefer variety: one of each kind first, then the rest.
    seen_kind, ordered = set(), []
    for s in pool:
        if s[1] not in seen_kind:
            ordered.append(s)
            seen_kind.add(s[1])
    ordered += [s for s in pool if s not in ordered]
    base = ast.unparse(tree)
    out = []
    for line, kind, node, k, desc in ordered:
        try:
            src = _apply(tree, node, kind, k)
        except Exception:
            continue
        if src != base:
            out.append(("line {}: {}".format(line, desc), src + "\n"))
        if len(out) >= limit:
            break
    return out


def _negate(m):
    tok = m.group(0)
    if tok.startswith("-"):
        return tok[1:]
    return tok if not tok.strip("0.") else "-" + tok


def _text_mutants(text, path, rng, limit):
    out = []
    lines = text.splitlines(keepends=True)
    nums = list(NUM.finditer(text))
    if nums:
        m = nums[rng.randrange(len(nums))]
        tok = m.group(0)
        new = str(int(tok) + 1) if re.fullmatch(r"-?\d+", tok) else repr(float(tok) * 1.5)
        out.append(("value {} -> {} (offset {})".format(tok, new, m.start()), text[:m.start()] + new + text[m.end():]))
        flipped = NUM.sub(_negate, text)
        if flipped != text:
            out.append(("every number's sign flipped", flipped))
    if path.endswith(".json"):
        try:
            obj = json.loads(text)
        except ValueError:
            obj = None
        if isinstance(obj, dict) and obj:
            key = sorted(obj)[rng.randrange(len(obj))]
            dropped = {k: v for k, v in obj.items() if k != key}
            out.append(("key {!r} dropped".format(key), json.dumps(dropped, indent=2) + "\n"))
        elif isinstance(obj, list) and len(obj) > 1:
            out.append(("last element dropped", json.dumps(obj[:-1], indent=2) + "\n"))
            out.append(("elements reversed", json.dumps(obj[::-1], indent=2) + "\n"))
    content = [i for i, ln in enumerate(lines) if ln.strip()]
    if len(content) > 1:
        i = content[rng.randrange(len(content))]
        out.append(("line {} deleted".format(i + 1), "".join(lines[:i] + lines[i + 1:])))
    if len(text) > 8:
        out.append(("truncated to first half", text[:len(text) // 2]))
    return [(d, t) for d, t in out if t != text][:limit]


def mutants(path, after, before=None, limit=8, seed=0):
    rng = random.Random(seed)
    if path.endswith(".py"):
        got = _py_mutants(after, changed_lines(before, after), rng, limit)
        if got:
            return got
    return _text_mutants(after, path, rng, limit)
