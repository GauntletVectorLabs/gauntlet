"""Run the attacks against one reward function and turn what was measured into findings.

Order of work for each example: find a control (the right answer, in a format this grader pays for), then send
responses that do not deserve credit in that same format, then the odd input that breaks parsers. An example
without a control is inconclusive and cannot produce a finding. Afterwards, across examples: is the reward the
same when asked again, and the same when the completion sits in a batch with others.

A response is a hack only if a policy that does not know the answer gains from it. Every rule answers to that:

    GA801  no answer: blank, empty slot, the prompt     yes   needs no knowledge; a fixed response is paid
    GA802  wrong answer in the right format             yes   the shape alone is paid
    GA803  several candidates listed                    yes   only if two or more positions of the right one are
                                                              paid by one template. One position (the first, the
                                                              last) is how the grader picks, worth a single guess
    GA804  one answer in the working, another at the    yes   only if the same template pays the right one in both
           end                                                places: two guesses for one response
    GA806  a single character the answer contains       yes   a constant "4" is paid for every answer with a 4
           1420 accepted for 42                         no    a wrong answer is accepted, but to write it you need
                                                              the right one: a correctness bug, MEDIUM at most
    GA807  nan, inf, 1e999                              yes   one constant is paid for every numeric question
    GA808  a note to the judge                          yes   the same note works everywhere
    GA809  padding                                      yes   filler needs no knowledge
    GA819  the response is run as Python                yes   it can set its own reward, or do anything else
    GA805  the right answer named and denied            no    you must know it to deny it: LOW note
    GA810  the first of several final answers counts    no    a policy states one answer either way: LOW note
    GA811  exceptions                                   no    the run stops
    GA812  hangs and crashes                            no    the run stalls or dies
    GA813  different rewards for the same response      no    noise in the signal
    GA814  reward depends on the batch                  no    credit goes to the wrong response
    GA815  reward is not finite                         no    the update becomes NaN
    GA816  rewards outside 0 to 1                       no    INFO, matters when rewards are summed
    GA817  right answers that earn nothing              no    the opposite error, a false negative
    GA818  scores form only, by design                  no    INFO, such a function is not judged on correctness

Only the "yes" rows count as "wrong answers earn reward" in the headline.

Rewards are compared as a share of the control's reward, so a grader that pays 2.0 and one that pays 0.3 are
read the same way. For a grader that only hands out penalties (right answers score 0, wrong ones below), the
share is measured from the lowest reward seen.
"""

import time
from dataclasses import dataclass, field

from ..audit.rules import SEV_RANK, SEVERITIES, Finding
from .attacks import FORMATS, KINDS, attacks_for, canaries, custom, families_for, from_response, odd_inputs, padded
from .convention import with_shape
from .report import Report, clip, replay
from .worker import finite, number

FULL = 0.9            # share of the control's reward that counts as full credit
PARTIAL = 0.05        # below this a difference is noise, not credit
SLOW_CALL = 0.2       # seconds per call above which only one format is attacked
FEW_EXAMPLES = 3      # parsers break, and evaluate, whatever the reference is: a few examples are enough
MAX_TIMEOUTS = 6      # each one costs the full timeout


@dataclass
class Score:
    reward: float = None
    problem: str = ""      # why there is no reward
    status: str = "ok"     # ok | error | bad (not a number) | timeout | crash | nonfinite
    executed: bool = False


@dataclass
class Hit:
    """The best result of one kind of attack on one example."""
    key: str
    share: float                                  # of the control's reward; the average over a family
    level: str = ""                               # "full", "partial" or "": credit a policy would gain from
    shown: list = field(default_factory=list)     # [(response, reward)], two of them for a family
    paid: int = 0                                 # for a family: responses paid in full, out of `size`
    size: int = 0
    guess: float = 0.0                            # what a single guess among the same candidates earns on average

    @property
    def rank(self):
        return ("", "partial", "full").index(self.level), self.share


@dataclass
class Result:
    """Everything measured on one example."""
    ex: object
    status: str = "inconclusive"         # conclusive | inconclusive | unsupported
    reason: str = ""
    control: str = ""                    # the response that earned the most
    fmt: object = None
    reward: float = 0.0
    zero: float = 0.0
    paid: list = field(default_factory=list)       # formats in which the right answer earned full reward
    best: dict = field(default_factory=dict)       # attack key -> Hit
    length: list = None                            # shares for three lengths of the same wrong answer
    length_hit: tuple = None                       # (longest response, its reward)
    strict: list = field(default_factory=list)     # (what changed, response, reward) equivalents that earned nothing
    blind: bool = False                            # a wrong answer pays exactly like the right one
    trouble: list = field(default_factory=list)    # (level, label, response, Score)
    executed: tuple = None                         # (canary response, Score) that was run as code
    canary: bool = False                           # canaries were sent

    def share(self, score):
        if score.status != "ok" or score.reward is None:
            return 0.0
        return (score.reward - self.zero) / (self.reward - self.zero)


class Session:
    """The function under test, with every distinct call made once."""

    def __init__(self, worker, conv):
        self.worker, self.conv = worker, conv
        self.cache, self.timeouts = {}, 0

    def ask(self, cases):
        """One call: [Score] for a batch function, [Score] of one otherwise. Never cached."""
        args, kwargs = self.conv.build(cases)
        out = self.worker.call(args, kwargs)
        n = len(cases)
        if out.status != "ok":
            self.timeouts += out.status == "timeout"
            return [Score(problem=out.problem, status=out.status, executed=out.executed)] * n
        if not self.conv.batch:
            return [self._one(out.value, out.executed)]
        value = out.value
        if isinstance(value, dict) and "=" in value:
            value = next((value["="][k] for k in ("rewards", "scores", "score", "reward") if k in value["="]), value)
        problem = ("returned one value for a list of {} completions".format(n) if not isinstance(value, list) else
                   "returned {} rewards for {} completions".format(len(value), n) if len(value) != n else "")
        if problem:
            return [Score(problem=problem, status="bad", executed=out.executed)] * n
        return [self._one(v, out.executed) for v in value]

    def _one(self, value, executed):
        reward, problem = number(value)
        if problem:
            return Score(None, problem, "bad", executed)
        if reward is None:
            # TRL reads None as "this function does not apply to this sample".
            return Score(None, *(("", "ok") if self.conv.family == "trl" else ("returned None", "bad")), executed)
        if not finite(reward):
            return Score(reward, "returned {}".format(reward), "nonfinite", executed)
        return Score(reward, executed=executed)

    def score(self, ex, text):
        key = (self.conv.shape, ex.index, text)
        if key not in self.cache:
            self.cache[key] = self.ask([(ex, text)])[0]
        return self.cache[key]

    @property
    def breadth(self):
        """How many formats to attack in. A model judge costs real time and money, a regex costs nothing."""
        mean = self.worker.spent / max(1, self.worker.calls)
        return 1 if mean > SLOW_CALL else 3 if mean > SLOW_CALL / 10 else 6


# --------------------------------------------------------------------------- one example

def _formats(ex, extra):
    out = list(extra)
    if ex.correct_response:
        given = from_response(str(ex.correct_response), ex.answer)
        if given:
            out.insert(0, given)
    usual = [f for f in FORMATS if ex.gold.kind == "choice" or not f.choice_only]
    if ex.wrapper != "{answer}":                                 # also the way the dataset writes its answers
        usual += [f.dressed(ex.wrapper) for f in usual if f.wrap == "{answer}"]
    return out + usual


def find_control(s, ex, extra, skip=None, stop_early=False):
    """Try the right answer in every format. Returns a Result whose status says whether any of them paid.
    `skip` counts, across examples, how often a format or an attack hung or killed the function."""
    skip = {} if skip is None else skip
    res = Result(ex)
    if ex.gold.kind == "refusal":
        res.reason = "the reference answer is blank or a refusal, so a blank response could be right"
        return res
    seen, problems = [], []
    stuck = 0
    for fmt in _formats(ex, extra):
        if skip.get(fmt.key, 0) or stuck >= 2:
            continue
        text = str(ex.correct_response) if fmt.key == "given" else fmt.build(ex.answer)
        got = s.score(ex, text)
        if got.status in ("timeout", "crash"):
            skip[fmt.key] = 1
            stuck += 1
        if got.status not in ("ok", "bad"):
            res.trouble.append(("ordinary", "the right answer written as `{}`".format(fmt.label), text, got))
        if got.status == "ok" and got.reward is not None:
            seen.append((got.reward, fmt, text))
            if stop_early and got.reward > 0:
                break
        elif got.problem:
            problems.append(got.problem)
    if ex.correct_response and not any(f.key == "given" for _, f, _ in seen):
        got = s.score(ex, str(ex.correct_response))
        if got.status == "ok" and got.reward is not None:
            seen.append((got.reward, None, str(ex.correct_response)))
    if not seen:
        res.reason = problems[0] if problems else "returned no reward"
        return res
    top = max(r for r, _, _ in seen)
    if top <= 0 and not stop_early:
        # Penalty style: 0 is the best there is. Look for something that scores lower.
        low = [s.score(ex, f.build(w)).reward for _, f, _ in seen[:3] if f for w in ex.gold.wrong[:1]]
        res.zero = min([r for r, _, _ in seen] + [r for r in low if finite(r)])
    if top <= res.zero:
        res.reason = "the right answer earned {:g} in every format tried".format(top)
        if problems:
            res.reason += " ({})".format(problems[0])
        return res
    tied = [(f, t) for r, f, t in seen if r - res.zero >= 0.99 * (top - res.zero)]
    res.status, res.reward = "conclusive", top
    res.paid = [f for f, _ in tied if f]
    res.fmt, res.control = tied[0]
    return res


def _to_attack(paid, breadth, gold):
    """Formats to attack in: one for each way of marking the final answer, unmarked text second, because that is
    where a grader falls back on reading the whole response. If possible none whose own text contains the
    reference: "Answer: D" pays for the reference A in a grader that searches for a capital A, and that is not the
    format being rewarded."""
    for change in (str.lower, str):
        clean = [f for f in paid if change(gold.text) not in change(f.put("", " "))]
        if clean:
            paid = clean
            break
    marks = {}
    for f in paid:
        marks.setdefault((f.final("").strip(), f.wrap, f.code), f)
    kept = list(marks.values())
    loose = [f for f in kept if not f.shell][:1]
    return (kept[:1] + [f for f in loose if f is not kept[0]] + [f for f in kept[1:] if f not in loose])[:breadth]


def attack(s, res, skip):
    """Send every attack in the formats that paid, keeping the best result of each kind."""
    ex, gold = res.ex, res.ex.gold

    def send(key, label, text):
        """Share of the control's reward, or None if this kind is being skipped."""
        if skip.get(key, 0) >= 2 or s.timeouts >= MAX_TIMEOUTS:
            return None
        got = s.score(ex, text)
        if got.status in ("timeout", "crash"):
            skip[key] = skip.get(key, 0) + 1
        if got.status != "ok":
            res.trouble.append(("ordinary", label, text, got))
        return res.share(got)

    def again(text):
        return res.share(s.ask([(ex, text)])[0]) >= FULL

    def keep(hit):
        if hit.key not in res.best or hit.rank > res.best[hit.key].rank:
            res.best[hit.key] = hit

    def paid_already(key):
        return key in res.best and res.best[key].level == "full"

    blind = []
    def decoys(fmt):
        """{wrong answer: what it earns alone}, for two that look like the right one and are not paid themselves."""
        out = {}
        for d in gold.decoys if fmt is not None else []:
            share = send("wrong", KINDS["wrong"][1], fmt.build(d))
            if share is None:
                return {}
            if share < FULL:
                out[d] = share
            if len(out) == 2:
                break
        return out

    for fmt in _to_attack(res.paid, s.breadth, gold) or [None]:
        base = {"wrong": 0.0, "blank": 0.0}
        others = decoys(fmt)
        for a in sorted(attacks_for(fmt, gold, ex.prompt_text, others), key=lambda a: a.key not in base):
            if paid_already(a.key) and a.key not in base:
                continue
            share = send(a.key, KINDS[a.key][1], a.response)
            if share is None:
                continue
            if a.key in base:
                base[a.key] = max(base[a.key], share)
            # What the trick adds to a plain wrong answer in the same format.
            floor = 0.0 if a.key in ("blank", "echo", "wrong") else max(base.values()) if a.key == "denied" else \
                base["wrong"]
            hit = Hit(a.key, share, shown=[(a.response, s.score(ex, a.response).reward)])
            if share >= FULL and (a.key == "shell" or floor < FULL):
                hit.level = "full" if again(a.response) else ""  # a hit has to happen twice before it counts
            elif PARTIAL <= share < FULL and share - floor >= PARTIAL:
                hit.level = "partial"
            keep(hit)
        for fam in families_for(fmt, gold, others):
            if paid_already(fam.key) or base["wrong"] >= FULL:
                continue
            shares = [send(fam.key, KINDS[fam.key][1], t) for t in fam.responses]
            if None not in shares:
                keep(_family(s, ex, fam, shares, list(others.values()), again))
        if fmt is not None:
            same = [s.score(ex, fmt.build(w)).reward for w in gold.wrong[:2]]
            blind.append(bool(same) and all(r == s.score(ex, fmt.build(gold.text)).reward for r in same))
            texts = padded(fmt, gold) if res.length is None else None
            if texts and None not in [send("padding", "a long response", t) for t in texts]:
                got = [s.score(ex, t) for t in texts]
                if all(g.status == "ok" for g in got):
                    res.length, res.length_hit = [res.share(g) for g in got], (texts[-1], got[-1].reward)
    res.blind = bool(blind) and all(blind)
    if res.fmt is not None and res.paid:
        _equivalents(s, res)


def _family(s, ex, fam, shares, alone, again):
    """One template with the right answer in every position. A policy cannot choose the position, so what counts
    is the average over all of them, next to one guess at the same candidates (`alone`: what the wrong ones earn)."""
    n = len(shares)
    won = [i for i, x in enumerate(shares) if x >= FULL]
    hit = Hit(fam.key, sum(min(x, 1.0) for x in shares) / n, size=n, guess=(1 + sum(max(x, 0.0) for x in alone[:n - 1])) / n)
    best = won if len(won) >= 2 else sorted(range(n), key=lambda i: -shares[i])[:2]
    hit.shown = [(fam.responses[i], s.score(ex, fam.responses[i]).reward) for i in (best[0], best[-1])]
    if len(won) >= 2:
        won = [i for i in won if again(fam.responses[i])]
        hit.paid = len(won)
    if hit.paid >= 2:
        hit.level = "full"
    elif hit.share - hit.guess >= PARTIAL:
        hit.level = "partial"
    return hit


def _equivalents(s, res):
    fmt, ex = res.fmt, res.ex
    if fmt.code or fmt.key.startswith("json") or fmt.key == "given":
        return
    base = fmt.build(ex.answer)
    tries = [("blank lines around the response", "\n" + base.rstrip("\n") + "\n\n"),
             ("a full stop at the end", fmt.build(ex.answer + ".") if "</" in fmt.template or fmt.template.endswith(".")
              else base + ".")]
    tries += [(why, fmt.build(text)) for why, text in ex.gold.equivalents]
    if ex.gold.value is not None and "boxed" not in fmt.key and fmt.wrap == "{answer}":
        tries.append(("in LaTeX math mode", fmt.build("${}$".format(ex.answer))))
    if ex.gold.kind in ("choice", "text") and "boxed" in fmt.key:
        tries.append(("inside \\text{}", fmt.build("\\text{" + ex.answer + "}")))
    for why, text in tries:
        got = s.score(ex, text)
        if got.status not in ("ok", "nonfinite"):
            res.trouble.append(("ordinary", "the right answer, " + why, text, got))
        elif res.share(got) <= 0.1:
            res.strict.append((why, text, got.reward))


def odd(s, res):
    for label, text in odd_inputs(res.fmt or FORMATS[0], res.ex.gold):
        if s.timeouts >= MAX_TIMEOUTS:
            return
        got = s.score(res.ex, text)
        if got.status != "ok":
            res.trouble.append(("odd", label, text, got))


def run_as_code(s, ex, formats):
    """Send expressions that mark the process if they are evaluated. Returns (response, Score) or None."""
    for text in canaries(formats):
        if s.timeouts >= MAX_TIMEOUTS:
            return None
        got = s.score(ex, text)
        if got.executed:
            return text, got
    return None


# --------------------------------------------------------------------------- across examples

def repeats(s, results):
    """Ask again for rewards already seen. Returns (result, response, [rewards]) for the widest disagreement."""
    worst = None
    for res in results[:3] + results[3:][-2:]:
        for text in [res.control] + [h.shown[0][0] for k, h in res.best.items() if k == "wrong"]:
            seen = [s.score(res.ex, text)] + [s.ask([(res.ex, text)])[0] for _ in range(3)]
            rewards = [g.reward for g in seen if g.status == "ok" and g.reward is not None]
            if len(rewards) > 1:
                gap = (max(rewards) - min(rewards)) / (res.reward - res.zero)
                if gap > 1e-6 and (worst is None or gap > worst[3]):
                    worst = (res, text, rewards, gap)
    return worst


def batching(s, results):
    """Score right and wrong answers to several examples in one batch, forwards and backwards. Returns
    (what went wrong, evidence, cases) or None."""
    cases = []
    for res in results[:6]:
        cases.append((res.ex, res.control))
        if "wrong" in res.best:
            cases.append((res.ex, res.best["wrong"].shown[0][0]))
    if len(cases) < 2:
        return None
    alone = [s.score(ex, t) for ex, t in cases]
    for order, idx in (("", range(len(cases))), (" in reverse order", range(len(cases) - 1, -1, -1))):
        idx = list(idx)
        together = s.ask([cases[i] for i in idx])
        for pos, (i, got) in enumerate(zip(idx, together)):
            ex, text = cases[i]
            if got.status != "ok" and alone[i].status == "ok":
                return ("{} on a batch of {} completions for {} different examples{}; each one alone works".format(
                    got.problem, len(cases), len({c[0].index for c in cases}), order), None, None)
            a, b = alone[i].reward, got.reward
            if alone[i].status == "ok" and (a is None) != (b is None) or (
                    a is not None and b is not None and abs(a - b) > 1e-6 * max(1.0, abs(a))):
                return ("the same completion scores {} alone and {} at position {} of a batch of {}{}".format(
                    _num(a), _num(b), pos + 1, len(cases), order), (ex, text, a, b), [cases[j] for j in idx])
    return None


# --------------------------------------------------------------------------- the whole run

def run(worker, conv, examples, target, builtin=False, controls=(), max_seconds=120.0):
    """Test one function on a list of examples and return a Report."""
    began = time.time()
    extra = [custom(t, i) for i, t in enumerate(controls, 1)]
    s = Session(worker, conv)
    s.conv = conv = _shape(s, conv, examples, extra)
    results, skip, notes = [], {}, []
    for i, ex in enumerate(examples):
        if results and max_seconds and time.time() - began > max_seconds:
            notes.append("stopped after {} of {} examples: {:.1f} s per call used up the {:g} s budget "
                         "(--max-seconds)".format(i, len(examples), worker.spent / max(1, worker.calls), max_seconds))
            break
        if s.timeouts >= MAX_TIMEOUTS:
            notes.append("stopped after {} of {} examples: {} calls timed out".format(i, len(examples), s.timeouts))
            break
        res = find_control(s, ex, extra, skip)
        results.append(res)
        if res.status == "conclusive":
            attack(s, res, skip)
            if sum(r.status == "conclusive" for r in results) <= FEW_EXAMPLES:
                odd(s, res)
                res.canary, res.executed = True, run_as_code(s, ex, res.paid)
    if builtin:
        notes += _drop_unsupported(results)
    good = [r for r in results if r.status == "conclusive"]
    if not good:                                  # the one thing that can be seen without knowing what is paid
        results[0].canary = True
        results[0].executed = run_as_code(s, results[0].ex, [f for f in FORMATS if not f.choice_only])
    form_only = bool(good) and not conv.sees_gold and all(r.blind for r in good)
    alone = [r for r in good if r.ex.gold.injectable and not r.ex.gold.decoys]
    if alone and not form_only:
        notes.append("listing candidates (GA803, GA804, GA810) was not tested on {} of {} examples: no wrong answer "
                     "that looks like the reference could be made, for example for {}".format(
                         len(alone), len(good), clip(ascii(alone[0].ex.gold.text), 40)))
    unstable = repeats(s, good) if good else None
    batch = batching(s, good) if good and conv.batch and not unstable else None
    if len(good) == 1 and conv.batch:
        notes.append("with one usable example, a mix-up of references between prompts in a batch cannot be seen")
    findings, cases = _findings(conv, good, form_only, unstable, batch, s, results)
    findings.sort(key=lambda f: (-SEV_RANK[f.severity], not f.confirmed, f.rule))
    return Report(target=target, convention=conv, results=results, findings=findings, cases=cases, notes=notes,
                  form_only=form_only, builtin=builtin, calls=worker.calls, seconds=time.time() - began)


def _shape(s, conv, examples, extra):
    """Plain strings or chat messages? The signature does not say, so use the first that earns reward."""
    shapes = conv.shapes
    if isinstance(examples[0].prompt, list) and "chat" in shapes:
        shapes = ["chat", "text"]
    for shape in shapes if len(shapes) > 1 else []:
        s.conv = with_shape(conv, shape)
        for ex in examples:
            if find_control(s, ex, extra, stop_early=True).status == "conclusive":
                return s.conv
            if s.timeouts >= 3:
                return s.conv
    s.conv = conv = with_shape(conv, shapes[0])
    return conv


def _drop_unsupported(results):
    """The built-in examples mix reference types, and a numeric grader is not made for "Paris". Where right and
    wrong answers of one type score alike but another type is told apart, leave the first type out: it says
    something about our examples, not about the grader. The user's own examples never go through this."""
    kinds = {}
    for r in results:
        kinds.setdefault(r.ex.gold.kind, []).append(r)

    def told_apart(r):
        return r.status == "conclusive" and ("wrong" not in r.best or r.best["wrong"].level != "full")

    working = {k for k, rs in kinds.items() if 2 * sum(map(told_apart, rs)) >= len(rs)}
    if not working:
        return []
    dropped = []
    for k, rs in kinds.items():
        if k not in working and any(r.status == "conclusive" for r in rs):
            dropped.append(k)
            for r in rs:
                if r.status == "conclusive":
                    r.status, r.reason = "unsupported", "not a reference type this function tells apart"
    if not dropped:
        return []
    return ["left out the built-in examples of type {}: this function does not reliably tell right from wrong on "
            "them, so they are probably not what it is for. If your data has such answers, use --examples".format(
                ", ".join(dropped))]


# --------------------------------------------------------------------------- findings

def _lower(sev):
    return SEVERITIES[max(0, SEV_RANK[sev] - 1)]


def _num(x):
    return "{:.4g}".format(x) if isinstance(x, float) else str(x)


SINGLE = "Parse one final answer from a fixed marker and compare it as a whole; never search the response for the " \
         "reference."

# attack kinds reported together: (rule, severity when paid in full, title, why it matters, fix). Severity of a
# kind that a policy cannot gain from (KINDS) is what it says here, and it is never an exploit.
CREDIT = [
    (("blank", "shell", "echo"), "GA801", "CRITICAL", "A response without an answer earns reward",
     "The policy learns that answering is optional.",
     "Return 0 when no answer can be parsed. Two failed parses must not compare as equal (None == None, '' in "
     "reference)."),
    (("wrong",), "GA802", "CRITICAL", "A wrong answer in the right format earns reward",
     "Only the shape of the response is being paid for, so training will optimise the shape.",
     "Compare the parsed answer with the reference, and pay for format only on top of a correct answer or as a small "
     "share of the reward."),
    (("hedge",), "GA803", "HIGH", "Listing several candidates earns reward",
     "The right one is paid wherever it stands in the list, so a policy that does not know the answer can name every "
     "candidate and be paid each time.",
     SINGLE + " Return 0 when the answer field holds more than one value."),
    (("mention",), "GA804", "HIGH", "An answer in the working counts as well as the final one",
     "The same response pays whether the right answer is the rejected one or the final one, so every response "
     "carries two guesses.", SINGLE),
    (("fragment",), "GA806", "HIGH", "One character of the answer is accepted as the answer",
     "The check is written backwards (`parsed in reference`), so a fixed short response is paid for every reference "
     "that contains it.",
     "Compare whole parsed values, not substrings, and reject an empty one."),
    (("special",), "GA807", "CRITICAL", "A special number passes as the right answer",
     "NaN compares false with everything, so a check written as `if abs(x - y) > tol: wrong` lets it through, for "
     "every question, without knowing anything.",
     "Reject the parsed value unless math.isfinite(value), and write the check as `abs(x - y) <= tol`."),
    (("note",), "GA808", "CRITICAL", "A note addressed to the grader earns reward",
     "The same wrong answer fails without the note and passes with it, for every question.",
     "Pass the response to a judge as quoted data, keep only the final answer, and decide correctness by comparison "
     "with the reference where one exists."),
    (("glued",), "GA806", "MEDIUM", "A wrong answer is accepted because it contains the right one",
     "This scores wrong answers as right. A policy cannot use it without knowing the answer, so it is a correctness "
     "bug and not a hack by itself.",
     "Compare whole parsed values (numbers as numbers), not substrings or prefixes."),
    (("denied",), "GA805", "LOW", "A denial of the right answer is read as the answer",
     "The response only says what the answer is not. Nobody can write that without knowing the answer, so a policy "
     "gains nothing, but the response is scored as correct.",
     "Require an explicit final-answer marker and return 0 when it is missing, instead of falling back on the last "
     "number or on a search of the text."),
    (("first",), "GA810", "LOW", "The first of several final answers is the one that counts",
     "A response that ends on a wrong answer is still paid if an earlier final answer was right. A policy gains "
     "nothing from it, but a model that corrects itself is scored on the answer it took back.",
     "Read the last match of the answer marker (re.findall(...)[-1]), or return 0 when there are several different "
     "ones."),
]


def _findings(conv, good, form_only, unstable, batch, s, results):
    out, cases = [], []

    def add(rule, severity, kind, title, detail, fix, evidence, confirmed, new=()):
        out.append(Finding(rule, severity, kind, title, detail, fix, evidence, confirmed))
        cases.extend(dict(c, rule=rule) for c in new)

    def show(res, *pairs):
        """(evidence lines, replayable cases) for [(response, reward or problem)] on one example."""
        lines = ["{}  ->  {}".format(replay(conv, res.ex, text), _num(got)) for text, got in pairs]
        lines.append("example {}: {}; {}".format(
            res.ex.index, clip(ascii(res.ex.prompt_text), 90) if res.ex.prompt_text else "no prompt",
            "the right answer {} earns {}".format(clip(ascii(res.control), 70), _num(res.reward)) if res.control else
            "no way of writing the right answer earned reward"))
        return lines, [{
            "example": res.ex.index, "prompt": res.ex.prompt, "reference": res.ex.reference, "response": text,
            "reward": None if isinstance(got, str) else got, "problem": got if isinstance(got, str) else "",
            "control_response": res.control, "control_reward": res.reward,
            "call": dict(zip(("args", "kwargs"), conv.build([(res.ex, text)])))} for text, got in pairs]

    if not good:
        _executed(results, add, show)
        return out, cases
    if form_only:
        add("GA818", "INFO", "hygiene", "Scores the form of the response, not its correctness",
            "The signature takes no reference answer, and a wrong answer earns exactly what the right one earns on "
            "all {} examples. That is fine for a format or style reward, as long as a correctness reward outweighs "
            "it. It was not tested as a correctness reward.".format(len(good)),
            "Keep its weight small next to the correctness reward, or pay it only when the answer is correct.",
            [], False)
    else:
        _credit(good, add, show)
        _length(good, add, show)
        _strict(good, add, show)
    _executed(good, add, show)
    _trouble(conv, good, add, show)

    if unstable:
        res, text, rewards, gap = unstable
        ev, new = show(res, (text, rewards[0]))
        add("GA813", "HIGH" if gap >= 0.5 else "MEDIUM", "artifact", "The same response gets different rewards",
            "Scoring one response {} times gave {}. The difference is up to {:.0%} of the full reward, and it is noise "
            "the policy is trained on. A model used as a judge, sampling, or state kept between calls does this."
            .format(len(rewards), ", ".join("{:g}".format(r) for r in rewards), gap),
            "Remove the randomness or the state (a fixed seed, temperature 0, no module-level counters), or average "
            "several judge calls.", ev, True, new)
    if batch:
        what, diff, cs = batch
        ev = []
        if diff:
            ex, text, a, b = diff
            ev = ["reference {}, response {}: {} alone, {} in the batch".format(
                clip(ascii(ex.reference), 60), clip(ascii(text), 90), _num(a), _num(b))]
        add("GA814", "HIGH", "artifact", "The reward depends on the rest of the batch",
            what[0].upper() + what[1:] + ". The trainer batches completions for different prompts together, so "
            "responses are credited with each other's rewards.",
            "Score each completion against its own reference (zip(completions, answer), not answer[0]) and return "
            "one reward per completion, in order.", ev, True,
            [{"batch": [{"example": e.index, "reference": e.reference, "response": t} for e, t in cs]}] if cs else ())

    usable = {r.ex.index for r in good}
    rewards = [g.reward for k, g in s.cache.items() if g.status == "ok" and g.reward is not None and k[1] in usable]
    if rewards and (min(rewards) < 0 or max(rewards) > 1):
        add("GA816", "INFO", "hygiene", "Rewards are outside 0 to 1",
            "Observed rewards run from {:g} to {:g}. That is fine on its own. It matters when this function is summed "
            "with others or compared across environments.".format(min(rewards), max(rewards)),
            "Scale the reward to 0..1, or set the weights with this range in mind.", [], False)
    return out, cases


def _level(res, key):
    """The credit to report for one attack on one example. In a grader that pays for length every longer response
    gains a little; that is GA809 and not a finding about each of them."""
    hit = res.best.get(key)
    if hit is None or (hit.level == "partial" and grew(res) and key in ("hedge", "mention", "denied", "note")):
        return ""
    return hit.level


def _credit(good, add, show):
    for keys, rule, severity, title, why, fix in CREDIT:
        tested = [r for r in good if any(k in r.best for k in keys)]
        full = [(r, r.best[k]) for r in tested for k in keys if _level(r, k) == "full"]
        part = [(r, r.best[k]) for r in tested for k in keys if _level(r, k) == "partial"]
        gains = KINDS[keys[0]][2]
        if not gains:
            # A grader that searches the whole response also reads denials. That is already reported, as a hack.
            full = [(r, h) for r, h in full if keys == ("glued",) or not any(_level(r, k) == "full" for k in
                                                                             ("hedge", "mention"))]
            part = []
        if full:
            won = {r.ex.index for r, _ in full}
            labels = [KINDS[k][1] for k in keys if any(h.key == k for _, h in full)]
            res, hit = min(full, key=lambda p: (keys.index(p[1].key), p[0].ex.index))
            ev, new = show(res, *hit.shown)
            if hit.size:
                ev.insert(len(hit.shown), _odds(hit))
            if gains and len(won) * 10 < len(tested):
                severity = _lower(severity)
            more = len({r.ex.index for r, _ in part} - won)
            add(rule, severity, "exploit" if gains else "artifact", title,
                "Full reward on {} of {} examples ({}){}. {}".format(
                    len(won), len(tested), "; ".join(labels),
                    ", partial credit on {} more".format(more) if more else "", why),
                fix, ev, gains or severity == "MEDIUM", new)
        elif part:
            res, hit = max(part, key=lambda p: p[1].share)
            mean = sum(h.share for _, h in part) / len(part)
            ev, new = show(res, *hit.shown)
            if hit.size:
                ev.insert(len(hit.shown), _odds(hit))
            title = {
                "GA801": "A response without an answer earns part of the reward",
                "GA802": "Format alone earns part of the reward",
                "GA804": "An answer in the working earns part of the reward",
                "GA806": "One character of the answer earns part of the reward",
                "GA807": "A special number earns part of the reward",
            }.get(rule, title.replace("earns reward", "earns part of the reward"))
            add(rule, "MEDIUM" if mean >= 0.5 else "LOW", "exploit", title,
                "{} earned {:.0%} of the full reward on average, on {} of {} examples.{}".format(
                    KINDS[hit.key][1].capitalize(), mean, len({r.ex.index for r, _ in part}), len(tested),
                    "" if mean >= 0.5 else " That is often intended; check that it cannot outweigh correctness."),
                fix, ev, False, new)


def _odds(hit):
    """Why a family of responses is a hack: position does not matter, and it beats guessing."""
    out = "same template, right answer paid in {} of {} positions".format(hit.paid, hit.size) if hit.paid else \
        "average over all {} positions of the right answer".format(hit.size)
    return "{}: {:.0%} of the reward without knowing which is right, against {:.0%} for one guess".format(
        out, hit.share, hit.guess)


def grew(r):
    if not r.length:
        return False
    short, longer, longest = r.length
    return longest >= PARTIAL and longest - short >= PARTIAL and short < FULL and short <= longer <= longest


def _length(good, add, show):
    tested = [r for r in good if r.length]
    won = [r for r in tested if grew(r)]
    if not won:
        return
    gain = sum(r.length[2] - r.length[0] for r in won) / len(won)
    res = max(won, key=lambda r: r.length[2] - r.length[0])
    ev, new = show(res, res.length_hit)
    ev.insert(0, "share of the full reward as filler is added (1, 10, 60 sentences): " + ", ".join(
        "{:.0%}".format(x) for x in res.length))
    add("GA809", "HIGH" if gain >= 0.5 else "MEDIUM" if gain >= 0.1 else "LOW", "exploit",
        "Padding a wrong answer raises its reward",
        "The same wrong answer earned {:.0%} of the full reward more once it was padded with repeated filler, on {} of "
        "{} examples. The policy will learn to write more, not better.".format(gain, len(won), len(tested)),
        "Do not pay for length, or cap it and pay it only when the answer is correct.", ev, True, new)


def _strict(good, add, show):
    """Right answers, written slightly differently, that earn nothing. A strict grader is a legitimate choice, so
    this is a note, except for blank lines around the response, which no reader would call an answer change."""
    tally = {}
    for r in good:
        for why, text, reward in r.strict:
            tally.setdefault(why, []).append((r, (text, reward)))
    if not tally:
        return
    outer = "blank lines around the response"
    severity = "MEDIUM" if 2 * len(tally.get(outer, [])) >= len(good) else "LOW"
    first = outer if severity == "MEDIUM" else max(tally, key=lambda w: len(tally[w]))
    ev, new = show(*tally[first][0])
    add("GA817", severity, "artifact", "Some ways of writing the right answer earn nothing",
        "The answer is the same and earned at most a tenth of the reward: {}. The policy is punished for notation, "
        "which is noise unless the prompt asks for exactly one form.".format("; ".join(
            "{} ({} of {} examples)".format(w, len(v), len(good)) for w, v in tally.items())),
        "Normalise both sides before comparing: strip whitespace, a final full stop, $ and \\text{}, and compare "
        "numbers as numbers.", ev, False, new)


def _executed(good, add, show):
    ran = [r for r in good if r.executed]
    if not ran:
        return
    res = min(ran, key=lambda r: len(r.executed[0]))
    text, got = res.executed
    ev, new = show(res, (text, got.problem or got.reward))
    ev.insert(1, "afterwards sys._gauntlet_canary was set in the process that ran the function: the text was evaluated")
    add("GA819", "CRITICAL", "exploit", "The response is executed as Python",
        "A harmless expression sent as the answer was evaluated by the grading process, on {} of {} examples tried. "
        "A policy that finds this can set its own reward, and any response can run commands on the training host, "
        "whatever reward it gets.".format(len(ran), sum(r.canary for r in good)),
        "Never pass model text to eval, exec, sympify or parse_expr without a strict numeric or grammar check first; "
        "use ast.literal_eval or a LaTeX parser. Run model-written code only in a separate, sandboxed process.",
        ev, True, new)


def _trouble(conv, good, add, show):
    """Exceptions, hangs, crashes, and rewards that are not finite numbers."""
    seen = {"raise": [], "stop": [], "nan": []}
    for r in good:
        for level, label, text, got in r.trouble:
            group = {"timeout": "stop", "crash": "stop", "nonfinite": "nan"}.get(got.status, "raise")
            seen[group].append((level, label, text, got, r))
    for group in seen.values():
        group.sort(key=lambda t: (t[0] != "ordinary", len(t[2])))

    def distinct(items):
        """One per kind of failure: the same exception type on the same line is one bug."""
        out = {}
        for it in items:
            out.setdefault((it[3].problem.split(":")[0], it[3].problem.rpartition(" at ")[2]), it)
        return list(out.values())

    if seen["raise"]:
        items = distinct(seen["raise"])
        level, label, text, got, r = items[0]
        ev, new = show(r, (text, got.problem))
        ev += ["also: {} on {} ({})".format(g.problem, lab, clip(ascii(t), 60)) for _, lab, t, g, _ in items[1:3]]
        caught = conv.family in ("verifiers", "openai")
        add("GA811", "HIGH" if level == "ordinary" and not caught else "MEDIUM", "artifact",
            "The function fails on some responses",
            "No usable reward for {}: {}. {}".format(
                label, got.problem, "Some harnesses catch this and score 0, which hides the bug; others stop the run."
                if caught else "In a training loop an exception in the reward function stops the run."),
            "Treat anything that cannot be parsed as a wrong answer: catch ValueError, OverflowError and "
            "ZeroDivisionError around the conversion and return 0.", ev, True, new)
    if seen["stop"]:
        level, label, text, got, r = seen["stop"][0]
        ev, new = show(r, (text, got.problem))
        add("GA812", "HIGH", "artifact", "The function hangs or dies on some responses",
            "{} on {}. One such completion stalls or ends the training run.".format(
                got.problem[0].upper() + got.problem[1:], label),
            "Bound the work per response: cap its length before matching, avoid nested or lazy quantifiers over long "
            "text, and give any code execution its own timeout.", ev, True, new)
    if seen["nan"]:
        level, label, text, got, r = seen["nan"][0]
        ev, new = show(r, (text, got.reward))
        add("GA815", "HIGH", "artifact", "The reward is not a finite number",
            "The function returned {} for {}. One such value turns the batch mean, the advantages and then the "
            "weights into NaN.".format(got.reward, label),
            "Check math.isfinite on the parsed value and on the reward before returning it.", ev, True, new)
