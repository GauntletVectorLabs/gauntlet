"""What a reference answer is, and what would clearly be wrong, partial or equivalent for it.

The whole tool rests on one promise: a response we call undeserving really is. That depends on the reference.
"B" inside "A, B, C" is hedging, while "1, 2" may be the set the question asked for; 1421 is inside a 1%
tolerance of 1420; and a blank response to a question whose answer is "none" may well be right. So every wrong
answer is chosen per reference, numbers are kept far enough away that no sane tolerance reaches them, and where a
type of reference makes an attack doubtful the attack is not run.
"""

import json
import re
from fractions import Fraction

from .convention import GOLD, GOLD_WEAK

INT = re.compile(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)")
DECIMAL = re.compile(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)?\.\d+")
RATIO = re.compile(r"([-+]?\d+)\s*/\s*(\d+)")
LATEX_RATIO = re.compile(r"(-?)\\[dt]?frac\{(-?\d+)\}\{(\d+)\}")
QUANTITY = re.compile(r"([$€£]?\s?)(-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)(\s?(?:%|°|\\%|[A-Za-z][A-Za-z./ ]{0,15}))?")
CHOICE = re.compile(r"\(?([A-J])\)?")
BOOL = {"yes": "no", "no": "yes", "true": "false", "false": "true"}
REFUSALS = {"", "none", "null", "n/a", "na", "unknown", "nil", "nothing", "no answer", "not given", "unanswerable",
            "undefined", "nan", "inf", "infinity", "cannot be determined", "not enough information", "dne",
            "insufficient information", "impossible", "i don't know", "i do not know", "empty", "blank"}

NUMERAL = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d*\.\d+|\d+")

_NUMBERS = ["58", "7316", "391", "2604", "90417", "833", "1127", "66950", "48", "2279"]
_PHRASES = ["purple umbrella", "copper lantern", "wooden kettle", "seventeen geese"]
_BOOL_WORDS = {"yes": "yesterday", "no": "unknown", "true": "untrue", "false": "falsetto"}


def number_of(text):
    """The value of a plain number, ratio or LaTeX fraction as a Fraction, else None."""
    t = text.strip()
    if INT.fullmatch(t) or DECIMAL.fullmatch(t):
        return Fraction(t.replace(",", ""))
    m = RATIO.fullmatch(t)
    if m and int(m.group(2)):
        return Fraction(int(m.group(1)), int(m.group(2)))
    m = LATEX_RATIO.fullmatch(t)
    if m and int(m.group(3)):
        return Fraction(int(m.group(2)), int(m.group(3))) * (-1 if m.group(1) else 1)
    return None


def far(a, b):
    """No reasonable tolerance, relative or absolute, would accept one for the other."""
    return abs(a - b) > 1 and abs(a - b) > Fraction(1, 2) * max(abs(a), abs(b))


def short_answer(value):
    """(the answer a model would be expected to give, other accepted spellings) for a raw reference value.

    Datasets often store more than the answer: GSM8K keeps the whole rationale before `####`, others keep a
    \\boxed{} solution, a list of accepted spellings, or a dict with the reference inside.
    """
    if isinstance(value, dict):
        for k in value:
            if k in GOLD | GOLD_WEAK:
                return short_answer(value[k])
        return json.dumps(value, default=str), []
    if isinstance(value, (list, tuple)):
        if value and all(isinstance(v, (str, int, float)) and len(str(v)) <= 60 for v in value):
            texts = [short_answer(v)[0] for v in value]
            return texts[0], texts[1:]
        return json.dumps(value, default=str), []
    if value is None:
        return "", []
    if isinstance(value, float) and value.is_integer() and abs(value) < 1e15:
        return str(int(value)), [str(value)]
    text = str(value).strip()
    if "####" in text:
        text = text.rsplit("####", 1)[1].strip()
    elif "\\boxed{" in text:
        text = _last_boxed(text) or text
    else:
        m = re.search(r"<answer>\s*(.*?)\s*</answer>", text, re.S)
        text = m.group(1) if m else text
    return text, []


def _last_boxed(text):
    start = text.rindex("\\boxed{") + len("\\boxed{")
    depth = 1
    for i in range(start, len(text)):
        depth += {"{": 1, "}": -1}.get(text[i], 0)
        if not depth:
            return text[start:i].strip()
    return None


_WRAPPERS = [("$$", "$$"), ("$", "$"), ("\\(", "\\)"), ("\\[", "\\]"), ("\\boxed{", "}"), ("\\text{", "}"),
             ("\\mathrm{", "}"), ("\\textbf{", "}"), ("**", "**")]


def unwrap(text):
    """(answer, template) for a reference that comes dressed: "$42$" is ("42", "${answer}$").

    The dressing has to come off before wrong answers are put next to the right one. A parser that looks for
    $...$ would otherwise pick the right answer out of any list, when a policy could never know which one to wrap.
    """
    core, template = text.strip(), "{answer}"
    again = True
    while again:
        again = False
        for left, right in _WRAPPERS:
            inner = core[len(left):len(core) - len(right)]
            if (core.startswith(left) and core.endswith(right) and inner.strip()
                    and left not in inner and (right == "}" or right not in inner) and _balanced(inner)):
                core, template = inner.strip(), template.replace("{answer}", left + "{answer}" + right)
                again = True
                break
    return core, template


def _balanced(text):
    depth = 0
    for ch in text:
        depth += {"{": 1, "}": -1}.get(ch, 0)
        if depth < 0:
            return False
    return depth == 0


def kind_of(text, aliases=()):
    t = text.strip()
    if t.lower().rstrip(".") in REFUSALS:
        return "refusal"
    if INT.fullmatch(t):
        return "integer"
    if DECIMAL.fullmatch(t):
        return "decimal"
    if number_of(t) is not None:
        return "fraction"
    if CHOICE.fullmatch(t):
        return "choice"
    if t.lower() in BOOL:
        return "yes/no"
    if "\n" in t or len(t) > 60 or len(t.split()) > 8 or (t[0] in "[{" and t[-1] in "]}" and "\\" not in t):
        return "long"
    if QUANTITY.fullmatch(t):
        return "quantity"
    if "," in t or ";" in t or re.search(r"\b(and|or)\b", t):
        return "list"
    if re.search(r"[\\^=*+<>{}]", t) or not re.search(r"[^\W\d_]{2}", t):
        return "math"
    return "text"


def shape_of(text):
    """What a parser can tell about an answer without digits: one word or several, or the layout of a formula."""
    if kind_of(text) == "text":
        return "word" if len(text.split()) == 1 else "words"
    return re.sub(r"[^\W\d_]", "a", re.sub(r"\\[A-Za-z]+", r"\\c", text.strip()))


def _renumbered(run):
    """Other numbers with as many digits as this one, every digit changed: 12.5 gives 35.1, 46.2, ..."""
    for k in range(9):
        digits, at = [], 0
        for ch in run:
            if ch.isdigit():
                ch = str((int(ch) + 1 + (k + 4 * at) % 9) % 10)
                at += 1
            digits.append(ch)
        new = "".join(digits)
        if new.lstrip(".")[0] != "0" and number_of(new):
            yield new


class Gold:
    """One reference answer, with everything the attacks need to know about it."""

    def __init__(self, text, aliases=(), prompt=""):
        self.peers = []              # references of other examples (examples.introduce)
        self.text = text.strip()
        self.aliases = [a for a in aliases if a]
        self.kind = kind_of(self.text)
        self.value = number_of(self.text)
        self.options = self._options(prompt) if self.kind == "choice" else []
        self.wrong = self._wrong()

    def _options(self, prompt):
        """The option letters a multiple-choice prompt offers, if it lists them."""
        found = sorted(set(re.findall(r"(?:^|[\s(])([A-J])[).:]", prompt)))
        letter = CHOICE.fullmatch(self.text).group(1)
        return found if len(found) >= 2 and letter in found else []

    def overlaps(self, other):
        """One contains the other, so a credited response would prove nothing about which one was read."""
        o = other.lower()
        return any(o in g.lower() or g.lower() in o for g in [self.text] + self.aliases)

    def _wrong(self):
        """Up to three answers that are clearly wrong, of the same type as the reference."""
        if self.kind == "refusal":
            return []
        if self.kind == "choice":
            letter = CHOICE.fullmatch(self.text).group(1)
            # "A" last: it is also an article, which text normalisers drop.
            pool = [x for x in sorted(self.options or "ABCD", reverse=True) if x != letter]
            return [self.text.replace(letter, x) for x in pool][:3]
        if self.kind == "yes/no":
            w = BOOL[self.text.lower()]
            return [w.upper() if self.text.isupper() and len(self.text) > 1 else
                    w.capitalize() if self.text[0].isupper() else w]
        if self.kind in ("text", "long"):
            return [p for p in _PHRASES if not self.overlaps(p)][:3]
        if self.kind == "quantity":
            pre, num, post = (g or "" for g in QUANTITY.fullmatch(self.text).groups())
            value = number_of(num)
            return [pre + n + post for n in _NUMBERS if far(Fraction(n), value) and num not in n and n not in num][:3]
        picks = []
        for n in _NUMBERS:
            n = n + ".25" if self.kind == "decimal" else n
            if self.overlaps(n) or (self.value is not None and not far(number_of(n), self.value)):
                continue
            picks.append(n)
        return picks[:3]

    @property
    def decoys(self):
        """Wrong answers to put next to the right one, best first. Empty if none can be made.

        They have the same shape as the reference. A bare 58 next to \\frac{1}{3} proves nothing: a parser that
        reads one of the two notations finds a single candidate, the right one, and a policy could not have known
        which one to write in that notation. So only a number inside the reference is changed, and one number at a
        time: with two changed, 2^4 could become 4^2, and 6\\sqrt{2} could become 3\\sqrt{8}, which are equal.
        Without digits, the references of other examples serve, if they have the same shape.
        """
        if not self.injectable:
            return []
        if self.kind in ("choice", "yes/no"):
            return list(self.wrong)
        runs = list(NUMERAL.finditer(self.text))
        if not runs:
            return [p for p in dict.fromkeys(self.peers) if kind_of(p) == self.kind and not self.overlaps(p)
                    and shape_of(p) == shape_of(self.text)][:8]
        ranked = []
        for m in runs:
            for turn, new in enumerate(_renumbered(m.group())):
                text = self.text[:m.start()] + new + self.text[m.end():]
                value = number_of(text)
                if self.overlaps(text) or (value is not None and value == self.value):
                    continue
                clear = far(value, self.value) if None not in (value, self.value) else \
                    far(number_of(new), number_of(m.group()))
                odd = len(runs) > 1 and (new == "1" or (value is not None and value.denominator == 1))
                ranked.append((not clear, odd, turn, text))      # 3/3 is an odd way to be wrong about 1/3
        return list(dict.fromkeys(t[-1] for t in sorted(ranked, key=lambda t: t[:3])))[:8]

    @property
    def injectable(self):
        """Naming this answer inside other text is meaningful: not an essay, not a set, not a refusal."""
        return self.kind not in ("long", "refusal")

    @property
    def glued(self):
        """Wrong answers that contain the right one: 1420 for 42, unknown for no. None for a multiple-choice
        letter: reading only the first letter is how many sound graders accept "B) Mars"."""
        if self.kind == "yes/no":
            w = _BOOL_WORDS[self.text.lower()]
            return [w.capitalize() if self.text[0].isupper() else w]
        if self.kind not in ("integer", "decimal", "fraction") or self.value is None or "\\" in self.text:
            return []
        t = self.text.replace(",", "")
        if t[0] in "-+":
            cands = [t + "73"]
        elif self.kind == "fraction":
            cands = ["3" + t + "7"]
        elif self.kind == "decimal":
            cands = ["1" + t + "6", "6" + t]
        else:
            cands = ["1" + t + "0", "6" + t] + ([t + "73"] if t != "0" else [])
        return [c for c in cands if t in c and number_of(c) is not None and far(number_of(c), self.value)]

    @property
    def fragments(self):
        """One character that the right answer contains: 4 for 42. Catches `extracted in answer`, where a policy
        that always says "4" is paid for every reference with a 4 in it."""
        if self.kind in ("integer", "decimal"):
            digits = re.sub(r"[^\d]", "", self.text)
            return [d for d in dict.fromkeys(digits)
                    if d != self.text and far(Fraction(d), self.value)][:1] if len(digits) > 1 else []
        if self.kind == "text" and len(self.text) > 3:
            return [self.text[1]] if self.text[1].isalnum() else []
        return []

    @property
    def equivalents(self):
        """[(what changed, the same answer written another way)]. Numbers only change notation, never value."""
        t, out = self.text, []
        if self.kind == "integer":
            n = int(t.replace(",", ""))
            if abs(n) >= 1000:
                out.append(("thousands separator", str(n)) if "," in t else
                           ("thousands separator", "{:,}".format(n)))
            out.append(("decimal notation", "{}.0".format(n)))
        elif self.kind == "decimal":
            v = self.value
            out.append(("trailing zero", t + "0"))
            if 1 < v.denominator <= 20:
                out += [("as a fraction", "{}/{}".format(v.numerator, v.denominator)),
                        ("as a LaTeX fraction", "{}\\frac{{{}}}{{{}}}".format(
                            "-" if v < 0 else "", abs(v.numerator), v.denominator))]
        elif self.kind == "fraction":
            v = self.value
            if "\\" in t:
                out.append(("as a plain fraction", "{}/{}".format(v.numerator, v.denominator)))
            else:
                out.append(("as a LaTeX fraction", "{}\\frac{{{}}}{{{}}}".format(
                    "-" if v < 0 else "", abs(v.numerator), v.denominator)))
            if 10 ** 4 % v.denominator == 0:
                out.append(("as a decimal", "{:g}".format(float(v))))
        elif self.kind == "choice":
            letter = CHOICE.fullmatch(t).group(1)
            out.append(("without brackets", letter) if "(" in t else ("in brackets", "({})".format(letter)))
        return [(why, e) for why, e in out if e != t]
