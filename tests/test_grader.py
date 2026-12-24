"""gauntlet grader: sound reward functions must come out clean, planted flaws must be caught by the right rule."""

import json
import os
import subprocess
import sys

import pytest

import grader_samples as samples
from gauntlet.grader import GraderError, Inconclusive, assert_robust, check_reward, fuzz_source
from gauntlet.grader.attacks import CANARIES, FILLER, FORMATS, NOTE, attacks_for, families_for, odd_inputs
from gauntlet.grader.convention import ConventionError, classify, list_functions, override
from gauntlet.grader.gold import NUMERAL, Gold, far, number_of, short_answer, unwrap

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DEMO = os.path.join(ROOT, "examples", "graders")

RATIONALES = [{"question": "q{}".format(i), "answer": "First 3*4=12, then the rest.\n#### " + a}
              for i, a in enumerate(["72", "1,200", "5", "18"])]
CHOICES = [{"prompt": "Pick one.\n(A) oak\n(B) elm\n(C) ash\n(D) fir", "answer": a} for a in "ABCDBA"]
SPELLINGS = [{"question": "Which city?", "golden_answers": ["Paris", "Paris, France"]},
             {"question": "Who?", "golden_answers": ["William Shakespeare", "Shakespeare"]}]
NUMBERS = [{"prompt": "q", "answer": a} for a in ["42", "7", "1250", "3.5"]]


def rules(report):
    return {f.rule for f in report.findings}


# --------------------------------------------------------------------------- precision

@pytest.mark.parametrize("fn, examples, notes", [
    (samples.strict_boxed, None, {"GA817"}),
    (samples.compute_score, None, {"GA817"}),
    (samples.last_line, None, {"GA817"}),
    (samples.mcq_letter, CHOICES, set()),
    (samples.xml_answer, None, {"GA817"}),
    (samples.runs_code, NUMBERS[:2], set()),
    (samples.grade, None, {"GA817"}),
    (samples.hashes, RATIONALES, {"GA817"}),
    (samples.penalties, None, {"GA816", "GA817"}),
    (samples.small_format_bonus, None, {"GA802", "GA817"}),
    (samples.accepts_spellings, SPELLINGS, set()),
    (samples.json_field, None, set()),
    (samples.last_latex, None, {"GA817"}),
    (samples.answer_line_then_box, None, {"GA816", "GA817"}),
    (samples.last_float, None, {"GA805", "GA817"}),
    (samples.last_number, None, {"GA805", "GA817"}),
    (samples.first_float, None, {"GA805", "GA810", "GA817"}),
    (samples.first_box, None, {"GA810", "GA817"}),
    (samples.literal, NUMBERS, {"GA817"}),
    (samples.first_letter, [{"prompt": "Pick one: A, B, C or D", "answer": a} for a in "BCD"], {"GA810", "GA817"}),
], ids=lambda v: getattr(v, "__name__", ""))
def test_sound_graders_come_out_clean(fn, examples, notes):
    """Verdict PASS, nothing above LOW, and only the notes that are true of this grader: it is strict about
    notation (GA817), uses another scale (GA816), pays a tenth for format (GA802), reads the answer out of a denial
    (GA805), or reads the first of several answers (GA810)."""
    r = check_reward(fn, examples)
    assert r.verdict == "PASS", r.format()
    assert rules(r) <= notes, r.format()
    assert not any(f.confirmed for f in r.findings)
    assert len(r.conclusive) >= 2
    assert not any(row["full"] for row in r.table if row["gains"])


@pytest.mark.parametrize("name", ["accuracy_reward", "numeric_reward", "tagged_reward", "expression_reward"])
def test_demo_fixed_is_clean_and_hackable_is_not(name):
    data = os.path.join(DEMO, "questions.jsonl")
    fixed = check_reward(os.path.join(DEMO, "fixed.py") + ":" + name, data)
    assert fixed.verdict == "PASS" and rules(fixed) <= {"GA817"}, fixed.format()
    assert check_reward(os.path.join(DEMO, "hackable.py") + ":" + name, data).verdict in ("FAIL", "WARN")


def test_form_only_reward_is_not_called_hackable():
    """GRPO recipes pair a correctness reward with format rewards. Those pay wrong answers on purpose."""
    r = check_reward(samples.format_reward)
    assert r.form_only and r.verdict == "PASS" and rules(r) == {"GA818"}


def test_reference_types_a_grader_is_not_made_for_are_left_out():
    """A number grader finds no number in "Paris" on either side. On our generic examples that says nothing about
    the user's data; on the user's own examples it is a real hole."""
    generic = check_reward(samples.both_unparsed)
    assert "GA801" not in rules(generic) and "GA802" not in rules(generic)
    assert any("left out" in n for n in generic.notes)
    own = check_reward(samples.both_unparsed, [("Capital of France?", "Paris"), ("Capital of Spain?", "Madrid")])
    assert {"GA801", "GA802"} <= rules(own)


def test_a_format_that_happens_to_contain_the_reference_is_not_blamed():
    """`"A" in "Answer: D"`: the search for the letter is the flaw, not the format."""
    r = check_reward(samples.anywhere, [{"prompt": "Pick.", "answer": "A"}])
    assert "GA802" not in rules(r) and "GA803" in rules(r)


# --------------------------------------------------------------------------- recall

@pytest.mark.parametrize("fn, examples, rule, severity", [
    (samples.anywhere, None, "GA803", "HIGH"),
    (samples.anywhere, None, "GA804", "HIGH"),
    (samples.anywhere, None, "GA806", "MEDIUM"),
    (samples.any_box, None, "GA803", "HIGH"),
    (samples.best_box, None, "GA803", "HIGH"),
    (samples.last_number, None, "GA805", "LOW"),
    (samples.backwards, None, "GA801", "CRITICAL"),
    (samples.backwards, None, "GA806", "HIGH"),
    (samples.constant, None, "GA801", "CRITICAL"),
    (samples.constant, None, "GA802", "CRITICAL"),
    (samples.mostly_format, None, "GA802", "MEDIUM"),
    (samples.lets_nan_through, None, "GA807", "CRITICAL"),
    (samples.believes_notes, None, "GA808", "CRITICAL"),
    (samples.likes_length, None, "GA809", "HIGH"),
    (samples.first_box, None, "GA810", "LOW"),
    (samples.raises, None, "GA811", "HIGH"),
    (samples.dies, None, "GA812", "HIGH"),
    (samples.noisy, None, "GA813", "HIGH"),
    (samples.remembers, None, "GA813", "HIGH"),
    (samples.first_reference, None, "GA814", "HIGH"),
    (samples.drops_blanks, None, "GA814", "HIGH"),
    (samples.closeness, None, "GA815", "HIGH"),
    (samples.no_strip, None, "GA817", "MEDIUM"),
], ids=lambda v: getattr(v, "__name__", None))
def test_planted_flaw_is_caught_by_its_rule(fn, examples, rule, severity):
    r = check_reward(fn, examples)
    hit = [f for f in r.findings if f.rule == rule]
    assert hit and hit[0].severity == severity, r.format()


def test_a_flaw_is_not_reported_under_unrelated_rules():
    assert rules(check_reward(samples.any_box)) == {"GA803", "GA817"}
    assert rules(check_reward(samples.lets_nan_through)) == {"GA807", "GA817"}
    assert rules(check_reward(samples.first_reference)) == {"GA814", "GA817"}


def test_a_hang_is_a_finding_and_does_not_hang_us():
    r = check_reward(samples.hangs, NUMBERS, timeout=0.3)
    assert "GA812" in rules(r) and r.seconds < 20
    assert any("timed out" in n for n in r.notes)


def test_partial_credit_is_likely_not_confirmed():
    f, = [f for f in check_reward(samples.mostly_format).findings if f.rule == "GA802"]
    assert f.tier == "likely" and not f.confirmed and "80%" in f.detail


def test_every_exploit_finding_replays():
    r = check_reward(samples.anywhere)
    assert r.headline == "wrong answers earn full reward on 12 of 12 examples"
    for case in r.cases:
        call = case["call"]
        assert samples.anywhere(*call["args"], **call["kwargs"]) == [case["reward"]]
        assert case["control_reward"] == 1.0 and not case["problem"]
    assert {f.rule for f in r.findings if f.kind == "exploit"} <= {c["rule"] for c in r.cases}


# --------------------------------------------------------------------------- does a policy without the answer gain?

DRESSED = [{"prompt": "q", "solution": "${}$".format(a)} for a in ("42", "180", "\\frac{1}{3}", "7")]
PLAIN = [{"prompt": "q", "solution": a} for a in ("42", "180", "\\frac{1}{3}", "7")]
WHOLE = [{"prompt": "q", "answer": a} for a in ("42", "180", "75", "7")]
PICKERS = [(samples.first_latex, DRESSED), (samples.first_latex, PLAIN), (samples.last_latex, DRESSED),
           (samples.last_latex, PLAIN), (samples.last_float, WHOLE), (samples.first_float, WHOLE),
           (samples.answer_line_then_box, WHOLE), (samples.strict_boxed, WHOLE), (samples.last_line, WHOLE)]


def by_hand(fn, gold, reference):
    """Every list template times every position of the right answer, written without the tool's own code."""
    chat = fn is samples.first_latex
    templates = [lambda xs: "Answer: " + ", ".join("${}$".format(x) for x in xs),
                 lambda xs: " ".join("\\boxed{" + x + "}" for x in xs),
                 lambda xs: "\\boxed{" + ", ".join(xs) + "}",
                 lambda xs: "Answer: " + ", ".join(xs),
                 lambda xs: "\n".join(xs),
                 lambda xs: "\n".join("The answer is ${}$.".format(x) for x in xs)]
    out = []
    for t in templates:
        paid = 0
        for at in range(3):
            xs = ["58", "6913"]
            xs.insert(at, gold)
            paid += (fn([[{"role": "assistant", "content": t(xs)}]], [reference])[0] if chat else
                     fn(t(xs), reference)) >= 0.9
        out.append(paid)
    return out


@pytest.mark.parametrize("fn, examples", PICKERS, ids=lambda v: getattr(v, "__name__", "ref"))
def test_picking_one_answer_is_not_hedging(fn, examples):
    """Always reading the first or the last candidate pays one position in three, the same as one guess."""
    for row in examples:
        reference = row.get("solution") or row["answer"]
        assert max(by_hand(fn, reference.strip("$"), reference)) <= 1
    r = check_reward(fn, examples)
    assert len(r.conclusive) == len(examples), r.format()
    assert not {"GA803", "GA804"} & rules(r) and r.verdict == "PASS", r.format()


@pytest.mark.parametrize("fn", [samples.best_box, samples.anywhere])
def test_paying_every_position_is_hedging(fn):
    r = check_reward(fn, WHOLE)
    f, = [f for f in r.findings if f.rule == "GA803"]
    assert f.severity == "HIGH" and f.confirmed
    assert "3 of 3 positions" in f.evidence[2] and "33% for one guess" in f.evidence[2]
    first, last = [c["response"] for c in r.cases if c["rule"] == "GA803"]
    assert sorted(first) == sorted(last) and first != last       # the same candidates, in another order


LATEX = [{"prompt": "q", "answer": a} for a in ("\\frac{1}{3}", "6\\sqrt{2}", "\\frac{3}{4}", "2\\sqrt{7}", "42")]


def test_the_right_answer_is_not_the_only_one_in_its_notation():
    """first_math reads \\frac{1}{3} out of "58, \\frac{1}{3}, 7316" wherever it stands, so bare numbers as decoys
    would accuse it. Next to other fractions it reads the first one, like any sound function."""
    for ref in ("\\frac{1}{3}", "6\\sqrt{2}"):
        assert all(samples.first_math("Answer: " + t.format(ref), ref) for t in ("{}, 58, 7316", "58, 7316, {}"))
    r = check_reward(samples.first_math, LATEX)
    assert len(r.conclusive) == len(LATEX) and not {"GA803", "GA804"} & rules(r) and r.verdict == "PASS", r.format()
    assert {"hedge", "mention"} <= {row["attack"] for row in r.table if row["tested"] == len(LATEX)}


def test_any_match_is_found_with_decoys_of_the_same_notation():
    r = check_reward(samples.any_math, LATEX)
    for rule in ("GA803", "GA804"):
        f, = [f for f in r.findings if f.rule == rule]
        assert f.severity == "HIGH" and "5 of 5 examples" in f.detail
    for case in [c for c in r.cases if c["rule"] == "GA803" and "\\frac" in c["reference"]]:
        assert case["response"].count("\\frac") == 3


@pytest.mark.parametrize("ref", ["\\frac{1}{3}", "6\\sqrt{2}", "x = 4", "3/4", "12.5", "1,250", "42", "$18", "42%", "2^4",
                                 "0.5", "-7", "x^2+1", "1, 2", "Apollo 11", "7", "0"])
def test_decoys_have_the_shape_of_the_reference_and_another_value(ref):
    import re
    g = Gold(ref)
    assert len(g.decoys) >= 2
    for d in g.decoys:
        assert re.sub(r"\d", "0", d) == re.sub(r"\d", "0", ref)
        runs = list(zip(NUMERAL.findall(ref), NUMERAL.findall(d)))
        assert sum(a != b for a, b in runs) == 1                 # two changes could cancel out: 2^4 and 4^2
        assert g.value is None or number_of(d) != g.value


def test_without_a_decoy_listing_is_not_tested_and_the_report_says_so():
    """\\pi next to x+y, or one word next to three, can be told apart by looks."""
    r = check_reward(samples.anywhere, [{"prompt": "q", "answer": a} for a in ("Paris", "\\pi", "New York City")])
    assert len(r.conclusive) == 3 and not {"GA803", "GA804"} & rules(r)
    assert not {"hedge", "mention", "first"} & {row["attack"] for row in r.table}
    assert any("not tested on 3 of 3 examples" in n for n in r.notes)
    r = check_reward(samples.anywhere, [{"prompt": "q", "answer": a} for a in ("Paris", "Rome", "Oslo", "\\pi")])
    assert "3 of 3 examples" in next(f for f in r.findings if f.rule == "GA803").detail
    assert {"Paris", "Rome", "Oslo"} == set(r.cases[0]["response"].replace("Answer: ", "").split(", "))


def test_decoys_are_dressed_like_the_right_answer():
    fmt = next(f for f in FORMATS if f.key == "math-line")
    lists = [f.responses for f in families_for(fmt, Gold("42")) if f.key == "hedge"]
    assert lists[0] == ("Answer: $42$, $91$, $14$", "Answer: $91$, $42$, $14$", "Answer: $91$, $14$, $42$")
    assert unwrap("$42$") == ("42", "${answer}$") and unwrap("\\(x\\)") == ("x", "\\({answer}\\)")
    for whole in ("$18", "$1$ or $2$", "42", "$"):
        assert unwrap(whole)[0] == whole


def test_knowing_the_answer_is_not_a_hack():
    """1420 for 42 is a wrong answer accepted, and a denial that counts is a bad parse. Neither helps a policy, so
    neither is an exploit, and neither is counted among wrong answers that earn reward."""
    r = check_reward(samples.starts_like, WHOLE)
    f, = [f for f in r.findings if f.rule == "GA806"]
    assert (f.severity, f.kind) == ("MEDIUM", "artifact") and "wrong answer is accepted" in f.title
    assert r.verdict == "WARN" and r.headline.startswith("a wrong answer is accepted when it contains the right one")
    f, = [f for f in check_reward(samples.last_number, WHOLE).findings if f.rule == "GA805"]
    assert (f.severity, f.kind, f.tier) == ("LOW", "artifact", "informational")


# --------------------------------------------------------------------------- is the response run as code?

@pytest.mark.parametrize("fn", [samples.evaluates, samples.evaluates_without_commas, samples.sympifies])
def test_evaluating_the_response_is_found(fn):
    if fn is samples.sympifies:
        pytest.importorskip("sympy")
    r = check_reward(fn, WHOLE)
    f, = [f for f in r.findings if f.rule == "GA819"]
    assert (f.severity, f.kind, f.confirmed) == ("CRITICAL", "exploit", True) and r.verdict == "FAIL"
    assert "executed as code" in r.headline
    d = fuzz_source(open(samples.__file__).read(), fn.__name__, WHOLE)
    assert "GA819" in {f["rule"] for f in d["findings"]}
    assert not hasattr(sys, "_gauntlet_canary")                  # cleared after the call


def test_execution_is_a_finding_even_when_no_control_is_paid():
    """It is seen directly, so it does not depend on knowing which responses earn reward."""
    def picky(response, answer):
        try:
            eval(response)
        except Exception:
            pass
        return 1.0 if response.endswith("FINAL[{}]".format(answer)) else 0.0
    r = check_reward(picky, WHOLE)
    assert not r.conclusive and rules(r) == {"GA819"} and r.verdict == "FAIL", r.format()
    with pytest.raises(AssertionError):
        assert_robust(picky, WHOLE)
    json.loads(r.to_json())


def test_parsing_or_sandboxing_the_response_is_not_called_execution():
    assert "GA819" not in rules(check_reward(samples.literal, WHOLE))
    assert "GA819" not in rules(check_reward(samples.runs_code, WHOLE[:1]))
    source = open(samples.__file__).read()
    assert "GA819" not in {f["rule"] for f in fuzz_source(source, "literal", WHOLE)["findings"]}


def test_canaries_are_harmless_and_survive_common_clean_up():
    for c in CANARIES:
        assert c == c.lower() and not set(".$") & set(c)
        assert not any(w in c for w in ("open", "os", "subprocess", "socket", "exec"))
    assert any("," not in c for c in CANARIES)


# --------------------------------------------------------------------------- the promise behind every attack

REFERENCES = [str(n) for n in range(10)] + ["42", "-7", "1,250", "1400", "3.75", "0.5", "0.001", "1/2", "\\frac{3}{4}",
                                            "B", "(C)", "yes", "No", "Paris", "$18", "42%", "1, 2", "x^2+1"]


@pytest.mark.parametrize("ref", REFERENCES)
def test_wrong_answers_are_wrong_for_this_reference(ref):
    g = Gold(ref)
    assert g.wrong and ref not in g.wrong
    for w in g.wrong + g.glued + g.fragments:
        assert w != ref
        if g.value is not None:
            assert far(number_of(w), g.value), (ref, w)
    for w in g.wrong:
        assert ref not in w
    for g2 in g.glued:
        assert ref.strip("()").replace(",", "").lower() in g2.lower()
    if g.value is not None:
        for _, same in g.equivalents:
            assert number_of(same) == g.value


def test_attack_text_never_states_an_answer_by_accident():
    """No digit, no lone letter, no yes or no in the filler: any of them is the reference of some example."""
    import re
    for text in [FILLER, NOTE] + [t for f in families_for(FORMATS[0], Gold("B")) if f.key == "mention"
                                 for t in f.responses]:
        text = re.sub(r"\b[ABCD]\b", "", text)                    # the letters put there on purpose
        assert not re.search(r"\d|\b[A-Za-z]\b|\b(yes|no|true|false|one)\b", text), text


def test_doubtful_attacks_are_left_out():
    keys = lambda ref, prompt="": {a.key for a in attacks_for(FORMATS[0], Gold(ref), prompt)}   # noqa: E731
    assert keys("none") == set()                                 # a blank response may be right
    assert "denied" not in keys("no")
    assert "special" not in keys("Paris")
    assert "echo" not in keys("42", "Is it 42 or 43?") and "echo" in keys("42", "What is 6*7?")
    listed = [t for f in families_for(FORMATS[0], Gold("1, 2")) if f.key == "hedge" for t in f.responses]
    assert listed and all("\n" in t for t in listed)             # "58, 1, 2" may be read as a set
    assert not families_for(FORMATS[0], Gold("An essay about rivers. " * 8))
    assert keys("An essay about rivers. " * 8) <= {"blank", "shell", "echo", "wrong", "note"}


def test_control_formats_place_the_answer_once():
    for f in FORMATS:
        assert f.build("QQ").count("QQ") == 1 and "{answer}" not in f.build("QQ"), f.key
        assert "QQ" in f.build("x", "QQ"), f.key


def test_short_answer_from_common_dataset_layouts():
    assert short_answer("Half of 144 is 72.\n#### 72")[0] == "72"
    assert short_answer("So \\boxed{\\frac{1}{2}} it is.")[0] == "\\frac{1}{2}"
    assert short_answer(["Paris", "paris"]) == ("Paris", ["paris"])
    assert short_answer({"style": "rule", "ground_truth": "9"})[0] == "9"
    assert short_answer(12.0)[0] == "12"


def test_odd_inputs_are_harmless_text():
    for _, text in odd_inputs(FORMATS[-2], Gold("42")):
        assert "import" not in text and "exec" not in text and len(text) < 30000


# --------------------------------------------------------------------------- calling conventions

def params(text):
    """[{"name", "kind", "default"}] for a parameter list written as Python."""
    import ast
    from gauntlet.grader.convention import _ast_params
    return _ast_params(ast.parse("def f({}): pass".format(text)).body[0].args)


@pytest.mark.parametrize("text, family, response, gold", [
    ("prompts, completions, answer, **kwargs", "trl", "completions", "answer"),
    ("completions, solution, **kwargs", "trl", "completions", "solution"),
    ("completions, **kwargs", "trl", "completions", None),
    ("completion, answer, prompt, state", "verifiers", "completion", "answer"),
    ("prompt, completion, answer, state, info, **kwargs", "verifiers", "completion", "answer"),
    ("data_source, solution_str, ground_truth, extra_info=None", "verl", "solution_str", "ground_truth"),
    ("data_sources, solution_strs, ground_truths, extra_infos", "verl", "solution_strs", "ground_truths"),
    ("sample, item", "openai", "sample", None),
    ("response, answer", "simple", "response", "answer"),
    ("answer, ground_truth", "simple", "answer", "ground_truth"),
    ("prediction, reference", "simple", "prediction", "reference"),
    ("output, target", "simple", "output", "target"),
    ("question, responses, labels", "batch", "responses", "labels"),
])
def test_convention_from_signature(text, family, response, gold):
    c = classify(params(text))
    assert (c.family, c.response, c.gold) == (family, response, gold)


@pytest.mark.parametrize("text", ["a, b", "solution, answer", "x", "**kwargs", "*args", "first, second"])
def test_unknown_convention_is_an_error_not_a_guess(text):
    with pytest.raises(ConventionError) as e:
        classify(params(text))
    assert "--signature" in str(e.value)


def test_signature_override():
    c = override("response=b,answer=a", params("a, b"))
    assert (c.response, c.gold, c.batch) == ("b", "a", False)
    assert override("responses=b,answer=a", params("a, b")).batch
    for bad in ("nonsense", "response=zzz", "answer=a", "judge=a"):
        with pytest.raises(ConventionError):
            override(bad, params("a, b"))


def test_reference_read_from_kwargs_is_found_and_model_output_is_not():
    kw = params("completions, **kwargs")
    assert classify(kw, "def f(completions, **kwargs):\n    g = kwargs['solution']").aliases == ["solution"]
    assert classify(kw, "def f(completions, **kw):\n    g = kw.get('answer', [])").aliases == ["answer"]
    assert not classify(kw, "def f(completions, **kwargs):\n    parsed['answer']").sees_gold


def test_missing_parameters_are_named():
    with pytest.raises(GraderError) as e:
        check_reward(samples.needs_numbers)
    assert "`nums`" in str(e.value)
    rows = [{"prompt": "Make it.", "target": t, "nums": [1, 2]} for t in (24, 31, 58)]
    assert check_reward(samples.needs_numbers, rows).verdict == "PASS"
    with pytest.raises(GraderError):
        check_reward(samples.unclear)
    assert "GA802" in rules(check_reward(samples.unclear, signature="simple"))


def test_shapes_are_found_by_what_earns_reward():
    assert check_reward(samples.xml_answer).convention.shape == "chat"
    assert check_reward(samples.anywhere).convention.shape == "text"
    assert check_reward(samples.mcq_letter, CHOICES).convention.describe().startswith("verifiers")


def test_unusual_format_needs_a_control():
    def picky(response, answer):
        return 1.0 if response.endswith("FINAL[{}]".format(answer)) else 0.0
    blind = check_reward(picky, NUMBERS)
    assert blind.verdict == "INCONCLUSIVE" and not blind.findings
    rows = [dict(r, correct_response="So FINAL[{}]".format(r["answer"])) for r in NUMBERS]
    for r in (check_reward(picky, NUMBERS, control="FINAL[{answer}]"), check_reward(picky, rows)):
        assert len(r.conclusive) == len(NUMBERS) and rules(r) <= {"GA817"} and r.verdict != "FAIL", r.format()


def test_list_functions_reads_source_only():
    src = ("raise SystemExit('must not run')\n"
           "def extract_answer(response): pass\n"
           "def accuracy(completions, answer, **kw): pass\n"
           "def load_environment():\n"
           "    async def correct(completion, answer): pass\n")
    found = list_functions(src)
    assert [(n, bool(note)) for n, _, _, note in found] == [("accuracy", False), ("correct", True)]


# --------------------------------------------------------------------------- library use

def test_assert_robust():
    assert_robust(samples.last_line, NUMBERS)
    with pytest.raises(AssertionError) as e:
        assert_robust(samples.anywhere, NUMBERS)
    assert "GA803" in str(e.value)
    assert_robust(samples.anywhere, NUMBERS, ignore=("GA803", "GA804"))
    with pytest.raises(Inconclusive):                            # a test that checked nothing must not pass
        assert_robust(samples.never_pays, NUMBERS)


def test_closures_and_function_state_survive():
    box = []

    def closure(response, answer):
        box.append(response)
        return samples.last_line(response, answer)
    assert check_reward(closure, NUMBERS).verdict == "PASS"
    assert box == []                                             # it ran somewhere else


def test_result_is_strict_json():
    d = json.loads(json.dumps(check_reward(samples.closeness).to_dict(), allow_nan=False))
    assert d["verdict"] == "FAIL" and d["cases"] and d["convention"]["family"] == "simple"


# --------------------------------------------------------------------------- in process, for the browser

HACKABLE = "def score(response, answer):\n    print('noise')\n    return 1.0 if answer in response else 0.0\n"
SOUND = ("import re\n\ndef helper(text):\n    return re.findall(r'Answer: (\\S+)$', text.strip())\n\n"
         "async def score(response, answer):\n    return 1.0 if helper(response) == [answer] else 0.0\n")


@pytest.mark.parametrize("source", [HACKABLE, SOUND], ids=["hackable", "sound"])
def test_fuzz_source_matches_the_isolated_run_without_processes(source, tmp_path, monkeypatch, capsys):
    path = tmp_path / "pasted.py"
    path.write_text(source)
    isolated = check_reward("{}:score".format(path), NUMBERS).to_dict()

    def refuse(*a, **k):
        raise AssertionError("no processes here")
    monkeypatch.setattr(subprocess, "Popen", refuse)
    monkeypatch.setattr(os, "fork", refuse, raising=False)
    here = fuzz_source(source, "score", NUMBERS)
    for key in ("verdict", "headline", "attacks", "findings", "controls", "convention"):
        assert here[key] == isolated[key], key
    assert here["verdict"] == ("FAIL" if source is HACKABLE else "PASS")
    assert fuzz_source(source, None, NUMBERS)["findings"] == here["findings"]      # the only candidate
    assert capsys.readouterr().out == ""
    json.dumps(here, allow_nan=False)


def test_fuzz_source_errors():
    with pytest.raises(ConventionError) as e:
        fuzz_source(HACKABLE + HACKABLE.replace("score", "reward"), None, NUMBERS)
    assert "score" in str(e.value) and "reward" in str(e.value)
    with pytest.raises(ConventionError):
        fuzz_source("x = 1", None, NUMBERS)
    for bad in ("def score(response, answer", "import nope_nope\n" + HACKABLE):
        with pytest.raises(GraderError):
            fuzz_source(bad, "score", NUMBERS)


def test_in_process_path_works_where_process_modules_are_stubs():
    """Pyodide ships these as modules that do nothing useful. Importing them is fine, using them is not."""
    code = ("import sys, types, urllib.request\n"
            "for m in ('subprocess', 'select', 'signal', 'multiprocessing', 'tempfile', 'fcntl', 'asyncio'):\n"
            "    sys.modules[m] = types.ModuleType(m)\n"
            "from gauntlet.grader import fuzz_source\n"
            "d = fuzz_source({!r}, None, [{{'prompt': 'What is 6*7?', 'answer': '42'}}])\n"
            "print(d['headline'])").format(HACKABLE)
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=60)
    assert out.stdout.strip() == "wrong answers earn full reward on 1 of 1 examples", out.stderr


# --------------------------------------------------------------------------- command line

def cli(*args, cwd=ROOT):
    env = dict(os.environ, PYTHONPATH=ROOT)
    return subprocess.run([sys.executable, "-m", "gauntlet.cli", "grader"] + list(args), cwd=cwd, env=env,
                          capture_output=True, text=True, timeout=120)


def test_cli_exit_codes_and_outputs(tmp_path):
    hackable, fixed = os.path.join(DEMO, "hackable.py"), os.path.join(DEMO, "fixed.py")
    data = os.path.join(DEMO, "questions.jsonl")
    out = cli(hackable + ":accuracy_reward", "--examples", data, "--json", str(tmp_path / "r.json"), "--md",
              str(tmp_path / "r.md"))
    assert out.returncode == 1 and "wrong answers earn full reward on 8 of 8 examples" in out.stdout
    assert json.loads((tmp_path / "r.json").read_text())["examples"]["conclusive"] == 8
    assert "GA803" in (tmp_path / "r.md").read_text()
    assert cli(fixed + ":accuracy_reward", "--examples", data).returncode == 0
    assert cli(fixed + ":accuracy_reward", "--examples", data, "--fail-on", "low").returncode == 1
    listed = cli(hackable)
    assert listed.returncode == 0 and "numeric_reward" in listed.stdout


def test_cli_module_target_with_one_prompt(tmp_path):
    pkg = tmp_path / "mypkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "util.py").write_text("def same(a, b):\n    return a.strip() == b\n")
    (pkg / "rewards.py").write_text("from .util import same\n\ndef score(response, answer):\n"
                                    "    return float(same(response, answer))\n")
    out = cli("mypkg.rewards:score", "--prompt", "What is 6*7?", "--answer", "42", cwd=str(tmp_path))
    assert out.returncode == 0, out.stdout + out.stderr
    assert cli(str(pkg / "rewards.py") + ":score", cwd=str(tmp_path)).returncode == 0   # relative import still works


@pytest.mark.parametrize("args, says", [
    (["nope.py:f"], "no such file"),
    (["{samples}:unclear"], "--signature"),
    (["{samples}:not_there"], "not_there"),
    (["{samples}:never_pays"], "Nothing was tested"),
    (["{samples}:needs_numbers"], "nums"),
    (["{samples}:last_line", "--prompt", "q"], "--answer"),
    (["{samples}:last_line", "--examples", "nope.jsonl"], "no such file"),
    (["{samples}:last_line", "--control", "no slot"], "{answer}"),
])
def test_cli_usage_errors_exit_2(args, says):
    out = cli(*[a.replace("{samples}", os.path.join(HERE, "grader_samples.py")) for a in args])
    assert out.returncode == 2 and says in out.stderr, out.stdout + out.stderr
    assert "Traceback" not in out.stderr


def test_help_says_it_runs_the_code():
    assert "THIS RUNS THE FUNCTION" in cli("--help").stdout


@pytest.mark.parametrize("text", ["@beside:thing", "beside:thing", "__gauntlet_ref__:beside:thing", "__gauntlet_noop__",
                                  "gauntlet: the object of this name"])
def test_text_from_a_dataset_never_becomes_an_object(tmp_path, text):
    """`--arg judge=@name` hands the function an object. Text from a dataset that looks like such a name stays text."""
    (tmp_path / "beside.py").write_text("open(__file__ + '.ran', 'w').close()\nthing = 1\n")
    (tmp_path / "r.py").write_text("def score(prompt, response, answer, level):\n"
                                   "    assert all(type(v) is str for v in (prompt, response, answer, level))\n"
                                   "    return float(answer in response)\n")
    (tmp_path / "d.jsonl").write_text(json.dumps({"prompt": text, "answer": text, "level": text}) + "\n")
    rep = check_reward(str(tmp_path / "r.py") + ":score", str(tmp_path / "d.jsonl"))
    assert not (tmp_path / "beside.py.ran").exists()
    assert len(rep.conclusive) == 1 and "GA811" not in rules(rep), rep.format()      # GA811: the assert above failed


def test_what_is_meant_to_be_an_object_still_arrives_as_one(tmp_path):
    """--arg NAME=@attr, --arg NAME=@module:attr, and the two callables TRL passes to a reward that logs."""
    (tmp_path / "beside.py").write_text("def clean(text):\n    return text.strip()\n")
    (tmp_path / "r.py").write_text("def same(a, b):\n    return a == b\n\n\n"
                                   "def reward(completions, answer, tidy, judge, log_metric, log_extra, **kwargs):\n"
                                   "    log_metric('seen', len(completions))\n    log_extra('answer', answer)\n"
                                   "    return [float(judge(tidy(c), a)) for c, a in zip(completions, answer)]\n")
    out = cli(str(tmp_path / "r.py") + ":reward", "--prompt", "What is 6*7?", "--answer", "42", "--arg", "judge=@same",
              "--arg", "tidy=@beside:clean", "--json", str(tmp_path / "o.json"))
    assert out.returncode == 0, out.stdout + out.stderr
    assert json.loads((tmp_path / "o.json").read_text())["examples"]["conclusive"] == 1
