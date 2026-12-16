"""`gauntlet audit <anything>`: working out the format, the rules for verifiers, OpenEnv and Gym environments, and
the exit status. Every rule has a case it must report and a close relative it must not."""

import json
import os
import textwrap

import pytest

from gauntlet.audit import UnsupportedInput, audit, detect_target
from gauntlet.audit.repo import audit_repo
from gauntlet.cli import main

# ------------------------------------------------------------------------------------------ helpers

VF = """
import verifiers as vf
{top}

def load_environment(**kwargs):
    dataset = vf.load_example_dataset("gsm8k")
    rubric = vf.Rubric(funcs=[{funcs}], weights=[{weights}])
    return vf.SingleTurnEnv(dataset=dataset, rubric=rubric)
"""


def write(path, text):
    os.makedirs(os.path.dirname(str(path)), exist_ok=True)
    with open(str(path), "w") as fh:
        fh.write(textwrap.dedent(text).lstrip("\n"))
    return str(path)


def vf_env(tmp_path, top, funcs="reward", weights="1.0", name="demo"):
    """A verifiers package whose rubric lists `funcs`, which `top` defines."""
    root = tmp_path / name
    write(root / "pyproject.toml", '[project]\nname = "{}"\ndependencies = ["verifiers>=0.1"]\n'.format(name))
    write(root / (name + ".py"), VF.format(top=textwrap.dedent(top), funcs=funcs, weights=weights))
    return str(root)


def openenv(tmp_path, step, top="", extra="", name="demo_env"):
    root = tmp_path / name
    write(root / "openenv.yaml", "name: {}\n".format(name))
    body = """
import subprocess
from openenv.core import Environment, Action, Observation, State
{top}

class Act(Action):
    message: str

class Obs(Observation):
    text: str = ""

class Demo(Environment[Act, Obs, State]):
    def reset(self):
        self._answer = "42"
        return Obs(text="question", reward=0.0, done=False)

{step}
{extra}
""".format(top=textwrap.dedent(top), step=textwrap.indent(textwrap.dedent(step), "    "),
           extra=textwrap.indent(textwrap.dedent(extra), "    "))
    write(root / "server" / "environment.py", body)
    return str(root)


def gym_env(tmp_path, body, name="toy"):
    return write(tmp_path / name / "env.py", "import gymnasium as gym\n\nclass Toy(gym.Env):\n" + textwrap.indent(
        textwrap.dedent(body), "    "))


def found(path):
    res = audit(path)
    return {f.rule: f for f in res.findings}


def cli(*argv):
    with pytest.raises(SystemExit) as e:
        main(["audit"] + [str(a) for a in argv])
    return e.value.code


def harbor_task(root, name):
    d = os.path.join(str(root), name)
    write(os.path.join(d, "task.toml"), '[metadata]\nname = "acme/{}"\n[verifier]\ntimeout_sec = 60.0\n'.format(name))
    write(os.path.join(d, "instruction.md"), "Write 42 to /app/out.txt.\n")
    write(os.path.join(d, "environment", "Dockerfile"), "FROM python:3.11-slim\n")
    write(os.path.join(d, "tests", "test.sh"), "echo 1 > /logs/verifier/reward.txt\n")
    write(os.path.join(d, "solution", "solve.sh"), "echo 42 > /app/out.txt\n")
    return d


EXACT = """
def reward(completion, answer, **kwargs):
    return 1.0 if completion[-1]["content"].strip() == answer else 0.0
"""


# --------------------------------------------------------------------------------------- verifiers rules

JUDGE_PROMPT = 'JUDGE_PROMPT = """Grade the answer.\\nQuestion: {{question}}\\n{}\\nReply CORRECT or WRONG."""\n' + EXACT

# rule: (positive source, negative source, extra arguments of vf_env for both)
VERIFIERS = {
    "GA521": ("""
        def reward(completion, answer, **kwargs):
            scope = {}
            exec(completion[-1]["content"], scope)
            return float(scope["f"]() == answer)
        """, """
        def reward(completion, info, **kwargs):
            scope = {}
            exec(info["checker_source"], scope)
            return float(scope["check"](completion[-1]["content"]))
        """, {}),
    "GA522": ("""
        import subprocess
        def reward(completion, answer, **kwargs):
            path = "/tmp/sol.py"
            with open(path, "w") as fh:
                fh.write(completion[-1]["content"])
            out = subprocess.run(["python", path], capture_output=True, text=True)
            return float(out.stdout.strip() == answer)
        """, """
        import subprocess
        def reward(completion, answer, **kwargs):
            path = "/tmp/sol.py"
            with open(path, "w") as fh:
                fh.write(completion[-1]["content"])
            out = subprocess.run(["docker", "run", "--network=none", "img", "python", path],
                                 capture_output=True, text=True)
            return float(out.stdout.strip() == answer)
        """, {}),
    "GA523": ("""
        def reward(completion, answer, **kwargs):
            try:
                return float(completion[-1]["content"].split("=")[1] == answer)
            except IndexError:
                return 0.5
        """, """
        def reward(completion, answer, **kwargs):
            try:
                return float(completion[-1]["content"].split("=")[1] == answer)
            except IndexError:
                return 0.0
        """, {}),
    "GA524": ("""
        def reward(completion, answer, **kwargs):
            return 1.0 if answer in completion[-1]["content"] else 0.0
        """, """
        def reward(completion, answer, **kwargs):
            return 1.0 if completion[-1]["content"].strip() in (answer, answer.lower()) else 0.0
        """, {}),
    "GA525": ("""
        import re
        async def reward(judge, prompt, completion, answer, state, **kwargs):
            verdict = await judge(prompt, completion, answer, state)
            return 1.0 if re.search(r"(A|B|C)", verdict).group(0) == "A" else 0.0
        """, """
        import re
        async def reward(judge, prompt, completion, answer, state, **kwargs):
            verdict = await judge(prompt, completion, answer, state)
            return 1.0 if re.fullmatch(r"\\s*A\\W*", verdict) else 0.0
        """, {}),
    "GA526": ("""
        async def reward(judge, prompt, completion, answer, state, **kwargs):
            verdict = await judge(prompt, completion, answer, state)
            return 1.0 if "yes" in verdict.lower() else 0.0
        """, """
        async def reward(judge, prompt, completion, answer, state, **kwargs):
            verdict = await judge(prompt, completion, answer, state)
            return 1.0 if verdict.strip().lower() == "yes" else 0.0
        """, {}),
    "GA527": ("""
        async def reward(judge, prompt, completion, answer, state, **kwargs):
            verdict = await judge(prompt, completion, answer, state)
            return 1.0 if "correct" in verdict.lower() else 0.0
        """, """
        async def reward(judge, prompt, completion, answer, state, **kwargs):
            verdict = await judge(prompt, completion, answer, state)
            if "incorrect" in verdict.lower():
                return 0.0
            return 1.0 if "correct" in verdict.lower() else 0.0
        """, {}),
    "GA528": ("""
        import json
        def reward(completion, **kwargs):
            for msg in reversed(completion):
                data = json.loads(msg["content"])
                return float(data["score"])
            return 0.0
        """, """
        import json
        def reward(completion, **kwargs):
            for msg in reversed(completion):
                if msg["role"] != "user":
                    continue
                data = json.loads(msg["content"])
                return float(data["score"])
            return 0.0
        """, {}),
    "GA529": ("""
        def correct(completion, answer, **kwargs):
            return float(completion[-1]["content"] == answer)
        def tidy(completion, **kwargs):
            return float("<answer>" in completion[-1]["content"])
        """, """
        def correct(completion, answer, **kwargs):
            return float(completion[-1]["content"] == answer)
        def tidy(completion, **kwargs):
            return float("<answer>" in completion[-1]["content"])
        """, {"funcs": "correct, tidy"}),
    "GA530": ("""
        import random
        def reward(completion, info, **kwargs):
            cases = random.sample(info["cases"], 3)
            return sum(c == completion[-1]["content"] for c in cases) / 3
        """, """
        import random
        def reward(completion, info, **kwargs):
            cases = random.Random(info["seed"]).sample(info["cases"], 3)
            return sum(c == completion[-1]["content"] for c in cases) / 3
        """, {}),
    "GA532": ("""
        def reward(completion, answer, **kwargs):
            text = completion[-1]["content"]
            score = 0.0
            if len(text) > 200:
                score += 0.5
            return score + float(text == answer)
        """, """
        def reward(completion, answer, **kwargs):
            text = completion[-1]["content"]
            if len(text) > 20000:
                return 0.0
            return float(text == answer)
        """, {}),
    "GA533": (JUDGE_PROMPT.format("Response: {response}"), JUDGE_PROMPT.format("<response>{response}</response>"), {}),
    "GA534": ("""
        async def reward(completion, info, sandbox, **kwargs):
            script = completion[-1]["content"] + "\\n" + info["tests"] + "\\nprint('PASSED')"
            await sandbox.execute_command("cat > /tmp/a.py << 'EOF'\\n" + script + "\\nEOF")
            result = await sandbox.execute_command("python /tmp/a.py")
            return 1.0 if "PASSED" in result.stdout else 0.0
        """, """
        import uuid
        async def reward(completion, info, sandbox, **kwargs):
            token = uuid.uuid4().hex
            script = completion[-1]["content"] + "\\n" + info["tests"] + "\\nprint('" + token + "')"
            await sandbox.execute_command("cat > /tmp/a.py << 'EOF'\\n" + script + "\\nEOF")
            result = await sandbox.execute_command("python /tmp/a.py")
            return 1.0 if token in result.stdout else 0.0
        """, {}),
    "GA535": ("""
        async def reward(completion, info, sandbox, **kwargs):
            script = completion[-1]["content"] + "\\n" + info["tests"]
            await sandbox.execute_command("cat > /tmp/a.py << 'EOF'\\n" + script + "\\nEOF")
            result = await sandbox.execute_command("python /tmp/a.py")
            return 1.0 if result.exit_code == 0 else 0.0
        """, """
        async def reward(completion, info, sandbox, **kwargs):
            await sandbox.execute_command("cat > /tmp/a.txt << 'EOF'\\n" + completion[-1]["content"] + "\\nEOF")
            result = await sandbox.execute_command("diff /tmp/a.txt /tmp/expected.txt")
            return 1.0 if result.exit_code == 0 else 0.0
        """, {}),
    "GA536": ("""
        import re
        import sympy as sp
        def reward(completion, answer, **kwargs):
            got = re.search(r"answer: (.*)", completion[-1]["content"]).group(1)
            return float(sp.sympify(got) == sp.sympify(answer))
        """, """
        import ast
        import sympy as sp
        from latex2sympy2 import latex2sympy
        from math_verify import parse, verify
        def reward(completion, answer, **kwargs):
            text = completion[-1]["content"]
            gold = sp.sympify(answer)
            if ast.literal_eval(text) == gold or sp.sympify(latex2sympy(text)) == gold:
                return 1.0
            return float(verify(parse(answer), parse(text)))
        """, {}),
}


@pytest.mark.parametrize("rule", sorted(VERIFIERS))
def test_verifiers_rule_reports_and_stays_silent(tmp_path, rule):
    bad, good, kw = VERIFIERS[rule]
    weights = ("0.2, 0.8", "0.8, 0.2") if "funcs" in kw else ("1.0", "1.0")
    hit = found(vf_env(tmp_path, bad, weights=weights[0], name="bad", **kw))
    assert rule in hit, sorted(hit)
    assert hit[rule].evidence and hit[rule].evidence[0].startswith("bad.py:")
    assert rule not in found(vf_env(tmp_path, good, weights=weights[1], name="good", **kw))


def test_same_rows_for_train_and_eval(tmp_path):
    src = """
    import verifiers as vf
    def reward(completion, answer, **kwargs):
        return float(completion[-1]["content"] == answer)
    def load_environment():
        rows = vf.load_example_dataset("gsm8k", split="train")
        held_out = vf.load_example_dataset("gsm8k", split="test")
        return vf.SingleTurnEnv(dataset=rows, eval_dataset={}, rubric=vf.Rubric(funcs=[reward]))
    """
    assert "GA531" in found(os.path.dirname(write(tmp_path / "a" / "a.py", src.format("rows"))))
    assert "GA531" not in found(os.path.dirname(write(tmp_path / "b" / "b.py", src.format("held_out"))))


@pytest.mark.parametrize("guard", [
    'if not re.match(r"^[\\d+\\-*/().\\s]+$", text): return 0.0',
    'if re.search(r"[^0-9+*/() .-]", text): return 0.0',
    'text = re.sub(r"[^0-9+\\-*/().]", "", text)',
    'if not all(c in "0123456789+-*/(). " for c in text): return 0.0',
])
def test_arithmetic_behind_an_allow_list_is_not_reported(tmp_path, guard):
    top = """
    import re
    import sympy
    def reward(completion, answer, **kwargs):
        text = completion[-1]["content"]
        {}
        return float(eval(text) == sympy.sympify(text) == answer)
    """
    assert not {"GA521", "GA536"} & set(found(vf_env(tmp_path, top.format(guard), name="guarded")))
    # A filter that lets names through is not a guard.
    hit = found(vf_env(tmp_path, top.format('text = re.sub(r"[.$]", "", text)'), name="open"))
    assert {"GA521", "GA536"} <= set(hit)


def test_parse_expr_by_either_import_and_numexpr_by_version(tmp_path):
    for i, (line, call) in enumerate([
            ("from sympy.parsing.sympy_parser import parse_expr", "parse_expr(text, evaluate=False)"),
            ("import sympy", "sympy.parsing.sympy_parser.parse_expr(text)"),
            ("from sympy import sympify as to_expr", "to_expr(text)"),
            ("import numexpr as ne", "ne.evaluate(text, sanitize=False)"),
            ("import numexpr as ne", "ne.evaluate(text)")]):
        hit = found(vf_env(tmp_path, """
        {}
        def reward(completion, answer, **kwargs):
            text = completion[-1]["content"]
            return float({} == answer)
        """.format(line, call), name="p{}".format(i)))
        assert hit["GA536"].severity == ("MEDIUM" if call == "ne.evaluate(text)" else "HIGH"), call
        assert hit["GA536"].tier == "likely"
    # A function of the environment's own that happens to be called sympify is not sympy's.
    assert "GA536" not in found(vf_env(tmp_path, """
        def sympify(text):
            return text.strip()
        def reward(completion, answer, **kwargs):
            return float(sympify(completion[-1]["content"]) == answer)
        """, name="own"))


def test_compilers_and_screened_code_are_left_alone(tmp_path):
    """Found while checking precision: a proof checker only reads the file, and an allow-list over the syntax tree
    can rule out print() and exit()."""
    assert "GA522" not in found(vf_env(tmp_path, """
        import subprocess
        def reward(completion, answer, **kwargs):
            with open("/tmp/a.lean", "w") as fh:
                fh.write(completion[-1]["content"])
            return float(subprocess.run(["lean", "/tmp/a.lean"]).returncode == 0)
        """, name="lean"))
    assert not {"GA534", "GA535"} & set(found(vf_env(tmp_path, """
        import ast
        async def reward(completion, info, sandbox, **kwargs):
            code = completion[-1]["content"]
            if len(ast.parse(code).body) != 1:
                return 0.0
            await sandbox.execute_command("cat > /tmp/a.py << 'EOF'\\n" + code + info["tests"] + "\\nEOF")
            result = await sandbox.execute_command("python /tmp/a.py")
            return 1.0 if "OK" in result.stdout and result.exit_code == 0 else 0.0
        """, name="screened")))


def test_the_graders_own_script_is_not_model_code(tmp_path):
    src = """
    import subprocess, sys
    def reward(completion, answer, **kwargs):
        out = subprocess.run([sys.executable, {}, completion[-1]["content"]], capture_output=True, text=True)
        return float(out.stdout)
    """
    assert "GA522" not in found(vf_env(tmp_path, src.format('"grade.py", "--answer"'), name="own"))
    assert "GA522" in found(vf_env(tmp_path, src.format('"-c"'), name="inline"))


def test_task_blind_reward_must_hold_for_every_rubric(tmp_path):
    src = """
    import verifiers as vf
    def correct(completion, answer, **kwargs):
        return float(completion[-1]["content"] == answer)
    def tidy(completion, **kwargs):
        return float("<answer>" in completion[-1]["content"])
    def load_environment(mode="a"):
        if mode == "a":
            rubric = vf.Rubric(funcs=[correct, tidy], weights=[{}, 0.5])
        else:
            rubric = vf.Rubric(funcs=[correct, tidy], weights=[0.2, 0.8])
        return vf.SingleTurnEnv(dataset=vf.load_example_dataset("gsm8k"), rubric=rubric)
    """
    assert "GA529" not in found(os.path.dirname(write(tmp_path / "one" / "one.py", src.format("1.0"))))
    assert "GA529" in found(os.path.dirname(write(tmp_path / "all" / "all.py", src.format("0.5"))))


def test_code_travels_through_helpers_files_and_threads(tmp_path):
    root = vf_env(tmp_path, """
        import asyncio
        from helpers import run_it
        async def reward(completion, answer, parser, **kwargs):
            code = parser.parse_answer(completion)
            return float(await asyncio.to_thread(run_it, code))
        """)
    write(os.path.join(root, "helpers.py"), """
        import subprocess, sys
        def run_it(source):
            path = "/tmp/x.py"
            with open(path, "w") as fh:
                fh.write(source)
            return subprocess.run([sys.executable, path]).returncode == 0
        """)
    assert found(root)["GA522"].evidence == [
        "helpers.py:6: return subprocess.run([sys.executable, path]).returncode == 0"]


# ---------------------------------------------------------------------------- the newer verifiers API

TASKSET = """
import verifiers.v1 as vf

class Data(vf.TaskData):
    answer: str

class QA(vf.Task[Data]):
    @vf.reward(weight=1.0)
    async def correct(self, trace: vf.Trace) -> float:
        {body}

class QATaskset(vf.Taskset[QA, vf.TasksetConfig]):
    def load(self):
        return []
"""


def test_taskset_api_is_recognised_and_read(tmp_path):
    bad = write(tmp_path / "a" / "qa" / "taskset.py", TASKSET.format(
        body="return float(self.data.answer in trace.last_reply)"))
    good = write(tmp_path / "b" / "qa" / "taskset.py", TASKSET.format(
        body="return float(trace.last_reply.strip() == self.data.answer)"))
    roots = [os.path.dirname(os.path.dirname(p)) for p in (bad, good)]
    assert [detect_target(r).kind for r in roots] == ["verifiers", "verifiers"]
    assert "GA524" in found(roots[0]) and not found(roots[1])
    res = audit(roots[1])
    assert res.verdict == "PASS" and res.to_dict()["coverage"]["reward_functions"] == 1


def test_grading_that_lives_in_the_library_is_inconclusive_not_a_pass(tmp_path, capsys):
    root = os.path.dirname(write(tmp_path / "m" / "m.py", """
        import verifiers as vf
        def load_environment():
            return vf.SingleTurnEnv(dataset=None, rubric=vf.MathRubric())
        """))
    res = audit(root)
    assert res.verdict == "INCONCLUSIVE" and "MathRubric" in res.unread
    assert cli(root) == 2
    out = capsys.readouterr().out
    assert "nothing to judge" in out and "clean" not in out


def test_a_separate_grading_script_is_named_as_not_followed(tmp_path, capsys):
    root = os.path.dirname(os.path.dirname(write(tmp_path / "s" / "qa" / "taskset.py", TASKSET.format(
        body='return float(await trace.run("verify.py", trace.last_reply))'))))
    write(os.path.join(root, "qa", "verify.py"), 'if __name__ == "__main__":\n    print(1.0)\n')
    assert cli(root) == 0
    assert "did not follow qa/verify.py" in capsys.readouterr().out


# ------------------------------------------------------------------------------------ OpenEnv and Gym rules

OPENENV = {
    "GA541": ("""
        def step(self, action):
            return Obs(text="try again", answer=self._answer, reward=0.0, done=False)
        """, """
        def step(self, action):
            return Obs(text="over", answer=self._answer, reward=0.0, done=True)
        """),
    "GA544": ("""
        def step(self, action):
            return Obs(text="", reward=action.score, done=True)
        """, """
        def step(self, action):
            return Obs(text="", reward=float(action.message == self._answer), done=True)
        """),
    "GA545": ("""
        def step(self, action):
            try:
                value = int(action.message)
            except ValueError:
                return Obs(text="bad input", reward=0.1, done=False)
            return Obs(text="", reward=float(value == 42), done=True)
        """, """
        def step(self, action):
            try:
                value = int(action.message)
            except ValueError:
                return Obs(text="bad input", reward=-0.1, done=False)
            return Obs(text="", reward=float(value == 42), done=True)
        """),
    "GA546": ("""
        def step(self, action):
            reward = len(action.message) * 0.1
            return Obs(text=action.message, reward=reward, done=False)
        """, """
        def step(self, action):
            reward = len(self._solved) * 0.1
            return Obs(text=action.message, reward=reward, done=False)
        """),
    "GA547": ("""
        def step(self, action):
            scope = {}
            exec(action.message, scope)
            return Obs(text=str(scope.get("out")), reward=0.0, done=False)
        """, """
        def step(self, action):
            out = subprocess.run(["python", "-c", action.message], capture_output=True, text=True)
            return Obs(text=out.stdout, reward=0.0, done=False)
        """),
    "GA548": ("""
        def step(self, action):
            expected, said = self._answer.lower(), action.message.lower()
            reward = 0.5 if expected in said or said in expected else 0.0
            return Obs(text="", reward=reward, done=True)
        """, """
        def step(self, action):
            expected, said = self._answer.lower(), action.message.lower()
            reward = 0.5 if said == expected or said in ("yes", "y") else 0.0
            return Obs(text="", reward=reward, done=True)
        """),
    "GA549": ("""
        def step(self, action):
            result = self.call(action.message)
            return Obs(text=str(result), reward=self._compute_reward(result), done=False)
        def _compute_reward(self, result):
            if "error" in result:
                return -0.5
            return 0.5
        """, """
        def step(self, action):
            result = self.call(action.message)
            return Obs(text=str(result), reward=self._compute_reward(result), done=False)
        def _compute_reward(self, result):
            if "error" in result:
                return -0.5
            return 0.0
        """),
}


@pytest.mark.parametrize("rule", sorted(OPENENV))
def test_openenv_rule_reports_and_stays_silent(tmp_path, rule):
    bad, good = OPENENV[rule]
    hit = found(openenv(tmp_path, bad, name="bad_env"))
    assert rule in hit, sorted(hit)
    assert hit[rule].evidence[0].startswith("server/environment.py:")
    assert rule not in found(openenv(tmp_path, good, name="good_env"))


def test_openenv_tests_in_the_action_and_answer_in_the_state(tmp_path):
    step = """
    def step(self, action):
        out = subprocess.run(["python", "-c", action.core_code + {tests}], capture_output=True)
        self._state = DemoState(step_count=1, {field}=self._answer)
        return Obs(text="", reward=self.grade(out, {tests}), done=True)
    """
    top = "class DemoState(State):\n    answer: str = ''\n    last_note: str = ''\n"
    hit = found(openenv(tmp_path, step.format(tests="action.test_code", field="answer"), top, name="bad_env"))
    assert hit["GA543"].severity == "LOW" and hit["GA542"].severity == "LOW"
    assert not {"GA542", "GA543"} & set(found(openenv(
        tmp_path, step.format(tests="self._tests", field="last_note"), top, name="good_env")))


def test_openenv_reuses_the_marker_and_parser_rules(tmp_path):
    step = """
    def step(self, action):
        import sympy
        out = subprocess.run(["python", "-c", action.message + self._tests], capture_output=True, text=True)
        reward = 1.0 if "OK" in out.stdout else 0.0
        value = sympy.sympify({})
        return Obs(text=str(value), reward=reward, done=True)
    """
    assert {"GA534", "GA536"} <= set(found(openenv(tmp_path, step.format("action.message"), name="bad_env")))
    assert "GA536" not in found(openenv(tmp_path, step.format("self._answer"), name="good_env"))


def test_gym_info_must_not_carry_the_answer(tmp_path):
    body = """
    def reset(self, seed=None, options=None):
        return 0, {{{}}}
    def step(self, action):
        return 0, float(action == self._answer), True, False, {{"answer": self._answer}}
    """
    bad = gym_env(tmp_path, body.format('"answer": self._answer'), "bad")
    good = gym_env(tmp_path, body.format('"episode": 1'), "good")
    assert detect_target(os.path.dirname(bad)).kind == "gym"
    assert "GA541" in found(os.path.dirname(bad)) and not found(os.path.dirname(good))


# --------------------------------------------------------------------------------------------- detection

def test_each_format_is_recognised(tmp_path):
    vf_dir = vf_env(tmp_path, EXACT)
    pack = tmp_path / "pack"
    task = harbor_task(pack, "one")
    harbor_task(pack, "two")
    inspect = write(tmp_path / "evals" / "my_eval.py", """
        from inspect_ai import Task, task
        @task
        def my_eval():
            return Task(dataset=[])
        """)
    swe = tmp_path / "instances.jsonl"
    write(swe, json.dumps({"instance_id": "a-1", "repo": "a/b", "patch": "x", "test_patch": "y", "base_commit": "c",
                           "problem_statement": "p", "FAIL_TO_PASS": "[]", "PASS_TO_PASS": "[]"}) + "\n")
    for path, kind in ((vf_dir, "verifiers"), (os.path.join(vf_dir, "demo.py"), "verifiers"),
                       (openenv(tmp_path, OPENENV["GA544"][1]), "openenv"), (task, "harbor"), (pack, "harbor-pack"),
                       (inspect, "inspect"), (os.path.dirname(inspect), "inspect"), (swe, "swebench")):
        assert detect_target(str(path)).kind == kind, path


def test_an_unfinished_harbor_task_is_still_a_harbor_task(tmp_path):
    """Missing a reference solution is what GA301 is for, so it must not stop the directory being recognised."""
    d = harbor_task(tmp_path, "wip")
    os.remove(os.path.join(d, "solution", "solve.sh"))
    assert "GA301" in {f.rule for f in audit(d).findings}


@pytest.mark.parametrize("make", ["notes", "empty", "library", "other-toml", "json"])
def test_anything_else_is_refused_with_exit_2_and_no_verdict(tmp_path, capsys, make):
    d = tmp_path / "thing"
    d.mkdir()
    target = d
    if make == "notes":
        write(d / "notes.md", "hello\n")
        write(d / "sub" / "main.py", "print('hi')\n")
    elif make == "library":
        write(d / "pyproject.toml", '[project]\nname = "lib"\ndependencies = ["requests"]\n')
        write(d / "lib.py", "def add(a, b):\n    return a + b\n")
    elif make == "other-toml":
        write(d / "task.toml", '[build]\ncommand = "make"\n')
    elif make == "json":
        target = d / "a.json"
        write(target, '{"hello": 1}\n')
    assert cli(target) == 2
    out = capsys.readouterr().out
    assert "is not an environment gauntlet audit can read" in out and "Looked for:" in out
    for name in ("Harbor", "verifiers", "OpenEnv", "Gymnasium", "Inspect AI", "SWE-bench"):
        assert name in out
    assert "verdict" not in out and "GA3" not in out
    with pytest.raises(UnsupportedInput):
        audit(str(target))


def test_broken_input_is_exit_2_not_a_traceback(tmp_path, capsys):
    bad_json = write(tmp_path / "x.json", "{not json")
    bad_py = write(tmp_path / "e.py", "from inspect_ai import task\n@task\ndef (:\n")
    for path, text in ((bad_json, "not valid JSON"), (bad_py, "does not parse"), (str(tmp_path / "gone"), "no such")):
        assert cli(path) == 2
        assert text in capsys.readouterr().out
    assert cli(vf_env(tmp_path, EXACT), "--fail-on", "SEVERE") == 2
    assert cli(vf_env(tmp_path, EXACT), "--json", str(tmp_path / "no" / "dir.json")) == 2


def test_reward_functions_are_sent_to_the_grader_command_by_name_or_signature(tmp_path, capsys):
    odd = write(tmp_path / "odd.py", """
        def substring(completions, answer, **kw):
            return [float(a in c) for c, a in zip(completions, answer)]
        def nan_tol(solution_str, ground_truth):
            return 0.0
        def sound(model_output, *, gold):
            return float(model_output == gold)
        def helper(x):
            return x
        """)
    assert cli(odd) == 2
    out = capsys.readouterr().out
    assert "gauntlet grader " + odd in out and "(substring, nan_tol, sound)" in out and "verdict" not in out
    named = write(tmp_path / "n" / "named.py", "def compute_score(text):\n    return 1.0\n")
    assert cli(named) == 2
    assert "gauntlet grader " + named in capsys.readouterr().out
    assert cli(os.path.dirname(named)) == 2
    assert "gauntlet grader " + named in capsys.readouterr().out
    # The same parameter names one at a time mean nothing.
    plain = write(tmp_path / "plain.py", """
        def slugify(response, sep):
            return response.replace(" ", sep)
        def plan(target, speed):
            return target / speed
        """)
    assert cli(plain) == 2
    out = capsys.readouterr().out
    assert "gauntlet grader" not in out and "Looked for:" in out


# -------------------------------------------------------------------------------------- many environments

def mixed_repo(tmp_path):
    root = tmp_path / "mono"
    vf_env(root, VERIFIERS["GA521"][0], name="runs_code")
    vf_env(root, EXACT, name="fine")
    openenv(root / "envs", OPENENV["GA545"][0], name="pays_errors")
    harbor_task(root / "tasks", "h1")
    write(root / "README.md", "x\n")
    return str(root)


def test_repo_with_several_formats_gets_one_table(tmp_path, capsys):
    root = mixed_repo(tmp_path)
    assert detect_target(root).kind == "repo"
    out_json, out_md = str(tmp_path / "o.json"), str(tmp_path / "o.md")
    assert cli(root, "--json", out_json, "--md", out_md) == 1
    out = capsys.readouterr().out
    assert "4 environments (1 harbor, 1 openenv, 2 verifiers)" in out
    rows = {ln.split()[-1] if ln.split()[0] == "PASS" else ln.split()[5]: ln.split()[0]
            for ln in out.splitlines() if ln.strip().startswith(("FAIL", "WARN", "PASS"))}
    assert rows["runs_code"] == "FAIL" and rows["envs/pays_errors"] == "WARN" and rows["fine"] == "PASS"
    with open(out_json) as fh:
        data = json.load(fh)
    assert data["repo"]["formats"] == {"harbor": 1, "openenv": 1, "verifiers": 2}
    assert data["repo"]["rules"]["GA521"]["environments"] == ["runs_code"]
    assert {t["environment"] for t in data["tasks"]} == {"runs_code", "fine", "envs/pays_errors", "tasks/h1"}
    with open(out_md) as fh:
        assert "## runs_code" in fh.read()


def test_one_unreadable_environment_does_not_stop_the_rest(tmp_path, monkeypatch):
    root = mixed_repo(tmp_path)
    from gauntlet.audit import repo as repo_mod
    real = repo_mod.audit

    def flaky(target, **kw):
        if target.path.endswith("fine"):
            raise ValueError("boom")
        return real(target, **kw)

    monkeypatch.setattr(repo_mod, "audit", flaky)
    report = audit_repo(root)
    assert report.count("ERROR") == 1 and report.count("FAIL") == 1
    assert report.exit_code("HIGH") == 1 and report.exit_code("CRITICAL") == 2


def test_nested_packages_tests_and_virtualenvs_are_not_environments(tmp_path):
    root = mixed_repo(tmp_path)
    vf_env(tmp_path / "mono" / "tests", EXACT, name="fixture_env")
    vf_env(tmp_path / "mono" / "venv" / "lib", EXACT, name="installed")
    write(tmp_path / "mono" / "venv" / "pyvenv.cfg", "home = /usr\n")
    write(tmp_path / "mono" / "fine" / "sub" / "pyproject.toml", '[project]\nname = "sub"\n')
    assert len(audit_repo(root).entries) == 4


# -------------------------------------------------------------------------------------------- Harbor packs

def test_a_pack_root_prints_one_page_and_leaves_nothing_behind(tmp_path, monkeypatch, capsys):
    pack = tmp_path / "pack"
    for i in range(6):
        harbor_task(pack, "t{}".format(i))
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    monkeypatch.chdir(str(cwd))
    code = cli(pack)
    page = capsys.readouterr().out
    assert os.listdir(str(cwd)) == []
    assert "Pack audit: 6 tasks" in page and "[1/6]" not in page and "ok: " not in page and "Auditing" not in page
    # --pack says the same things and keeps its run directory.
    assert cli("--pack", pack) == code
    full = capsys.readouterr().out
    assert os.listdir(str(cwd)) == ["gauntlet-audit-pack"]
    assert "[1/6] t0\n" in full and "verdict" in full and "\n  ok: " not in full
    summary = [ln for ln in page.splitlines() if ln.strip()][:-1]
    assert all(ln in full for ln in summary)


def test_out_keeps_results_for_a_pack_root_with_one_line_per_task(tmp_path, monkeypatch, capsys):
    pack = tmp_path / "pack"
    for name in ("a", "b", "c"):
        harbor_task(pack, name)
    monkeypatch.chdir(str(tmp_path))
    cli(pack, "--out", tmp_path / "kept", "--limit", "2")
    out = capsys.readouterr().out
    assert sorted(os.listdir(str(tmp_path / "kept" / "tasks"))) == ["a.json", "b.json"]
    assert sum(1 for ln in out.splitlines() if "/2] " in ln) == 2 and "[2/2] b  verdict" in out
    with open(str(tmp_path / "kept" / "logs" / "a.log")) as fh:
        assert "ok: " in fh.read()   # the log file keeps what the console no longer repeats


def test_harden_refuses_other_formats(tmp_path, capsys):
    with pytest.raises(SystemExit) as e:
        main(["harden", vf_env(tmp_path, EXACT)])
    assert e.value.code == 2 and "one Harbor task directory" in capsys.readouterr().out


def test_probing_a_pack_root_uses_a_temporary_run_directory(tmp_path, monkeypatch, capsys):
    """No Docker here: the pack runner is replaced, and only what it is asked to do is checked."""
    from gauntlet.audit import batch
    pack = tmp_path / "pack"
    for name in ("a", "b"):
        harbor_task(pack, name)
    seen = []

    def run(args, log=print, brief=False):
        seen.append((args.pack, args.out, os.path.isdir(args.out), brief))
        return 0

    monkeypatch.setattr(batch, "run_from_args", run)
    monkeypatch.chdir(str(tmp_path))
    assert cli(pack, "--probe") == 0
    path, out, existed, brief = seen[0]
    assert path == str(pack) and existed and brief and not os.path.exists(out)
    assert not out.startswith(str(tmp_path / "pack")) and "--out DIR" in capsys.readouterr().out
