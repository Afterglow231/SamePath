"""The command samepath-check, the archives in the package, and tools/current_builds.py"""
import collections
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from samepath_spec import cli, plan
from samepath_spec.check import archive
from samepath_spec.ref import run

ROOT = Path(__file__).resolve().parent.parent
ARCHIVES = sorted(cli.DATA.glob("*.npz"))


def test_every_command_exists_and_explains_itself(capsys):
    for name in [*cli.COMMANDS, "all"]:
        with pytest.raises(SystemExit) as stop:
            if name == "graph":
                pytest.importorskip("torch")
            cli.main([name, "--help"])
        assert stop.value.code == 0
        assert f"samepath-check {name}" in capsys.readouterr().out


def test_an_unknown_command_or_none_is_an_error(capsys):
    assert cli.main(["plam"]) == 2 and "unknown command 'plam'" in capsys.readouterr().err
    assert cli.main([]) == 2 and cli.main(["--help"]) == 0


def test_the_version_names_the_plan(capsys):
    assert cli.main(["--version"]) == 0
    assert plan.plan_hash("xv") in capsys.readouterr().out


def test_all_runs_what_it_can_and_names_the_rest(capsys):
    assert cli.main(["all"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert sum(line.startswith("ok ") for line in out[:-1]) == 2 + len(ARCHIVES)              # plan, faults, the archives
    assert out[-1] == "ok; not run: graph, source, early-launch, binary, runtime, bits"


def test_all_fails_with_one_failing_step(capsys, tmp_path):
    bad = ROOT / "faults/01_tf32_lowering/bad_sm100.ptx"
    assert cli.main(["all", "--binaries", str(bad), "--logs", str(tmp_path / "none.json"), "--out", str(tmp_path / "out")]) == 1
    assert capsys.readouterr().out.splitlines()[-1] == "FAILED: binary, runtime; not run: graph, source, early-launch, bits"
    assert any("no_log" in f.read_text() for f in (tmp_path / "out").glob("*-runtime.txt"))


def test_all_passes_on_what_is_known_about_the_deployment(monkeypatch, capsys):
    from samepath_spec.check import early_launch, runtime, source
    seen = []
    for module in (source, early_launch, runtime):
        monkeypatch.setattr(module, "main", lambda argv: seen.append(argv) or 0)
    assert cli.main(["all", "--engine", "E", "--logs", "L", "--gpus", "4", "--env", "A=1", "B=2"]) == 0
    assert seen == [["E", "--tier", "xv", "--gpus", "4", "--env", "A=1", "B=2"], ["E", "--env", "A=1", "B=2"], ["L", "--tier", "xv", "--engine", "E", "--gpus", "4"]]


def test_a_command_that_crashes_is_a_failure(monkeypatch, capsys):
    monkeypatch.setattr(archive, "main", lambda argv: 1 / 0)
    assert cli.main(["all"]) == 1
    assert "ZeroDivisionError" in capsys.readouterr().out


def test_the_package_works_without_torch(tmp_path):
    """numpy and the standard library are enough for everything but the graph check and a recording"""
    code = ("import sys\nfor m in ('torch', 'transformers', 'triton'): sys.modules[m] = None\n"
            "from samepath_spec import cli\nassert cli.main(['all']) == 0\nassert cli.main(['graph', 'x']) == 1")
    r = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env={**os.environ, "PYTHONPATH": os.pathsep.join([str(ROOT), os.environ.get("PYTHONPATH", "")])}, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "needs torch" in r.stderr


# ------------------------------------------------------------------------------------------------------------ the archives
@pytest.mark.parametrize("path", ARCHIVES, ids=lambda p: p.stem)
def test_an_archive_belongs_to_this_plan(path):
    """After a change of the numerics the stored answers are those of an old plan: record new ones, do not change the name only."""
    meta, requests = archive.read(path)
    number = lambda version: int(version.split("-")[1])
    changed = {e["op"] for e in plan.load() if e["tier"] == "xv" and number(e["version"]) > number(meta["plan_version"])}
    assert len(requests) == 2 and not changed, changed
    answers = run.load_answers(str(path), None)
    assert [a.temperature for a in answers.values()] == [0.0, 0.6]
    for i, a in answers.items():
        assert a.seed == (archive.client_seed(i) if a.temperature else None)
        assert a.prompt and len(a.tokens) == len(a.logprobs) == 64


def test_the_answers_of_a_result_file_are_the_same(tmp_path):
    """one answer in the archive, in a client's result file and in outputs.json gives one Answer"""
    _, requests = archive.read(ARCHIVES[0])
    r = requests[0]
    lp = r["bits"].view(np.float32).astype(float).tolist()
    want = run.load_answers(str(ARCHIVES[0]), None)[r["id"]]
    (tmp_path / "prompts.json").write_text(json.dumps([[r["id"], r["prompt"].tolist()]]))
    (tmp_path / "result.json").write_text(json.dumps(dict(config=dict(temperature=0.0), results={r["id"]: dict(output_ids=r["ids"].tolist(), logprob=lp)})))
    (tmp_path / "outputs.json").write_text(json.dumps({"0": dict(input_ids=r["prompt"].tolist(), output_ids=r["ids"].tolist(), logprob=lp)}))
    got = [run.load_answers(str(tmp_path / "result.json"), str(tmp_path / "prompts.json"))[r["id"]],
           next(iter(run.load_answers(str(tmp_path), temperature=0.0).values()))]
    for g in got:
        assert (list(g.tokens), list(g.prompt), g.temperature, g.top_p, g.top_k) == (list(want.tokens), list(want.prompt), 0.0, 1.0, 0)
        assert np.array_equal(np.asarray(g.logprobs, np.float32).view(np.uint32), np.asarray(want.logprobs, np.float32).view(np.uint32))
    with pytest.raises(ValueError, match="temperature"):
        run.load_answers(str(tmp_path))
    with pytest.raises(ValueError):
        run.load_answers(str(tmp_path / "result.json"))                          # no prompts


# ------------------------------------------------------------------------------------------------------------ tools
def test_the_list_of_current_builds(tmp_path):
    """a cache with one build of the registered kernel, one that is older than its source, and one of another version"""
    from samepath_spec.check import source_scan
    text = "import triton\n\n\n@triton.jit\ndef {}(x):\n    {}\n"
    package = tmp_path / "tree/sglang"
    for name, body in (("now", "x = 1"), ("late", "x = 2"), ("other", "x = 3")):
        (package / "srt").mkdir(parents=True, exist_ok=True)
        (package / "srt" / f"{name}.py").write_text(text.format(name, body))
    engine = source_scan.Engine(str(tmp_path / "tree"))
    kernels = [dict(name=n, lang="triton", tier=["xv"], arch=["sm90"], fingerprint="0" if n == "other" else source_scan.kernel_fingerprint(engine, engine.modules[f"srt/{n}.py"], n))
               for n in ("now", "late", "other")]
    (tmp_path / "registry.json").write_text(json.dumps(dict(kernels=kernels)))
    for name in ("now", "late", "other"):
        d = tmp_path / "cache/xa_dot" / name
        d.mkdir(parents=True)
        (d / f"{name}.source").write_text(f'loc("{package}/srt/{name}.py":5:0)')
        (d / f"{name}.ptx").write_text("")
        when = (package / "srt" / f"{name}.py").stat().st_mtime + (-100 if name == "late" else 100)
        os.utime(d / f"{name}.source", (when, when))

    def listed(*more):
        r = subprocess.run([sys.executable, str(ROOT / "tools/current_builds.py"), str(tmp_path / "cache"), "--registry", str(tmp_path / "registry.json"), *more],
                           capture_output=True, text=True)
        assert r.returncode == (0 if r.stdout else 1), r.stderr          # an empty list is an error: a check of nothing would pass
        return [Path(p).stem for p in r.stdout.split()], r.stderr
    builds, counts = listed("--tier", "xv")
    assert builds == ["now"] and "1 current" in counts and "1 source edited after the build" in counts and "1 another version" in counts
    assert listed("--tier", "family")[0] == []
    assert listed("--tier", "xv", "--arch", "sm90")[0] == ["now"] and listed("--tier", "xv", "--arch", "sm100")[0] == []
    # --like: the tree of the build must be the given engine, byte for byte
    shutil.copytree(tmp_path / "tree", tmp_path / "engine")
    assert listed("--tier", "xv", "--like", str(tmp_path / "engine"))[0] == ["now"]
    # and it must have been so when the build was made: a checkout is at another commit every other day
    newer, times = package / "srt/later.py", (package / "srt/now.py").stat().st_mtime + 200
    for tree in (newer, tmp_path / "engine/sglang/srt/later.py"):
        tree.write_text("")
        os.utime(tree, (times, times))
    assert listed("--tier", "xv")[0] == ["now"] and listed("--tier", "xv", "--like", str(tmp_path / "engine"))[0] == []
    for tree in (newer, tmp_path / "engine/sglang/srt/later.py"):
        tree.unlink()
    for change in (lambda f: f.write_text(f.read_text() + "\n"), lambda f: f.unlink()):
        change(tmp_path / "engine/sglang/srt/other.py")
        builds, counts = listed("--tier", "xv", "--like", str(tmp_path / "engine"))
        assert builds == [] and "3 from another version of the engine" in counts
