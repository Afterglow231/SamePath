"""L2: the comparison itself, the input generator, the archive. CPU only; no model and no stored run is needed.
Set SAMEPATH_GPU_OPS to a folder with recorded kernel outputs (gpu_gemm_ref.npz, gpu_ops_ref.npz, gpu_attn_ref.npz) to compare these too."""
import json
import math
import os
import pickle
import zipfile
from pathlib import Path

import numpy as np
import pytest

from samepath_spec import plan
from samepath_spec.check import archive as A
from samepath_spec.check import bits as B

F32, U16, U32 = np.float32, np.uint16, np.uint32
DATA = Path(B.__file__).parent.parent / "data"
FAULTS = Path(__file__).resolve().parent.parent / "faults"


# ---------------------------------------------------------------- arrays
def test_equal_means_equal_patterns():
    z = np.array([0.0, 1.0], F32)
    assert B.compare_arrays(z, z.copy()) is None
    d = B.compare_arrays(z, np.array([-0.0, 1.0], F32))
    assert d["n_diff"] == 1 and d["zero_sign_only"] and d["max_ulp"] == 0
    nan = np.array([0x7FC00000, 0x7FC00000], U32).view(F32)
    assert B.compare_arrays(nan, nan.copy()) is None
    other = np.array([0x7FC00000, 0x7FC00001], U32).view(F32)
    d = B.compare_arrays(nan, other)
    assert d["first"] == (1,) and d["nonfinite"] == 1 and d["max_ulp"] is None


def test_shape_and_dtype_are_differences():
    a = np.zeros((2, 3), F32)
    assert B.compare_arrays(a, a.reshape(3, 2))["kind"] == "shape"
    assert B.compare_arrays(a, a.astype(np.float64))["kind"] == "dtype"
    assert B.compare_arrays(np.zeros(3, U16), np.zeros(3, np.int16)) is None  # both are bf16 bits


def test_byte_order_does_not_matter_and_does_not_hide():
    a = np.array([1.0, -2.5, np.nan], F32)
    assert B.compare_arrays(a, a.astype(">f4")) is None                          # the same values
    same_bytes = np.frombuffer(a.tobytes(), ">f4")
    assert B.compare_arrays(a, same_bytes)["n_diff"] == 3 and B.compare_arrays(same_bytes, a)["b"] == 1.0
    assert B.compare_arrays(np.array([1, 2], ">u2"), np.array([1, 2], U16)) is None


def test_ulp_counts_representable_numbers():
    a = np.array([1.0, -1e-45], F32)
    b = np.array([np.nextafter(F32(1), F32(2)), 1e-45], F32)
    d = B.compare_arrays(a, b)
    assert d["max_ulp"] == 2 and d["first"] == (0,)          # -1e-45 -> 0 -> 1e-45
    # the trace recorder widens bf16 to fp32: the distance is still counted in bf16 steps
    x = B.fp32(np.array([0x3F80, 0x4000], U16))
    y = B.fp32(np.array([0x3F81, 0x4000], U16))
    d = B.compare_arrays(x, y)
    assert d["max_ulp"] == 1 and d["unit"] == "bf16"
    d = B.compare_arrays(np.array([[1, 2], [3, 4]]), np.array([[1, 2], [3, 5]]))
    assert d["first"] == (1, 1) and "4 against 5" in d["text"]


def test_bf16_rounds_to_nearest_even():
    p = B.all_bf16()
    p = p[(p & 0x7FFF) != 0x7F7F]                            # the next number after the largest is inf
    lo, hi = B.fp32(p).astype(np.float64), B.fp32((p + 1).astype(U16)).astype(np.float64)
    mid = ((lo + hi) / 2).astype(F32)
    assert np.array_equal(B.bf16(B.fp32(p)), p)
    assert np.array_equal(B.bf16(mid), np.where(p & 1, p + 1, p))
    assert B.bf16(1.0) == 0x3F80


# ---------------------------------------------------------------- responses
def lp(n, seed=0):
    return [float(x) for x in -np.random.default_rng(seed).random(n).astype(F32)]


def result(tmp_path, name, d, **config):
    p = tmp_path / name
    p.write_text(json.dumps({"config": config, "results": {k: {"output_ids": i, "logprob": l} for k, (i, l) in d.items()}}))
    return p


def next_up(x):
    return float(np.nextafter(F32(x), F32(0)))


def test_response_classes(tmp_path):
    ids, l = list(range(20)), lp(20)
    l2, i3 = list(l), list(ids)
    l2[7] = next_up(l[7])
    i3[11] = 99
    a = result(tmp_path, "a.json", {k: (ids, l) for k in "pqrs"})
    b = result(tmp_path, "b.json", {"p": (ids, l), "q": (ids, l2), "r": (i3, l2), "s": (ids[:15], l[:15])})
    r = B.compare_responses(a, b)
    s = r["stats"]
    assert not r["ok"] and r["covered"] == 4 and s["class"] == B.TOKENS_DIFFER
    assert s["classes"] == {B.BITS_EQUAL: 1, B.BITS_DIFFER: 1, B.TOKENS_DIFFER: 2} and (s["tokens_equal"], s["bits_equal"]) == (2, 1)
    by = {f["where"]: f for f in r["findings"]}
    assert "p" not in by and by["q"]["rule"] == "logprob-bits" and "first at 7" in by["q"]["what"] and "max 1 ulp" in by["q"]["what"]
    assert "first other token at 11" in by["r"]["what"] and "first at 7" in by["r"]["what"]
    assert "first other token at 15" in by["s"]["what"]
    only_bits = B.compare_responses(a, result(tmp_path, "c.json", {"q": (ids, l2)}))
    assert only_bits["stats"]["class"] == "tokens equal, bits differ" and not only_bits["ok"]
    assert B.compare_responses(a, a)["ok"]


@pytest.mark.parametrize("bad, why", [([], "no logprobs"), (lp(19), "19 logprobs for 20 tokens"), ([None] + lp(19), "missing"), ([0.1] * 20, "not an fp32")])
def test_undecidable_is_an_error(tmp_path, bad, why):
    ids = list(range(20))
    a, b = result(tmp_path, "a.json", {"p": (ids, lp(20))}), result(tmp_path, "b.json", {"p": (ids, bad)})
    for r in (B.compare_responses(a, b), B.compare_responses(b, a), B.compare_responses(b, b)):
        assert not r["ok"] and r["stats"]["class"] == B.UNDECIDED and why in r["findings"][0]["what"]


def test_nothing_to_compare_is_an_error(tmp_path):
    a, b = result(tmp_path, "a.json", {"p": ([1], [0.0])}), result(tmp_path, "b.json", {"q": ([1], [0.0])})
    assert not B.compare_responses(a, b)["ok"]
    e = result(tmp_path, "e.json", {"p": ([], [])})
    assert not B.compare_responses(e, e)["ok"]                # an empty answer is not an equal answer
    z = result(tmp_path, "z.json", {})
    assert not B.compare_responses(z, z)["ok"]


def test_subset_is_a_warning_unless_all_are_required(tmp_path):
    a = result(tmp_path, "a.json", {"p": ([1], [0.0]), "q": ([1], [0.0])})
    b = result(tmp_path, "b.json", {"p": ([1], [0.0])})
    r = B.compare_responses(a, b)
    assert r["ok"] and r["findings"][0]["severity"] == "warn"
    assert not B.compare_responses(a, b, require_all=True)["ok"]


def test_older_format_and_prompts(tmp_path):
    def entry(task, phase, prompt, ids, l):
        return {"task": task, "phase": phase, "input_ids": prompt, "output_ids": ids, "logprob": l, "logprob_token": ids}
    d = {"p_s0@main": entry("p_s0", "main", [5, 6], [1, 2], lp(2)), "p_s0@warm": entry("p_s0", "warm", [5, 6], [1, 2], lp(2))}
    for name, x in (("a", d), ("b", {**d, "p_s0@main": entry("p_s0", "main", [5, 7], [1, 2], lp(2))}), ("c", {"p_s0@main": {**d["p_s0@main"], "logprob_token": [1, 3]}})):
        (tmp_path / name).mkdir()
        (tmp_path / name / "outputs.json").write_text(json.dumps(x))
    r = B.compare_responses(tmp_path / "a", tmp_path / "a")
    assert r["ok"] and r["covered"] == 2 and r["stats"]["prompts_checked"] == 2
    assert set(B.load_responses(tmp_path / "a")[1]) == {"p_s0", "p_s0@warm"}
    r = B.compare_responses(tmp_path / "a", tmp_path / "b")
    assert not r["ok"] and "prompts differ" in r["findings"][0]["what"]
    r = B.compare_responses(tmp_path / "a", tmp_path / "c")
    assert not r["ok"] and "other tokens" in r["findings"][0]["what"]


@pytest.mark.parametrize("value", [float("nan"), float("-inf"), float("inf")])
def test_a_logprob_that_is_not_finite_is_undecided(tmp_path, value):
    """JSON writes every NaN alike, so two different NaNs would look equal; an engine that returns NaN for every token would pass"""
    a = result(tmp_path, "a.json", {"p": ([1, 2], [value, value])})
    r = B.compare_responses(a, a, require_all=True)
    assert not r["ok"] and r["stats"]["class"] == B.UNDECIDED and r["stats"]["bits_equal"] == 0
    with pytest.raises(ValueError, match="NaN or infinite"):
        A.take(a)
    bits = np.array([value, value], F32).view(U32)
    with pytest.raises(ValueError, match="NaN or infinite"):
        A.write(tmp_path / "x.npz", [{"id": "p", "ids": [1, 2], "bits": bits, "cut": False}], "m", "v")


def test_a_repeated_id_is_an_error(tmp_path, capsys):
    one = result(tmp_path, "one.json", {"p": ([1, 2], [-0.5, -0.25])})
    entry = json.dumps({"output_ids": [1, 2], "logprob": [-0.5, -0.25]})
    twice = tmp_path / "twice.json"
    twice.write_text('{"results": {"p": {"output_ids": [9, 9], "logprob": [0.5, 0.5]}, "p": %s}}' % entry)       # Python keeps the last one
    assert B.main(["response", str(one), str(twice)]) == 1
    assert "'p' stands twice" in capsys.readouterr().out
    twice.write_text('{"p": {"token": [1], "logprob": [0.5]}, "p": {"token": [1], "logprob": [0.5]}}')
    with pytest.raises(ValueError, match="twice"):
        B.load_reference(twice)


@pytest.mark.parametrize("ids", [[1.9, 2], ["1", 2], [True, 2], [-1, 2], [2 ** 32, 2], None, "12"])
def test_only_integers_are_token_ids(tmp_path, ids):
    """a cast would make 1.9, "1" and true equal to 1"""
    a = result(tmp_path, "a.json", {"p": ([1, 2], [-0.5, -0.25])})
    assert B.main(["response", str(a), str(result(tmp_path, "b.json", {"p": (ids, [-0.5, -0.25])}))]) == 1
    text = result(tmp_path, "c.json", {"p": ([1, 2], ["-0.5", "-0.25"])})
    assert B.compare_responses(a, text)["stats"]["class"] == B.UNDECIDED


@pytest.mark.parametrize("entry", [None, {"error": "timeout"}, [1, 2]])
def test_a_failed_request_is_named(tmp_path, capsys, entry):
    p = tmp_path / "r.json"
    p.write_text(json.dumps({"results": {"gsm8k_7": entry}}))
    assert B.main(["response", str(p), str(p)]) == 1 and "request gsm8k_7" in capsys.readouterr().out


@pytest.mark.parametrize("size, short", [("fp16", lambda x: x.astype(np.float16).astype(F32)), ("bf16", lambda x: B.fp32(B.bf16(x)))])
def test_logprobs_that_were_rounded_before_storage_are_refused(tmp_path, size, short):
    ids, x = list(range(20)), np.array(lp(20), F32)
    y = x.copy()
    y[7] = next_up(x[7])
    file = lambda name, v: result(tmp_path, name, {"p": (ids, [float(i) for i in v])})
    assert not B.compare_responses(file("x.json", x), file("y.json", y))["ok"]
    r = B.compare_responses(file("rx.json", short(x)), file("ry.json", short(y)))            # the rounding hides the difference
    assert [f["rule"] for f in r["findings"] if f["severity"] == "error"] == ["rounded"] * 2 and size in r["findings"][0]["what"]
    fault = B.load_responses(FAULTS / "06_xla_refactored_division/response_ref.npz")[1]                    # 48 real logprobs
    small = {k: B.Response(r.ids, short(r.bits.view(F32)).view(U32)) for k, r in fault.items()}
    assert B.rounded_to(small.values()) == size and B.rounded_to(fault.values()) is None
    # known limit: a file in which only one of the answers was rounded passes
    mixed = result(tmp_path, "m.json", {"p": (ids, [float(i) for i in short(x)]), "q": (ids, lp(20))})
    assert B.compare_responses(mixed, mixed)["ok"]


def test_logprobs_of_certain_tokens_are_not_taken_for_rounded_ones(tmp_path):
    """x - log(sum) of two numbers near 20 leaves few bits when the token is almost certain; this is an answer of the 35B model"""
    a = result(tmp_path, "a.json", {"p": (list(range(9)), [-(2.0 ** -18), -0.00063323974609375, 0.0, -(2.0 ** -18), 0.0, 0.0, -(2.0 ** -19), -(2.0 ** -17), -(2.0 ** -18)])})
    assert B.compare_responses(a, a)["ok"]


def test_the_report_says_that_prompts_were_not_compared(tmp_path):
    a = result(tmp_path, "a.json", {"p": ([1], [-0.5]), "q": ([1], [-0.5])})
    r = B.compare_responses(a, a)
    assert r["ok"] and r["stats"]["prompts_checked"] == 0 and [f["rule"] for f in r["findings"]] == ["prompts-not-compared"]
    A.write(tmp_path / "x.npz", A.take(a, prompts={"p": [1], "q": [2]}), "m", "v")
    r = A.verify(tmp_path / "x.npz", [str(a)])
    assert r["ok"] and r["stats"]["prompts_checked"] == 0 and [f["rule"] for f in r["findings"]] == ["prompts-not-compared"]
    b = tmp_path / "b.json"
    b.write_text(json.dumps({"results": {k: {"output_ids": [1], "logprob": [-0.5], "input_ids": [i]} for k, i in (("p", 1), ("q", 2))}}))
    r = A.verify(tmp_path / "x.npz", [str(b)])
    assert r["ok"] and r["stats"]["prompts_checked"] == 2 and not r["findings"]
    with pytest.raises(ValueError, match="another prompt"):
        A.take(b, prompts={"p": [1], "q": [3]})


# ---------------------------------------------------------------- traces
def test_empty_records_are_not_a_comparison():
    z, x = np.zeros((0, 4), F32), np.ones(3, F32)
    r = B.compare_traces({"a": z}, {"a": z})
    assert not r["ok"] and r["covered"] == 0 and r["findings"][0]["rule"] == "nothing-compared"
    r = B.compare_traces({"a": z, "b": x}, {"a": z, "b": x})
    assert r["ok"] and r["covered"] == 1 and r["stats"]["empty"] == 1


@pytest.mark.parametrize("x, y", [((0.0, 1), (-0.0, 1)), ([1, 2.0], [True, 2.0]), ({"eps": 0.0}, {"eps": -0.0}), ((np.zeros(2, F32),), (np.array([0.0, -0.0], F32),))])
def test_values_inside_a_tuple_are_compared_by_bits(x, y):
    assert B.compare_traces({"a": x}, {"a": x})["ok"] and not B.compare_traces({"a": x}, {"a": y})["ok"]


def test_trace_names_the_first_module(tmp_path):
    rng = np.random.default_rng(0)
    names = [f"f{f}/layers.{i}.{m}#0" for f in range(2) for i in range(3) for m in ("norm", "attn", "mlp")]
    t = {n: B.fp32(B.bf16(rng.standard_normal((4, 8)))) for n in names}
    u = {k: v.copy() for k, v in t.items()}
    for n in names[4:9]:
        u[n][2, 3] *= 2
    u[names[4]][1, 5] = B.fp32((B.bf16(u[names[4]][1, 5]) + 1).astype(U16))
    np.savez(tmp_path / "a.npz", **{k.replace("/", "|"): v for k, v in t.items()})   # npz as a trace keeps the order too
    assert [k.replace("|", "/") for k in B.load_trace(tmp_path / "a.npz")] == names
    assert B.compare_traces(t, t)["ok"]
    r = B.compare_traces(t, u)
    assert not r["ok"] and r["stats"]["first"] == names[4] == "f0/layers.1.attn#0" and r["stats"]["different"] == 5
    assert "first at (1, 5)" in r["findings"][0]["what"] and "2 of 32" in r["findings"][0]["what"]
    assert r["stats"]["first_per_forward"] == {"f0": names[4]}


def test_trace_gaps_are_errors():
    x = np.ones(3, F32)
    sha = ("sha", "00", (3,))
    assert not B.compare_traces({"a": x, "b": x}, {"a": x})["ok"]
    assert not B.compare_traces({"a": x}, {"a": x, "b": x})["ok"]
    assert B.compare_traces({"a": x}, {"a": sha})["stats"]["rules"] == {"trace-undecided": 1}
    assert B.compare_traces({"a": sha}, {"a": sha})["ok"]
    r = B.compare_traces({"a": sha}, {"a": ("sha", "01", (3,))})
    assert r["stats"]["rules"] == {"trace-hash": 1} and not r["ok"]
    r = B.compare_traces({"a": np.zeros(2, F32)}, {"a": np.array([0.0, -0.0], F32)})
    assert r["stats"]["rules"] == {"trace-zero-sign": 1} and not r["ok"]
    assert not B.compare_traces({}, {})["ok"]


def test_torch_files_are_read_without_torch(tmp_path):
    torch = pytest.importorskip("torch")
    x = torch.arange(24, dtype=torch.float32).reshape(4, 6)
    d = {"order": ["f0/a#0", "f0/b#0", "f0/c#0", "f0/d#0"],
         "rec": {"f0/a#0": x, "f0/b#0": x.t()[1:3], "f0/c#0": x.to(torch.bfloat16), "f0/d#0": ("sha", "ab", (70000,))}}
    torch.save(d, tmp_path / "t.pt")
    t = B.load_trace(tmp_path / "t.pt")
    assert list(t) == d["order"] and t["f0/d#0"] == ("sha", "ab", (70000,))
    assert np.array_equal(t["f0/a#0"], x.numpy()) and np.array_equal(t["f0/b#0"], x.t()[1:3].numpy())
    assert np.array_equal(t["f0/c#0"], x.to(torch.bfloat16).view(torch.int16).numpy().view(U16))
    torch.save({"q": x, "scale": 0.5}, tmp_path / "args.pt")
    assert B.compare_traces(tmp_path / "args.pt", tmp_path / "args.pt")["ok"]


def test_a_trace_file_cannot_run_code(tmp_path):
    class Evil:
        def __reduce__(self):
            return os.system, ("true",)
    with zipfile.ZipFile(tmp_path / "e.pt", "w") as z:
        z.writestr("e/data.pkl", pickle.dumps({"a": Evil()}))
    with pytest.raises(pickle.UnpicklingError):
        B.load_trace(tmp_path / "e.pt")
    assert B.main(["trace", str(tmp_path / "e.pt"), str(tmp_path / "e.pt")]) == 1


# ---------------------------------------------------------------- archive
def test_archive_round_trip(tmp_path):
    ids, l = list(range(50)), lp(50)
    r = result(tmp_path, "r.json", {"p": (ids, l), "q": (ids[::-1], l)}, temperature=0.6, top_p=0.95)
    A.write(tmp_path / "x.npz", A.take(r, prompts={"p": [1, 2], "q": [3]}, max_tokens=30, seed=A.client_seed), "m", "xv-0")
    meta, reqs = A.read(tmp_path / "x.npz")
    assert [q["cut"] for q in reqs] == [True, True] and reqs[0]["sampling"] == {"temperature": 0.6, "top_p": 0.95, "seed": A.client_seed("p")}
    assert reqs[1]["prompt"].tolist() == [3] and meta["model"] == "m"
    assert A.verify(tmp_path / "x.npz", [str(r)], "xv-0", "m")["ok"]                 # 30 kept tokens against 50
    assert not A.verify(tmp_path / "x.npz", [str(r)], "xv-1")["ok"]
    assert not A.verify(tmp_path / "x.npz", [f"{r}=p"])["ok"]                         # q is not answered
    short = result(tmp_path, "short.json", {"p": (ids[:20], l[:20]), "q": (ids[::-1], l)})
    assert not A.verify(tmp_path / "x.npz", [str(short)])["ok"]                       # shorter than the kept part
    l2 = list(l)
    l2[29] = next_up(l2[29])
    one = result(tmp_path, "one.json", {"p": (ids, l2), "q": (ids[::-1], l)})
    rep = A.verify(tmp_path / "x.npz", [str(one)])
    assert not rep["ok"] and rep["stats"]["bits_equal"] == 1 and rep["findings"][0]["rule"] == "logprob-bits"


def test_archive_is_reproducible_and_notices_damage(tmp_path):
    r = result(tmp_path, "r.json", {"p": (list(range(9)), lp(9))})
    for n in ("1.npz", "2.npz"):
        A.write(tmp_path / n, A.take(r), "m", "xv-0")
    assert (tmp_path / "1.npz").read_bytes() == (tmp_path / "2.npz").read_bytes()
    with np.load(tmp_path / "1.npz") as z:
        a = {k: z[k] for k in z.files}
    meta = json.loads(a["meta"].tobytes())
    for key, edit in (("bits", lambda x: x ^ (np.arange(9) == 4)), ("ids", lambda x: x[::-1]), ("ids", lambda x: x[:-1])):
        np.savez(tmp_path / "bad.npz", **{**a, key: edit(a[key]).astype(U32)})
        assert not A.verify(tmp_path / "bad.npz")["ok"]
    meta["plan_version"] = "xv-1"
    np.savez(tmp_path / "bad.npz", **{**a, "meta": np.frombuffer(json.dumps(meta).encode(), np.uint8)})
    assert not A.verify(tmp_path / "bad.npz")["ok"]
    with pytest.raises(ValueError):
        A.take(result(tmp_path, "n.json", {"p": ([1, 2], [])}))


def edited(path, out, **arrays):
    """the archive with other arrays; an edited description gets a new, valid hash"""
    with np.load(path) as z:
        a = {k: z[k] for k in z.files}
    for k, edit in arrays.items():
        if k == "meta":
            m = edit(json.loads(a["meta"].tobytes()))
            if isinstance(m, dict):
                m["archive_sha256"] = A._meta_hash(m)
            a["meta"] = np.frombuffer(json.dumps(m).encode(), np.uint8)
        else:
            a[k] = edit(a.get(k))
    np.savez(out, **a)
    return out


@pytest.mark.parametrize("arrays, why", [
    (dict(ids=lambda x: x.astype(np.float64) + 0.4), "float64"), (dict(ids=lambda x: x.astype(np.int64) - 2 ** 32), "int64"),
    (dict(bits=lambda x: x.astype(np.uint64) + 2 ** 32), "uint64"), (dict(bits=lambda x: x.view(F32)), "float32"),
    (dict(prompt=lambda x: x.astype(np.int64)), "int64"), (dict(bits=lambda x: x.astype(">u4")), ">u4"), (dict(more=lambda x: np.zeros(3)), "not an archive"),
    (dict(meta=lambda m: [1]), "not in the format"), (dict(meta=lambda m: {**m, "model": None}), "not complete"),
    (dict(meta=lambda m: {**m, "requests": [{**r, "id": "p"} for r in m["requests"]]}), "stands twice"),
    (dict(meta=lambda m: {**m, "requests": [{**r, "cut": "no"} for r in m["requests"]]}), "not complete"),
    (dict(meta=lambda m: {k: v for k, v in m.items() if k != "plan_version"}), "not complete")])
def test_an_archive_with_valid_hashes_and_other_content_is_refused(tmp_path, arrays, why):
    r = A.verify(edited(DATA / "sample.qwen3_8b.npz", tmp_path / "x.npz", **arrays), plan_version="x")
    assert not r["ok"] and r["findings"][0]["rule"] == "archive-damaged" and why in r["findings"][0]["what"], r


def test_a_wrong_answer_under_a_repeated_id_does_not_hide(tmp_path):
    """three rows, the first with the id of the second and a wrong answer; every hash fits"""
    source = DATA / "sample.qwen3_8b.npz"
    ids, bits = np.full(4, 7, U32), np.zeros(4, U32)
    row = dict(n=4, cut=False, prompt_n=0, prompt_sha256=None, sha256=A.request_hash(ids, bits))
    x = edited(source, tmp_path / "x.npz", ids=lambda a: np.concatenate([ids, a]), bits=lambda a: np.concatenate([bits, a]),
               meta=lambda m: {**m, "requests": [{**m["requests"][0], **row}, *m["requests"]]})
    assert not A.verify(x, [str(source)])["ok"] and not B.main(["response", str(x), str(source)]) == 0


def test_a_flipped_bit_gives_a_report(tmp_path):
    """anywhere in the file: never a traceback, and never ok with other content"""
    raw, rng, damaged = (DATA / "sample.qwen3_8b.npz").read_bytes(), np.random.default_rng(1), 0
    want = [(r["id"], r["ids"].tobytes(), r["bits"].tobytes()) for r in A.read(DATA / "sample.qwen3_8b.npz")[1]]
    for i in rng.integers(0, len(raw), 400):
        b = bytearray(raw)
        b[i] ^= 1 << int(rng.integers(8))
        (tmp_path / "f.npz").write_bytes(b)
        if A.verify(tmp_path / "f.npz")["ok"]:
            assert [(r["id"], r["ids"].tobytes(), r["bits"].tobytes()) for r in A.read(tmp_path / "f.npz")[1]] == want
        else:
            damaged += 1
    assert damaged > 300


def test_sample_archives():
    files = sorted(DATA.glob("sample.*.npz"))
    assert len(files) == 2 and sum(f.stat().st_size for f in files) < 200_000
    for f in files:
        assert A.verify(f)["ok"]
        meta, reqs = A.read(f)
        assert [len(r["ids"]) for r in reqs] == [64, 64] and all(r["prompt"] is not None for r in reqs)
        assert meta["plan_version"] == plan.get("linear", "xv")["version"].rsplit("+")[0][: len(meta["plan_version"])]
        assert reqs[0]["sampling"]["temperature"] == 0 and reqs[1]["sampling"]["temperature"] == 0.6 and reqs[1]["sampling"]["seed"] == A.client_seed(reqs[1]["id"])


# ---------------------------------------------------------------- distance to fp32
def fp32_file(tmp_path, d):
    p = tmp_path / "ref.json"
    p.write_text(json.dumps({k: {"token": t, "logprob": l} for k, (t, l) in d.items()}))
    return p


def test_accuracy(tmp_path):
    ids, l = list(range(100)), lp(100)
    ref = fp32_file(tmp_path, {"p": (ids, [x - 0.01 for x in l]), "q": (ids, l)})
    other = ids[:40] + [999] * 60                                               # after token 40 this is another text
    r = B.accuracy(result(tmp_path, "r.json", {"p": (ids, l), "q": (other, l[:40] + [-50.0] * 60)}), ref, 0.02, 0.1)
    assert r["ok"] and r["covered"] == 140 and abs(r["stats"]["mean_abs"] - 0.01 * 100 / 140) < 1e-6
    assert not B.accuracy(tmp_path / "r.json", ref, 0.005, 0.1)["ok"]            # mean
    assert not B.accuracy(tmp_path / "r.json", ref, 0.02, 0.1, min_tokens=141)["ok"]
    far = result(tmp_path, "far.json", {"p": (ids, l), "q": (ids, [l[0] - 1.0] + l[1:])})
    assert B.accuracy(far, ref, 0.1, 0.5)["findings"][0]["rule"] == "far-token"
    nan = result(tmp_path, "nan.json", {"p": (ids, [float("nan")] + l[1:])})
    assert not B.accuracy(nan, ref, 1.0, 1e9)["ok"]
    assert not B.accuracy(result(tmp_path, "t.json", {"p": (ids, l)}, temperature=0.6), ref, 0.1, 1.0)["ok"]
    assert not B.accuracy(result(tmp_path, "no.json", {"z": (ids, l)}), ref, 0.1, 1.0)["ok"]
    # another engine's run, or an archive, can be the reference too
    A.write(tmp_path / "a.npz", A.take(tmp_path / "r.json"), "m", "xv-0")
    assert B.accuracy(far, tmp_path / "a.npz", 0.1, 2.0)["stats"]["max_abs"] == pytest.approx(1.0)
    with pytest.raises(ValueError):
        B.accuracy(far, result(tmp_path, "empty.json", {"p": (ids, [])}), 0.1, 2.0)


def test_one_broken_request_does_not_hide_in_the_mean(tmp_path):
    ids, l = list(range(100)), lp(100)
    ref = fp32_file(tmp_path, {str(i): (ids, l) for i in range(50)})
    r = B.accuracy(result(tmp_path, "r.json", {str(i): (ids, [x - 0.125 for x in l] if i == 7 else l) for i in range(50)}), ref, 0.01, 1.0)
    assert r["stats"]["mean_abs"] < 0.01 and not r["ok"] and r["findings"][0]["where"] == "7"


def broken(tmp_path, good, total=16, first=()):
    """a reference with `total` requests, and a run that answers only the first `good` ones; the others repeat one token"""
    ids, l = list(range(100)), lp(100)
    ref = {str(i): (np.array(ids), np.array(l)) for i in range(total)}
    run = {str(i): (ids, l) if i < good else ([*first, *[999] * 100][:100], l) for i in range(total)}
    return B.load_responses(result(tmp_path, "run.json", run)), ref


def test_broken_requests_do_not_hide_because_nothing_can_be_compared(tmp_path):
    """fault 17: a broken answer has no token in common with the reference, so it has no distance"""
    run, ref = broken(tmp_path, 12)
    r = B.accuracy(run, ref, 0.01, 1.0, limit=99)
    assert not r["ok"] and [f["where"] for f in r["findings"] if f["rule"] == "no-shared-token"] == ["12", "13", "14", "15"]
    assert (r["stats"]["requests"], r["stats"]["of"], r["stats"]["no_shared_token"], r["stats"]["mean_abs"]) == (12, 16, 4, 0.0)
    run, ref = broken(tmp_path, 11, first=[0, 1, 2])                             # a few tokens right, then broken
    assert [f["rule"] for f in B.accuracy(run, ref, 0.01, 1.0)["findings"]] == ["early-divergence"]
    # known limit: a few such requests look like the ordinary parting of two engines, and what follows is never compared
    run, ref = broken(tmp_path, 12, first=[0, 1, 2])
    r = B.accuracy(run, ref, 0.01, 1.0)
    assert r["ok"] and r["stats"]["fewer_than_8_shared"] == 4
    assert [(f["severity"], f["rule"]) for f in r["findings"]] == [("warn", "early-divergence")] and "12, 13, 14, 15" in r["findings"][0]["what"]


def test_the_samples_of_fault_17_mixed_with_correct_answers():
    folder = FAULTS / "17_dropped_result"
    ref = B.load_reference(folder / "distance_ref.json")
    good, bad = (B.load_responses(folder / f"distance_{x}.npz")[1] for x in ("good", "bad"))
    assert B.accuracy(({}, good), ref, 0.0145, 2, 100)["ok"]
    for k in good:
        r = B.accuracy(({}, {**good, k: bad[k]}), ref, 0.0145, 2, 100)
        assert not r["ok"] and ("no-shared-token", k) in [(f["rule"], f["where"]) for f in r["findings"]]


def test_a_request_without_an_answer_is_an_error_unless_a_subset_was_asked_for(tmp_path, capsys):
    ids, l = list(range(40)), lp(40)
    ref = fp32_file(tmp_path, {k: (ids, l) for k in "abc"})
    r = result(tmp_path, "r.json", {k: (ids, l) for k in "abz"})
    words = ["accuracy", str(r), str(ref), "--max-mean", "0.01", "--max-single", "1", "--min-tokens", "10"]
    assert B.main(words) == 1
    rep = json.loads(capsys.readouterr().out)
    assert [(f["severity"], f["rule"]) for f in rep["findings"]] == [("error", "missing-requests"), ("warn", "not-in-reference")]
    assert B.main([*words, "--subset"]) == 0


# ---------------------------------------------------------------- operators
OPS = sorted(B.GENERATORS)


@pytest.mark.parametrize("op", OPS)
@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_generated_cases(op, tmp_path):
    """The inputs are the same every time, the reference answers every case except those marked undefined, a stored case comes
    back unchanged, and one flipped bit in one output is found."""
    cases, again = B.make_cases(op), B.make_cases(op)
    assert any(not c["undefined"] for c in cases)
    for c, d in zip(cases, again):
        assert not any(B.compare_arrays(np.asarray(v), np.asarray(d["inputs"][k])) for k, v in c["inputs"].items() if not isinstance(v, str))
        if c["undefined"]:
            with pytest.raises(ValueError):
                B.run_reference(c)
            r = B.check_ops([c])
            assert not r["ok"] and r["findings"][-1]["rule"] == "op-undefined"  # nothing was compared, so this is no pass
            continue
        out = B.run_reference(c)
        assert not any(np.isnan(B._values(v)).any() for v in out.values() if B._values(v).dtype.kind == "f")
        B.save_case(tmp_path / "c.npz", c, out)
        assert B.check_ops([tmp_path / "c.npz"])["ok"] and B.compare_op_files(tmp_path / "c.npz", tmp_path / "c.npz")["ok"]
        for name, v in out.items():
            p = B.pattern(v).reshape(-1).copy()
            p[-1] ^= 1
            B.save_case(tmp_path / "d.npz", c, {**out, name: p.view(v.dtype).reshape(v.shape)})
            r = B.check_ops([tmp_path / "d.npz"])
            assert not r["ok"] and len(r["findings"]) == 1 and f"{name}: 1 of {v.size}" in r["findings"][0]["what"]


def test_every_xv_operator_has_inputs():
    missing = [e["op"] for e in plan.operators("xv") if e["ref"] and e["op"] not in B.GENERATORS]
    assert not missing, f"no generator in check/bits.py for {missing}"


def test_missing_output_or_reference_is_an_error(tmp_path):
    c = next(c for c in B.make_cases("silu_mul"))
    B.save_case(tmp_path / "in.npz", c)
    assert not B.check_ops([tmp_path / "in.npz"])["ok"]
    out = B.run_reference(c)
    assert not B.check_ops([{**c, "outputs": {"something else": next(iter(out.values()))}}])["ok"]
    assert not B.check_ops([{**c, "op": "no_such_operator", "outputs": out}])["ok"]
    r = B.check_ops([{**c, "op": "rmsnorm", "tier": "family", "outputs": out}])      # family: no CPU reference
    assert not r["ok"] and "names no reference" in r["findings"][-1]["what"]
    assert not B.check_ops([])["ok"]
    B.save_case(tmp_path / "a.npz", c, out)
    assert B.compare_op_files(tmp_path / "a.npz", tmp_path / "a.npz")["ok"]
    B.save_case(tmp_path / "b.npz", {**c, "inputs": {**c["inputs"], "up": c["inputs"]["up"] ^ 1}}, out)
    assert not B.compare_op_files(tmp_path / "a.npz", tmp_path / "b.npz")["ok"]
    B.save_case(tmp_path / "none.npz", c, {k: v[:0] for k, v in out.items()})
    r = B.compare_op_files(tmp_path / "none.npz", tmp_path / "none.npz")
    assert not r["ok"] and r["covered"] == 0                                      # two empty outputs are not a comparison


def test_an_input_that_is_a_word_is_compared_too(tmp_path):
    c = next(c for c in B.make_cases("gelu_mul"))
    out = B.run_reference(c)
    B.save_case(tmp_path / "a.npz", c, out)
    B.save_case(tmp_path / "b.npz", {**c, "inputs": {**c["inputs"], "approximate": "other"}}, out)
    r = B.compare_op_files(tmp_path / "a.npz", tmp_path / "b.npz")
    assert [(f["rule"], f["where"]) for f in r["findings"]] == [("op-inputs", "approximate")]


# Kernels that look right and are not: the generated inputs must tell them from the reference.
def _dense(c):
    return B.fp32(c["inputs"]["x"]).astype(np.float64), B.fp32(c["inputs"]["w"]).astype(np.float64)


def linear_rounded_once(c):
    """exact product, one rounding to bf16 (the plan rounds to fp32 first)"""
    x, w = _dense(c)
    y = x @ w.T
    p = B.bf16(y.astype(F32))
    lo = np.where(np.abs(B.fp32(p)) > np.abs(y), p - 1, p).astype(U16)        # bf16 below |y|
    a, b = B.fp32(lo).astype(np.float64), B.fp32((lo + 1).astype(U16)).astype(np.float64)
    m = (a + b) / 2
    return np.where(np.abs(y) > np.abs(m), lo + 1, np.where(np.abs(y) < np.abs(m), lo, lo + (lo & 1))).astype(U16)


def linear_fp32_chain(c):
    x, w = B.fp32(c["inputs"]["x"]), B.fp32(c["inputs"]["w"])
    return B.bf16(np.stack([np.add.accumulate(x * r, axis=1)[:, -1] for r in w], 1))


def tree_as_chain(c):
    p = c["inputs"]["parts"]
    y = p[0]
    for q in p[1:]:
        y = y + q
    return B.bf16(y)


def silu_flushes_subnormals(c):
    want = next(iter(B.run_reference(c).values()))
    return np.where((want & 0x7F80) == 0, want & 0x8000, want).astype(U16)


def router_breaks_ties_backwards(c):
    g = B.fp32(c["inputs"]["logits"])
    w = B.run_reference(c)
    ids = np.stack([sorted(range(len(r)), key=lambda i: (-r[i], -i))[: c["inputs"]["k"]] for r in g]).astype(np.int32)
    return (list(w.values())[0], ids)


def log_softmax_fp32(c):
    x = c["inputs"]["logits"]
    m = x.max(1, keepdims=True)
    return x - (m + np.log(np.exp(x - m).sum(1, keepdims=True)))


def log_softmax_fused(c):
    """max + log2(sum) * ln 2 in one operation; everything else as in the plan"""
    from samepath_spec.ref import ops
    x = c["inputs"]["logits"].astype(F32)
    m = x.max(1, keepdims=True)
    total = (ops.exp(x - m) * F32(2.0 ** 40)).astype(np.int64).sum(1, keepdims=True)
    log2, ln2 = ops.log2(total.astype(F32) * F32(2.0 ** -40)), F32(math.log(2))
    assert B.compare_arrays(x - (m + log2 * ln2), B.run_reference(c)["lp"]) is None                    # in two operations it is the plan
    return x - fma(log2, ln2, m)


def rmsnorm_fp32_sum(c):
    x, w = B._values(c["inputs"]["x"]), c["inputs"].get("w")
    s = np.add.accumulate(x * x, axis=1)[:, -1:]
    want = next(iter(B.run_reference(c).values()))
    y = x * (F32(1) / np.sqrt(s * F32(1 / x.shape[1]) + F32(c["inputs"]["eps"]))) * (1 if w is None else B.fp32(w))
    return np.where(np.isfinite(s), B.bf16(y), want).astype(U16)


def rope_without_fma(c):
    x, t = B.fp32(c["inputs"]["x"]), c["inputs"]["table"][c["inputs"]["pos"]][:, None]
    h = x.shape[2] // 2
    a, b, cos, sin = x[..., :h], x[..., h:], t[..., :h], t[..., h:]
    return B.bf16(np.concatenate([a * cos - b * sin, b * cos + a * sin], 2))


def attention_other_tiles(c):
    """softmax statistics merged every 32 keys instead of every 64"""
    return next(iter(B.run_reference({**c, "inputs": {**c["inputs"], "tile": 32}}).values()))


def fma(a, b, c):
    """one rounding: the product of two fp32 numbers is exact in fp64"""
    return (np.asarray(a, F32).astype(np.float64) * np.asarray(b, F32) + np.asarray(c, F32)).astype(F32)


def moe_combine_fused(c):
    y, w = c["inputs"]["y"], c["inputs"]["w"]
    a = np.zeros_like(y[:, 0])
    for i in range(y.shape[1]):
        a = fma(w[:, i, None, None], y[:, i], a)
    a = B.fp32(B.bf16(a))
    return B.bf16(a) if c["inputs"].get("keep_cells") else B.bf16((a[:, 0] + a[:, 1]) + (a[:, 2] + a[:, 3]))


def shared_gate_fused(c):
    from samepath_spec.ref import ops
    x, w, routed, shared = (B.fp32(c["inputs"][k]) for k in ("x", "w_gate", "routed", "shared"))
    a = B.fp32(B.bf16(fma(ops.sigmoid(ops.xsum(x * w))[:, None, None], shared, routed)))
    return B.bf16((a[:, 0] + a[:, 1]) + (a[:, 2] + a[:, 3]))


def gate_rounded_twice(c):
    """sigmoid rounded to bf16 before the product"""
    from samepath_spec.ref import ops
    return B.bf16(B.fp32(B.bf16(ops.sigmoid(B.fp32(c["inputs"]["gate"])))) * B.fp32(c["inputs"]["x"]))


@pytest.mark.parametrize("op, kernel, kind", [("moe_combine", moe_combine_fused, None), ("moe_shared_gate_add", shared_gate_fused, None), ("sigmoid_gate_mul", gate_rounded_twice, None),
                                              ("rmsnorm", rmsnorm_fp32_sum, "normal"), ("rope", rope_without_fma, None), ("attention", attention_other_tiles, None),
                                              ("linear", linear_rounded_once, "ties"), ("linear", linear_fp32_chain, "wide"), ("all_reduce_tree", tree_as_chain, None),
                                              ("silu_mul", silu_flushes_subnormals, None), ("moe_router", router_breaks_ties_backwards, None), ("log_softmax", log_softmax_fp32, "normal"),
                                              ("log_softmax", log_softmax_fused, None)])
@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_wrong_kernels_are_caught(op, kernel, kind):
    cases = [c for c in B.make_cases(op) if not c["undefined"] and c["inputs"].get("cells", 1) == 1]
    found = []
    for c in cases:
        r = kernel(c)
        r = r if isinstance(r, tuple) else (r,)
        rep = B.check_ops([{**c, "outputs": dict(zip(B.run_reference(c), r))}])
        found += [f["what"] for f in rep["findings"] if f["rule"] == "op-bits"]
    assert found and (kind is None or any(kind in f for f in found)), found


def test_a_build_with_fused_operations_is_caught(tmp_path, monkeypatch):
    """The reference itself, compiled with permission to fuse a separate multiply and add: every operator that has such a place
    in core.cpp must show it. Random inputs do not show it, because the final rounding to bf16 hides it.
    The reference refuses such a library by its own self check; the check is off here, because a kernel under test has none."""
    import ctypes
    import platform
    import subprocess
    from samepath_spec.ref import build, ops
    if platform.machine() != "x86_64" or "fma" not in open("/proc/cpuinfo").read():
        pytest.skip("needs an x86 CPU with fused multiply-add")
    flags = [f for f in build.FLAGS if not f.startswith("-ffp-contract")]
    so = tmp_path / "fused.so"
    subprocess.run([os.environ.get("CXX", "g++"), *flags, "-ffp-contract=fast", "-mfma", "-mavx2", "-o", so, build.HERE / "core.cpp"], check=True)
    names = ("rmsnorm", "norm_residual_scale", "attention", "moe_combine", "fn_gelu_tanh")
    want = {n: [(c, B.run_reference(c)) for c in B.make_cases(n) if not c["undefined"]] for n in names}
    monkeypatch.setattr(build, "check", lambda lib: None)
    ops.use_library(ctypes.CDLL(str(so)))
    try:
        seen = {n: any(B.compare_arrays(w[k], v) for c, w in want[n] for k, v in B.run_reference(c).items()) for n in names}
    finally:
        ops.use_library(None)
    assert all(seen.values()), seen


# ---------------------------------------------------------------- command line and recorded kernels
def test_command_line(tmp_path, capsys):
    a = result(tmp_path, "a.json", {"p": ([1, 2], lp(2))})
    b = result(tmp_path, "b.json", {"p": ([1, 2], lp(2, 1))})
    assert B.main(["response", str(a), str(a)]) == 0
    assert B.main(["response", str(a), str(b)]) == 1
    assert B.main(["response", str(a), str(tmp_path / "none.json")]) == 1
    capsys.readouterr()
    assert B.main(["gen", str(tmp_path / "ops"), "--op", "softcap"]) == 0
    files = capsys.readouterr().out.split()
    assert files and B.main(["op", *files]) == 0
    rep = json.loads(capsys.readouterr().out)
    assert set(rep) == {"check", "ok", "covered", "findings", "stats"} and rep["check"] == "bits"
    assert A.main(["build", str(tmp_path / "x.npz"), f"{a}=p", "--model", "m", "--plan-version", "v"]) == 0
    assert A.main(["verify", str(tmp_path / "x.npz"), "--result", str(a)]) == 0
    assert A.main(["verify", str(tmp_path / "x.npz"), "--result", str(b)]) == 1


def test_archive_command_reports_unreadable_files(tmp_path, capsys):
    sample = DATA / "sample.qwen3_8b.npz"
    (tmp_path / "cut.npz").write_bytes(sample.read_bytes()[:900])
    (tmp_path / "text.json").write_text("not json")
    for argv, rule in (([str(sample), "--result", str(tmp_path / "none.json")], "unreadable"),
                       ([str(sample), "--result", str(tmp_path / "text.json")], "unreadable"),
                       ([str(sample), "--result", str(tmp_path / "cut.npz")], "unreadable"),
                       ([str(tmp_path / "cut.npz")], "archive-damaged"), ([str(tmp_path / "none.npz")], "archive-damaged")):
        assert A.main(["verify", *argv]) == 1
        assert rule in [f["rule"] for f in json.loads(capsys.readouterr().out)["findings"]]


def recorded_kernels(folder):
    """The recorded H100 kernel outputs as cases: (op, name, inputs, outputs in plan order)"""
    u = lambda a: a.view(U16)
    z = np.load(folder / "gpu_gemm_ref.npz")
    for n in ("qkv", "down", "o", "small"):
        yield "linear", n, {"x": u(z[n + "_x"]), "w": u(z[n + "_w"]), "cells": int(z[n + "_cells"]) or 1}, [u(z[n + "_y"])]
    z = np.load(folder / "gpu_ops_ref.npz")
    x, r, w = (u(z["rms_" + k]) for k in "xrw")
    yield "rmsnorm", "bf16 input", {"x": x, "w": w, "eps": 1e-6}, [u(z["rms_y0"])]
    yield "rmsnorm", "after a residual add", {"x": B.fp32(x) + B.fp32(r), "w": w, "eps": 1e-6}, [u(z["rms_y1"])]
    s, n = u(z["silu_x"]), z["silu_x"].shape[1] // 2
    yield "silu_mul", "", {"gate": s[:, :n], "up": s[:, n:]}, [u(z["silu_y"])]
    T = len(z["qk_pos"])
    h = lambda k: u(z[k]).reshape(T, -1, 128)
    yield "qk_norm_rope", "", {"q": h("qk_q"), "k": h("qk_k"), "wq": u(z["qk_wq"]), "wk": u(z["qk_wk"]), "pos": z["qk_pos"].astype(np.int32),
                               "table": z["cos_sin"], "eps": 1e-6}, [h("qk_qo"), h("qk_ko")]
    yield "log_softmax", "T = 1", {"logits": z["lsm_x"]}, [z["lsm_y"]]
    yield "temperature_div", "T = 0.6", {"logits": z["lsm_x"], "temperature": 0.6}, [z["lsmt_div"]]
    yield "log_softmax", "T = 0.6", {"logits": z["lsmt_div"]}, [z["lsmt_y"]]
    z = np.load(folder / "gpu_attn_ref.npz")
    for n in ("dec", "pre", "ext"):                                              # decode, prefill, prefill after a cached prefix
        i = j = 0
        for p, m, L in zip(z[n + "_prefix"], z[n + "_qlen"], z[n + "_L"]):
            yield "attention", f"{n}, {p} + {m} tokens", {"q": u(z[n + "_q"][i:i + m]), "k": u(z[n + "_k"][j:j + L]), "v": u(z[n + "_v"][j:j + L]),
                                                          "pos": np.arange(p, p + m, dtype=np.int32), "scale": 128 ** -0.5}, [u(z[n + "_o"][i:i + m])]
            i, j = i + m, j + L


@pytest.mark.skipif("SAMEPATH_GPU_OPS" not in os.environ, reason="SAMEPATH_GPU_OPS is not set")
def test_recorded_gpu_kernels():
    n = 0
    for op, name, inputs, outputs in recorded_kernels(Path(os.environ["SAMEPATH_GPU_OPS"])):
        c = {"op": op, "name": name, "inputs": inputs}
        r = B.check_ops([{**c, "outputs": dict(zip(B.run_reference(c), outputs))}])
        assert r["ok"], r["findings"]
        n += r["stats"]["elements"]
    assert n == 8_670_848
