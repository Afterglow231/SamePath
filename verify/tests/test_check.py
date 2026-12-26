"""Negative controls for the archive and HTTP response contracts."""
import asyncio
import base64
import copy
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import check as c


def response():
    return {"output_ids": [42], "meta_info": {"finish_reason": {"type": "length", "length": 1},
            "completion_tokens": 1, "output_token_logprobs": [[-0.25, 42, None]]}}


@pytest.mark.parametrize("case", ["http", "missing", "mismatch", "aborted", "length", "count", "multiple",
                                 "empty", "nan", "overflow", "positive", "float_id", "bool_id"])
def test_response_rejections(case):
    r = response()
    meta = r["meta_info"]
    if case == "missing":
        del r["output_ids"]
    if case == "mismatch":
        r["output_ids"] = [41]
    if case == "aborted":
        meta["finish_reason"]["type"] = "abort"
    if case == "length":
        meta["finish_reason"]["length"] = 0
    if case == "count":
        meta["completion_tokens"] = 2
    if case in ("multiple", "empty"):
        r = [r, r] if case == "multiple" else []
    if case in ("nan", "overflow", "positive"):
        meta["output_token_logprobs"][0][0] = {"nan": float("nan"), "overflow": -1e99, "positive": 1}[case]
    if case in ("float_id", "bool_id"):
        r["output_ids"] = [42.0 if case == "float_id" else True]
    with pytest.raises((ValueError, KeyError, OverflowError)):
        c.parse_response(500 if case == "http" else 200, r, 1, 100)


@pytest.mark.parametrize("case", ["mode", "name", "short", "bits", "model", "tier", "nan", "b64", "checksum"])
def test_archive_contract(case):
    prompts = [["p", [2]]]
    record = c.encode([42] * 512, c.pack([-1.] * 512))
    data = {k: {"p": copy.deepcopy(record)} for k in c.KINDS}
    row = data["plain"]["p"]
    if case == "mode":
        del data["plain"]
    if case == "name":
        data["plain"]["other"] = record
    if case == "short":
        row["tokens"].pop()
    if case == "bits":
        row["logprobs"] = ""
    if case == "nan":
        row["logprobs"] = base64.b64encode(b"\xff" * 2048).decode()
    if case == "b64":
        row["logprobs"] += "!"
    out = c.archive("m", "xv", prompts, data, {})
    if case in ("model", "tier"):
        out[case] = "different"
    if case == "checksum":
        row["tokens"][0] = 1
    with pytest.raises(ValueError):
        c.validate_archive(out, "m", "xv", prompts)


def test_empty_duplicates_and_recording(tmp_path, monkeypatch):
    with pytest.raises(ValueError):
        c.loads('{"x":1,"x":2}')
    for p in ([], [["a", []]], [["a", [0]], ["a", [1]]]):
        with pytest.raises(ValueError):
            c.prompts_of(p, "m")
    with pytest.raises(ValueError):
        asyncio.run(c.Checker("", [], {}, 1).fixed_loads(None))
    monkeypatch.setattr(c, "HERE", tmp_path)
    for name in ["../file", "/file", "", "a/b"]:
        with pytest.raises(ValueError):
            c.output_path(name)
    target = c.output_path("run")
    c.save(target, {"first": True})
    with pytest.raises(FileExistsError):
        c.save(target, {})
    assert json.loads(target.read_text()) == {"first": True}


def test_record_65_and_detect_one_bit():
    prompts = [[str(i), [i]] for i in range(65)]
    x = c.Checker("", prompts, None, 1)
    async def generate(*args):
        return [42] * 512, c.pack([-1.] * 512)
    x.generate = generate
    asyncio.run(x.fixed_loads(None))
    x.answers = x.recorded
    assert all(len(d) == 65 for d in x.answers.values())
    async def delta(*args):
        bits = bytearray(c.pack([-1.] * 512))
        bits[0] ^= 1
        return [42] * 512, bytes(bits)
    x.generate = delta
    asyncio.run(x.request(None, "plain", prompts[0], 512))
    assert len(x.wrong) == 1 and "log-probability" in x.wrong[0]


def test_bundled_answers():
    for path in (c.HERE / "answers").glob("*.json"):
        model, tier = path.stem.rsplit(".", 1)
        ps = c.loads((c.HERE / "prompts" / f"{model}.json").read_bytes())
        c.validate_archive(c.loads(path.read_bytes()), model, tier, ps)
