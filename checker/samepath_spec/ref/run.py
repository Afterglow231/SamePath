"""Replay stored answers on the CPU and compare them bit for bit.

    samepath-check replay --weights MODEL_DIR --answers samepath_spec/data/sample.qwen3_8b.npz
    samepath-check replay --weights MODEL_DIR --answers run.json --prompts prompts.json --count 2 --tokens 128

For every request the prompt and the stored answer go through the reference model in one pass. Two things are checked for every
generated token: the log-probability has the same 32 bits as the stored one, and the token is the one the plan picks from the
reference's logits (greedy, or seeded sampling with temperature, top-k and top-p). Exit code 0 only if every token passes both.

--answers is one of
  an archive of check/archive.py (.npz) that holds the prompts, the sampling settings and the seeds;
  {"results": {id: {"output_ids": [...], "logprob": [...]}}, "config": {"temperature": ..., "top_p": ...}}, which needs --prompts; the
    seed of a request is crc32 of its id, as the benchmark client sets it;
  a file of ../verify/answers of this release, which needs --prompts ../verify/prompts/MODEL.json. The ids are KIND/ID, for example
    greedy/gsm8k_0; the sampling settings of the three kinds are those of ../verify/check.py;
  outputs.json, or the folder that holds it: one entry per answer with "input_ids", "output_ids", "logprob" and "sampling_seed"; needs
    --temperature, and --top-p and --top-k if the run used them.
--prompts: [[id, token ids], ...], or the folder of a manifest (official-manifest.json) that names one token-id file per request."""
import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import NamedTuple

import numpy as np

from ..check import archive, bits
from . import models, ops

ROWS = 32            # rows of logits held at once
KINDS = {"greedy": (0.0, 1.0), "sampled": (0.6, 0.95), "plain": (0.6, 1.0)}      # temperature and top-p of the requests of ../verify/check.py
SAFE_GAP = 1e-9      # fp64 distance to the runner-up below which the fp64 log of another library could pick another token


class Answer(NamedTuple):
    prompt: list
    tokens: list
    logprobs: list
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = 0
    seed: int | None = None


def load_prompts(path):
    path = Path(path)
    if path.is_dir():
        tasks = json.loads((path / "official-manifest.json").read_text())["tasks"]
        first = {}
        for t in tasks:                      # several samples of a request share one prompt
            first.setdefault(t["prompt_id"], next(iter(t["inputs"].values()))["file"])
        return {k: json.loads((path / f).read_text()) for k, f in first.items()}
    return dict(json.loads(path.read_text()))


def load_answers(path, prompts=None, temperature=None, top_p=None, top_k=None):
    """{request id: Answer}. An argument that is not None replaces the setting in the file. A setting that is nowhere is an error."""
    path = os.path.join(path, "outputs.json") if os.path.isdir(path) else str(path)
    if path.endswith(".npz"):
        out = {}
        for r in archive.read(path)[1]:
            if r["prompt"] is None:
                raise ValueError(f"{path}: {r['id']}: the archive holds only the hash of the prompt")
            s = r["sampling"]
            out[r["id"]] = Answer(r["prompt"].tolist(), r["ids"].tolist(), r["bits"].view(np.float32).tolist(), s["temperature"], s.get("top_p", 1.0),
                                  s.get("top_k", 0), s.get("seed"))
        return out
    with open(path) as f:
        d = json.load(f)
    if "answers" in d:
        if prompts is None:
            raise ValueError(f"{path} does not hold the prompts: pass --prompts")
        prompts, out = load_prompts(prompts), {}
        for i, r in bits.stored_answers(d).items():
            kind, name = i.split("/", 1)
            t, p = KINDS[kind]
            out[i] = Answer(prompts[name], r["output_ids"], r["logprob"], t, p, 0, archive.client_seed(name))
        return out
    config = d.get("config", {}) if "results" in d else {}
    pick = lambda value, name, default=None: value if value is not None else config[name] if name in config else default
    t, p, k = pick(temperature, "temperature"), pick(top_p, "top_p", 1.0), pick(top_k, "top_k", 0)
    if t is None:
        raise ValueError(f"{path} does not say with which temperature it was made: pass --temperature")
    if "results" in d:
        if prompts is None:
            raise ValueError(f"{path} does not hold the prompts: pass --prompts")
        prompts = load_prompts(prompts)
        return {i: Answer(prompts[i], r["output_ids"], r["logprob"], t, p, k, archive.client_seed(i)) for i, r in d["results"].items()}
    if t and not all("sampling_seed" in r for r in d.values()):
        raise ValueError(f"{path}: a sampled answer without sampling_seed")
    return {i: Answer(r["input_ids"], r["output_ids"], r["logprob"], t, p, k, r.get("sampling_seed")) for i, r in d.items()}


def replay(model, prompt, tokens, logprobs, temperature=0.0, top_p=1.0, top_k=0, seed=None):
    """Compare one answer. Returns a dict: bad_logprob and bad_token are lists of (index, stored, reference)."""
    if not tokens or len(tokens) != len(logprobs):
        raise ValueError("the answer has no log-probability for some of its tokens")
    if temperature and seed is None:
        raise ValueError("a sampled answer cannot be replayed without its seed")
    want = bits.logprob_bits(logprobs)
    h = model.forward(list(prompt) + list(tokens[:-1]))[len(prompt) - 1:]
    r = {"tokens": len(tokens), "bad_logprob": [], "bad_token": [], "ties": 0, "min_gap": float("inf")}
    for i0 in range(0, len(tokens), ROWS):
        logits = model.logits(h[i0:i0 + ROWS])
        lp = ops.log_softmax(ops.temperature_div(logits, temperature) if temperature else logits)
        pick = ops.top_k_top_p_mask(lp, top_k=top_k, top_p=top_p) if temperature else logits
        for j, row in enumerate(pick):
            i = i0 + j
            got = lp[j, tokens[i]]
            if got.view(np.uint32) != want[i]:
                r["bad_logprob"].append((i, float(want[i].view(np.float32)), float(got)))
            if temperature:                  # the sampler's position is that of the token whose logits are used
                token, gap = ops.sample(row, seed, len(prompt) - 1 + i, return_gap=True)
                r["min_gap"] = min(r["min_gap"], gap)
            else:
                token = ops.sample(row)
                r["ties"] += int(np.count_nonzero(row == row[token]) > 1)
            if token != tokens[i]:
                r["bad_token"].append((i, int(tokens[i]), token))
    return r


def main(argv=None):
    ap = argparse.ArgumentParser(prog="samepath-check replay", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True, help="checkpoint folder: config.json and bf16 safetensors")
    ap.add_argument("--answers", required=True, help="stored answers, see above")
    ap.add_argument("--prompts", help="needed if the answers file does not hold them")
    ap.add_argument("--ids", help="comma-separated request ids; default: --count requests from --first on")
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--count", type=int, help="default: all")
    ap.add_argument("--tokens", type=int, default=128, help="generated tokens to check per request")
    ap.add_argument("--temperature", type=float, help="default: the value in the answers file")
    ap.add_argument("--top-p", type=float, help="default: the value in the answers file, else 1")
    ap.add_argument("--top-k", type=int, help="default: the value in the answers file, else 0 = off")
    ap.add_argument("--threads", type=int)
    a = ap.parse_args(argv)
    if a.threads:
        ops.set_threads(a.threads)
    try:
        answers = load_answers(a.answers, a.prompts, a.temperature, a.top_p, a.top_k)
    except (OSError, ValueError, KeyError) as err:
        ap.error(f"{type(err).__name__}: {err}")
    ids = a.ids.split(",") if a.ids else list(answers)[a.first:a.count and a.first + a.count]
    if unknown := [i for i in ids if i not in answers]:
        ap.error(f"no answer for {unknown}")
    model = models.load_model(a.weights)
    covered, equal, ties, gap, findings = 0, 0, 0, float("inf"), []
    for rid in ids:
        t0, x = time.time(), answers[rid]
        r = replay(model, x.prompt, x.tokens[:a.tokens], x.logprobs[:a.tokens], x.temperature, x.top_p, x.top_k, x.seed)
        covered, ties, gap = covered + r["tokens"], ties + r["ties"], min(gap, r["min_gap"])
        equal += not (r["bad_logprob"] or r["bad_token"])
        for rule, bad in (("replay-logprob", r["bad_logprob"]), ("replay-token", r["bad_token"])):
            if bad:
                i, stored, ours = bad[0]
                findings.append({"severity": "error", "rule": rule, "where": f"{rid} token {i}", "plan_op": None,
                                 "what": f"{len(bad)} of {r['tokens']} differ; first: stored {stored!r}, reference {ours!r}"})
        if r["min_gap"] < SAFE_GAP:
            findings.append({"severity": "warn", "rule": "replay-sample-gap", "where": rid, "plan_op": "sample",
                             "what": f"two tokens are {r['min_gap']:.1e} apart in fp64: the choice may depend on the log function"})
        detail = f"smallest sampling gap {r['min_gap']:.1e}" if x.temperature else f"{r['ties']} greedy ties"
        print(f"{rid}: prompt {len(x.prompt)}, {r['tokens']} tokens, {len(r['bad_logprob'])} log-probabilities and "
              f"{len(r['bad_token'])} tokens differ, {detail}, {time.time() - t0:.0f} s", file=sys.stderr, flush=True)
    if not covered:
        findings.append({"severity": "error", "rule": "nothing-compared", "where": a.answers, "what": "no token was replayed", "plan_op": None})
    ok = not any(f["severity"] == "error" for f in findings)
    stats = {"requests": len(ids), "requests_equal": equal, "greedy_ties": ties, "smallest_sampling_gap": None if gap == float("inf") else gap}
    print(json.dumps({"check": "replay", "ok": ok, "covered": covered, "findings": findings, "stats": stats}, indent=1))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
