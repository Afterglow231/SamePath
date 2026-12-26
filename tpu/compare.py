#!/usr/bin/env python3
"""Compare answers with reference answers: token ids and the fp32 bits of the log-probabilities.

  python compare.py answers.json ../verify/answers/qwen3-8b.xv.json

If answers.json holds fewer tokens per prompt than the reference, only these first tokens are compared. Two formats
are read: {"results": {id: {"output_ids": [..], "logprob": [..]}}}, and the format of ../verify, which holds one set
of answers per kind of request: {"answers": {kind: {id: {"tokens": [..], "logprobs": base64 of little-endian
fp32}}}}. The kind (greedy, sampled: temperature 0.6 and top-p 0.95, plain: temperature 0.6) follows from the
settings in answers.json. Two generated files can use any matching temperature and top-p.
Exit status 0 if everything is equal.
"""

import argparse
import base64
import json
import math
import struct
import sys

KINDS = {(0.0, 1.0): "greedy", (0.6, 0.95): "sampled", (0.6, 1.0): "plain"}


def bits(values):
    return list(struct.unpack(f"<{len(values)}I", struct.pack(f"<{len(values)}f", *values)))


def _unique(items):
    data = dict(items)
    if len(data) != len(items):
        raise ValueError("duplicate JSON key")
    return data


def _load(path):
    with open(path) as f:
        return json.load(f, object_pairs_hook=_unique)


def _sampling(doc):
    temperature, top_p = doc.get("temperature"), doc.get("top_p", 1.0)
    if (type(temperature) not in (int, float) or not math.isfinite(temperature) or temperature < 0
            or type(top_p) not in (int, float) or not 0 < top_p <= 1):
        raise ValueError("invalid sampling configuration")
    return temperature, top_p


def read(path, kind=None):
    return _decode(_load(path), kind)


def _decode(doc, kind):
    if "results" in doc:
        kind = KINDS.get(_sampling(doc))
        data = {p: (r["output_ids"], bits(r["logprob"])) for p, r in doc["results"].items()}
    else:
        if kind not in doc["answers"]:
            raise ValueError(f"choose an archive kind from {sorted(doc['answers'])} with --kind")
        data = {}
        for name, row in doc["answers"][kind].items():
            raw = base64.b64decode(row["logprobs"], validate=True)
            data[name] = row["tokens"], list(struct.unpack(f"<{len(raw) // 4}I", raw))
    if not data:
        raise ValueError("empty response set")
    for name, (tokens, packed) in data.items():
        if not tokens or len(tokens) != len(packed) or any(type(t) is not int or t < 0 for t in tokens):
            raise ValueError(f"{name}: invalid tokens or log-probability count")
        if any(x & 0x7f800000 == 0x7f800000 for x in packed):
            raise ValueError(f"{name}: non-finite log-probability")
    return data, kind


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("answers")
    p.add_argument("reference")
    p.add_argument("--kind", choices=sorted(KINDS.values()))
    a = p.parse_args()
    left, right = _load(a.answers), _load(a.reference)
    configs = [_sampling(doc) for doc in (left, right) if "results" in doc]
    if len(configs) == 2 and configs[0] != configs[1]:
        sys.exit("select matching sampling configurations")
    kind = KINDS.get(configs[0]) if configs else a.kind
    if (a.kind and a.kind != kind) or (len(configs) < 2 and not kind):
        sys.exit("select matching sampling configurations and a supported archive kind")
    mine, _ = _decode(left, kind)
    ref, _ = _decode(right, kind)
    ids = logprobs = tokens = 0
    for name, (t, b) in mine.items():
        if name not in ref:
            sys.exit(f"{name}: not in the reference")
        t0, b0 = (x[: len(t)] for x in ref[name])
        ids, logprobs, tokens = ids + (t == t0), logprobs + (b == b0), tokens + len(t)
        if t != t0 or b != b0:
            i = next((i for i in range(min(len(t), len(t0))) if (t[i], b[i]) != (t0[i], b0[i])), len(t0))
            show = lambda t, b: f"token {t[i]} bits {b[i]:08x}" if i < len(t) else "nothing"
            print(f"{name}: first difference at token {i}: {show(t, b)}, reference {show(t0, b0)}")
    n = len(mine)
    print(
        f"token ids equal: {ids} of {n} answers; log-probability bits equal: {logprobs} of {n} answers; {tokens} tokens"
    )
    sys.exit(0 if ids == logprobs == n else 1)


if __name__ == "__main__":
    main()
