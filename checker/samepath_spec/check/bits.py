"""Compare bit patterns of operators, layer traces and complete responses.

Compare every bit, including signed zero. Responses require finite log-probabilities.
The accuracy command compares the common token prefix with an independent FP32
reference. The rounded rule detects file-wide 16-bit rounding given sufficient
informative values. Use --require-all for identical request sets and include
prompts on both sides for content validation."""
import argparse
import base64
import functools
import hashlib
import importlib
import json
import math
import os
import pickle
import struct
import sys
import zipfile
import zlib
from collections import Counter, OrderedDict

import numpy as np

MAX_FINDINGS = 8  # findings printed per comparison; the counts in `stats` always cover everything


# ---------------------------------------------------------------- report

def finding(rule, where, what, severity="error", plan_op=None):
    return {"severity": severity, "rule": rule, "where": where, "what": what, "plan_op": plan_op}


def report(covered, findings, stats, limit=MAX_FINDINGS):
    """The common result format of all checks. `ok` is decided before the list is shortened."""
    ok = covered > 0 and not any(f["severity"] == "error" for f in findings)
    if covered == 0:
        findings = [finding("nothing-compared", "", "no common item to compare")] + findings
    shown = findings[:limit]
    if len(findings) > limit:
        shown.append(finding("more", "", f"{len(findings) - limit} more findings not shown", "warn"))
    return {"check": "bits", "ok": ok, "covered": covered, "findings": shown, "stats": stats}


# ---------------------------------------------------------------- arrays

def _native(a):
    """The array in the byte order of this machine; only the bytes move, so every bit pattern stays"""
    a = np.asarray(a)
    return a if a.dtype.isnative else a.byteswap().view(a.dtype.newbyteorder("="))


def pattern(a):
    """The bit patterns of an array as unsigned integers. Values are never converted: a cast could hide a difference."""
    a = _native(a)
    if a.dtype.kind not in "fiub":
        raise TypeError(f"no bit pattern for dtype {a.dtype}")
    return np.ascontiguousarray(a).view(f"=u{a.dtype.itemsize}").reshape(a.shape)


def bf16(x):
    """fp32 -> bf16 patterns (uint16), nearest-even."""
    b = np.asarray(x, np.float32).view(np.uint32) if np.ndim(x) else np.float32(x).view(np.uint32)
    return ((b + np.uint32(0x7FFF) + ((b >> 16) & 1)) >> 16).astype(np.uint16)


def fp32(x):
    """bf16 patterns (uint16) -> fp32, exact."""
    return (np.asarray(x).astype(np.uint16).astype(np.uint32) << 16).view(np.float32)


def _values(a):
    a = np.asarray(a)
    return fp32(a) if a.dtype.itemsize == 2 and a.dtype.kind in "iu" else a


def _ordered(p):
    """Bit patterns -> integers in the order of the values, so that a difference counts representable numbers (ULP)."""
    bits = 8 * p.dtype.itemsize
    mag = (p & p.dtype.type((1 << (bits - 1)) - 1)).astype(np.int64)
    return np.where(p >> (bits - 1) == 1, -mag, mag)


def compare_arrays(a, b):
    """None if every bit is equal, else a dict that describes the difference."""
    a, b = _native(a), _native(b)
    if a.shape != b.shape:
        return {"kind": "shape", "text": f"shape {a.shape} against {b.shape}"}
    ka, kb = (("bf16" if x.dtype.itemsize == 2 and x.dtype.kind in "iu" else x.dtype.name) for x in (a, b))
    if ka != kb:
        return {"kind": "dtype", "text": f"dtype {ka} against {kb}"}
    pa, pb = pattern(a), pattern(b)
    diff = pa != pb
    n = int(diff.sum())
    if n == 0:
        return None
    first = tuple(int(i) for i in np.unravel_index(int(np.argmax(diff)), diff.shape))
    width = 2 * pa.dtype.itemsize
    d = {"kind": "bits", "n_diff": n, "n": int(diff.size), "first": first,
         "a_bits": f"0x{int(pa[first]):0{width}x}", "b_bits": f"0x{int(pb[first]):0{width}x}"}
    va, vb = _values(a)[diff], _values(b)[diff]
    if va.dtype.kind != "f":
        d["text"] = f"{n} of {diff.size} integers differ, first at {first}: {int(np.asarray(a)[first])} against {int(np.asarray(b)[first])}"
        return d
    fin = np.isfinite(va) & np.isfinite(vb)
    unit, qa, qb = ka, pa[diff], pb[diff]
    # a bf16 tensor widened to fp32 (that is how the trace recorder stores it): count ULP of bf16, not of fp32
    if ka == "float32" and not (pa & 0xFFFF).any() and not (pb & 0xFFFF).any():
        unit, qa, qb = "bf16", (qa >> 16).astype(np.uint16), (qb >> 16).astype(np.uint16)
    d["unit"] = unit
    d["max_ulp"] = int(np.abs(_ordered(qa[fin]) - _ordered(qb[fin])).max()) if fin.any() else None
    d["max_abs"] = float(np.abs(va[fin].astype(np.float64) - vb[fin].astype(np.float64)).max()) if fin.any() else None
    d["nonfinite"] = int((~fin).sum())
    d["zero_sign_only"] = bool(((va == 0) & (vb == 0)).all())
    d["a"], d["b"] = float(_values(a)[first]), float(_values(b)[first])
    d["text"] = (f"{n} of {diff.size} elements differ, first at {first}: {d['a']!r} ({d['a_bits']}) against {d['b']!r} ({d['b_bits']}); "
                 f"max {d['max_ulp']} ulp ({unit}), max abs {d['max_abs']}"
                 + (f"; {d['nonfinite']} with inf or nan" if d["nonfinite"] else "")
                 + ("; only the sign of zero differs" if d["zero_sign_only"] else ""))
    return d


# ---------------------------------------------------------------- traces (module level)

_STORAGE = {"FloatStorage": "<f4", "DoubleStorage": "<f8", "HalfStorage": "<f2", "BFloat16Storage": "<u2", "LongStorage": "<i8",
            "IntStorage": "<i4", "ShortStorage": "<i2", "CharStorage": "|i1", "ByteStorage": "|u1", "BoolStorage": "|b1"}


def _rebuild_tensor(storage, offset, size, stride, *_):
    a = np.lib.stride_tricks.as_strided(storage[offset:], tuple(size), tuple(s * storage.itemsize for s in stride))
    return a.copy()


class _TorchFile(pickle.Unpickler):
    """Reads a torch.save file of tensors without torch. Only the names below may appear, so a stored file cannot run code."""

    def __init__(self, z, root):
        super().__init__(z.open(root + "data.pkl"))
        self.z, self.root, self.cache = z, root, {}

    def find_class(self, module, name):
        if (module, name) == ("torch._utils", "_rebuild_tensor_v2"):
            return _rebuild_tensor
        if (module, name) == ("collections", "OrderedDict"):
            return OrderedDict
        if module == "torch" and name in _STORAGE:
            return _STORAGE[name]
        raise pickle.UnpicklingError(f"{module}.{name} is not allowed in a trace file")

    def persistent_load(self, pid):
        _, dtype, key, _, _ = pid
        if key not in self.cache:
            self.cache[key] = np.frombuffer(self.z.read(f"{self.root}data/{key}"), dtype)
        return self.cache[key]


def load_trace(path):
    """-> OrderedDict name -> array | ("sha", hex, shape) | plain value, in call order.

    Reads the files of the engine's recorder (batch_invariant_ops/xv_dump.py: {"order", "rec"}), its argument snapshots
    (a plain dict of tensors), and npz files, whose array order is the call order."""
    path = str(path)
    if path.endswith(".npz"):
        with np.load(path, allow_pickle=False) as z:
            return OrderedDict((k, z[k]) for k in z.files)
    with zipfile.ZipFile(path) as z:
        root = next(n for n in z.namelist() if n.endswith("data.pkl"))[: -len("data.pkl")]
        if root + "byteorder" in z.namelist() and z.read(root + "byteorder") != b"little":
            raise ValueError(f"{path}: not little-endian")
        d = _TorchFile(z, root).load()
    if not isinstance(d, dict):
        raise ValueError(f"{path}: not a dict of tensors")
    if "order" in d and "rec" in d:
        return OrderedDict((k, d["rec"][k]) for k in d["order"])
    return OrderedDict(d)


def same_value(x, y):
    """Plain values and arrays, nested or not: same types, and the same bits of every float"""
    if isinstance(x, np.ndarray) and isinstance(y, np.ndarray):
        return compare_arrays(x, y) is None
    if type(x) is not type(y):
        return False
    if isinstance(x, (list, tuple)):
        return len(x) == len(y) and all(map(same_value, x, y))
    if isinstance(x, dict):
        return list(x) == list(y) and all(same_value(x[k], y[k]) for k in x)
    return struct.pack("<d", x) == struct.pack("<d", y) if isinstance(x, float) else x == y


def _compare_records(x, y):
    """-> None (equal) or (rule, text)"""
    hx, hy = (isinstance(v, tuple) and len(v) == 3 and v[0] == "sha" for v in (x, y))
    if hx and hy:
        if tuple(x[2]) != tuple(y[2]):
            return "trace-shape", f"shape {tuple(x[2])} against {tuple(y[2])}"
        return None if x[1] == y[1] else ("trace-hash", f"sha256 of the {tuple(x[2])} output differs; the element is unknown because only the hash was recorded")
    if hx or hy:
        return "trace-undecided", "one side recorded the tensor, the other only its hash"
    if isinstance(x, np.ndarray) and isinstance(y, np.ndarray):
        d = compare_arrays(x, y)
        if d is None:
            return None
        return ("trace-" + d["kind"] if not d.get("zero_sign_only") else "trace-zero-sign"), d["text"]
    if isinstance(x, np.ndarray) or isinstance(y, np.ndarray):
        return "trace-undecided", f"{type(x).__name__} against {type(y).__name__}"
    return None if same_value(x, y) else ("trace-value", f"{x!r} against {y!r}")


def compare_traces(a, b, limit=MAX_FINDINGS):
    """Walks the records in call order. The first finding is the first module whose output differs; what follows it is
    usually only the same difference carried on."""
    a, b = (load_trace(t) if isinstance(t, (str, os.PathLike)) else t for t in (a, b))
    out, first_per_forward, rules = [], OrderedDict(), Counter()
    equal = hashed = nonfinite = empty = 0
    for name, x in a.items():
        if name not in b:
            r = ("trace-missing", "recorded only in A")
        else:
            r = _compare_records(x, b[name])
        if r is None:
            equal += 1
            empty += isinstance(x, np.ndarray) and not x.size
            hashed += isinstance(x, tuple)
            if isinstance(x, np.ndarray) and x.size and _values(x).dtype.kind == "f":
                nonfinite += not np.isfinite(_values(x)).all()
            continue
        rules[r[0]] += 1
        first_per_forward.setdefault(name.split("/")[0] if "/" in name else "", name)
        out.append(finding(r[0], name, r[1]))
    for name in b:
        if name not in a:
            rules["trace-missing"] += 1
            out.append(finding("trace-missing", name, "recorded only in B"))
    common = [n for n in a if n in b]
    if common != [n for n in b if n in a]:
        out.append(finding("trace-order", "", "the modules ran in another order", "warn"))
    stats = {"records": len(common), "equal": equal, "equal_by_hash": hashed, "different": sum(rules.values()), "rules": dict(rules),
             "first": out[0]["where"] if out else None, "first_per_forward": dict(first_per_forward),
             "equal_with_inf_or_nan": nonfinite, "empty": empty}
    return report(len(common) - empty, out, stats, limit)            # two empty tensors are equal, but nothing was compared


# ---------------------------------------------------------------- responses

BITS_EQUAL = "bits equal"
BITS_DIFFER = "tokens equal, bits differ"
TOKENS_DIFFER = "tokens differ"
UNDECIDED = "undecided"


class Response:
    """One answer: token ids, the logprob bits (uint32) of these tokens or None, and the hash of the prompt if known."""
    __slots__ = ("ids", "bits", "prompt", "cut", "why")

    def __init__(self, ids, bits=None, prompt=None, cut=False, why=""):
        self.ids, self.bits, self.prompt, self.cut, self.why = np.asarray(ids, np.int64), bits, prompt, cut, why


def finite_bits(bits):
    """The logprob bits of an answer, or ValueError if one of them is NaN or infinite"""
    if not np.isfinite(bits.view(np.float32)).all():
        raise ValueError("a logprob is NaN or infinite: a token that was chosen has a finite one, and JSON does not keep the bits of a NaN")
    return bits


def logprob_bits(values):
    """Logprobs from a JSON file -> their fp32 bits. JSON holds them as fp64, so each one must be exactly an fp32 number;
    if not, the file was rounded or never held fp32 values, and its bits mean nothing."""
    if any(v is None for v in values):
        raise ValueError("a logprob is missing (null)")
    if any(type(v) not in (float, int) for v in values):
        raise ValueError("a logprob is not a number")
    d = np.array(values, np.float64)
    with np.errstate(over="ignore"):
        f = d.astype(np.float32)
    if not np.array_equal(f.astype(np.float64), d, equal_nan=True):
        raise ValueError("a logprob is not an fp32 number: the file does not hold the original bits")
    return finite_bits(f.view(np.uint32))


def token_ids(ids):
    """A list of token ids from a JSON file, unchanged. 1.9, "1" and true would become ids by a cast."""
    if not isinstance(ids, list) or any(type(i) is not int or not 0 <= i < 2 ** 32 for i in ids):
        raise ValueError("not a list of token ids")
    return ids


def load_json(path):
    """A JSON file in which no key stands twice: Python's own reader would keep the last value and drop the others silently"""
    def unique(pairs):
        d = dict(pairs)
        if len(d) != len(pairs):
            raise ValueError(f"{path}: the key {Counter(k for k, _ in pairs).most_common(1)[0][0]!r} stands twice in one object")
        return d
    with open(path) as f:
        return json.load(f, object_pairs_hook=unique)


def prompt_hash(ids):
    return hashlib.sha256(np.asarray(ids, "<u4").tobytes()).hexdigest()


def _response(key, v):
    try:
        ids, prompt = token_ids(v["output_ids"]), v.get("input_ids") and token_ids(v["input_ids"])
    except (ValueError, KeyError, TypeError, AttributeError) as e:
        raise ValueError(f"request {key}: no answer that can be read ({type(e).__name__}: {e})") from None
    lp, why, bits = v.get("logprob"), "", None
    if not lp:
        why = "no logprobs stored"
    elif len(lp) != len(ids):
        why = f"{len(lp)} logprobs for {len(ids)} tokens"
    elif v.get("logprob_token") not in (None, ids):
        why = "the logprobs belong to other tokens (logprob_token)"
    else:
        try:
            bits = logprob_bits(lp)
        except ValueError as e:
            why = str(e)
    return Response(ids, bits, prompt_hash(prompt) if prompt else None, why=why)


def stored_answers(d):
    """{"kind/id": {"output_ids", "logprob"}} of a file of ../verify/answers, which holds the log-probabilities as base64 of little-endian fp32"""
    try:
        return {f"{kind}/{i}": {"output_ids": r["tokens"], "logprob": np.frombuffer(base64.b64decode(r["logprobs"], validate=True), "<f4").tolist()}
                for kind, answers in d["answers"].items() for i, r in answers.items()}
    except (AttributeError, KeyError, TypeError, ValueError) as e:
        raise ValueError(f"not a file of stored answers ({type(e).__name__}: {e})") from None


def load_responses(path):
    """-> (meta, {request id: Response}). Knows the four result formats and the archive of archive.py:
      {"answers": {kind: {id: {"tokens", "logprobs": base64}}}}                    answers of ../verify, request id "kind/id"
      {"config" | "summary": ..., "results": {id: {"output_ids", "logprob"}}}      benchmark client, TPU engine
      {"<task>@<phase>": {"task", "phase", "input_ids", "output_ids", "logprob"}}  older runs, outputs.json or its folder"""
    path = str(path)
    if os.path.isdir(path):
        path = os.path.join(path, "outputs.json")
    if path.endswith(".npz"):
        from . import archive
        return archive.load(path)
    d = load_json(path)
    if not isinstance(d, dict) or not isinstance(d.get("results", {}), dict):
        raise ValueError(f"{path}: not a result file")
    if "answers" in d:
        return {k: v for k, v in d.items() if k != "answers"}, {k: _response(k, v) for k, v in stored_answers(d).items()}
    if "results" in d:
        return d.get("config") or d.get("summary") or {}, {k: _response(k, v) for k, v in d["results"].items()}
    if not d or not all(isinstance(v, dict) and "output_ids" in v for v in d.values()):
        raise ValueError(f"{path}: not a result file (entries without output_ids)")
    out = {}
    for k, v in d.items():
        phase = v.get("phase", "main")
        out[v.get("task", k) if phase == "main" else k] = _response(k, v)
    if len(out) != len(d):
        raise ValueError(f"{path}: two entries for one request")
    return {}, out


def compare_response(a, b):
    """-> dict: class, first_token, first_bit (positions or None), shared (tokens before the first other token),
    n_bits (different logprobs among these), max_ulp, max_abs, why"""
    ia, ib, ba, bb = a.ids, b.ids, a.bits, b.bits
    # an archive may hold only the start of an answer: compare that part, but only if the other side is at least as long
    if a.cut and len(ib) > len(ia):
        ib, bb = ib[:len(ia)], bb if bb is None else bb[:len(ia)]
    if b.cut and len(ia) > len(ib):
        ia, ba = ia[:len(ib)], ba if ba is None else ba[:len(ib)]
    n = min(len(ia), len(ib))
    other = np.flatnonzero(ia[:n] != ib[:n])
    first_token = int(other[0]) if len(other) else (n if len(ia) != len(ib) else None)
    shared = n if first_token is None else first_token
    r = {"class": None, "first_token": first_token, "first_bit": None, "shared": shared, "n_bits": None, "max_ulp": None, "max_abs": None, "why": ""}
    if ba is not None and bb is not None:
        pa, pb = ba[:shared], bb[:shared]
        d = np.flatnonzero(pa != pb)
        r["n_bits"] = len(d)
        if len(d):
            c = compare_arrays(pa.view(np.float32), pb.view(np.float32))
            r.update(first_bit=int(d[0]), max_ulp=c["max_ulp"], max_abs=c["max_abs"])
    if a.prompt and b.prompt and a.prompt != b.prompt:
        r.update({"class": UNDECIDED, "why": "the prompts differ"})
    elif first_token is not None:
        r["class"] = TOKENS_DIFFER
    elif n == 0:
        r.update({"class": UNDECIDED, "why": "no tokens"})
    elif ba is None or bb is None:
        r.update({"class": UNDECIDED, "why": f"tokens equal, but {a.why or b.why}"})
    else:
        r["class"] = BITS_DIFFER if r["n_bits"] else BITS_EQUAL
    return r


def rounded_to(responses):
    """"bf16" or "fp16" if the answers hold only logprobs of that size and this cannot be chance, else None.

    A logprob is the difference of two logits. Below 128 they are multiples of 2^-17, so a logprob of size 2^e has e + 18 random
    bits; e + 10 of them do not fit in bf16 and e + 7 not in fp16. If more than 32 such bits are all zero, the file was rounded. The
    logprobs of almost certain tokens have none of these bits and count nothing. Among 101,121 stored answers, each taken alone,
    none was refused wrongly; the largest number of such zero bits was 5."""
    bits = np.concatenate([r.bits for r in responses if r.bits is not None] or [np.zeros(0, np.uint32)])
    e = (bits >> 23 & 0xFF).astype(np.int64) - 127
    for size, low, more in (("bf16", 0xFFFF, 10), ("fp16", 0x1FFF, 7)):
        if not (bits & low).any() and np.maximum(e + more, 0).sum() > 32:
            return size
    return None


def compare_responses(a, b, require_all=False, limit=MAX_FINDINGS):
    """Compares the requests both files hold. A request that only one file holds is a warning (a run with 8 requests is a
    subset of one with 64), or an error with require_all."""
    (_, A), (_, B) = (load_responses(x) if isinstance(x, (str, os.PathLike)) else x for x in (a, b))
    common = [k for k in A if k in B]
    res = {k: compare_response(A[k], B[k]) for k in common}
    cls = Counter(r["class"] for r in res.values())
    out = [finding("rounded", side, f"every logprob fits in {size}: the file does not hold the fp32 values, so equal bits would say little")
           for side, R in (("A", A), ("B", B)) for size in [rounded_to(R.values())] if size]
    for k, r in res.items():
        c = r["class"]
        if c == BITS_EQUAL:
            continue
        head = f"{c}: " + r["why"] if c == UNDECIDED else c
        if r["first_token"] is not None:
            head += f"; first other token at {r['first_token']}"
        if r["n_bits"]:
            head += f"; {r['n_bits']} of {r['shared']} logprobs {'before that ' if r['first_token'] is not None else ''}differ, first at {r['first_bit']}, max {r['max_ulp']} ulp, max abs {r['max_abs']:.3g}"
        out.append(finding({BITS_DIFFER: "logprob-bits", TOKENS_DIFFER: "tokens", UNDECIDED: "undecided"}[c], k, head))
    lone = {"only_a": len(A) - len(common), "only_b": len(B) - len(common)}
    if any(lone.values()):
        out.append(finding("missing-requests", "", f"{lone['only_a']} requests only in A, {lone['only_b']} only in B", "error" if require_all else "warn"))
    if not common:
        verdict = UNDECIDED
    else:
        verdict = next(c for c in (TOKENS_DIFFER, BITS_DIFFER, UNDECIDED, BITS_EQUAL) if cls[c])  # a found difference outranks a doubt
    prompts = sum(bool(A[k].prompt and B[k].prompt) for k in common)
    if prompts < len(common):
        out.append(finding("prompts-not-compared", "", f"{len(common) - prompts} of {len(common)} requests: a file does not hold the prompt; matched by ID only", "warn"))
    pos = lambda key: sorted(r[key] for r in res.values() if r[key] is not None)
    ft, fb = pos("first_token"), pos("first_bit")
    stats = {"class": verdict, "requests": len(common), **lone,
             "tokens_equal": sum(r["first_token"] is None for r in res.values()), "bits_equal": cls[BITS_EQUAL], "classes": dict(cls),
             "prompts_checked": prompts,
             "positions": sum(r["shared"] for r in res.values()), "positions_bits_differ": sum(r["n_bits"] or 0 for r in res.values()),
             "first_token": {"min": ft[0], "median": ft[len(ft) // 2]} if ft else None,
             "first_bit": {"min": fb[0], "median": fb[len(fb) // 2]} if fb else None,
             "max_ulp": max(pos("max_ulp"), default=0), "max_abs": max(pos("max_abs"), default=0.0)}
    return report(len(common), out, stats, limit)


# ---------------------------------------------------------------- distance to an fp32 reference

def load_reference(path):
    """-> {request id: (token ids, fp64 logprobs)} from an fp32 reference run {id: {"token", "logprob"}}, or from any result file
    or archive (then the distance is the distance to that engine, not to fp32)"""
    if str(path).endswith(".json"):
        d = load_json(path)
        if isinstance(d, dict) and d and all(isinstance(v, dict) and "token" in v and "logprob" in v for v in d.values()):
            return {k: (np.asarray(v["token"], np.int64), np.asarray(v["logprob"], np.float64)) for k, v in d.items()}
    ref = {k: (r.ids, r.bits.view(np.float32).astype(np.float64)) for k, r in load_responses(path)[1].items() if r.bits is not None}
    if not ref:
        raise ValueError(f"{path}: holds no logprobs")
    return ref


EARLY_TOKENS, EARLY_SHARE = 8, 0.25         # see accuracy()


def accuracy(result, reference, max_mean, max_single, min_tokens=1, limit=MAX_FINDINGS, subset=False):
    """Distance of the logprobs of a run to a reference run of the same model, normally an fp32 one.

    A result can be compared as long as it has the same tokens as the reference text (the shared prefix); after the first other
    token the two are different texts. `max_mean` bounds the mean |difference| over all shared tokens and, so that one broken
    prompt cannot hide in the mean, 4 * max_mean bounds it per request with at least 32 shared tokens. `max_single` bounds every
    token. There is no universal threshold: take the distance of an engine you trust on the same text as the measure.

    A broken answer leaves the reference text at once, and then there is no distance to measure. So these are errors too: a request
    without any shared token, more than a quarter of the requests with fewer than 8 (a warning names them if they are fewer), and a
    request of the reference that the result does not answer (`subset` makes this a warning). The limits come from 16 comparisons of correct engines with
    stock SGLang, 16 or 64 greedy requests each: no request without a shared token, at most 2 of 16 with fewer than 8."""
    meta, R = load_responses(result) if isinstance(result, (str, os.PathLike)) else result
    ref = load_reference(reference) if isinstance(reference, (str, os.PathLike)) else reference
    out, dist, per, apart, early = [], [], {}, 0, []
    t = meta.get("temperature")
    if t not in (None, 0, 1):
        out.append(finding("temperature", "", f"the logprobs of this run belong to temperature {t}, the reference to 1"))
    for k, (want, want_lp) in ref.items():
        if k not in R:
            continue
        r = R[k]
        if r.bits is None:
            out.append(finding("undecided", k, r.why))
            continue
        n = min(len(want), len(r.ids))
        other = np.flatnonzero(want[:n] != r.ids[:n])
        n = int(other[0]) if len(other) else n
        early += [k] if n < min(EARLY_TOKENS, len(want)) else []
        if n == 0:
            apart += 1
            out.append(finding("no-shared-token", k, f"the first token is {r.ids[0] if len(r.ids) else 'missing'}, the reference has {want[0] if len(want) else 'none'}: nothing to compare"))
            continue
        with np.errstate(invalid="ignore"):
            d = np.abs(r.bits[:n].view(np.float32).astype(np.float64) - want_lp[:n])
        d[~np.isfinite(d)] = np.inf  # a nan logprob is infinitely far away
        dist.append(d)
        per[k] = (float(d.mean()), n)
        if d.max() > max_single:
            i = int(d.argmax())
            out.append(finding("far-token", k, f"token {i}: |dlogprob| {d[i]:.4g} > {max_single}"))
        if n >= 32 and d.mean() > 4 * max_mean:
            out.append(finding("far-request", k, f"mean |dlogprob| {d.mean():.4g} over {n} tokens > {4 * max_mean:.4g}"))
    missing, extra = [k for k in ref if k not in R], [k for k in R if k not in ref]
    if missing:
        out.insert(0, finding("missing-requests", "", f"{len(missing)} of {len(ref)} requests of the reference have no answer, e.g. {missing[0]}", "warn" if subset else "error"))
    if extra:
        out.append(finding("not-in-reference", "", f"{len(extra)} answers excluded from the reference comparison, e.g. {extra[0]}", "warn"))
    if early:
        text = f"{len(early)} of {len(per) + apart} requests share fewer than {EARLY_TOKENS} tokens with the reference: {', '.join(early[:8])}{' ...' if len(early) > 8 else ''}"
        many = len(early) > EARLY_SHARE * (len(per) + apart)
        out.insert(0 if many else len(out), finding("early-divergence", "", text, "error" if many else "warn"))
    d = np.concatenate(dist) if dist else np.zeros(0)
    if len(d) < min_tokens:
        out.append(finding("too-few-tokens", "", f"{len(d)} shared tokens, {min_tokens} needed"))
    if len(d) and d.mean() > max_mean:
        out.insert(0, finding("far-from-reference", "", f"mean |dlogprob| {d.mean():.4g} > {max_mean}"))
    stats = {"requests": len(per), "of": len(ref), "missing": len(missing), "no_shared_token": apart, "fewer_than_8_shared": len(early),
             "not_in_reference": len(extra), "tokens": len(d), "mean_abs": float(d.mean()) if len(d) else None, "max_abs": float(d.max()) if len(d) else None,
             "p99_abs": float(np.quantile(d, 0.99)) if len(d) else None, "worst_request": max(per, key=lambda k: per[k][0]) if per else None,
             "worst_request_mean": max(m for m, _ in per.values()) if per else None, "full_length": sum(n == len(ref[k][0]) for k, (_, n) in per.items()),
             "max_mean": max_mean, "max_single": max_single}
    return report(len(d), out, stats, limit)


# ---------------------------------------------------------------- inputs for the operator level
#
# Random inputs almost never meet the places where two correct-looking kernels differ. Every generated matrix therefore has rows
# of fixed kinds (the kind of each row is stored with the case, so a finding can say "only the rows of kind `ties` differ").
# The plan defines results for finite inputs in a stated range. Inputs outside it (inf, nan, blocks too small to scale) are
# separate cases marked `undefined`: there the reference must refuse to answer, and nothing is compared. A finite input may
# overflow to inf, which is a defined result; no generated case gives nan, whose bits differ between chips.

def _spread(rng, n, lo, hi):
    """bf16 values with random sign and mantissa and exponents uniform in lo .. hi"""
    return (rng.integers(0, 2, n) << 15 | (rng.integers(lo, hi + 1, n) + 127) << 7 | rng.integers(0, 128, n)).astype(np.uint16)


def _row(rng, kind, n, lo, hi, scale):
    if kind == "wide":
        return _spread(rng, n, lo, hi)
    if kind == "zero":
        return np.zeros(n, np.uint16)
    if kind == "negative zero":
        return np.full(n, 0x8000, np.uint16)
    if kind == "one large":  # everything else is absorbed or not, depending on the order of the additions
        v = _spread(rng, n, lo, lo + 2)
        v[rng.integers(n)] = bf16(2.0 ** hi)
        return v
    if kind == "cancel":  # neighbours cancel exactly
        v = _spread(rng, n, lo, hi)
        v[1::2] = v[: n - n % 2: 2] ^ 0x8000
        return v
    if kind == "max and min":  # one largest number only: two could give inf - inf, and the bits of that nan depend on the chip
        v = rng.choice(np.array([0x0080, 0x8080, 0x0001, 0x8001, 0x3F80, 0], np.uint16), n)
        v[rng.integers(n)] = rng.choice(np.array([0x7F7F, 0xFF7F], np.uint16))
        return v
    if kind in ("ties", "ties odd"):  # with the `tie` weights: sums exactly between two bf16 or two fp32 numbers
        v = np.zeros(n, np.uint16)
        v[:4] = bf16(np.array([1 if kind == "ties" else 1 + 2.0 ** -7, 2.0 ** -8, 2.0 ** -12, 2.0 ** -11], np.float32))
        return v
    v = bf16(rng.standard_normal(n) * scale)
    if kind == "subnormal":  # subnormals between ordinary values
        i = rng.random(n) < 0.5
        v[i] = (rng.integers(1, 128, int(i.sum())) | rng.integers(0, 2, int(i.sum())) << 15).astype(np.uint16)
    elif kind != "normal":
        raise ValueError(kind)
    return v


KINDS = ("normal", "wide", "subnormal", "zero", "negative zero", "one large", "cancel", "ties", "ties odd", "max and min")


def hard_rows(rng, rows, n, kinds=KINDS, lo=-14, hi=14, scale=3.0):
    """-> bf16 [rows, n], kind of every row"""
    names = [kinds[i % len(kinds)] for i in range(rows)]
    return np.stack([_row(rng, k, n, lo, hi, scale) for k in names]), names


def hard_weights(rng, rows, n, tiny=True):
    """Weight rows: ordinary, wide, with subnormals, zero, near zero (blocks around the 2^-64 limit below which the engine
    treats a block as zero; a 35B checkpoint really has such rows) and rows that make ties with the `ties` inputs"""
    w, _ = hard_rows(rng, rows, n, ("normal", "wide", "subnormal", "zero", "normal"), -20, 6, 0.02)
    tie = np.array([[1.5, 0, 0, 0], [1, 1, 0, 0], [1, 1, 2.0 ** -12, 0], [1, 1, -(2.0 ** -12), 0], [1, -1, 0, 2.0 ** -12]], np.float32)
    w[1:6] = 0
    w[1:6, :4] = bf16(tie)
    if tiny:
        w[6] = _spread(rng, n, -90, -65)
        w[7] = _spread(rng, n, -63, -62)
        w[8, : n // 2] = _spread(rng, n // 2, -100, -66)  # near zero in some blocks only
    return w


def all_bf16():
    """Every finite bf16 number once"""
    p = np.arange(65536, dtype=np.uint16)
    return p[(p & 0x7F80) != 0x7F80]


def _near_tie(t):
    """bf16 factors u in [1, 2) for which t * u lies as close as possible to the middle between two bf16 numbers. An error of
    one fp32 ulp in t then changes the rounded product in about one of 100 places; with a random factor, in one of 65,000."""
    c = 1 + np.arange(128) / 128
    m = np.frexp(np.abs(np.asarray(t, np.float64))[..., None] * c)[0] * 256
    return bf16(c[np.abs(m - np.floor(m) - 0.5).argmin(-1)].astype(np.float32))


def _cancelling(x, y):
    """bf16 pairs a, b with a * x + b * y as close to 0 as possible: the result then consists of the rounding errors of the
    products, and one fused operation more or less changes most of its bits"""
    x, y = np.broadcast_arrays(np.asarray(x, np.float64), np.asarray(y, np.float64))
    c = 1 + np.arange(128) / 128
    ok = (x != 0) & (y != 0)
    q = np.where(ok, -x / np.where(ok, y, 1), 1.0)[..., None] * c
    m = np.frexp(np.abs(q))[0] * 256
    best = (np.abs(m - np.round(m)) / m).argmin(-1)
    return bf16(c[best].astype(np.float32)), bf16(np.take_along_axis(q, best[..., None], -1)[..., 0].astype(np.float32))


def _norm64(x, w, eps=1e-6):
    """RMSNorm in fp64: close enough to aim an input at a tie or at a cancellation"""
    x = fp32(x).astype(np.float64)
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + eps) * fp32(w).astype(np.float64)


def _positions_table(rng, dim=128, theta=1e6, rows=700):
    a = np.arange(rows)[:, None] / theta ** (np.arange(0, dim, 2) / dim)
    pos = np.array([0, 1, 2, 63, 64, 511, 512, rows - 1, 17, 300], np.int32)
    return pos, np.concatenate([np.cos(a), np.sin(a)], 1).astype(np.float32)


def _unit(rng, shape):
    x = rng.standard_normal(shape)
    return bf16(x / np.sqrt((x * x).sum(-1, keepdims=True)))


def _gen_linear(rng):
    k = KINDS
    x, r = hard_rows(rng, 20, 320, k)
    x4, r4 = hard_rows(rng, 20, 640, k)
    yield "one cell, padded block", {"x": x, "w": hard_weights(rng, 40, 320)}, r
    yield "four cells", {"x": x4, "w": hard_weights(rng, 40, 640), "cells": 4}, r4
    yield "not flushed", {"x": x, "w": hard_weights(rng, 24, 320, tiny=False), "flush_tiny": False}, r
    w = hard_weights(rng, 8, 320, tiny=False)
    for bad in (0x7F80, 0xFF80, 0x7FC0):
        y = x[:1].copy()
        y[0, 5] = bad
        yield f"undefined: x holds 0x{bad:04x}", {"x": y, "w": w}, None
    yield "undefined: a block below 2^-106", {"x": _spread(rng, (1, 320), -120, -110), "w": w}, None


def _gen_lm_head(rng):
    x, r = hard_rows(rng, 10, 384)
    yield "rows", {"h": x, "w": hard_weights(rng, 300, 384)}, r


def _gen_embed(rng):
    t = rng.permutation(all_bf16()).reshape(256, 255)
    ids = np.concatenate([rng.permutation(256), [0, 0, 255]]).astype(np.int64)
    yield "every bf16 number", {"table": t, "ids": ids}, None
    yield "every bf16 number, scaled", {"table": t, "ids": ids, "scale": 2816 ** 0.5}, None
    yield "undefined: id outside the table", {"table": t, "ids": np.array([256])}, None


def _gen_rmsnorm(rng):
    k = [x for x in KINDS if x != "max and min"]
    x, r = hard_rows(rng, 18, 1000, k, -40, 40)
    w = hard_rows(rng, 1, 1000, ("normal",), scale=1.0)[0][0]
    yield "with scale", {"x": x, "w": w, "eps": 1e-6}, r
    yield "no scale", {"x": x, "eps": 1e-6}, r
    yield "fp32 input", {"x": fp32(x) + fp32(np.roll(x, 1, 0)), "w": w, "eps": 1e-5}, None
    # mean + eps is where a compiler can fuse. It matters for small rows only, there in about one row of five, and then in few
    # elements: pick 8 rows where it changes the sum, and aim column c at a tie of row c mod 8. (1 / N must round: N is no power of 2.)
    n = 12288
    x = bf16(rng.standard_normal((100, n)) * 10.0 ** -np.linspace(0.5, 3.0, 100)[:, None])
    mean, inv, eps = (fp32(x).astype(np.float64) ** 2).sum(1).astype(np.float32), np.float32(1 / n), np.float32(1e-6)
    x = x[np.flatnonzero(mean * inv + eps != (mean.astype(np.float64) * inv + eps).astype(np.float32))[:8]]
    c = np.arange(n)
    yield "near ties", {"x": x, "w": _near_tie(_norm64(x, np.full(n, 0x3F80))[c % len(x), c]), "eps": 1e-6}, ["normal"] * len(x)


def _pairs(rng):
    """Two operands: every finite bf16 number against a shuffled copy, then pairs whose sum or product is a tie"""
    a = all_bf16()
    b = rng.permutation(a)
    e = rng.integers(-20, 20, 256)
    ta, tb = bf16(2.0 ** e), bf16(2.0 ** (e - 8) * rng.choice([1.0, -1.0, 3.0], 256))
    return np.concatenate([a, ta]).reshape(256, -1), np.concatenate([b, tb]).reshape(256, -1)


def _gen_residual_add(rng):
    a, b = _pairs(rng)
    yield "every bf16 number", {"x": a, "r": b}, None


def _gen_norm_residual_scale(rng):
    k = [x for x in KINDS if x != "max and min"]
    (x1, r), (x2, _), (res, _) = hard_rows(rng, 18, 1000, k, -30, 30), hard_rows(rng, 18, 1000, k[::-1], -30, 30), hard_rows(rng, 18, 1000, k[3:] + k[:3])
    w = hard_rows(rng, 3, 1000, ("normal",), scale=1.0)[0]
    yield "three norms", {"x1": x1, "w1": w[0], "x2": x2, "w2": w[1], "w3": w[2], "r": res, "scale": bf16(np.array([0.7], np.float32)), "eps": 1e-6}, r
    x1, x2 = (hard_rows(rng, 8, 1000, ("normal",))[0] for _ in range(2))
    y = _norm64(x1, w[0]) + _norm64(x2, w[1])
    y = y / np.sqrt((y * y).mean(-1, keepdims=True) + 1e-6) * fp32(w[2])
    yield "the residual cancels", {"x1": x1, "w1": w[0], "x2": x2, "w2": w[1], "w3": w[2], "r": bf16(-y.astype(np.float32)), "scale": bf16(np.array([1.0], np.float32)), "eps": 1e-6}, None


def _gate_cases(rng, f, name="every gate"):
    """Every finite bf16 number as the gate, which covers the activation f completely: with an ordinary second factor, with 1,
    and with factors that put the product next to a tie"""
    g = all_bf16().reshape(255, 256)
    with np.errstate(over="ignore", invalid="ignore"):
        t = np.nan_to_num(f(fp32(g).astype(np.float64)), nan=0.0, posinf=1.0, neginf=1.0)
    yield name, g, bf16(rng.standard_normal(g.shape) * 3)
    yield name + ", factor 1", g, np.full(g.shape, 0x3F80, np.uint16)
    yield name + ", near ties", g, _near_tie(np.where(t == 0, 1.0, t))


def _sigmoid64(x):
    return 1 / (1 + np.exp(-x))


def _gen_silu_mul(rng):
    for name, g, u in _gate_cases(rng, lambda x: x * _sigmoid64(x)):
        yield name, {"gate": g, "up": u}, None


def _gen_gelu_mul(rng):
    for name, g, u in _gate_cases(rng, lambda x: 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x ** 3)))):
        yield name + ", tanh", {"gate": g, "up": u, "approximate": "tanh"}, None
    erf = np.vectorize(math.erf)
    for name, g, u in _gate_cases(rng, lambda x: 0.5 * x * (1 + erf(np.clip(x, -30, 30) / np.sqrt(2)))):
        yield name + ", erf", {"gate": g, "up": u, "approximate": "none"}, None


def _gen_sigmoid_gate_mul(rng):
    for name, g, u in _gate_cases(rng, _sigmoid64):
        yield name, {"x": u, "gate": g}, None


def _gen_softcap(rng):
    x = fp32(all_bf16())
    yield "logits up to 2^16", {"x": x[np.abs(x) < 2.0 ** 16][None], "cap": 30.0}, None


def _gen_rope(rng):
    pos, t = _positions_table(rng)
    x, r = hard_rows(rng, len(pos) * 3, 128, lo=-20, hi=20)
    yield "3 heads", {"x": x.reshape(len(pos), 3, 128), "pos": pos, "table": t}, None
    c, si = t[pos][:, :64], t[pos][:, 64:]
    y = np.stack([np.concatenate(_cancelling(c, -si), 1), np.concatenate(_cancelling(si, c), 1)], 1)
    yield "the two products cancel", {"x": y, "pos": pos, "table": t}, None
    yield "undefined: position outside the table", {"x": x.reshape(len(pos), 3, 128), "pos": pos + 1, "table": t}, None


def _gen_rope_table(rng):
    yield "1,000,000", {"n": 2048, "dim": 128, "theta": 1e6}, None


def _gen_qk_norm_rope(rng):
    pos, t = _positions_table(rng)
    k = [x for x in KINDS if x != "max and min"]
    q, _ = hard_rows(rng, len(pos) * 4, 128, k)
    kk, _ = hard_rows(rng, len(pos) * 2, 128, k[::-1])
    w = hard_rows(rng, 2, 128, ("normal",), scale=1.0)[0]
    yield "4 and 2 heads", {"q": q.reshape(len(pos), 4, 128), "k": kk.reshape(len(pos), 2, 128), "wq": w[0], "wk": w[1], "pos": pos, "table": t, "eps": 1e-6}, None


def _gen_attention(rng):
    L, HQ, HK, D = 530, 4, 2, 64
    pos = np.array([0, 1, 62, 63, 64, 65, 510, 511, 512, 529], np.int32)
    q = bf16(rng.standard_normal((len(pos), HQ, D)))
    k = bf16(rng.standard_normal((L, HK, D)) * 0.7)
    v = hard_rows(rng, L * HK, D, KINDS[:-1])[0].reshape(L, HK, D)
    yield "positions around the tile and segment ends", {"q": q, "k": k, "v": v, "pos": pos, "scale": D ** -0.5}, None
    q2, k2 = q.copy(), k.copy()
    q2[:, 0] = 0                       # all scores equal
    k2[7] = bf16(fp32(q[-1, ::2]) * 8)  # one key takes almost all the weight
    k2[100:140] = 0x8000
    yield "equal and dominating scores", {"q": q2, "k": k2, "v": v, "pos": pos, "scale": 1.0}, None
    # Two segments with opposite values: all scores are 0, so segment 1 has weight 512 and segment 2 has weight n in the row
    # with n keys of it. Column d is aimed at row d mod 18.
    n = np.arange(HK * D).reshape(HK, D) % 18 + 1
    a, b = _cancelling(1.0, n / 512)
    v3 = np.where(np.arange(L)[:, None, None] < 512, a, b)
    late = np.arange(512, 530, dtype=np.int32)
    yield "the two segments cancel", {"q": np.zeros((18, HQ, D), np.uint16), "k": k, "v": v3, "pos": late, "scale": 1.0}, None
    yield "window of 100", {"q": q, "k": k, "v": v, "pos": pos, "scale": 1.0, "window": 100}, None


def _router_logits(rng, E):
    x, _ = hard_rows(rng, 12, E, ("normal", "zero", "negative zero", "wide", "one large", "cancel"), -8, 4)
    x[6:9] = bf16(np.round(rng.standard_normal((3, E)) * 2) / 2)  # many equal logits
    x[9] = rng.choice(np.array([0, 0x8000], np.uint16), E)         # +0 and -0 mixed
    return x


def _gen_moe_router(rng):
    yield "ordered by probability", {"logits": _router_logits(rng, 256), "k": 8}, None
    x = _router_logits(rng, 64)
    x[0, 3] = 0x7FC0
    yield "undefined: a logit is nan", {"logits": x, "k": 8}, None


def _gen_moe_router_gemma4(rng):
    yield "ordered by logit, expert scale", {"logits": _router_logits(rng, 128), "k": 8, "per_expert_scale": bf16(1 + rng.standard_normal(128) * 0.1)}, None


def _gen_moe_experts(rng):
    x, r = hard_rows(rng, 9, 256, KINDS[:-1])
    ids = np.stack([rng.permutation(5)[:3] for _ in range(9)]).astype(np.int32)
    w = {"gate_up": np.stack([hard_weights(rng, 256, 256, tiny=False) for _ in range(5)]), "down": np.stack([hard_weights(rng, 256, 128, tiny=False) for _ in range(5)])}
    for act in ("silu_mul", "gelu_mul"):
        yield f"5 experts, {act}", {"x": x, "ids": ids, **w, "act": act, "cells": 1}, r


def _gen_moe_combine(rng):
    y = fp32(hard_rows(rng, 6 * 8 * 4, 128, KINDS[:-1])[0]).reshape(6, 8, 4, 128) * np.float32(1.1)
    w = np.sort(rng.random((6, 8)).astype(np.float32))[:, ::-1]
    w = np.ascontiguousarray(w / w.sum(1, keepdims=True, dtype=np.float32))
    yield "8 experts, 4 cells", {"y": y, "w": w}, None
    z = y.copy()                                           # the last expert takes back what the others added
    z[:, 7] = -np.add.accumulate(w[:, :, None, None] * z, axis=1)[:, 6] / w[:, 7, None, None]
    yield "the experts cancel", {"y": z, "w": w}, None
    yield "cells kept", {"y": y, "w": w, "keep_cells": True}, None


def _logits(rng, V=3000, rows=48):
    # a row has one sum, so a wrong sum shows in few rows: use many
    x = np.stack([fp32(bf16(rng.standard_normal(V) * (1 + i % 8))) for i in range(rows)])
    x[1] = 2.5                                             # all equal
    x[2, [5, 9]] = 40.0                                    # two equal maxima
    x[3, 7] = 1e4                                          # probability 1
    x[4] = fp32(_spread(rng, V, -20, 5))
    x[5] = 0.0; x[5, ::2] = -0.0
    x[6] *= np.float32(1.0000001)                          # full fp32 mantissas
    return x, ["normal", "all equal", "two equal maxima", "one dominates", "wide", "signed zeros", "fp32 mantissa"] + ["normal"] * (rows - 7)


def _gen_log_softmax(rng):
    x, r = _logits(rng)
    yield "bf16 and fp32 logits", {"logits": x}, r
    yield "after a temperature of 0.6", {"logits": x / np.float32(0.6)}, r
    x = x.copy()
    x[0, 0] = np.inf
    yield "undefined: a logit is inf", {"logits": x}, None


def _gen_temperature_div(rng):
    x, r = _logits(rng)
    for t in (0.6, 0.7, 1.3):
        yield f"temperature {t}", {"logits": x, "temperature": t}, r


def _gen_top_k_top_p_mask(rng):
    x, r = _logits(rng, 1024, 12)
    lp = (x - np.log(np.exp((x - x.max(1, keepdims=True)).astype(np.float64)).sum(1, keepdims=True)) - x.max(1, keepdims=True)).astype(np.float32)
    lp[1] = np.float32(-np.log(1024))                      # equal probabilities: the cut falls inside a group of ties
    yield "top-p 0.95", {"lp": lp, "top_p": 0.95}, r
    yield "top-p 0.5", {"lp": lp, "top_p": 0.5}, r
    yield "top-k 20 and top-p 0.9", {"lp": lp, "top_k": 20, "top_p": 0.9}, r


def _gen_sample(rng):
    x, _ = _logits(rng, 1024, 8)
    lp = (x - np.log(np.exp((x - x.max(1, keepdims=True)).astype(np.float64)).sum(1, keepdims=True)) - x.max(1, keepdims=True)).astype(np.float32)
    yield "greedy, two equal maxima", {"lp": lp[2]}, None
    yield "greedy, all equal", {"lp": lp[1]}, None
    cut = np.where(rng.random(1024) < 0.9, np.float32(-np.inf), lp[0])
    for i in range(6):
        yield f"seed {i}", {"lp": (lp[0], cut)[i % 2], "seed": int(rng.integers(2 ** 31)), "position": i * 37}, None


def _gen_moe_shared_gate_add(rng):
    x, r = hard_rows(rng, 9, 256, KINDS[:-1])
    k = ("normal", "wide", "cancel", "zero", "negative zero")
    routed, shared = (hard_rows(rng, 9 * 4, 256, k, -8, 8)[0].reshape(9, 4, 256) for _ in range(2))
    w = bf16(rng.standard_normal(256) * 0.02)
    yield "4 cells", {"routed": routed, "shared": shared, "x": x, "w_gate": w}, r
    x = bf16(rng.standard_normal((9, 256)))
    gate = _sigmoid64((fp32(x).astype(np.float64) * fp32(w)).sum(1))
    shared = bf16(rng.standard_normal((9, 4, 256)))
    routed = np.zeros_like(shared)                         # one cell, so that the other cells do not hide it
    routed[:, 0] = bf16(-(gate[:, None] * fp32(shared[:, 0])).astype(np.float32))
    shared[:, 1:] = 0
    yield "the shared expert cancels", {"routed": routed, "shared": shared, "x": x, "w_gate": w}, None


def _gen_all_reduce_tree(rng):
    p = fp32(hard_rows(rng, 4, 4096, ("wide",), -20, 20)[0]) * np.float32(1.0000001)
    p[:, :256] = fp32(_spread(rng, (4, 256), -3, 3))
    p[2, 256:512], p[3, 256:512] = -p[0, 256:512], -p[1, 256:512]   # cancels between the two halves of the tree
    p[:, 512:520] = -0.0
    p[:, 520:600] = fp32(rng.integers(0, 128, (4, 80)).astype(np.uint16))
    p[0, 600:700], p[1, 600:700], p[2:, 600:700] = 1.0, 2.0 ** -8, 2.0 ** -26   # a tie, or not, depending on the order
    for n in (1, 2, 4):
        yield f"{n} GPUs", {"parts": p[:n]}, None


def _gen_gdn_inproj(rng):
    x, r = hard_rows(rng, 10, 256)
    yield "1 key head, 2 value heads", {"x": x, "w_qkvz": hard_weights(rng, 768, 256), "w_ba": hard_weights(rng, 12, 256)[-4:], "key_heads": 1, "value_heads": 2}, r


def _gen_gdn_conv(rng):
    k = KINDS[:-1]
    x, r = hard_rows(rng, 18, 512, k)
    w = bf16(rng.standard_normal((512, 4)))
    yield "from the start", {"x": x, "w": w}, r
    yield "continued", {"x": x[3:], "w": w, "before": x[:3]}, r[3:]


def _gen_gdn_gate(rng):
    a = all_bf16().reshape(255, 256)
    yield "every bf16 number", {"a": a, "b": np.roll(a, 1, 0), "a_log": bf16(rng.standard_normal(256)), "dt_bias": bf16(rng.standard_normal(256) * 3)}, None


def _gen_gdn_l2norm(rng):
    k = [x for x in KINDS if x != "max and min"]
    x, r = hard_rows(rng, 27, 128, k, -40, 40)
    yield "heads", {"x": x}, r


def _gen_gdn_recurrence(rng):
    T, HK, HV = 130, 1, 2
    g = -np.abs(rng.standard_normal((T, HV)) * np.array([0.05, 2.0])).astype(np.float32)
    g[5], g[6], g[70] = 0.0, -0.0, -200.0                  # keep everything, keep everything, forget everything
    q, k = _unit(rng, (T, HK, 128)), _unit(rng, (T, HK, 128))
    k[9] = 0
    d = {"q": q, "k": k, "v": hard_rows(rng, T * HV, 128, KINDS[:-1], -6, 6)[0].reshape(T, HV, 128), "g": g,
         "beta": fp32(bf16(rng.random((T, HV))))}
    yield "130 tokens", d, None
    yield "with a state", {**d, "state": rng.standard_normal((HV, 128, 128)).astype(np.float32)}, None


def _gen_gdn_out(rng):
    x = hard_rows(rng, 18, 128, KINDS[:-1])[0].reshape(9, 2, 128)
    z = hard_rows(rng, 9, 256, KINDS[:-1])[0]
    yield "2 value heads", {"x": x, "z": z, "w": bf16(1 + rng.standard_normal(128) * 0.1), "eps": 1e-6}, None


GENERATORS = {k[len("_gen_"):]: f for k, f in list(globals().items()) if k.startswith("_gen_")}


# The fp32 functions inside the operators (plan entries of kind "function"). Their results are not rounded to bf16, so a
# fused or approximate instruction is visible at once. Each gets the range it is used in: exponent range, sign, largest |x|.
_FUNCTIONS = {"exp2": (-30, 7, 0, 160), "exp": (-30, 6, 0, 110), "safe_exp": (-30, 6, 0, 110), "rcp": (-60, 60, 0, None), "div": (-40, 40, 0, None),
              "rsqrt": (-60, 60, 1, None), "sqrt": (-60, 60, 1, None), "log2": (-100, 100, 1, None), "log": (-100, 100, 1, None), "sigmoid": (-30, 6, 0, 100),
              "silu": (-30, 6, 0, 100), "softplus": (-30, 6, 0, 100), "tanh": (-30, 4, 0, 20), "erf": (-30, 2, 0, 6), "gelu_tanh": (-30, 4, 0, 20), "gelu_erf": (-30, 4, 0, 20)}


def _fp32_spread(rng, n, lo, hi, positive):
    e = (rng.integers(lo, hi + 1, n) + 127).astype(np.uint32)
    return ((0 if positive else rng.integers(0, 2, n).astype(np.uint32) << 31) | e << 23 | rng.integers(0, 1 << 23, n).astype(np.uint32)).view(np.float32)


def _gen_function(name, rng, n=1 << 17):
    lo, hi, positive, limit = _FUNCTIONS[name]
    x = _fp32_spread(rng, n, lo, hi, positive)
    if limit:
        # the exponential splits x log2(e) at every k + 1/2: put points on both sides of these places, for x and for 2 x (tanh)
        k = (np.arange(-160, 161) + 0.5)[:, None] * np.array([1.0, math.log(2), math.log(2) / 2])
        k = k.astype(np.float32).view(np.uint32).reshape(-1, 1) + np.arange(-4, 5).astype(np.uint32)
        x = np.concatenate([x, np.array([0.0, -0.0, limit, -limit], np.float32), fp32(all_bf16()), k.view(np.float32).reshape(-1)])
        x = x[np.abs(x) <= limit]
    yield ("its range", {"a": x, "b": _fp32_spread(rng, n, lo, hi, 0)}, None) if name == "div" else ("its range", {"x": x}, None)


def _gen_sums(rng, single=False):
    k = [x for x in KINDS if x != "max and min"]
    x, r = hard_rows(rng, 63, 1000, k, -20, 20)
    x = fp32(x) * np.float32(1.0000001)
    if single:  # the reference of the prefix sum takes one vector
        for name, row in zip(k, x):
            yield name, {"x": row}, None
    else:
        yield "rows", {"x": x}, r


GENERATORS.update({"fn_" + f: functools.partial(_gen_function, f) for f in _FUNCTIONS})
GENERATORS.update({"fn_sum": _gen_sums, "fn_cumsum": functools.partial(_gen_sums, single=True)})


def make_cases(op, seed=0):
    """-> [case]. case = {"op", "name", "seed", "undefined", "rows", "inputs": {parameter: array or scalar}}"""
    rng = np.random.default_rng([seed, *op.encode()])
    return [{"op": op, "name": name, "seed": seed, "undefined": name.startswith("undefined"), "rows": rows, "inputs": inputs}
            for name, inputs, rows in GENERATORS[op](rng)]


# ---------------------------------------------------------------- operator level

def save_case(path, case, outputs=None):
    """in.<parameter> and out.<name> arrays; everything else, scalars too, is in `meta` (JSON)"""
    arrays = {k: v for k, v in case["inputs"].items() if isinstance(v, np.ndarray)}
    meta = {k: v for k, v in case.items() if k not in ("inputs", "outputs")}
    meta["scalars"] = {k: v for k, v in case["inputs"].items() if k not in arrays}
    np.savez_compressed(path, meta=np.frombuffer(json.dumps(meta).encode(), np.uint8), **{"in." + k: v for k, v in arrays.items()},
                        **{"out." + k: np.asarray(v) for k, v in (outputs or {}).items()})


def load_case(path):
    """-> case with "outputs": {name: array}, what a kernel produced ({} if the file holds only inputs)"""
    with np.load(path, allow_pickle=False) as z:
        case = json.loads(z["meta"].tobytes())
        case["inputs"] = {**{k[3:]: z[k] for k in z.files if k.startswith("in.")}, **case.pop("scalars")}
        case["outputs"] = {k[4:]: z[k] for k in z.files if k.startswith("out.")}
    return case


def reference(op, tier="xv"):
    """The reference function the plan names for this operator, and the names of its outputs"""
    from .. import plan
    e = plan.get(op, tier)
    if not e["ref"]:
        raise ValueError(f"{op} ({tier}): the plan names no reference: {e.get('ref_note', '')}")
    module, name = e["ref"].split(":")
    return getattr(importlib.import_module(module), name), [o["name"] for o in e["outputs"]]


def run_reference(case, tier=None):
    """-> {output name: array}. Raises ValueError where the plan defines no result, or names no reference (tier family)."""
    f, names = reference(case["op"], tier or case.get("tier", "xv"))
    kw = dict(case["inputs"])
    if isinstance(kw.get("act"), str):  # the expert operator takes the activation as a function
        kw["act"] = getattr(sys.modules[f.__module__], kw["act"])
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):  # an overflow to inf is a defined result
        r = f(**kw)
    r = r if isinstance(r, tuple) else (r,)
    names = names if len(names) == len(r) else [f"out{i}" for i in range(len(r))]
    return {n: np.asarray(v) for n, v in zip(names, r)}


def _kinds_that_differ(rows, a, b):
    if not rows or a.ndim == 0 or len(rows) != len(a):
        return ""
    bad = (pattern(a) != pattern(b)).reshape(len(a), -1).any(1)
    return "; rows by kind: " + ", ".join(f"{k} {n}" for k, n in Counter(k for k, d in zip(rows, bad) if d).items())


def compare_outputs(case, want, got):
    """-> findings; want and got are {name: array}"""
    where, out = f"{case['op']} / {case.get('name', '')}", []
    for n, w in want.items():
        if n not in got:
            out.append(finding("op-output-missing", where, f"output {n} was not recorded", plan_op=case["op"]))
            continue
        d = compare_arrays(w, got[n])
        if d:
            more = _kinds_that_differ(case.get("rows"), w, np.asarray(got[n])) if d["kind"] == "bits" else ""
            out.append(finding("op-" + d["kind"], where, f"{n}: {d['text']}{more}", plan_op=case["op"]))
    out += [finding("op-output-unknown", where, f"output {n} is not in the plan", plan_op=case["op"]) for n in got if n not in want]
    return out


def check_ops(cases, tier=None, limit=MAX_FINDINGS):
    """Every case (a dict from load_case, or a path): the CPU reference on the stored inputs against the stored outputs.
    The tier is the argument, else the one stored with the case, else xv."""
    out, ops, done, elements = [], set(), 0, 0
    for c in cases:
        c = c if isinstance(c, dict) else load_case(c)
        ops.add(c["op"])
        where = f"{c['op']} / {c.get('name', '')}"
        try:
            want = run_reference(c, tier)
        except (ValueError, KeyError, TypeError, ImportError, AttributeError) as e:
            undefined = c.get("undefined") and isinstance(e, ValueError)
            out.append(finding("op-undefined" if undefined else "op-no-reference", where, f"{type(e).__name__}: {e}", "warn" if undefined else "error", c["op"]))
            continue
        if not c.get("outputs"):
            out.append(finding("op-output-missing", where, "the file holds no kernel output", plan_op=c["op"]))
            continue
        out += compare_outputs(c, want, c["outputs"])
        n = sum(v.size for v in want.values())
        done += n > 0
        elements += n
    out.sort(key=lambda f: f["severity"])
    return report(done, out, {"cases": done, "elements": elements, "ops": sorted(ops)}, limit)


def compare_op_files(a, b, limit=MAX_FINDINGS):
    """Two kernels on the same inputs, for operators without a reference (tier family)"""
    a, b = load_case(a), load_case(b)
    out = [finding("op-inputs", k, "the two files hold other inputs") for k in {**a["inputs"], **b["inputs"]}
           if k not in a["inputs"] or k not in b["inputs"] or not same_value(a["inputs"][k], b["inputs"][k])
           ] if a["op"] == b["op"] else [finding("op-inputs", "", f"{a['op']} against {b['op']}")]
    if not a["outputs"] or not b["outputs"]:
        out.append(finding("op-output-missing", "", "a file holds no kernel output"))
    out += compare_outputs(a, a["outputs"], b["outputs"])
    elements = sum(v.size for v in a["outputs"].values())
    return report(int(elements > 0), out, {"ops": [a["op"]], "elements": elements}, limit)


# ---------------------------------------------------------------- command line

def generate(folder, ops=None, seed=0, with_reference=True):
    """Write the input files of the given operators (default: all). With the reference output they are complete examples; a
    kernel test replaces the out.* arrays by its own."""
    os.makedirs(folder, exist_ok=True)
    files = []
    for op in ops or sorted(GENERATORS):
        for i, c in enumerate(make_cases(op, seed)):
            if c["undefined"]:
                continue
            path = os.path.join(folder, f"{op}.{i}.npz")
            save_case(path, c, run_reference(c) if with_reference else None)
            files.append(path)
    return files


# what a missing, cut, damaged or foreign file raises; the command lines report it as an error
UNREADABLE = (OSError, ValueError, LookupError, EOFError, zipfile.BadZipFile, zlib.error, struct.error, pickle.UnpicklingError, StopIteration,
              TypeError, AttributeError, ArithmeticError, NotImplementedError, RuntimeError, MemoryError)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="samepath-check bits", description=__doc__.split("\n")[0])
    ap.add_argument("--limit", type=int, default=MAX_FINDINGS, help="findings to print")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("gen", help="write test inputs for operators")
    p.add_argument("folder")
    p.add_argument("--op", action="append")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--inputs-only", action="store_true")
    p = sub.add_parser("op", help="kernel outputs (npz) against the CPU reference")
    p.add_argument("case", nargs="+")
    p = sub.add_parser("op-pair", help="outputs of two kernels on the same inputs")
    p.add_argument("a"); p.add_argument("b")
    p = sub.add_parser("trace", help="two recordings of all module outputs (.pt or .npz)")
    p.add_argument("a"); p.add_argument("b")
    p = sub.add_parser("response", help="two result files or archives")
    p.add_argument("a"); p.add_argument("b")
    p.add_argument("--require-all", action="store_true", help="both sides must hold the same requests")
    p = sub.add_parser("accuracy", help="distance of the logprobs to an fp32 reference")
    p.add_argument("result"); p.add_argument("reference", help="fp32 run {id: {token, logprob}}, or a result file / archive")
    p.add_argument("--max-mean", type=float, required=True, help="largest allowed mean |difference| in nats")
    p.add_argument("--max-single", type=float, required=True, help="largest allowed |difference| of one token")
    p.add_argument("--min-tokens", type=int, default=1000)
    p.add_argument("--subset", action="store_true", help="the result may hold fewer requests than the reference")
    a = ap.parse_args(argv)
    if a.cmd == "gen":
        print("\n".join(generate(a.folder, a.op, a.seed, with_reference=not a.inputs_only)))
        return 0
    try:
        rep = {"op": lambda: check_ops(a.case, limit=a.limit), "op-pair": lambda: compare_op_files(a.a, a.b, a.limit),
               "trace": lambda: compare_traces(a.a, a.b, a.limit), "response": lambda: compare_responses(a.a, a.b, a.require_all, a.limit),
               "accuracy": lambda: accuracy(a.result, a.reference, a.max_mean, a.max_single, a.min_tokens, a.limit, a.subset)}[a.cmd]()
    except UNREADABLE as e:
        rep = report(1, [finding("unreadable", a.cmd, f"{type(e).__name__}: {e}")], {})
    print(json.dumps(rep, indent=1))
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
