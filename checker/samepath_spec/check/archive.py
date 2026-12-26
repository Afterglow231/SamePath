"""archive.py: a small reference archive of answers, to compare a run on other hardware with.

One npz file (compressed) with
  ids      uint32, the token ids of all requests one after another
  bits     uint32, the fp32 bit patterns of their logprobs
  prompt   uint32, the prompt token ids one after another (optional: without them only the hash is kept)
  meta     JSON text: format, model, plan_version, note, and per request {id, n, cut, sha256, prompt_n, prompt_sha256, sampling};
           archive_sha256 = sha256 of this JSON without that field.

The hash of a request covers its ids and bits only (little-endian uint32, ids first). Two sites can therefore compare a run by
exchanging hashes, without exchanging answers. `cut` marks a request of which only the first n tokens are kept.
The hashes detect a damaged or edited file. They do not say who made it, and a file whose hashes were computed again passes.

Known limit: result files often do not hold the prompt. `verify` then knows only from the request id that both sides answered the same
prompt. It says so (`prompts_checked` in the stats, warning `prompts-not-compared`).
"""
import argparse
import hashlib
import json
import sys
import zlib

import numpy as np

from . import bits as B

FORMAT = "samepath-archive-1"


def request_hash(ids, bits):
    return hashlib.sha256(np.asarray(ids, "<u4").tobytes() + np.asarray(bits, "<u4").tobytes()).hexdigest()


def _meta_hash(meta):
    m = {k: v for k, v in meta.items() if k != "archive_sha256"}
    return hashlib.sha256(json.dumps(m, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def load_prompts(path):
    """[[id, [token ids]], ...] or {id: [token ids]}"""
    d = B.load_json(path)
    pairs = d if isinstance(d, list) else list(d.items())
    if len({k for k, _ in pairs}) != len(pairs):
        raise ValueError(f"{path}: a request id stands twice")
    return {k: B.token_ids(v) for k, v in pairs}


def write(path, requests, model, plan_version, note=""):
    """requests: [{"id", "ids", "bits", "cut", "prompt" (ids or None), "prompt_sha256", "sampling"}]"""
    if len({r["id"] for r in requests}) != len(requests):
        raise ValueError("a request id appears twice")
    rows, ids, bits, prompt = [], [], [], []
    for r in requests:
        if r["bits"] is None or len(r["ids"]) != len(r["bits"]) or not len(r["ids"]):
            raise ValueError(f"{r['id']}: no logprob for every token, cannot be archived")
        B.finite_bits(np.asarray(r["bits"], "<u4"))
        p = r.get("prompt")
        rows.append({"id": r["id"], "n": len(r["ids"]), "cut": bool(r["cut"]), "sha256": request_hash(r["ids"], r["bits"]),
                     "prompt_n": len(p) if p is not None else 0, "prompt_sha256": B.prompt_hash(p) if p is not None else r.get("prompt_sha256"),
                     "sampling": r.get("sampling") or {}})
        ids.append(np.asarray(r["ids"], "<u4")); bits.append(np.asarray(r["bits"], "<u4"))
        if p is not None:
            prompt.append(np.asarray(p, "<u4"))
    meta = {"format": FORMAT, "model": model, "plan_version": plan_version, "note": note, "requests": rows}
    meta["archive_sha256"] = _meta_hash(meta)
    text = np.frombuffer(json.dumps(meta).encode(), np.uint8)
    np.savez_compressed(path, ids=np.concatenate(ids), bits=np.concatenate(bits),
                        prompt=np.concatenate(prompt) if prompt else np.zeros(0, "<u4"), meta=text)
    return meta


_FIELDS = {"id": str, "n": int, "cut": bool, "sha256": str, "prompt_n": int, "sampling": dict}


def read(path):
    """-> (meta, requests as for write()). Raises ValueError if a hash, a length, a type or an id does not fit."""
    with np.load(path, allow_pickle=False) as z:
        if not isinstance(z, np.lib.npyio.NpzFile) or sorted(z.files) != ["bits", "ids", "meta", "prompt"]:
            raise ValueError(f"{path}: not an archive")
        meta, ids, bits, prompt = json.loads(z["meta"].tobytes()), z["ids"], z["bits"], z["prompt"]
    if not isinstance(meta, dict) or meta.get("format") != FORMAT:
        raise ValueError(f"{path}: not in the format {FORMAT}")
    if _meta_hash(meta) != meta.get("archive_sha256"):
        raise ValueError(f"{path}: the description does not match archive_sha256")
    for name, x in (("ids", ids), ("bits", bits), ("prompt", prompt)):      # the hashes are over uint32: a cast could hide other numbers
        if x.dtype != np.uint32 or x.ndim != 1:
            raise ValueError(f"{path}: {name} is a {x.ndim}-dimensional array of {x.dtype}, not a list of uint32")
    rows, out, i, j = meta.get("requests"), [], 0, 0
    if not all(isinstance(meta.get(k), str) for k in ("model", "plan_version")) or not isinstance(rows, list) or not rows or not all(
            isinstance(r, dict) and all(type(r.get(k)) is t for k, t in _FIELDS.items()) and r["n"] > 0 and r["prompt_n"] >= 0 for r in rows):
        raise ValueError(f"{path}: the description is not complete")
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError(f"{path}: a request id stands twice")
    if sum(r["n"] for r in rows) != len(ids) or len(ids) != len(bits) or sum(r["prompt_n"] for r in rows) != len(prompt):
        raise ValueError(f"{path}: array lengths do not match the description")
    for r in rows:
        a, b, p = ids[i:i + r["n"]], bits[i:i + r["n"]], prompt[j:j + r["prompt_n"]] if r["prompt_n"] else None
        i += r["n"]; j += r["prompt_n"]
        if request_hash(a, b) != r["sha256"]:
            raise ValueError(f"{path}: {r['id']}: the answer does not match its sha256")
        if p is not None and B.prompt_hash(p) != r.get("prompt_sha256"):
            raise ValueError(f"{path}: {r['id']}: the prompt does not match its sha256")
        B.finite_bits(b)
        out.append({**r, "ids": a, "bits": b, "prompt": p})
    return meta, out


def load(path):
    """The archive as bits.load_responses returns a result file."""
    meta, reqs = read(path)
    return {}, {r["id"]: B.Response(r["ids"], r["bits"], r.get("prompt_sha256"), cut=r["cut"]) for r in reqs}


def take(result, ids=None, prompts=None, max_tokens=None, seed=None):
    """Requests of a result file in the form write() wants. seed: function(request id) -> sampling seed, for sampled runs."""
    cfg, R = B.load_responses(result)
    out = []
    for k in ids or R:
        r = R[k]
        n = min(len(r.ids), max_tokens or len(r.ids))
        if r.bits is None:
            raise ValueError(f"{result}: {k}: {r.why}")
        if prompts and r.prompt and B.prompt_hash(prompts[k]) != r.prompt:
            raise ValueError(f"{result}: {k}: answers another prompt than the one in the list of prompts")
        s = {x: cfg[x] for x in ("temperature", "top_p") if x in cfg}
        if s.get("temperature") and seed:
            s["seed"] = seed(k)
        out.append({"id": k, "ids": r.ids[:n], "bits": r.bits[:n], "cut": r.cut or n < len(r.ids), "prompt": prompts[k] if prompts else None,
                    "prompt_sha256": r.prompt, "sampling": s})
    return out


def client_seed(request_id):
    """The seed rule of the benchmark client that made the stored runs."""
    return zlib.crc32(request_id.encode()) & 0x7FFFFFFF


def _split(arg):
    """"RESULT" or "RESULT=id,id" -> (path, [ids] or None)"""
    path, _, ids = arg.partition("=")
    return path, ids.split(",") if ids else None


def verify(path, results=(), plan_version=None, model=None):
    """Checks the hashes of the archive, then plan version and model id if given, then result files against the archive.

    results: "RESULT" or "RESULT=id,id". An archive may mix greedy and sampled requests while a result file has one setting, so
    the ids say which requests a file answers. If any result is given, every archived request must be answered."""
    try:
        meta, reqs = read(path)
    except B.UNREADABLE as e:
        return B.report(1, [B.finding("archive-damaged", str(path), f"{type(e).__name__}: {e}")], {})
    out = [B.finding("archive-" + k, str(path), f"{k} is {meta[k]!r}, expected {want!r}")
           for k, want in (("plan_version", plan_version), ("model", model)) if want is not None and meta[k] != want]
    stats = {"model": meta["model"], "plan_version": meta["plan_version"], "requests": len(reqs), "tokens": sum(r["n"] for r in reqs)}
    if results:
        want, seen, equal, prompts = load(path)[1], set(), set(), set()
        for f, ids in map(_split, results):
            try:
                got = B.load_responses(f)[1]
            except B.UNREADABLE as e:
                out.append(B.finding("unreadable", f, f"{type(e).__name__}: {e}"))
                continue
            for k in ids or [k for k in want if k in got]:
                if k not in want or k not in got:
                    out.append(B.finding("missing-requests", k, "not in the archive" if k not in want else "not in the result"))
                    continue
                r = B.compare_responses(({}, {k: want[k]}), ({}, {k: got[k]}))
                out += [x for x in r["findings"] if x["severity"] == "error"]
                seen.add(k)
                equal |= {k} if r["ok"] else set()
                prompts |= {k} if r["stats"]["prompts_checked"] else set()
        out += [B.finding("missing-requests", k, "archived, but no result answers it") for k in want if k not in seen]
        if len(equal) < len(reqs) and not any(x["severity"] == "error" for x in out):
            out.append(B.finding("not-all-equal", str(path), f"only {len(equal)} of {len(reqs)} requests were found equal"))
        if len(prompts) < len(reqs):
            out.append(B.finding("prompts-not-compared", str(path), f"{len(reqs) - len(prompts)} of {len(reqs)} requests: the archive or the result does not hold the prompt; "
                                 "matched by ID only", "warn"))
        stats.update(bits_equal=len(equal), prompts_checked=len(prompts))
    return B.report(len(reqs), out, stats)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="samepath-check archive", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("build", help="result file(s) -> archive")
    p.add_argument("out")
    p.add_argument("result", nargs="+", help="RESULT or RESULT=id,id,...")
    p.add_argument("--model", required=True)
    p.add_argument("--plan-version", required=True)
    p.add_argument("--prompts", help="JSON with the prompt token ids, to store them too")
    p.add_argument("--max-tokens", type=int)
    p.add_argument("--client-seeds", action="store_true", help="sampled runs: store crc32(request id) as the seed")
    p.add_argument("--note", default="")
    p = sub.add_parser("verify", help="check an archive, and optionally a result against it")
    p.add_argument("archive")
    p.add_argument("--result", action="append", default=[], help="RESULT or RESULT=id,id,... (may be repeated)")
    p.add_argument("--plan-version")
    p.add_argument("--model")
    p = sub.add_parser("hashes", help="one line per request: sha256 and id")
    p.add_argument("result")
    a = ap.parse_args(argv)
    if a.cmd == "build":
        prompts, reqs = load_prompts(a.prompts) if a.prompts else None, []
        for r in a.result:
            path, ids = _split(r)
            reqs += take(path, ids, prompts, a.max_tokens, client_seed if a.client_seeds else None)
        m = write(a.out, reqs, a.model, a.plan_version, a.note)
        print(json.dumps({"archive": a.out, "requests": len(m["requests"]), "tokens": sum(r["n"] for r in m["requests"]), "archive_sha256": m["archive_sha256"]}))
        return 0
    if a.cmd == "hashes":
        for r in take(a.result):
            print(request_hash(r["ids"], r["bits"]), r["id"])
        return 0
    rep = verify(a.archive, a.result, a.plan_version, a.model)
    print(json.dumps(rep, indent=1))
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
