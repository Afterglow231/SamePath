#!/usr/bin/env python3
"""Compare actual output IDs and FP32 log-probability bits with an archive.

The fixed workload sends 64, 16 and 8 requests per mode at concurrency 64, 8
and 1. Recording and custom datasets cover every prompt. Random mixes compare
prefixes against full references while background traffic varies the batch.
"""
import hashlib
import math
import os
import re
import tempfile
from datetime import datetime, timezone
import argparse
import asyncio
import base64
import collections
import json
import random
import struct
import sys
import time
import zlib
from pathlib import Path

import aiohttp

HERE = Path(__file__).resolve().parent
KINDS = {
    "greedy": {"temperature": 0.0},
    "sampled": {"temperature": 0.6, "top_p": 0.95},
    "plain": {"temperature": 0.6},
}
LOADS = ((64, 64), (16, 8), (8, 1))  # requests, requests in flight
NEW_TOKENS = 512


VOCAB = {"qwen3-8b": 151936, "qwen3.6-35b-a3b": 248320}


def unique(pairs):
    data = dict(pairs)
    if len(pairs) != len(data):
        raise ValueError("duplicate JSON key")
    return data


def loads(text):
    return json.loads(text, object_pairs_hook=unique, parse_constant=reject_constant)


def reject_constant(value):
    raise ValueError(f"non-finite JSON value {value}")


def digest(data):
    canonical = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode()).hexdigest()


def validate_ids(ids, vocab, length=None):
    if (not isinstance(ids, list) or not ids or (length is not None and len(ids) != length)
            or any(type(t) is not int or not 0 <= t < vocab for t in ids)):
        raise ValueError("invalid token IDs or sequence length")


def prompts_of(data, model):
    if not isinstance(data, list) or not data:
        raise ValueError("empty prompt set")
    seen = set()
    for name, ids in data:
        if not isinstance(name, str) or not name or name in seen:
            raise ValueError(f"invalid or duplicate prompt ID {name!r}")
        seen.add(name)
        validate_ids(ids, VOCAB.get(model, 2**31))
    return data


def check_bits(raw, n):
    if len(raw) != n * 4 or not all(math.isfinite(x) and x <= 0 for x, in struct.iter_unpack("<f", raw)):
        raise ValueError("expected one finite nonpositive FP32 log-probability per token")
    return raw


def pack(values: list) -> bytes:
    if any(type(v) not in (float, int) or not math.isfinite(v) or v > 0 for v in values):
        raise ValueError("invalid log-probability")
    return check_bits(struct.pack(f"<{len(values)}f", *values), len(values))


def archive(model, tier, prompts, answers, provenance):
    return dict(model=model, tier=tier, answers=answers, metadata=dict(
        schema=1, prompts_sha256=digest(prompts), answers_sha256=digest(answers),
        prompt_count=len(prompts), new_tokens=NEW_TOKENS, sampling=KINDS,
        seed_rule="crc32(utf8(prompt_id)) & 0x7fffffff", ignore_eos=True,
        logprobs="base64, little-endian FP32", provenance=provenance))


def validate_archive(data, model, tier, prompts):
    prompts_of(prompts, model)
    if not isinstance(data, dict) or data.get("model") != model or data.get("tier") != tier:
        raise ValueError("archive model or tier mismatch")
    answers = data["answers"]
    meta = data["metadata"]
    if meta != archive(model, tier, prompts, answers, meta["provenance"])["metadata"]:
        raise ValueError("archive identity, parameters or checksum mismatch")
    if set(answers) != set(KINDS):
        raise ValueError("incomplete sampling modes")
    for kind, entries in answers.items():
        if set(entries) != {name for name, _ in prompts}:
            raise ValueError(f"{kind}: prompt set mismatch")
        for item in entries.values():
            validate_ids(item["tokens"], VOCAB.get(model, 2**31), NEW_TOKENS)
            encoded = item["logprobs"]
            raw = base64.b64decode(encoded, validate=True)
            if base64.b64encode(raw).decode() != encoded:
                raise ValueError("noncanonical Base64")
            check_bits(raw, NEW_TOKENS)
    return answers


def parse_response(status, data, n, vocab):
    if status != 200 or n < 1:
        raise ValueError(f"generation failed (HTTP {status}, requested length {n})")
    if isinstance(data, list):
        if len(data) != 1:
            raise ValueError("expected exactly one response")
        data = data[0]
    meta = data["meta_info"]
    reason = meta["finish_reason"]
    if (not isinstance(reason, dict) or reason.get("type") != "length"
            or reason.get("length", n) != n or meta.get("completion_tokens", n) != n):
        raise ValueError("generation did not complete at the requested length")
    ids = data["output_ids"]
    validate_ids(ids, vocab, n)
    rows = meta["output_token_logprobs"]
    if not isinstance(rows, list) or len(rows) != n or any(
        not isinstance(row, list) or len(row) < 2 or type(row[1]) is not int or row[1] != token
        for row, token in zip(rows, ids)
    ):
        raise ValueError("output_ids and log-probability token IDs differ")
    return ids, pack([row[0] for row in rows])


def output_path(name):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]{0,100}", name):
        raise ValueError("use a single recording name without directory components")
    root = HERE / "recordings"
    if root.is_symlink():
        raise ValueError("recordings must be a local directory")
    path = root / (name + ".json")
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)
    return path


def save(path, data):
    path.parent.mkdir(exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as fp:
        try:
            json.dump(data, fp, separators=(",", ":"), allow_nan=False)
            fp.write("\n")
            fp.flush()
            os.fsync(fp.fileno())
            os.link(fp.name, path)  # publish atomically, never replace another recording
        finally:
            os.unlink(fp.name)


def encode(tokens: list, logprobs: bytes) -> dict:
    return {"tokens": tokens, "logprobs": base64.b64encode(logprobs).decode()}


class Checker:
    def __init__(self, url: str, prompts: list, answers: dict | None, seed: int, vocab=2**31):
        self.vocab = vocab
        self.url, self.prompts, self.answers = url.rstrip("/"), prompts, answers
        self.random, self.count, self.wrong, self.recorded = random.Random(seed), collections.Counter(), [], {k: {} for k in KINDS}

    async def generate(self, session, input_ids: list, params: dict, new_tokens: int) -> tuple[list, bytes]:
        params = {**params, "max_new_tokens": new_tokens, "ignore_eos": True}
        body = {"input_ids": input_ids, "sampling_params": params, "return_logprob": True}
        async with session.post(f"{self.url}/generate", json=body) as response:
            return parse_response(response.status, loads(await response.text()), new_tokens, self.vocab)

    async def request(self, session, kind: str, prompt: tuple, new_tokens: int) -> None:
        name, input_ids = prompt
        params = dict(KINDS[kind])
        if kind == "greedy" and self.random.random() < 0.5:
            params = {"temperature": 1.5, "top_k": 1}  # greedy in another form, with the same answer
        elif params["temperature"] > 0:
            params["sampling_seed"] = zlib.crc32(name.encode()) & 0x7FFFFFFF
        tokens, logprobs = await self.generate(session, input_ids, params, new_tokens)
        self.count["requests"] += 1
        self.count["tokens"] += len(tokens)
        if self.answers is None:
            self.recorded[kind][name] = encode(tokens, logprobs)
            return
        stored = self.answers[kind][name]
        want, want_bits = stored["tokens"][:new_tokens], base64.b64decode(stored["logprobs"], validate=True)[: 4 * new_tokens]
        if tokens == want and logprobs == want_bits:
            self.count["right"] += 1
            return
        steps = range(min(len(tokens), len(want)))
        at = next((i for i in steps if tokens[i] != want[i] or logprobs[4 * i : 4 * i + 4] != want_bits[4 * i : 4 * i + 4]), len(steps))
        what = "length" if at == len(steps) else "token" if tokens[at] != want[at] else "log-probability"
        self.wrong.append(f"{kind} {name}: {what} differs at step {at} of {len(want)}")

    async def disturb(self, session) -> None:
        params = {
            "temperature": self.random.choice([0.0, 0.3, 1.0, 1.5]),
            "top_p": self.random.choice([1.0, 0.99, 0.5]),
            "top_k": self.random.choice([-1, 1, 5, 200]),
            "sampling_seed": self.random.randrange(1 << 30),
        }
        await self.generate(session, self.random.choice(self.prompts)[1], params, self.random.choice([1, 5, 40, 150]))
        self.count["background requests"] += 1

    async def run_all(self, jobs: list, in_flight: int) -> None:
        slots = asyncio.Semaphore(in_flight)

        async def one(job):
            async with slots:
                await job()

        await asyncio.gather(*[one(job) for job in jobs])

    async def fixed_loads(self, session) -> None:
        if not self.prompts:
            raise ValueError("empty prompt set")
        for kind in KINDS:
            for limit, in_flight in LOADS if self.answers is not None else LOADS[:1]:
                requests = len(self.prompts) if limit == 64 else min(limit, len(self.prompts))
                before, wrong, start = self.count.copy(), len(self.wrong), time.perf_counter()
                await self.run_all([lambda p=p: self.request(session, kind, p, NEW_TOKENS) for p in self.prompts[:requests]], in_flight)
                rate = (self.count["tokens"] - before["tokens"]) / (time.perf_counter() - start)
                if self.count["requests"] - before["requests"] != requests:
                    raise ValueError("incomplete fixed workload")
                right = self.count["right"] - before["right"]
                state = "recorded" if self.answers is None else f"{right}/{requests} matched"
                print(f"{kind:8s} {in_flight:3d} in flight: {state}, {rate:.0f} tokens/s", flush=True)
                if len(self.wrong) > wrong:
                    print("   first:", self.wrong[wrong], flush=True)

    async def soak(self, session, seconds: float) -> None:
        end, rounds, before, wrong = time.monotonic() + seconds, 0, self.count.copy(), len(self.wrong)
        while time.monotonic() < end and len(self.wrong) - wrong < 20:
            in_flight = self.random.choice([1, 2, 3, 5, 8, 13, 24, 40, 64])
            short = self.random.random() < 0.3  # rounds of one-token answers: prefill only
            jobs = []
            for _ in range(self.random.randint(in_flight, 2 * in_flight + 4)):
                kind = self.random.choices([*KINDS, None], [2, 3, 2, 2])[0]
                if kind is None:
                    jobs.append(lambda: self.disturb(session))
                    continue
                prompt, length = self.random.choice(self.prompts), 1 if short else self.random.choice([1, 3, 17, 60, 200])
                jobs.append(lambda k=kind, p=prompt, n=length: self.request(session, k, p, n))
            await self.run_all(jobs, in_flight)
            rounds += 1
        checked = self.count["requests"] - before["requests"]
        if not checked:
            raise ValueError("random workload compared zero responses")
        print(f"random mixes: {checked - (len(self.wrong) - wrong)}/{checked} matched in {rounds} rounds, "
              f"{self.count['background requests']} background requests", flush=True)
        for line in self.wrong[wrong : wrong + 3]:
            print("   ", line, flush=True)

    async def main(self, soak_seconds: float) -> None:
        timeout, connector = aiohttp.ClientTimeout(total=3600), aiohttp.TCPConnector(limit=0)
        async with aiohttp.ClientSession(timeout=timeout, connector=connector) as session:
            await self.fixed_loads(session)
            if self.answers is not None and soak_seconds > 0:
                await self.soak(session, soak_seconds)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, choices=sorted(p.stem for p in (HERE / "prompts").glob("*.json")))
    parser.add_argument("--tier", required=True, choices=("family", "xv"))
    parser.add_argument("--url", default="http://127.0.0.1:30000")
    parser.add_argument("--soak", type=float, default=0, metavar="SECONDS")
    parser.add_argument("--seed", type=int, default=1, help="seed of the random mixes")
    parser.add_argument("--record", metavar="NAME")
    parser.add_argument("--archive", type=Path, help="compare with an alternate recording")
    parser.add_argument("--revision", help="checkpoint revision for a new recording")
    parser.add_argument("--build", help="engine build identifier for a new recording")
    parser.add_argument("--device", help="recording accelerator model")
    parser.add_argument("--tp", type=int, choices=(1, 2, 4))
    args = parser.parse_args()
    if not math.isfinite(args.soak) or args.soak < 0:
        parser.error("--soak must be a finite nonnegative duration")
    if args.record is not None:
        if args.soak or args.archive or not all((args.revision, args.build, args.device, args.tp)):
            parser.error("--record requires --revision, --build, --device and --tp, without --archive or --soak")
        target = output_path(args.record)
    prompts = prompts_of(loads((HERE / "prompts" / f"{args.model}.json").read_bytes()), args.model)
    stored = args.archive or HERE / "answers" / f"{args.model}.{args.tier}.json"
    answers = None if args.record else validate_archive(loads(stored.read_bytes()), args.model, args.tier, prompts)
    checker = Checker(args.url, prompts, answers, args.seed, VOCAB.get(args.model, 2**31))
    asyncio.run(checker.main(soak_seconds=args.soak))
    count = checker.count["requests"]
    if count <= 0:
        raise ValueError("zero responses")
    if args.record:
        provenance = dict(checkpoint=args.revision, engine=args.build, device=args.device, tp=args.tp,
                          recorded_utc=datetime.now(timezone.utc).isoformat(), client_seed=args.seed)
        out = archive(args.model, args.tier, prompts, checker.recorded, provenance)
        validate_archive(out, args.model, args.tier, prompts)
        save(target, out)
        print(f"Recorded {count} responses in {target}")
        return
    passed = not checker.wrong and checker.count["right"] == count
    print("PASS" if passed else "FAIL", f"{checker.count['right']}/{count} responses matched, "
          f"{checker.count['tokens']} token and FP32 pairs")
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, OverflowError, KeyError, TypeError, aiohttp.ClientError) as error:
        sys.exit(f"verification failed: {error}")
