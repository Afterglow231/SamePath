#!/usr/bin/env python3
"""Generate the answers of the reference file in several ways and compare token ids and log-probability bits.

  python tests/tpu/check_answers.py --model Qwen3-8B --prompts ../verify/prompts/qwen3-8b.json \\
      --reference ../verify/answers/qwen3-8b.xv.json [--chips 4] [--draft eagle3.npz]

Greedy and sampled (temperature 0.6, top-p 0.95) answers with 64, 8 and 1 slots, without a draft model and, with
--draft, with 1, 3 and 5 drafted tokens. Every way must give the same bits.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import compare
import generate


def main():
    p = generate.arguments(__doc__)
    p.add_argument("--reference", required=True)
    a = p.parse_args()
    prompts, engine, bad = generate.read_prompts(a), generate.make_engine(a), 0
    checked = 0
    for kind, sampling in (("greedy", {}), ("sampled", dict(T=0.6, top_p=0.95))):
        ref, found = compare.read(a.reference, kind)
        if found != kind:  # a file of generate.py holds one kind of answers
            continue
        for k in (0, 1, 3, 5) if a.draft else (0,):
            for slots, n in ((64, 64), (8, 16), (1, 4)):
                out, _ = engine.generate(prompts[:n], a.max_new_tokens, slots=slots, k=k, **sampling)
                if not out or set(out) != {name for name, _ in prompts[:n]}:
                    raise ValueError("incomplete response set")
                checked += len(out)
                equal = 0
                for name, r in out.items():
                    t, b = ref[name]
                    m = a.max_new_tokens
                    equal += r["output_ids"] == t[:m] and compare.bits(r["logprob"]) == b[:m]
                bad += len(out) - equal
                print(f"{kind}, {k} drafted tokens, {slots} slots: {equal} of {len(out)} answers equal", flush=True)
    if not checked:
        sys.exit("reference has no matching sampling configuration")
    print(f"{checked - bad}/{checked} responses match")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
