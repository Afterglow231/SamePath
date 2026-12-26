#!/usr/bin/env python3
"""List the compiled Triton kernels that a recorded run launched.

    python tools/launched_builds.py run.*.json --cache TRITON_CACHE > files.txt
    samepath-check binary --tier xv @files.txt

A launch log names the build of every Triton launch by its hash, which is the name of its folder in the cache. The hash does not depend on
SGLANG_DET_XA_DOT, so the engine keeps the builds of that mode apart, in xa_dot*/ of the cache, and one hash can stand in both places. The log
says which mode ran. Errors: a build that the log names and that place does not have, or has without compiled code. --serving leaves out the
kernels that ran only while the weights were loaded. Reads only."""
import argparse
import json
import sys
from pathlib import Path

COMPILED = ("*.ptx", "*.amdgcn")


def files_of(cache, xa_dot, key):
    """(compiled files of the build, None) or (nothing, what is wrong)"""
    places = sorted(cache.glob("xa_dot*/" + key)) if xa_dot else [cache / key]
    found = [sorted(f for pattern in COMPILED for f in place.glob(pattern)) for place in places]
    if sum(map(bool, found)) > 1:
        return [], f"more than one build {key}: " + ", ".join(map(str, places))
    files = [f for some in found for f in some]
    return files, None if files else f"no compiled code of build {key} in {cache}" + ("/xa_dot*" if xa_dot else "")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("logs", nargs="+", type=Path)
    ap.add_argument("--cache", required=True, type=Path, help="TRITON_CACHE_DIR of the run")
    ap.add_argument("--serving", action="store_true")
    args = ap.parse_args()
    wanted = {}
    for log in args.logs:
        data = json.loads(log.read_text())
        xa_dot = data["env"].get("SGLANG_DET_XA_DOT") == "1"         # the engine knows no other value
        for row in data["kernels"]:
            if row["lang"] == "triton" and (row["phase"] == "serve" or not args.serving):
                wanted.setdefault((xa_dot, row["hash"]), set()).add(row["name"])
    bad = 0
    for (xa_dot, key), names in sorted(wanted.items(), key=str):
        files, problem = files_of(args.cache, xa_dot, key) if key else ([], "the log does not name its build")
        for file in files:
            print(file)
        if problem:
            bad += 1
            print(f"error: {'/'.join(sorted(names))}: {problem}", file=sys.stderr)
    print(f"{len(wanted)} builds of {len(set().union(*wanted.values()))} kernels launched, {bad} not found", file=sys.stderr)
    if not wanted:
        print("error: no launch of a Triton kernel in these logs", file=sys.stderr)
    return bool(bad or not wanted)


if __name__ == "__main__":
    sys.exit(main())
