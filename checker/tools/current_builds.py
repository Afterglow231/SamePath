#!/usr/bin/env python3
"""List the compiled Triton kernels of a cache that were built from the source the registry describes.

    python tools/current_builds.py CACHE... --tier xv --like ENGINE > files.txt
    samepath-check binary --tier xv @files.txt

A Triton cache collects builds of every version that ever ran. Each entry keeps the path of the source it came from. A build is listed if that
tree is still there, none of its files that took part is newer than the build, and the fingerprint of the kernel (with everything it uses)
equals the one in the registry. The settings of the run are not recorded in the cache: one source can be compiled for several tiers, and
--tier only selects the folder (the engine keeps xv builds in xa_dot*). Builds left out are counted on stderr. Reads only.

An old tree can hold a kernel that is still current and yet have launched it with other settings. --like ENGINE keeps only the builds whose
source tree is, byte for byte, the engine at ENGINE, and was so when the build was made (no file of the tree is newer).

With --arch sm100 (or gfx942, ...) it lists only the newest build of every kernel that the registry has for that GPU: the input of
samepath-check binary --retarget."""
import argparse
import collections
import concurrent.futures
import filecmp
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from samepath_spec import registry  # noqa: E402
from samepath_spec.check import source_scan  # noqa: E402


def contents(root):
    """{relative path: file} of a package, without what Python writes itself"""
    return {os.path.relpath(os.path.join(d, f), root): os.path.join(d, f) for d, _, files in os.walk(root) if "__pycache__" not in d for f in files}


def same_code(root, like):
    a, b = contents(root), contents(like)
    return a.keys() == b.keys() and all(filecmp.cmp(a[f], b[f], shallow=False) for f in a)


def of_tree(root, jobs, known, like):
    """jobs: [(source file, kernel file, {files that took part})] -> [(source file, verdict)]"""
    out, cache = [], {}
    if like:
        same_since = max(map(os.path.getmtime, contents(root).values()), default=0) if same_code(root, like) else float("inf")
        out = [(s, "from another version of the engine") for s, _, _ in jobs if os.path.getmtime(s) < same_since]
        jobs = [j for j in jobs if os.path.getmtime(j[0]) >= same_since]
        if not jobs:
            return out
    try:
        engine = source_scan.Engine(root)
    except (OSError, SyntaxError) as e:
        return out + [(s, f"tree not readable: {type(e).__name__}") for s, _, _ in jobs]
    for src, rel, used in jobs:
        name, built = os.path.basename(src)[:-len(".source")], os.path.getmtime(src)
        try:
            if any(os.path.getmtime(os.path.join(engine.root, u)) > built for u in used):
                out.append((src, "source edited after the build"))
                continue
            if (rel, name) not in cache:
                cache[rel, name] = source_scan.kernel_fingerprint(engine, engine.modules[rel], name)
            out.append((src, "current" if cache[rel, name] in known.get(name, ()) else "another version of the kernel" if name in known else "kernel not in the registry"))
        except (OSError, KeyError) as e:
            out.append((src, f"tree not readable: {type(e).__name__}"))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cache", nargs="+")
    ap.add_argument("--tier", required=True, choices=["xv", "family"])
    ap.add_argument("--registry", default=registry.path())
    ap.add_argument("--like", metavar="ENGINE", help="only builds from a source tree that is identical to this checkout")
    ap.add_argument("--arch", help="only the newest build of each kernel registered for this GPU, whatever GPU the build is for")
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    like = a.like and source_scan.find_package(a.like)
    known, wanted = collections.defaultdict(set), set()
    with open(a.registry) as f:
        for k in json.load(f)["kernels"]:
            if k["lang"] == "triton":
                known[k["name"]].add(k["fingerprint"])
                if a.arch and a.tier in k["tier"] and {a.arch, "amd" if a.arch.startswith("gfx") else "nvidia"} & set(k["arch"]):
                    wanted.add(k["name"])
    trees, left = collections.defaultdict(list), collections.Counter()
    for folder in a.cache:
        for d, dirs, files in os.walk(folder):
            dirs.sort()
            for name in files:
                if not name.endswith(".source") or bool(re.search(r"/xa_dot[^/]*(/|$)", d)) != (a.tier == "xv"):
                    continue
                src = os.path.join(d, name)
                if not os.path.exists(src[:-len("source")] + "ptx"):
                    left["no compiled code"] += 1
                    continue
                with open(src, errors="replace") as f:
                    text = f.read()
                paths = re.findall(r'loc\("(/[^"]*?/sglang)/([^":]*\.py)":', text)
                first = re.search(r'loc\("(/[^"]*?/sglang)/([^":]*\.py)":\d+:0\)', text)        # the kernel's def line
                if not first:
                    left["no engine source named"] += 1
                    continue
                trees[first.group(1)].append((src, first.group(2), {p for r, p in paths if r == first.group(1)}))
    current = []
    with concurrent.futures.ProcessPoolExecutor(a.jobs) as ex:
        for result in ex.map(of_tree, trees, trees.values(), [dict(known)] * len(trees), [like] * len(trees)):
            for src, verdict in result:
                left[verdict] += 1
                if verdict == "current":
                    current.append(src[:-len("source")] + "ptx")
    if a.arch:
        newest = {os.path.basename(f): f for f in sorted(current, key=os.path.getmtime)}
        current = [f for name, f in sorted(newest.items()) if name[:-len(".ptx")] in wanted]
    print(f"{sum(left.values())} builds from {len(trees)} source trees: " + ", ".join(f"{n} {v}" for v, n in left.most_common()), file=sys.stderr)
    if not current:
        sys.exit("error: no build of this source in the cache; nothing is listed")
    print("\n".join(current))


if __name__ == "__main__":
    main()
