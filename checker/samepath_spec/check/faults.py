"""Run paired regression fixtures and verify their rule IDs and detection matrix."""
import argparse
import collections
import json
import sys
from pathlib import Path

from ..registry import path as shipped_registry
from . import binary, bits, runtime, source

FAULTS = Path(__file__).resolve().parents[1] / "fixtures"
if not FAULTS.is_dir():
    FAULTS = Path(__file__).resolve().parents[2] / "faults"
CHECKS = {"graph": "graph", "source": "source", "binary": "binary", "bits_op": "operator bits", "bits_module": "layer bits",
          "bits_response": "answer bits", "fp32_distance": "distance to a reference", "runtime": "launch log"}
WORDS = {"catches": "found", "misses": "undetected", "outside scope": "-", "no fixture": "no fixture"}


def option(sample, name, default=None):
    """the value of --name in the stored command, so that a run here does what the command does"""
    words = sample["command"].split()
    return words[words.index(name) + 1] if name in words else default


def registry_of(sample):
    """which registry the sample is judged with: the one in its folder, the shipped one, or none"""
    if not sample["command"].startswith(tuple(f"python -m samepath_spec.check.{c} " for c in ("source", "binary", "runtime"))) or "--no-registry" in sample["command"]:
        return "none"
    return "sample" if option(sample, "--registry") else "shipped"


def report(fault, check, side, folder=FAULTS):
    """The report of one check on the "good" or the "bad" file of a sample"""
    s, folder = fault["samples"][check], Path(folder) / fault["name"]
    good, file, tier = str(folder / s["good"]), str(folder / s[side]), option(s, "--tier", "xv")
    stored = str(folder / "registry.json") if registry_of(s) == "sample" else shipped_registry()
    if check == "binary":
        registry = None if registry_of(s) == "none" else binary.load_registry(stored)
        return binary.check_pair(good, file, registry, tier) if "--pair" in s["command"] else binary.check([file], registry, tier, jobs=1)
    if check == "bits_op":
        return bits.compare_op_files(good, file) if "op-pair" in s["command"] else bits.check_ops([file])
    if check == "bits_module":
        return bits.compare_traces(good, file)
    if check == "bits_response":
        return bits.compare_responses(good, file, require_all=True)
    if check == "fp32_distance":
        return bits.accuracy(file, str(folder / "distance_ref.json"), **s["args"])
    registry = json.loads(Path(stored).read_text())
    if check == "runtime":
        return runtime.check([file], registry, tier, option(s, "--arch"))
    if check != "source":
        raise ValueError(f"{fault['name']}: no such check: {check}")
    return source.check(file, registry, tier)


def measure(fault, check, folder=FAULTS):
    """(verdict, the error rules of the faulty file, the warnings that only the faulty file has). ValueError if the sample shows nothing: the
    correct file fails too, or the faulty one fails for another reason than the stated one."""
    good, bad = report(fault, check, "good", folder), report(fault, check, "bad", folder)
    found = lambda r, severity: {f["rule"] for f in r["findings"] if f["severity"] == severity}
    rules, stated = sorted(found(bad, "error")), fault["samples"][check]["rule"]
    if not good["ok"]:
        raise ValueError(f"the correct file fails: {[f['rule'] for f in good['findings'] if f['severity'] == 'error']}")
    if bad["ok"] == bool(rules) or not (bad["covered"] or rules):
        raise ValueError("the report on the faulty file contradicts itself or covers nothing")
    if stated and rules and stated not in rules:
        raise ValueError(f"the faulty file fails for {rules}, not for {stated}")
    return "misses" if bad["ok"] else "catches", rules, sorted(found(bad, "warn") - found(good, "warn"))


def check(folder=FAULTS):
    """(report, measured {(fault id, check): (verdict, rules, warnings)}, the index)"""
    index = json.loads((Path(folder) / "index.json").read_text())
    faults = index["faults"]
    findings, measured = [], {}
    bad = lambda f, c, what: findings.append(dict(severity="error", rule="fault-verdict", where=f"{f['name']} {c}", what=what, plan_op=None))
    for f in faults:
        if set(f["checks"]) != set(CHECKS):
            bad(f, "", f"the index must have a verdict for each of {sorted(CHECKS)}")
        for c, claim in f["checks"].items():
            if c in f["samples"]:
                try:
                    measured[f["id"], c] = verdict, rules, _ = measure(f, c, folder)
                except (OSError, ValueError, KeyError) as e:
                    bad(f, c, f"{type(e).__name__}: {e}")
                    continue
                if verdict != claim:
                    bad(f, c, f"the index says {claim!r}, the check {verdict} it ({', '.join(rules) or 'no error'})")
            elif claim not in ("outside scope", "no fixture") or not f["why"].get(c):
                bad(f, c, f"{claim!r} without a sample or a reason")
    stats = dict(faults=len(faults), samples=sum(len(f["samples"]) for f in faults), found=sum(v == "catches" for v, *_ in measured.values()),
                 missed=sum(v == "misses" for v, *_ in measured.values()))
    return dict(check="faults", ok=not findings, covered=len(measured), findings=findings, stats=stats), measured, index


def _row(*cells):
    return "| " + " | ".join(str(c) for c in cells) + " |"


def matrix(measured, index):
    """The table as Markdown. A found or missed cell comes from `measured` only."""
    faults = index["faults"]

    def cell(f, c):
        if c not in f["samples"]:
            return WORDS[f["checks"][c]]
        return WORDS[measured[f["id"], c][0]] if (f["id"], c) in measured else "ERROR"

    def total(c):
        n = collections.Counter(cell(f, c) for f in faults)
        return f"**{n['found']} / {n['found'] + n['undetected']}**"

    def rules(f, c):
        _, errors, warnings = measured.get((f["id"], c), (0, [], []))
        text = ", ".join(f"`{r}`" for r in errors) or "none"
        return text if errors or not warnings else "none, only the warning " + ", ".join(f"`{r}`" for r in warnings)
    static = [f for f in faults if any(cell(f, c) == "found" for c in ("graph", "source", "binary"))]
    any_check = [f for f in faults if any(cell(f, c) == "found" for c in CHECKS)]
    out = ["# Which check finds which fault", "",
           "Written by `samepath-check faults --write` from the runs of the checks on the samples of this folder. Do not edit.", "",
           f"{len(faults)} faults. {len(any_check)} are found by at least one check, {len(static)} of them without running the engine "
           "(graph, source, binary).", "",
           "- **found**: the faulty sample gives the expected error and the correct sample gives none. **undetected**: the faulty sample passes.",
           "- A dash marks a case outside the check’s scope. **No fixture** marks an unmeasured pairing. See `index.json` for details.",
           "- Counts measure paired regression fixtures in this release.", "",
           _row("fault", "class", *CHECKS.values()), _row(*["---"] * (2 + len(CHECKS)))]
    out += [_row(f"[{f['name']}]({f['name']}/README.md)", f["class"], *(cell(f, c) for c in CHECKS)) for f in faults]
    out += [_row("**found / tested**", "", *map(total, CHECKS)), "",
            "## The samples", "", _row("fault", "check", "result", "error rules of the faulty sample", "kind of sample", "registry"), _row(*["---"] * 6)]
    for f in faults:
        for c, s in f["samples"].items():
            out.append(_row(f["id"], CHECKS[c], cell(f, c), rules(f, c), s["kind"], registry_of(s)))
    out += ["", "Kinds of sample:", ""] + [f"- {k}: {text}." for k, text in index["kinds"].items()]
    out += ["", "Registry: `sample` is the small registry in the folder of the fault, written for its excerpt of the engine; `shipped` is samepath_spec/registry/sglang.json;",
            "`none` means that the check needs no registry. For the source samples of faults " + ", ".join(str(f["id"]) for f in faults if f["samples"].get("source", {}).get("real_engine")) +
            " tests/test_engine_faults.py", "puts the same fault back into the complete engine and finds it with the shipped registry."]
    return "\n".join(out) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser(prog="samepath-check faults", description="Run the stored faults through the checks.")
    p.add_argument("--dir", type=Path, default=FAULTS, help="the faults folder of the repository")
    p.add_argument("--write", action="store_true", help="write the table to MATRIX.md in that folder")
    p.add_argument("--json", action="store_true", help="print the report instead of the table")
    a = p.parse_args(argv)
    if not (a.dir / "index.json").is_file():
        print(f"error: no index.json in {a.dir}; specify a fixture directory with --dir", file=sys.stderr)
        return 1
    result, measured, index = check(a.dir)
    table, stored = matrix(measured, index), a.dir / "MATRIX.md"
    if a.write and result["ok"]:
        stored.write_text(table)
    elif not stored.is_file() or stored.read_text() != table:
        result["findings"].append(dict(severity="error", rule="matrix-out-of-date", where="MATRIX.md", plan_op=None,
                                       what="the stored table is not the table of this run; look at the difference, then use --write"))
        result["ok"] = False
    print(json.dumps(result, indent=1) if a.json else table)
    for f in [] if a.json else result["findings"]:
        print(f"{f['severity']}: [{f['rule']}] {f['where']}: {f['what']}")
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
