"""Inspect the Family and XV launch paths for programmatic dependent launch (PDL).

The source scan evaluates preset settings, explicit launch attributes, vendor
defaults and native calls. --all includes excluded branches with their guards.
--binaries accepts complete PTX modules or SASS disassembly listings. Pair
these checks with a runtime log to inspect the deployment configuration.
"""
import argparse
import ast
import collections
import json
import re
import sys

from ..registry import load, path as registry_path
from . import source, binary
from pathlib import Path
from .source_eval import TIERS, UNKNOWN, Evaluator
from .source_scan import c_text

SWITCH = "kernels/jit/utils/arch.py", "is_arch_support_pdl()"
_COMPILED = re.compile(r"griddepcontrol\.\w+|\bPREEXIT\b|\bDEPBAR\.PDL\b")


class _Early(source._Check):
    """The PDL rules of the source check for every launch in the scanned files, also for those the registry calls unreachable"""

    def run(self):
        self.scan()
        self.unused = collections.Counter()
        for a in self.archs:
            self.switch(a)
        entries = collections.defaultdict(list)
        for e in self.registry["torch_sites"]:
            entries[e["file"], e["func"], e["call"], e.get("n", 0)].append(e)
        for s in self.sites:
            self.launch(s, entries[s["file"], s["func"], s["call"], s["n"]])
        self.c_texts()
        return self.findings

    def switch(self, a):
        file, call = SWITCH
        module, ev = self.engine.modules.get(file), self.eval[a]
        value = module and Evaluator(self.engine, ev.env, {k: v for k, v in ev.facts.items() if k != call}).value(module, None, ast.parse(call, mode="eval").body)
        if value is not False:
            self.report("switch", f"{file} {call}", "is gone" if module is None else f"is {'not known' if value is UNKNOWN else value} under this tier; it must be False", arch=a)

    def launch(self, s, entries):
        where = f"{s['file']}:{s['line']} {s['func']} `{s['call']}`"
        for a in self.archs:
            kept, self.findings = self.findings, {}
            self.pdl(s, where, None, a)
            wrong, self.findings = [(rule, where, what) for severity, rule, where, what, _ in self.findings if severity == "error"], kept
            why = self.never_runs(s, entries, a) if wrong else None
            for _, where, what in wrong:
                if why:
                    self.unused[where, what, why] += 1
                else:
                    self.report("launch", where, what, arch=a)

    def never_runs(self, s, entries, a):
        """why the tier does not come to this launch, or None"""
        ev, module = self.eval[a], self.engine.modules[s["file"]]
        proof = self.reachable()[a].site(module, s["func"], s["unit"], s["path"])
        if proof:
            return "proved unreachable (" + proof + ")"
        cases = [c for e in entries if e["fingerprint"] == s["fingerprint"] for c in (e, *e.get("elsewhere", ())) if a in c.get("arch", self.archs)]
        for c in cases:                                # a decision is about the code, so one made for another tier counts if its guard holds here
            if c["disposition"] == "not_in_path":
                return "reviewed: " + c.get("reason", "code for another model or device")
            guard = self.guard(c.get("guard")) if c["disposition"] == "bypassed" else None
            if guard and "value" in guard:
                value = self.guard_value(guard, ev)
                if value == guard["value"] or value is UNKNOWN and guard.get("assume"):
                    return f"reviewed: `{guard['code']}` is {guard['value']}"
        return None

    def c_texts(self):
        """CUDA text that sets the launch attribute itself"""
        for rel, module in self.files.items():
            if self.natives(module):
                files = [f for f in self.engine.native_files(module) if not self.only_defines_pdl(f)]
                kept, self.findings = self.findings, {}
                self.c_gate(rel, module, c_text(module) + "\n".join(self.engine.native_text(f) for f in files))
                found, self.findings = self.findings, kept
                for (severity, _, where, what, _), archs in found.items():
                    for a in archs if severity == "error" else ():
                        if not self.used_by_a_tier(rel):
                            self.unused[where, what, "reviewed: no tier launches a kernel of this file"] += 1
                        else:
                            self.report("launch", where, what, arch=a)

    def used_by_a_tier(self, rel):
        return any(k["file"] == rel and k["tier"] for k in self.registry["kernels"])


def compiled(files):
    """findings for the text of compiled kernels: PTX, or the listing of cuobjdump -sass"""
    out = []
    for f in files:
        try:
            text = Path(f).read_text(encoding="utf-8")
            if not text.strip() or "\0" in text:
                raise ValueError("empty listing or binary input")
            if re.search(r"(?m)^\s*\.version\s+\d+", text):
                builds, _ = binary.read_ptx(text, str(f))
                if not re.search(r"(?m)^\s*\.target\s+sm_", text):
                    raise ValueError("missing PTX target")
            else:
                builds = binary.read_sass(text, str(f))
            if not builds or any(b.error or not b.kinds or any(k[0] == "unknown" for k in b.kinds) for b in builds):
                raise ValueError("expected a complete PTX module or SASS listing with recognized instructions")
        except (OSError, ValueError, UnicodeError) as exc:
            out.append(dict(severity="error", rule="unreadable", where=str(f), what=str(exc), plan_op=None))
            continue
        hits = collections.Counter(m.group(0) for line in text.splitlines() for m in _COMPILED.finditer(line.split("//")[0]))
        out += [dict(severity="error", rule="compiled", where=str(f), what=f"holds {n} x {what}", plan_op=None) for what, n in hits.items()]
    return out


def check(root, registry=None, tiers=TIERS, env=None, binaries=()):
    registry = registry or load("sglang")
    findings, unused, stats = [], {}, {}
    for tier in tiers:
        c = _Early(root, registry, tier, env=env, gpus=1)
        for (severity, rule, where, what, _), archs in c.run().items():
            some = ", ".join(sorted({a for a in archs if a}))
            findings.append(dict(severity=severity, rule=rule, where=where, what=f"[{tier}{': ' + some if some else ''}] {what}", plan_op=None))
        unused[tier] = [dict(where=where, what=what, why=why) for where, what, why in sorted(c.unused)]
        launches = sum(s["kind"] == "launch" for s in c.sites)
        stats[tier] = dict(gpu_groups=c.archs, files=len(c.files), kernel_launches=launches, other_calls=len(c.sites) - launches, early_but_never_reached=len(unused[tier]))
    listings = compiled(binaries)
    findings += listings
    parsed = len(binaries) - sum(f["rule"] == "unreadable" for f in listings)
    return dict(check="early_launch", ok=not any(f["severity"] == "error" for f in findings), covered=sum(s["kernel_launches"] for s in stats.values()) + parsed,
                findings=findings, stats=stats, unused=unused)


def main(argv=None):
    p = argparse.ArgumentParser(prog="samepath-check early-launch", description="No kernel of a tier may be launched early (PDL).")
    p.add_argument("engine", help="checkout of the engine")
    p.add_argument("--tier", nargs="+", choices=TIERS, default=list(TIERS))
    p.add_argument("--registry", default=registry_path())
    p.add_argument("--env", nargs="+", default=[], metavar="NAME=VALUE", help="settings of the server that differ from the preset")
    p.add_argument("--binaries", nargs="+", default=[], metavar="FILE", help="compiled kernels (.ptx, or the text of cuobjdump -sass)")
    p.add_argument("--all", action="store_true", help="also list the launches that would be early in code that the tier never reaches")
    p.add_argument("--json", action="store_true")
    a = p.parse_args(argv)
    try:
        report = check(a.engine, load(a.registry), a.tier, dict(x.split("=", 1) for x in a.env), a.binaries)
    except (OSError, ValueError, KeyError) as e:
        print(f"error: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    if a.json:
        print(json.dumps(report, indent=1))
        return 0 if report["ok"] else 1
    for f in report["findings"]:
        print(f"{f['severity']}: [{f['rule']}] {f['where']}: {f['what']}")
    for tier, rows in report["unused"].items() if a.all else ():
        print("\n".join(f"never reached [{tier}] {r['where']}: {r['what']}\n    {r['why']}" for r in rows))
    for tier, s in report["stats"].items():
        print(f"{tier}: " + ", ".join(f"{k} {v}" for k, v in s.items()))
    print("ok" if report["ok"] else "FAILED")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
