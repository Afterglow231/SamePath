"""Match SGLang code to the SamePath numerical and launch registry.

The site scan resolves preset conditions per architecture, verifies the arithmetic
owner of each rounding operation, and checks collective order at the requested TP.
File and function fingerprints cover control flow, indirect calls, constants,
implicit casts and imports. Registry entries document external calls and guards.

Supply configuration differences with --env. The wheel profile lists packaging
differences. Use binary and runtime checks for compiled dependencies, then compare
responses under load to exercise memory ordering and scheduling."""
import argparse
import ast
import fnmatch
import json
import os
import re
import sys

from .. import plan
from ..registry import code_path, load, path as registry_path
from .source_eval import OFF_OR_ABSENT, UNKNOWN, Evaluator, Reachable, preset_settings
from .source_scan import (Engine, c_fingerprint, c_kernels, c_text, calls_out, expression, fingerprint, kernel_fingerprint,
                          native_fingerprint, native_kernels, normalised, scan_module, short)
from .source_tree import inventory_key, accept, build, code_files, raw_print, text_print, unit_prints, writes

REGISTRY = registry_path()
DISPOSITIONS = ("plan_op", "exact", "bypassed", "not_in_path", "unknown")
NATIVE = ("cuda", "hip")
PACKAGES = ("flashinfer", "deep_gemm")              # kernels of a Python package: their source is not part of the engine
_PDL = re.compile(r"pdl|gdc", re.I)                    # launch_pdl, enable_pdl, PDL, USE_GDC
_PDL_ATTRIBUTE = ("launch_pdl", "enable_pdl", "launch_with_pdl")      # these set the launch attribute; the others are flags of the kernel text
_PDL_LAUNCH = re.compile(r"ProgrammaticStreamSerialization|\benable_pdl\(")             # in C text: this launch may start early
_RELEASE = re.compile(r"griddepcontrol\.launch_dependents|\bPDLTriggerSecondary\b")     # in C text: the next launch may start now
_WRITE = re.compile(r"(\w+\s*\[[^\]]*\]|\*\s*\w+)\s*[-+*/|&^]?=[^=]")
_LAUNCH = {"enable_fp_fusion": ("fp_fusion", True), "debug": ("is_debug", False)}      # Triton launch argument: (name in `attrs`, Triton's default)
_COMMON = ("forward", "init", "run", "get", "main", "apply", "split")       # named too often to be worth following


def _groups(arch):
    """GPU names of a kernel entry -> the groups that have their own settings: sm90, sm80, other (other NVIDIA GPUs), amd"""
    out = set()
    for a in arch:
        out |= {"sm90", "sm80", "other"} if a == "nvidia" else {a} if a in ("sm90", "sm80", "other", "amd") else {
            "amd" if a.startswith("gfx") else "other"}
    return out


def _launch_names(kernel):
    """how the scan names a launch of this kernel: file:name, C:symbol for a call into CUDA / HIP code, V:function for a function
    of a package that is built ahead of time (sgl_kernel)"""
    symbols = [*kernel.get("entry", ()), *([kernel["name"]] if kernel["lang"] in NATIVE else [])]
    return [f"{kernel['file']}:{kernel['name']}", *("C:" + x for x in symbols), *("V:" + x for x in kernel.get("called_as", ()))]


def _names(site):
    return site.get("kernels") or (["V:" + site["call"]] if site["kind"] in ("vendor", "comm") else [])


class _Check:
    def __init__(self, root, registry, tier, arch=None, gpus=None, env=None):
        self.engine, self.registry, self.tier, self.gpus = Engine(root), registry, tier, gpus
        self.findings, self.covered, self.files, self.sites = {}, 0, {}, []
        self.stats = {d: 0 for d in DISPOSITIONS}
        self.stats.update(proved_unreachable=0, reviewed_guard=0, reviewed_guard_with_assumption=0)
        spoken = {g for k in registry["kernels"] for g in _groups(k["arch"])} or {"sm90"}
        presets = {a: settings for (t, a), settings in preset_settings(self.engine, env or {}).items() if t == tier}
        self.archs, self.one_group = [a for a in presets if a in spoken and arch in (None, a)], arch is not None
        if not self.archs:
            self.report("nothing_checked", "_det_preset.py", f"no GPU group to check: the {tier} preset has {sorted(presets)}, the registry {sorted(spoken)}, asked for {arch or 'all'}")
        needed = registry.get("requires", {}).get(tier, {})
        for name, value in needed.get("env", {}).items() if gpus != 1 else ():
            for a in [a for a in self.archs if presets[a].get(name) != value]:
                self.report("requires", "_det_preset.py", f"nothing sets {name}={value}: {needed['reason']}. Pass --env {name}={value} if the server is "
                            "started with it, or --gpus 1", arch=a)
        facts = registry.get("facts", {})
        self.eval = {}
        for a in self.archs:
            env = {**registry.get("deployment_env", {}), **needed.get("env", {}), **presets[a], **self.engine_env()}
            known = [facts.get(g, {}) for g in ("all", "amd" if a == "amd" else "nvidia", a)]
            self.eval[a] = Evaluator(self.engine, env, {k: v for part in known for k, v in part.items()})
        self.found = {}                                # {(function, text of a condition): its expression}
        self.dead = None                               # {arch: Reachable}, made when a "callers" guard needs it

    def report(self, rule, where, what, plan_op=None, arch=None, severity="error"):
        self.findings.setdefault((severity, rule, where, what, plan_op), []).append(arch)

    # -- the run ----------------------------------------------------------------------------------------------------
    def run(self):
        self.scan()
        self.index()
        for s in self.sites:
            self.site(s)
        for key, e in self.torch.items():
            if key not in self.used:
                self.report("missing", f"{e['file']}:{e.get('line', '?')} {e['func']} `{e['call']}`", "registered, but not in the source", e.get("plan_op"))
        for k in self.kernels:
            self.kernel(k)
        self.native_modules()
        self.outside()
        self.ranks()
        self.code()
        for rel, why in self.engine.modules.unreadable.items():
            self.report("unreadable", rel, why)
        if not self.covered:
            self.report("nothing_checked", self.engine.root, "no registered site was found in the source")
        return self.result()

    def result(self):
        found = []
        for (severity, rule, where, what, plan_op), archs in self.findings.items():
            some = sorted({a for a in archs if a})
            found.append(dict(severity=severity, rule=rule, where=where, plan_op=plan_op,
                              what=what + (f" [{', '.join(some)}]" if some and len(some) < len(self.archs) else "")))
        found.sort(key=lambda f: (f["severity"], f["rule"], f["where"]))
        self.stats.update(sites=len(self.sites), files=len(self.files), kernels=sum(self.tier in k["tier"] for k in self.registry["kernels"]),
                          gpu_groups=self.archs)
        return dict(check="source", ok=not any(f["severity"] == "error" for f in found), covered=self.covered, findings=found, stats=self.stats)

    def scan(self):
        """the sites of every file in scope, except files that are registered as a whole"""
        scope, whole = self.registry.get("scope"), {f["file"]: f for f in self.registry.get("files", ())}
        for pattern in scope or ():
            if not any(fnmatch.fnmatchcase(r, pattern) for r in self.engine.modules):
                self.report("missing", pattern, "no such file in the engine")
        for rel in self.engine.modules:
            if scope is not None and not any(fnmatch.fnmatchcase(rel, p) for p in scope):
                continue
            self.files[rel] = module = self.engine.modules[rel]
            if rel in whole:
                entry = whole.pop(rel)
                if fingerprint(module.tree) != entry["fingerprint"]:
                    self.report("changed", rel, f"registered as a whole ({entry['reason']}); the file has changed")
                else:
                    self.covered += entry["sites"]
                    self.stats["not_in_path"] += entry["sites"]
            else:
                self.sites += scan_module(self.engine, module)
        for rel in whole:
            self.report("missing", rel, "registered, but not in the source")
        for p in self.registry.get("pinned", ()):      # no sites, but it decides how kernels are compiled or which method runs
            module = self.engine.modules.get(p["file"])
            if module is None or fingerprint(module.tree) != p["fingerprint"]:
                self.report("changed", p["file"], f"has changed or is gone; registered scope: {p['reason']}")

    # -- code without a site ------------------------------------------------------------------------------------------
    def code(self):
        """all engine code against the hashes of the code table (source_tree.py)"""
        table = self.registry.get("code")
        if table is None:                              # a registry without `scope` is an excerpt, for a few functions only
            return self.report("no_fingerprint", "code table", "missing: a change of code without a site would not be noticed",
                               severity="error" if self.registry.get("scope") else "warn")
        changed = self.scanned_code(table["units"]) | self.other_code(table["files"])
        stored = {rel: w for rel, w in table["writes"].items() if self.inventory_paths.get(rel, rel) not in changed}
        present = {rel: [f"{func}: {what}" for _, func, what in writes(self.engine.modules[rel])] for rel in changed if rel in self.engine.modules}
        by_path = {self.inventory_paths.get(k, k): v for k, v in stored.items()}
        self.state({**by_path, **present})
        for rel, via in table["reached"].items():
            if not any(fnmatch.fnmatchcase(rel, e["file"]) for e in [*self.registry.get("frontier", ()), *self.registry.get("outside", ())]):
                self.report("frontier", rel, f"holds tensor operations and is imported by {via}, requires a registry entry")
        for e in self.registry.get("frontier", ()):
            if not any(fnmatch.fnmatchcase(rel, e["file"]) for rel in table["reached"]):
                self.report("missing", e["file"], "registered under `frontier`, but no scanned file reaches it any more", severity="warn")
        self.facts(changed)

    def scanned_code(self, stored):
        """functions, constants, imports and layout of the files in scope; returns the names that differ, and their files"""
        whole, changed = {f["file"] for f in self.registry.get("files", ())}, set()
        for rel in sorted(set(self.files) | set(stored)):
            old, now = stored.get(rel, {}), unit_prints(self.files[rel]) if rel in self.files else {}
            if rel in self.files and not old:
                self.report("code", rel, "the file is not in the code table")
                changed.add(rel)
                continue
            differ = [key for key in {**now, **old} if old.get(key) != now.get(key, (None,))[0]]
            if len(differ) > 1 and "<layout>" in differ and (set(old) != set(now)):
                differ.remove("<layout>")              # follows from the new or missing name
            for key in differ if rel not in whole else ():
                where = f"{rel}:{now[key][1]} {key}" if key in now else f"{rel} {key}"
                self.report("code", where, "added since registration" if key not in old else "missing from current sources" if key not in now else
                            f"has changed since registration; registered {old[key]}, now {now[key][0]}")
            changed |= {rel, *(f"{rel}:{key}" for key in differ)} if differ else set()
        self.stats["units"] = sum(map(len, stored.values()))
        return changed

    def other_code(self, stored):
        """every other code file of the package. Track dependencies by file fingerprint."""
        files, links = code_files(self.engine.root)
        lookup = {inventory_key(f): f for f in files if f not in self.files}
        self.inventory_paths = lookup
        present, changed = set(lookup), set()
        if self.wheel():
            absent, added = ({f for f in some if self.wheel(kind, f)} for kind, some in (("absent", stored), ("added", present - set(stored))))
            present, stored = present - added, {rel: v for rel, v in stored.items() if rel not in absent}
            self.report("wheel", self.registry["wheel"]["absent"][0], f"{len(absent)} source-only files excluded by the wheel profile; "
                        f"{len(added)} wheel additions outside the source comparison: {self.registry['wheel']['reason']}", severity="warn")
        for rel in links:
            self.report("code", rel, "a symbolic link to a folder: its files can be imported and are not looked at")
        for rel in sorted(present | set(stored)):
            if rel not in present:
                self.report("code", rel, "missing from current sources")
            elif rel not in stored:
                self.report("code", lookup[rel], "a new file")
            elif raw_print(self.engine.root, lookup[rel]) != stored[rel][0] and text_print(self.engine, lookup[rel]) != stored[rel][1]:
                self.report("code", lookup[rel], "has changed since registration. File fingerprint mismatch")
            else:
                continue
            changed.add(lookup.get(rel, rel))
        self.stats["other_files"] = len(stored)
        return changed

    _wheel = None

    def wheel(self, kind=None, rel=None):
        """Is the tree an installed package? It lacks some folders of the repository (`absent`) and holds files made for the wheel (`added`)."""
        w = self.registry.get("wheel")
        if self._wheel is None:
            self._wheel = bool(w) and not any(fnmatch.fnmatchcase(f, p) for f in code_files(self.engine.root)[0] for p in w["absent"])
        return self._wheel and (kind is None or any(fnmatch.fnmatchcase(rel, p) for p in w[kind]))

    def state(self, found):
        """what files change outside themselves; `state` of the registry says for each why it cannot touch the numbers, or what it sets"""
        entries, used = self.registry.get("state", ()), set()
        for rel, lines in found.items():
            for line in lines:
                hits = {i for i, e in enumerate(entries) if (fnmatch.fnmatchcase(rel, e["file"]) or inventory_key(rel) == e["file"]) and any(_like(line, w) for w in e.get("what", ["*"]))}
                used |= hits
                if not hits:
                    self.report("state", f"{rel} {line}", "changes the environment, a torch setting or another module, without a registered state rule")
        for i, e in enumerate(entries):
            if i not in used:
                self.report("missing", f"{e['file']} {e.get('what', '')}", "registered under `state`, but nothing like it was found", severity="warn")

    def engine_env(self):
        """variables that the engine itself sets when it is imported"""
        return {k: v for e in self.registry.get("state", ()) for k, v in e.get("env", {}).items()}

    def facts(self, changed):
        """a fact states what a function of the engine returns, so it falls with the code it was read from"""
        sources = self.registry.get("fact_sources", {})
        for group, facts in self.registry.get("facts", {}).items():
            for name, value in facts.items():
                source = sources.get(name)
                if source is None:
                    self.report("fact", name, f"stated to be {value!r}, but `fact_sources` does not say where that comes from")
                    continue
                for place in source.get("from", ()):
                    file, _, func = place.partition(":")
                    module = self.engine.modules.get(file)
                    if place in changed or file in changed and file not in self.files or module is None or not any(q == func for q, _ in module.units):
                        self.report("fact", name, f"stated to be {value!r} because of {place}, which has changed or is gone")
                    elif name == func + "()":
                        for a in [a for a in self.archs if group in ("all", a, "amd" if a == "amd" else "nvidia")]:
                            ev = self.eval[a]
                            alone = Evaluator(self.engine, ev.env, {k: v for k, v in ev.facts.items() if k != name})
                            seen = alone.value(module, None, ast.parse(name, mode="eval").body)
                            if seen is not UNKNOWN and seen != value:
                                self.report("fact", name, f"stated to be {value!r}, but {place} returns {seen!r}", arch=a)

    def ranks(self):
        """`ranks` of an all-reduce: the numbers of GPUs for which it adds in the order of the plan's tree, (c0 + c1) + (c2 + c3). A sum in
        rank order has that order for two GPUs only, so the engine must not come to it with four."""
        held = [e["ranks"] for e in self.torch.values() if "ranks" in e] + [k["ranks"] for k in self.kernels if "ranks" in k]
        numbers = sorted({1, *(n for ranks in held for n in ranks)})
        if held and self.gpus not in numbers:
            self.report("ranks", "all_reduce_tree", f"the registered all-reduces add in the order of the plan for {numbers} GPUs in a group" +
                        (f", not for {self.gpus}" if self.gpus else "; --gpus was not given"), "all_reduce_tree", severity="error" if self.gpus else "warn")
        for s in self.sites if self.gpus not in (None, 1) else ():
            entry = self.torch.get((s["file"], s["func"], s["call"], s["n"]), {})
            for a in self.archs if self.gpus not in entry.get("ranks", [self.gpus]) else ():
                ev = self.eval[a]
                with_n = Evaluator(self.engine, ev.env, {**ev.facts, ".world_size": self.gpus})
                if with_n.reachable(self.engine.modules[s["file"]], s["unit"], s["path"]) is not False:
                    self.report("ranks", f"{s['file']}:{s['line']} {s['func']} `{s['call']}`", f"adds in the order of the plan for {entry['ranks']} GPUs, "
                                f"but {self.gpus} can come here", entry.get("plan_op"), a)

    def index(self):
        mine = [e for e in self.registry["torch_sites"] if self.tier in e.get("tier", [self.tier])]
        self.torch, self.used = {}, set()
        for e in mine:
            key = e["file"], e["func"], e["call"], e.get("n", 0)
            if key in self.torch:
                self.report("ambiguous", f"{e['file']} {e['func']} `{e['call']}`", "registered twice for one tier")
            self.torch[key] = e
        self.kernels = [k for k in self.registry["kernels"] if self.tier in k["tier"]]
        self.kernel_names = {name for k in self.registry["kernels"] for name in _launch_names(k) if not name.startswith("V:")}
        self.launches, self.launched = {}, set()
        for k in self.kernels:
            for name in _launch_names(k):
                for s in k["launch_sites"]:
                    self.launches.setdefault((name, s["file"], s["func"]), []).append((k, s))

    # -- one site ---------------------------------------------------------------------------------------------------
    def site(self, s):
        where = f"{s['file']}:{s['line']} {s['func']} `{s['call']}`"
        before = len(self.findings)
        key = s["file"], s["func"], s["call"], s["n"]
        entry, cases = self.torch.get(key), {}
        if entry:
            self.used.add(key)
            cases = {a: entry for a in entry.get("arch", self.archs)}
            cases.update({a: other for other in entry.get("elsewhere", ()) for a in other["arch"]})
        kernels, open_ = self.kernel_cases(s, [a for a in self.archs if a not in cases])
        if open_ and not entry and not kernels:
            return self.report("unregistered", where, self.hint(s))
        for a in open_:
            self.report("arch", where, "registered, but not for this GPU type", arch=a)
        for fp in {entry["fingerprint"]} if entry else {l.get("fingerprint") for _, l in sum(kernels.values(), [])}:
            if fp is not None and fp != s["fingerprint"]:
                self.report("changed", where, f"the function has changed since registration; registered {fp}, now {s['fingerprint']}", entry and entry.get("plan_op"))
                for a in self.archs:                   # the old decision no longer counts, but PDL must be off in any version of live code
                    if a in kernels or a in cases and cases[a]["disposition"] in ("plan_op", "exact"):
                        self.pdl(s, where, None, a)
                return None
        for a in self.archs:
            if a in kernels:
                self.count(a, "plan_op" if any(k["plan_op"] for k, _ in kernels[a]) else "exact")
                for k, l in kernels[a]:
                    self.live(s, where, k["plan_op"], a, "exact" if k["plan_op"] is None else "plan_op")
                    if k["lang"] == "triton":
                        self.settings(s, where, k, l.get("settings", {}), a)
            elif a in cases:
                self.case(s, where, cases[a], a)
        self.other_launches(s, where)
        if len(self.findings) == before:
            self.covered += 1

    def kernel_cases(self, s, archs):
        """({arch: [(kernel entry, launch site entry)]}, archs that no entry covers) for a launch"""
        found, open_ = {}, []
        for a in archs:
            hits = [[(k, l) for k, l in self.launches.get((name, s["file"], s["func"]), ()) if a in _groups(k["arch"])]
                    for name in _names(s)]
            if hits and all(hits):                     # every kernel the name may stand for is registered for this place
                found[a] = sum(hits, [])
                self.launched |= {(id(k), id(l)) for k, l in found[a]}
            else:
                open_.append(a)
        return found, open_

    def other_launches(self, s, where):
        """Kernels of a site that has its own entry. A launch of a kernel that comes in as an argument, a call into a package built
        ahead of time, or a launch by the draft model: that model only proposes tokens, so its kernels may be any, but they share the
        stream with the target model, so none may use PDL."""
        if s["call"].startswith("launch ?"):
            self.launched |= {(id(k), id(l)) for k in self.kernels for l in k["launch_sites"] if l.get("passed") and (l["file"], l["func"]) == (s["file"], s["func"])}
        for name in _names(s):
            for k, l in self.launches.get((name, s["file"], s["func"]), ()):
                if k.get("role") == "draft" or name.startswith("V:"):
                    self.launched.add((id(k), id(l)))
                if k.get("role") == "draft":
                    for a in self.archs:
                        if a in _groups(k["arch"]):
                            self.pdl(s, where, None, a)

    def count(self, a, what):
        """the numbers of a report are those of the first GPU group"""
        self.stats[what] += a == self.archs[0]

    def case(self, s, where, case, a):
        d = case["disposition"]
        self.count(a, d if d in DISPOSITIONS else "unknown")
        if d not in DISPOSITIONS or d == "unknown":
            self.report("unknown", where, f"disposition {d!r}: classification required; {case.get('reason') or self.hint(s)}")
        elif d == "bypassed":
            self.bypassed(s, where, case, a)
        elif d == "not_in_path":
            if not case.get("reason"):
                self.report("no_reason", where, "not_in_path needs a reason")
        else:
            self.launch_without_kernel(s, where, case)
            self.live(s, where, case.get("plan_op"), a, d)

    def launch_without_kernel(self, s, where, case):
        """a live launch must stand in the entry of its kernel, unless `via` names the Python method that takes the call"""
        if "via" in case:
            file, _, func = case["via"].partition(":")
            if self.function_print(dict(file=file, func=func)) is None:
                self.report("kernel", where, f"it should go to {case['via']}, which is not in the source")
        elif any(name in self.kernel_names for name in s.get("kernels") or ()):
            self.report("kernel", where, "the kernel of this launch is registered, but not as launched here")

    def live(self, s, where, op, a, disposition):
        if op is None and disposition == "plan_op":
            self.report("plan_op", where, "no plan operator is named", severity="warn")
        elif op:
            self.defined(op)
        self.pdl(s, where, op, a)

    def defined(self, op):
        """a site is held to the definition of its operator, so the plan must have one for this tier; one finding for each operator"""
        if not plan.has(op, self.tier):
            self.report("plan_op", f"plan:{op}", f"the plan does not define {op!r} for the {self.tier} tier, but the engine code is registered under it", op)

    def settings(self, s, where, k, read, a):
        """The launch arguments that change what the compiler makes of a kernel: with fusion it may round a * b + c once instead of twice.
        `settings` of the launch site (`read` here) holds what a reviewer has read where the text of the function does not tell."""
        for argument, (name, default) in _LAUNCH.items():
            seen, stated = self.setting(s, a, argument, default), k["attrs"].get(name, None if default else False)
            seen = read.get(argument, UNKNOWN) if seen is UNKNOWN else seen
            if seen is UNKNOWN:
                self.report("attribute", where, f"cannot tell what {argument} is at this launch", k["plan_op"], a)
            elif stated is None:
                self.report("attribute", f"{k['file']}:{k['name']}", f"the registry entry does not say what `{name}` is; it is launched with {argument}={seen}", k["plan_op"],
                            severity="error" if self.registry.get("scope") else "warn")
            elif seen not in (stated if isinstance(stated, list) else [stated]):
                self.report("attribute", where, f"launched with {argument}={seen}; registered for {k['name']}: {stated}", k["plan_op"], a)

    def setting(self, s, a, argument, default):
        """the value of a launch argument that is written out or comes in a dictionary (**x). A dictionary that cannot be followed holds
        no such argument if a reviewer has read where it is made (`pdl_off`)."""
        ev, module, seen = self.eval[a], self.engine.modules[s["file"]], default
        for k in s.get("keywords") or ():
            if k.arg == argument:
                return ev.value(module, s["unit"], k.value)
            values = ev.entries(module, s["unit"], k.value, lambda name: name == argument) if k.arg is None else []
            known = {v for v in values if v is not UNKNOWN}
            if len(known) > 1 or any(v is OFF_OR_ABSENT for v in known) or UNKNOWN in values and self.pdl_not_reviewed(s, k, a):
                return UNKNOWN
            seen = known.pop() if known else seen
        return seen

    # -- unreachable sites --------------------------------------------------------------------------------------------
    def bypassed(self, s, where, case, a):
        guard, ev, module = self.guard(case.get("guard")), self.eval[a], self.engine.modules[s["file"]]
        if not guard:
            return self.report("guard", where, "bypassed, but no guard is named", arch=a)
        by, text = guard.get("by", "reviewed"), f"`{guard['code']}` ({guard['file']}:{guard['line']})"
        if by == "path":
            if ev.reachable(module, s["unit"], s["path"]) is not False:
                return self.report("guard", where, f"reachable, or not known: {text} no longer switches it off", arch=a)
        elif by == "callers":
            if not self.reachable()[a].dead(module, s["func"]):
                return self.report("guard", where, f"has a caller that is reachable, or not known; it was switched off by {text}", arch=a)
        else:
            value = self.guard_value(guard, ev)
            if value is None:
                return self.report("guard", where, f"the guard {text} is gone or its function has changed", arch=a)
            if value is UNKNOWN and not guard.get("assume") or value not in (UNKNOWN, guard["value"]):
                return self.report("guard", where, f"the guard {text} is {value}, the registry needs {guard['value']}", arch=a)
            by = "reviewed_guard_with_assumption" if value is UNKNOWN else "reviewed_guard"
        self.count(a, "proved_unreachable" if by in ("path", "callers") else by)

    def guard(self, guard):
        return self.registry.get("guards", {}).get(guard) if isinstance(guard, str) else guard

    def guard_value(self, guard, ev):
        """the value of the condition under the settings, or None if the function no longer holds it"""
        module = self.engine.modules.get(guard["file"])
        for unit in [n for q, n in module.units if q == guard["func"]] if module else ():
            if guard.get("fingerprint") in (None, fingerprint(unit)):
                node = self.find(module, unit, guard["code"])
                if node is not None:
                    return ev.truth(module, unit, node)
        return None

    def find(self, module, unit, code):
        """the first expression of a function that is the same as the registered text"""
        key = id(unit), code
        if key not in self.found:
            wanted = expression(code)
            text = normalised(wanted)
            self.found[key] = next((n for n in module.expressions(unit) if type(n) is type(wanted) and normalised(n) == text), None)
        return self.found[key]

    def reachable(self):
        if self.dead is None:
            names = {p for s in self.sites for p in s["func"].split(".") if not p.startswith(("__", "<")) and p not in _COMMON}
            references = self.engine.references(names)
            self.dead = {a: Reachable(self.engine, self.eval[a], references) for a in self.archs}
        return self.dead

    # -- PDL ---------------------------------------------------------------------------------------------------------
    def pdl(self, s, where, op, a):
        """Programmatic dependent launch: a kernel launched with it may start before the one in front of it has written its results.
        Two switches: the launch attribute, and a flag of the kernel before it that lets the next one start early. The flag alone
        is harmless as long as nothing is launched with the attribute."""
        stated = False
        for name, argument, values in self.pdl_arguments(s, a):
            text = (f"{name}=" if name else "**") + short(argument.value)
            launch = name in _PDL_ATTRIBUTE or name is None
            stated = stated or name == "enable_pdl"
            if UNKNOWN in values and (why := self.pdl_not_reviewed(s, argument, a)):
                self.report("pdl", where, f"cannot tell whether PDL is on: {text} ({why})", op, a, "error" if launch else "warn")
            elif any(v and v is not UNKNOWN for v in values):
                what = "launched with PDL" if launch else "this kernel lets the next one start early; harmless while no launch uses PDL"
                self.report("pdl", where, f"{what}: {text}", op, a, "error" if launch else "warn")
        default = self.registry.get("pdl_default_on", {}).get(s["call"])
        if default and a in default["arch"] and not stated:
            off = default.get("env", {})               # settings that keep it off
            if not off or any(self.eval[a].env.get(name) != value for name, value in off.items()):
                self.report("pdl", where, f"this function turns PDL on by itself: {default['reason']}", op, a)

    def pdl_arguments(self, s, a):
        """(argument name or None if it can be any, its tree, possible values) of the arguments that can switch PDL"""
        ev, module, unit = self.eval[a], self.engine.modules[s["file"]], s["unit"]
        for k in s.get("keywords") or ():
            if k.arg is None:
                values = ev.entries(module, unit, k.value, _PDL.search)
                if values:
                    yield None, k, values
            elif _PDL.search(k.arg):
                yield k.arg, k, [ev.value(module, unit, k.value)]

    def pdl_not_reviewed(self, s, argument, a):
        """None if a reviewer has followed this argument to where it is made (`pdl_off`): the functions on that way must be unchanged, and
        the switch that turns PDL off, if there is one, must have its value. Else the reason why it is not known."""
        text, module = normalised(argument), self.engine.modules[s["file"]]
        for p in self.registry.get("pdl_off", ()):
            if (p["file"], p["func"]) == (s["file"], s["func"]) and any(normalised(expression(t)) == text for t in p["arguments"]):
                guard = self.guard(p.get("guard"))
                changed = [f"{f['file']}:{f.get('func', '*')}" for f in p["follows"] if self.function_print(f) != f["fingerprint"]]
                if changed:
                    return f"PDL dependency changed, {', '.join(changed)} has changed since"
                if guard and self.guard_value(guard, self.eval[a]) != guard["value"]:
                    return f"the guard `{guard['code']}` ({guard['file']}:{guard['line']}) no longer switches it off"
                return None
        return f"`{short(self.eval[a].unknown_part(module, s['unit'], argument.value))}` cannot be evaluated"

    def function_print(self, f):
        """fingerprint of a function, or of a whole file, as it is in the tree"""
        module = self.engine.modules.get(f["file"])
        unit = module and (next((n for q, n in module.units if q == f["func"]), None) if "func" in f else module.tree)
        return unit and fingerprint(unit)

    # -- kernels ----------------------------------------------------------------------------------------------------
    def kernel(self, k):
        where = f"{k['file']}:{k['name']}"
        if k["plan_op"]:
            self.defined(k["plan_op"])
        if (k.get("attrs") or {}).get("pdl") is not False:
            self.report("pdl", where, "the registry entry does not say pdl: false", k["plan_op"])
        for l in k["launch_sites"] if _groups(k["arch"]) & set(self.archs) else ():       # with --arch the launches for other GPUs are not looked for
            if (id(k), id(l)) not in self.launched:
                self.report("missing", f"{l['file']} {l['func']}", f"no launch of {k['name']} here", k["plan_op"])
        if k["lang"] in PACKAGES:
            return                                     # its source is not part of the engine
        now = self.kernel_print(k)
        if now is None and self.wheel("absent", k["file"]):
            return None                                # said once, in other_code
        if now is None:
            return self.report("missing", where, "no such file in the engine, or the kernel is not in this file", k["plan_op"])
        if k.get("fingerprint") is None:
            self.report("no_fingerprint", where, "a change of the kernel would not be noticed", k["plan_op"], severity="warn")
        elif k["fingerprint"] != now:
            self.report("changed", where, f"the kernel, or code it uses, has changed; registered {k['fingerprint']}, now {now}", k["plan_op"])

    def kernel_print(self, k):
        """fingerprint of a registered kernel as it is in the tree, or None"""
        if not k["file"].endswith(".py"):              # C source of a package that is built ahead of time
            text = self.ahead_of_time(k["file"])
            return c_fingerprint(text) if text and k["name"] in c_kernels(text) else None
        module = self.engine.modules.get(k["file"])
        if module is None or k["name"] not in (self.natives(module) if k["lang"] in NATIVE else {q for q, _ in module.units} | set(module.kernels)):
            return None
        return self.native_print(module) if k["lang"] in NATIVE else kernel_fingerprint(self.engine, module, k["name"])

    def ahead_of_time(self, rel):
        return self.engine.native_text(rel) if os.path.isfile(os.path.join(self.engine.root, rel)) else ""

    _native = _print = None

    def natives(self, module):
        self._native = self._native or {}
        if module.rel not in self._native:
            self._native[module.rel] = native_kernels(self.engine, module)
        return self._native[module.rel]

    def native_print(self, module):
        self._print = self._print or {}
        if module.rel not in self._print:
            self._print[module.rel] = native_fingerprint(self.engine, module)
        return self._print[module.rel]

    def native_modules(self):
        """CUDA / HIP text: a kernel that is not registered, and PDL that is switched inside C"""
        whole = {f["file"] for f in self.registry.get("files", ())}
        known = {(k["file"], k["name"]) for k in self.registry["kernels"]}
        live = {k["file"] for k in self.kernels}
        for rel, module in self.files.items():
            if rel in whole:
                continue
            for name in self.natives(module):
                if (rel, name) not in known:
                    self.report("unregistered", f"{rel}:{name}", "a CUDA / HIP kernel that is not in the registry")
            if rel in live:
                files = [f for f in self.engine.native_files(module) if not self.only_defines_pdl(f)]
                self.c_gate(rel, module, c_text(module) + "\n".join(self.engine.native_text(f) for f in files))
        for rel in sorted(f for f in live if not f.endswith(".py")):
            self.c_gate(rel, None, self.ahead_of_time(rel))

    def only_defines_pdl(self, rel):
        """a header that offers launches with PDL and starts none itself; reviewed, and unchanged since"""
        return any(d["file"] == rel and d["fingerprint"] == c_fingerprint(self.engine.native_text(rel)) for d in self.registry.get("pdl_definitions", ()))

    def c_gate(self, rel, module, text):
        """PDL that is switched in C text: `pdl_gates` of the registry names the switches, and every one must be off"""
        gate = self.registry.get("pdl_gates", {}).get(rel)
        if not _PDL_LAUNCH.search(text) and not _RELEASE.search(text):
            return
        if gate is None:
            if _PDL_LAUNCH.search(text):
                return self.report("pdl", rel, "the C text can launch a kernel with PDL, and no switch is registered for it")
            if any(_WRITE.search(_rest_of_function(text, m.end())) for m in _RELEASE.finditer(text)):
                return self.report("pdl", rel, "a kernel releases the next one before its last write, and no switch is registered for it")
            return self.report("pdl", rel, "a kernel releases the next one after its last write; harmless while no launch uses PDL", severity="warn")
        for a in self.archs:
            on = [v for v in gate.get("env", ()) if self.eval[a].env.get(v, "0") not in ("", "0")]
            on += [f"`{g['code']}` in {g['func']}" for g in map(self.guard, gate.get("guards", ())) if self.guard_value(g, self.eval[a]) != g["value"]]
            for v in on:
                self.report("pdl", rel, f"{v} is on, or not known: the CUDA / HIP text releases the next kernel early", arch=a)

    # -- calls out of the scanned files --------------------------------------------------------------------------------
    def outside(self):
        """Functions of unscanned files that hold sites and are named in reachable scanned code. One step only. The review of such a
        function is about the places that call it, so a new caller is an error too."""
        if self.registry.get("scope") is None:
            return
        entries, used = self.registry.get("outside", ()), set()
        for (rel, name), (held, callers) in sorted(self.outside_calls().items()):
            where = f"{rel}:{name}"
            hits = self.outside_entries(rel, name)
            used |= set(hits)
            for caller, line in sorted(callers.items()):
                i = next((i for i in hits if caller in entries[i].get("callers", [caller])), None)
                if i is None:
                    self.report("outside", where, f"called from {caller} (line {line}), without a registered mapping to the external operation {held}")
                    continue
                guard = self.guard(entries[i].get("guard"))
                for a in self.archs if guard else ():
                    value = self.guard_value(guard, self.eval[a])
                    if value is None or value != guard["value"] and not (value is UNKNOWN and guard.get("assume")):
                        self.report("guard", where, f"the guard `{guard['code']}` ({guard['file']}:{guard['line']}) no longer switches it off", arch=a)
        for i, e in enumerate(entries):
            if i not in used and self.tier in e.get("tier", [self.tier]) and not self.one_group:     # another GPU type may call it
                self.report("missing", f"{e['file']}:{e.get('func', '*')}", "registered as called from the scanned code, but no such call was found", severity="warn")

    def outside_entries(self, rel, name):
        return [i for i, e in enumerate(self.registry.get("outside", ())) if self.tier in e.get("tier", [self.tier])
                and fnmatch.fnmatchcase(rel, e["file"]) and fnmatch.fnmatchcase(name, e.get("func", "*"))]

    def outside_calls(self):
        """{(file, function): (some of its sites, {"file:function" that calls it: line})}"""
        inside = set(self.files) - {f["file"] for f in self.registry.get("files", ())}
        mentions, sites, out = {}, {}, {}
        for rel in sorted(inside):
            for func, unit, node, path, target, name in calls_out(self.engine, self.files[rel], inside):
                mentions.setdefault((target.rel, name), []).append((rel, func, unit, node, path))
        for (rel, name), places in mentions.items():
            if rel not in sites:
                sites[rel] = scan_module(self.engine, self.engine.modules[rel])
            held = sorted({s["call"] for s in sites[rel] if (s["func"] + ".").startswith(name + ".")})
            if not held and name not in self.engine.modules[rel].kernels:
                continue
            callers = {}
            for file, func, unit, node, path in places:
                key = f"{file}:{func}"
                if key not in callers and any(self.eval[a].reachable(self.files[file], unit, path) is not False for a in self.archs):
                    callers[key] = node.lineno
            if callers:
                out[rel, name] = ", ".join(held[:4]), callers
        self.stats["outside"] = len(out)
        return out

    # -- proposals ---------------------------------------------------------------------------------------------------
    def hint(self, s):
        """for the person who reviews; it is never used as a decision"""
        module, notes = self.engine.modules[s["file"]], []
        for a in self.archs:
            b = self.eval[a].blocker(module, s["unit"], s["path"])
            if b is not None:
                notes.append(f"on {a} `{short(b)}` (line {b.lineno}) seems to switch it off")
        ops = {k["plan_op"] for k in self.registry["kernels"] for name in s.get("kernels") or () if name.split(":")[-1] in (k["name"], *k.get("entry", ()))}
        ops |= {e.get("plan_op") for e in self.registry["torch_sites"] if (e["file"], e["func"], e["call"]) == (s["file"], s["func"], s["call"])}
        notes += [f"elsewhere {o}" for o in sorted(ops - {None})]
        return "not in the registry" + (": " + "; ".join(notes) if notes else "")

    def propose(self):
        """entries for sites that are new or changed. The disposition is always "unknown": a reviewer has to decide it."""
        self.scan()
        self.index()
        out = []
        for s in self.sites:
            entry = self.torch.get((s["file"], s["func"], s["call"], s["n"]))
            kernels, open_ = self.kernel_cases(s, self.archs)
            old = {entry["fingerprint"]} if entry else {l.get("fingerprint") for _, l in sum(kernels.values(), [])} if not open_ else {""}
            if old - {None, s["fingerprint"]}:
                was = f"was {entry['disposition'] if entry else 'a registered launch'}, the function has changed; " if old != {""} else ""
                out.append(dict(file=s["file"], func=s["func"], call=s["call"], n=s["n"], line=s["line"], fingerprint=s["fingerprint"],
                                tier=[self.tier], disposition="unknown", plan_op=None, reason=was + self.hint(s), text=s["text"]))
        return out


def _rest_of_function(text, at):
    """the C text from `at` to the next closing brace in column 0"""
    end = text.find("\n}", at)
    return text[at:] if end < 0 else text[at:end]


def _like(line, pattern):
    """a line of the code table against a pattern in which only * is special"""
    return re.fullmatch(".*".join(map(re.escape, pattern.split("*"))), line, re.S) is not None


def check(root, registry=REGISTRY, tier="xv", arch=None, gpus=None, env=None):
    """report of the check (format: DESIGN.md). arch: only one GPU group (sm90, sm80, other, amd); default: all that the tier supports.
    gpus: how many GPUs share a model. env: settings of the server that the preset does not make."""
    return _Check(root, load(registry), tier, arch, gpus, env).run()


def store(root, registry, patterns):
    """put the present hashes of the named code into the table beside the registry file; returns the patterns that name nothing"""
    stored = load(registry)
    engine = Engine(root)
    scope = [rel for rel in engine.modules if any(fnmatch.fnmatchcase(rel, p) for p in stored["scope"])]
    table, idle = accept(stored.get("code") or {}, build(engine, scope), patterns)
    with open(code_path(registry), "w", encoding="utf-8") as f:
        f.write(json.dumps(table, indent=0, sort_keys=True).replace('",\n"', '", "') + "\n")
    return idle


def main(argv=None):
    p = argparse.ArgumentParser(prog="samepath-check source", description="Check the engine source against the registry.")
    p.add_argument("engine", nargs="?", default=os.environ.get("SAMEPATH_ENGINE"), help="checkout or `sglang` package (default: $SAMEPATH_ENGINE)")
    p.add_argument("--tier", required=True, choices=["xv", "family"])
    p.add_argument("--registry", default=REGISTRY)
    p.add_argument("--arch", choices=["sm90", "sm80", "other", "amd"])
    p.add_argument("--gpus", type=int, metavar="N", help="GPUs that share one model (tensor parallelism)")
    p.add_argument("--env", nargs="+", default=[], metavar="NAME=VALUE", help="settings of the server that differ from the preset")
    p.add_argument("--propose", action="store_true", help="print entries for new and changed sites, to be decided by a reviewer")
    p.add_argument("--accept", nargs="+", metavar="FILE[:NAME]", help="the caller states that this code was read: store its present hash (* and ? allowed). "
                   "Decisions about sites stay as they are")
    a = p.parse_args(argv)
    if not a.engine:
        p.error("no engine: give a path or set SAMEPATH_ENGINE")
    if any("=" not in x for x in a.env):
        p.error("--env takes NAME=VALUE")
    if a.accept:
        idle = store(a.engine, a.registry, a.accept)
        print("\n".join(f"error: nothing in the engine or the table is called {x}" for x in idle) or "stored", file=sys.stderr if idle else sys.stdout)
        return 1 if idle else 0
    if a.propose:
        entries = _Check(a.engine, load(a.registry), a.tier, a.arch).propose()
        print("[" + ",\n ".join(json.dumps(e) for e in entries) + "]")
        return 1 if entries else 0
    report = check(a.engine, a.registry, a.tier, a.arch, a.gpus, dict(x.split("=", 1) for x in a.env))
    print(json.dumps(report, indent=1))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
