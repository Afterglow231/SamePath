"""Load, validate, fingerprint and render the numerical plan.
Invalid entries raise PlanError before any dependent check runs."""
import argparse
import functools
import hashlib
import importlib
import json
import math
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TIERS = ("xv", "family")
# What each reduction must state besides its kind. Without it the order of the additions is not defined.
REDUCTION_NEEDS = {"exact_int": ("group",), "exact_fixed_point": ("fraction_bits",), "fma_chain": ("order",), "fixed_tree": ("tree",),
                   "compiler_tree": ("order",), "hardware_chain": ("group", "order"), "none": ()}
# A rounding to a format makes a value of that format; truncation makes an integer.
ROUND_DTYPES = {"rn_fp32": ("fp32",), "rn_fp64": ("fp64",), "rn_bf16": ("bf16",), "trunc": ("int32", "int64"), "host_libm": ("fp64",), "gpu_libm": ("fp64",)}
HARDWARE_ROUNDS = ("hardware", "gpu_libm")
# The fields that say what is computed. Titles, notes, limits, history and file names are not numerics.
NUMERIC_FIELDS = ("op", "kind", "tier", "version", "params", "uses", "inputs", "outputs", "steps", "reduction")


class PlanError(ValueError):
    """The plan is malformed, or a name in it does not exist."""


# ------------------------------------------------------------------------------------------------------------ validation
_TYPES = {"object": dict, "array": list, "string": str, "boolean": bool, "null": type(None)}
_KEYWORDS = {"$ref", "$defs", "title", "type", "enum", "pattern", "minLength", "minItems", "uniqueItems", "items", "required", "properties", "additionalProperties"}


def _is_type(value, name):
    if name == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if name == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    return isinstance(value, _TYPES[name])


def schema_errors(value, schema, root, where="plan"):
    """The part of JSON Schema that schema.json uses. Returns a list of messages. A keyword it does not know is an error."""
    if "$ref" in schema:
        return schema_errors(value, root["$defs"][schema["$ref"].removeprefix("#/$defs/")], root, where)
    unknown = set(schema) - _KEYWORDS
    if unknown:
        raise PlanError(f"schema.json uses {sorted(unknown)}, which this validator does not know")
    if "enum" in schema and value not in schema["enum"]:
        return [f"{where}: {value!r} is not one of {schema['enum']}"]
    if "type" in schema:
        names = schema["type"] if isinstance(schema["type"], list) else [schema["type"]]
        if not any(_is_type(value, n) for n in names):
            return [f"{where}: expected {' or '.join(names)}, got {type(value).__name__}"]
    out = []
    if isinstance(value, str):
        if len(value) < schema.get("minLength", 0):
            out.append(f"{where}: empty text")
        if "pattern" in schema and not re.search(schema["pattern"], value):
            out.append(f"{where}: {value!r} does not match {schema['pattern']}")
    elif isinstance(value, list):
        if len(value) < schema.get("minItems", 0):
            out.append(f"{where}: needs at least {schema['minItems']} item(s)")
        if schema.get("uniqueItems") and len({json.dumps(v, sort_keys=True) for v in value}) != len(value):
            out.append(f"{where}: repeated item")
        for i, v in enumerate(value):
            out += schema_errors(v, schema.get("items", {}), root, f"{where}[{i}]")
    elif isinstance(value, dict):
        known = schema.get("properties", {})
        out += [f"{where}: missing field {k!r}" for k in schema.get("required", ()) if k not in value]
        if schema.get("additionalProperties") is False:
            out += [f"{where}: unknown field {k!r}" for k in value if k not in known]
        for k, v in value.items():
            if k in known:
                out += schema_errors(v, known[k], root, f"{where}.{k}")
    return out


def _numbers_ok(value):
    if isinstance(value, dict):
        return all(_numbers_ok(v) for v in value.values())
    if isinstance(value, list):
        return all(_numbers_ok(v) for v in value)
    return not isinstance(value, float) or math.isfinite(value)


def _reduction_errors(r, where):
    out = [f"{where}: kind {r['kind']!r} must state {k!r}" for k in REDUCTION_NEEDS[r["kind"]] if k not in r]
    return out + (_reduction_errors(r["then"], where + ".then") if "then" in r else [])


def _number(version):
    return int(version.split("-", 1)[1])


def entry_errors(e, where):
    """The rules between fields that a schema cannot express"""
    out = []
    for i, s in enumerate(e["steps"]):
        at = f"{where}.steps[{i}]"
        if s.get("hw", False) != (s["round"] in HARDWARE_ROUNDS):
            out.append(f"{at}: hw must be true exactly when round is one of {HARDWARE_ROUNDS}")
        if s["dtype"] not in ROUND_DTYPES.get(s["round"], (s["dtype"],)):
            out.append(f"{at}: round {s['round']} cannot give {s['dtype']}")
        out += [f"{at}: {f} is not listed in uses" for f in s.get("fn", ()) if f not in e.get("uses", ())]
    named = {f for s in e["steps"] for f in s.get("fn", ())}
    out += [f"{where}: uses {f}, but no step names it" for f in e.get("uses", ()) if f not in named]
    out += _reduction_errors(e["reduction"], where + ".reduction")
    hardware = any(s.get("hw") for s in e["steps"])
    if e["reduction"]["kind"] in ("hardware_chain", "compiler_tree") and e["tier"] == "xv":
        out.append(f"{where}: the xv tier fixes every reduction; {e['reduction']['kind']} does not")
    if hardware and e["ref"] is not None and "ref_note" not in e:
        out.append(f"{where}: a reference for an entry with hardware steps needs ref_note: what can it not reproduce?")
    if e["ref"] is None and "ref_note" not in e:
        out.append(f"{where}: ref is null, ref_note must say why")
    if not _numbers_ok(e):
        out.append(f"{where}: a number is not finite")
    # version
    if not e["version"].startswith(e["tier"] + "-"):
        out.append(f"{where}: version {e['version']} does not name the tier {e['tier']}")
    changes = [_number(h["version"]) for h in e.get("history", ())]
    if changes != sorted(set(changes)):
        out.append(f"{where}: history is not in order of version")
    if changes and changes[-1] != _number(e["version"]):
        out.append(f"{where}: the last change in history belongs to version {changes[-1]}, the entry has {e['version']}")
    if not e["source"] and "source_note" not in e:
        out.append(f"{where}: no source, source_note must say why")
    # rules
    if e.get("kind", "operator") == "function":
        if not e["op"].startswith("fn_") or e["graph_rules"]:
            out.append(f"{where}: a function is named fn_... and has no graph rules")
    elif e["op"].startswith("fn_") or not e["graph_rules"]:
        out.append(f"{where}: an operator needs at least one graph rule and no fn_ name")
    return out


def plan_errors(entries, where=None):
    """The rules between entries: names are unique, and every function an entry uses exists in its tier"""
    out, seen = [], {}
    for i, e in enumerate(entries):
        at = where[i] if where else f"entry {i}"
        key = (e["op"], e["tier"])
        if key in seen:
            out.append(f"{at}: {key} is also defined in {seen[key]}")
        seen[key] = at
    for i, e in enumerate(entries):
        out += [f"{where[i] if where else f'entry {i}'}: uses {f}, which the {e['tier']} tier does not define" for f in e.get("uses", ()) if (f, e["tier"]) not in seen]
    return out


def _no_repeated_keys(pairs):
    d = dict(pairs)
    if len(d) != len(pairs):
        raise PlanError(f"repeated key in {[k for k, _ in pairs]}")
    return d


def read_json(path):
    def constant(name):
        raise PlanError(f"{path}: {name} is not allowed")
    try:
        return json.loads(Path(path).read_text(encoding="ascii"), object_pairs_hook=_no_repeated_keys, parse_constant=constant)
    except (UnicodeDecodeError, json.JSONDecodeError) as err:
        raise PlanError(f"{path}: {err}") from None


def load_dir(directory):
    """All entries of directory/*.json, validated. Raises PlanError with every problem found."""
    schema, entries, where, errors = read_json(HERE / "schema.json"), [], [], []
    files = sorted(Path(directory).glob("*.json"))
    if not files:
        raise PlanError(f"no plan files in {directory}")
    for f in files:
        data = read_json(f)
        bad = schema_errors(data, schema, schema, f.name)
        if bad:   # the other rules read fields that may be missing here
            errors += bad
            continue
        for i, e in enumerate(data):
            at = f"{f.name}[{i}] {e['op']}/{e['tier']}"
            errors += entry_errors(e, at)
            entries.append(e)
            where.append(at)
    errors += plan_errors(entries, where)
    if errors:
        raise PlanError(f"{len(errors)} problem(s) in the plan:\n  " + "\n  ".join(errors))
    return entries


@functools.lru_cache(maxsize=1)
def load():
    """The entries of this package, validated once. Do not change them."""
    return tuple(load_dir(HERE / "ops.d"))


# ------------------------------------------------------------------------------------------------------------ look up
def _select(tier, kind):
    if tier is not None and tier not in TIERS:
        raise PlanError(f"unknown tier {tier!r}; the tiers are {TIERS}")
    return [e for e in load() if tier in (None, e["tier"]) and e.get("kind", "operator") == kind]


def operators(tier=None):
    """Entries that kernels and graph nodes map to"""
    return _select(tier, "operator")


def functions(tier=None):
    """Entries for the math functions that operators use (exp2, reciprocal, ...)"""
    return _select(tier, "function")


def get(op, tier="xv"):
    for e in load():
        if (e["op"], e["tier"]) == (op, tier):
            return e
    raise KeyError(f"the plan has no entry {op!r} for the {tier} tier")


def has(op, tier="xv"):
    return any((e["op"], e["tier"]) == (op, tier) for e in load())


def graph_rules():
    return sorted({r for e in load() for r in e["graph_rules"]})


def compiled_rules():
    return sorted({r for e in load() for r in e["compiled_rules"]})


def version(tier="xv"):
    """The newest version of the tier's operators: the name of the plan as a whole"""
    return max((e["version"] for e in _select(tier, "operator") + _select(tier, "function")), key=_number)


def numeric_content(e):
    """The part of an entry that decides output bits. The words of a step count, its note does not."""
    c = {k: e[k] for k in NUMERIC_FIELDS if k in e}
    c["steps"] = [{k: v for k, v in s.items() if k != "note"} for s in e["steps"]]
    return c


def hash_entries(entries):
    entries = sorted((numeric_content(e) for e in entries), key=lambda e: (e["tier"], e["op"]))
    return hashlib.sha256(json.dumps(entries, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def plan_hash(tier="xv"):
    """sha256 over the numeric content of a tier. Two plans with one hash prescribe the same operations."""
    return hash_entries(_select(tier, "operator") + _select(tier, "function"))


def resolve(ref):
    """The reference function that `module:function` names. PlanError if there is none."""
    module, name = ref.split(":")
    try:
        f = getattr(importlib.import_module(module), name)
    except (ImportError, AttributeError) as err:
        raise PlanError(f"{ref}: {err}") from err
    if not callable(f):
        raise PlanError(f"{ref} is not a function")
    return f


# ------------------------------------------------------------------------------------------------------------ Markdown
def _tensors(ts):
    return ", ".join(f"{t['name']} {t['dtype']} [{', '.join(map(str, t['shape']))}]" for t in ts)


def _reduction(r):
    extra = ", ".join(f"{k} {v}" for k, v in r.items() if k not in ("kind", "then"))
    text = r["kind"] + (f" ({extra})" if extra else "")
    return text + ("; then " + _reduction(r["then"]) if "then" in r else "")


def _cell(text):
    return str(text).replace("|", "\\|")


def _row(*cells):
    return "| " + " | ".join(_cell(c) for c in cells) + " |"


def markdown(tier=None):
    """One overview table per tier, then the ordered steps of every operator"""
    out = []
    for t in TIERS if tier is None else (tier,):
        ops, fns = operators(t), functions(t)
        out += [f"# Numerics plan, tier `{t}`, version {version(t)}", "", f"{len(ops)} operators, {len(fns)} functions, hash `{plan_hash(t)[:16]}`.", "",
                _row("operator", "inputs", "output", "reduction", "bits of", "reference"), _row(*["---"] * 6)]
        for e in ops + fns:
            out.append(_row(f"`{e['op']}`", _tensors(e["inputs"]), _tensors(e["outputs"]), _reduction(e["reduction"]), e["version"], f"`{e['ref']}`" if e["ref"] else "none"))
        out.append("")
        for e in ops + fns:
            out += [f"## `{e['op']}` ({e['version']})", ""] + ([e["title"], ""] if "title" in e else [])
            out += [_row("step", "operation", "result", "rounding"), _row(*["---"] * 4)]
            out += [_row(i + 1, s["do"] + (f" ({s['note']})" if "note" in s else ""), s["dtype"], s["round"]) for i, s in enumerate(e["steps"])]
            out += [""] + [f"- limit: {x}" for x in e.get("limits", ())]
            out += [f"- without a reference: {e['ref_note']}"] if e["ref"] is None else [f"- reference: {e['ref_note']}"] if "ref_note" in e else []
            out += [f"- not in the GPU engine: {e['source_note']}"] if "source_note" in e else []
            out += [f"- {h['version']}: {h['change']}" for h in e.get("history", ())] + [""]
    return "\n".join(out)


def main(argv=None):
    p = argparse.ArgumentParser(prog="samepath-check plan", description="Print or validate the numerics plan.")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--md", action="store_true", help="the plan as Markdown")
    g.add_argument("--hash", action="store_true", help="version and hash of every tier")
    g.add_argument("--validate", action="store_true", help="validate every entry and resolve every reference function")
    g.add_argument("--json", metavar="OP", help="one entry as JSON")
    p.add_argument("--tier", choices=TIERS)
    a = p.parse_args(argv)
    try:
        tiers = (a.tier,) if a.tier else TIERS
        if a.md:
            print(markdown(a.tier))
        elif a.hash:
            for t in tiers:
                print(t, version(t), plan_hash(t))
        elif a.json:
            print(json.dumps(get(a.json, a.tier or "xv"), indent=1))
        else:
            entries = [e for e in load() if e["tier"] in tiers]
            for e in entries:
                if e["ref"]:
                    resolve(e["ref"])
            print(f"{len(entries)} entries valid, {sum(e['ref'] is not None for e in entries)} reference functions found")
    except (PlanError, KeyError) as err:
        print(f"error: {err.args[0]}", file=sys.stderr)
        return 1
    return 0

