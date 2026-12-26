"""Inspect generated arithmetic and launch instructions.

Read PTX, SASS, AMD assembly and optimized HLO. Match instruction classes to
the tier and operator plan, then compare counts across compiler stages. Supply
the complete build directory to associate IR, metadata and machine code.

Counts identify changes in precision and fusion. Output fixtures cover operand
order and indexing. Division and special-function expansion can add instructions
between PTX and SASS. The report identifies excluded comparisons, opaque calls
and assembly-only coverage. Validate launch options with early-launch and runtime."""
import argparse
import collections
import concurrent.futures
import fnmatch
import glob
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from typing import NamedTuple

HERE = os.path.dirname(os.path.abspath(__file__))
REGISTRY = os.path.join(os.path.dirname(HERE), "registry", "sglang.json")

# ---------------------------------------------------------------------------------------------------------------------
# Kinds and rules
# ---------------------------------------------------------------------------------------------------------------------

KINDS = {
    "tc_int8": "matrix instruction on int8",
    "tc_bf16": "matrix instruction bf16 x bf16 -> fp32",
    "tc_fp32": "AMD matrix instruction fp32 x fp32 -> fp32",
    "tc_tf32": "matrix instruction on tf32",
    "tc_float": "matrix instruction on fp16 or fp8",
    "contracted": "fused operation that the source did not write",
    "contracted_exact": "fused operation that the source did not write, with the same bits as the separate ones: its product is exact (times a power of two; only an overflow could show), or it adds x*y to x*y",
    "fusible": "unrounded multiply feeding an unrounded add: ptxas may fuse them",
    "unqualified": "add / multiply without rounding modifier (no multiply feeds an add)",
    "split": "multiply-add that rounds twice, or a fused operation that the assembler took apart",
    "approx": "approximate function of the hardware",
    "div": "correctly rounded division or root",
    "directed": "rounding other than to nearest",
    "modified": "result changed by a modifier of the instruction: clamped to [0, 1], doubled or halved",
    "half": "arithmetic in fp16, bf16 or a smaller type",
    "fp8": "conversion to a float of 8 bits or fewer",
    "tf32": "conversion to tf32 (11 significant bits)",
    "ftz": "subnormals flushed to zero",
    "ftz_floor": "rounding to an integer that takes a subnormal input for zero: floor(-tiny) is 0 instead of -1",
    "float_atomic": "atomic add on floats",
    "float_reduce": "sum of floats in an order the program does not fix",
    "rewritten": "arithmetic replaced by other arithmetic",
    "unnamed": "float arithmetic that no single operation of the program claims: the compiler may have made it",
    "pdl_launch": "compiled for a launch that may overlap the kernel in front (launch_pdl=True)",
    "launch_unknown": "nothing says whether the launch may overlap the kernel in front",
    "pdl": "launch dependency instruction; without effect unless a launch asks for the overlap",
    "early_release": "write to global memory after the next kernel was allowed to start",
    "early_read": "access to global memory before the wait for the kernel in front",
    "opaque": "machine code that this file does not show",
    "uncompared": "machine code whose arithmetic was not compared with the PTX, because a division or an approximate function brings its own operations",
    "draft": "float arithmetic of the draft model (a draft only proposes tokens; the target model decides)",
    "unknown": "not in the tables",
}
RULES = {
    "no_float_tensor_core": {"tc_bf16", "tc_tf32", "tc_float"},
    "no_fp32_mfma": {"tc_fp32"},                             # one fused step per k as measured on gfx942, but the text cannot show it
    "bf16_tensor_core_only": {"tc_tf32", "tc_float", "tc_fp32"},
    "bf16_or_tf32_tensor_core_only": {"tc_float", "tc_fp32"},
    "no_tensor_core": {"tc_int8", "tc_bf16", "tc_tf32", "tc_float"},
    "no_implicit_contraction": {"contracted", "fusible"},
    "no_exact_contraction": {"contracted_exact"},
    "no_unqualified_rounding": {"unqualified"},
    "no_split_fma": {"split"},
    "no_approx_math": {"approx"},
    "no_ftz": {"ftz"},
    "no_ftz_floor": {"ftz_floor"},
    "round_to_nearest": {"directed"},
    "no_half_arithmetic": {"half", "fp8", "tf32"},
    "no_result_modifier": {"modified"},
    "no_float_atomic": {"float_atomic"},
    "no_float_reduce": {"float_reduce"},
    "no_float_rewrite": {"rewritten", "unnamed"},
    "no_pdl_launch": {"pdl_launch", "launch_unknown"},
    "no_pdl": {"pdl"},
    "no_early_release": {"early_release"},
    "no_early_read": {"early_read"},
    "no_opaque_code": {"opaque"},
    "no_uncompared_code": {"uncompared"},
    "no_draft_arithmetic": {"draft"},
    "known_instruction": {"unknown"},
}
EXCEPTIONS = {"allow_directed_rounding": "round_to_nearest"}   # every other exception allow_X takes away the rule no_X
# Rules of a tier for every kernel. A rule that a plan operator names is always an error.
TIER_RULES = {
    "xv": {
        "no_float_tensor_core": "error", "no_fp32_mfma": "error", "no_implicit_contraction": "error", "no_split_fma": "error",
        "no_approx_math": "error", "round_to_nearest": "error", "no_half_arithmetic": "error", "no_float_atomic": "error",
        "no_float_reduce": "error", "no_float_rewrite": "error", "no_pdl_launch": "error", "no_early_release": "error",
        "no_early_read": "error", "no_opaque_code": "error", "known_instruction": "error",
        "no_unqualified_rounding": "warn", "no_ftz": "warn", "no_ftz_floor": "warn", "no_draft_arithmetic": "warn",
        "no_pdl": "warn", "no_exact_contraction": "warn", "no_result_modifier": "warn", "no_uncompared_code": "warn",
    },
    # One GPU family: hardware approximations, fusion and the vendor's libm (log1p rounds toward zero inside) give the same bits on
    # every run of one kernel. Plan operators on bf16 weights name bf16_tensor_core_only; the small fp32 products of Gated
    # DeltaNet use tf32. No sum may depend on timing.
    "family": {
        "bf16_or_tf32_tensor_core_only": "error", "no_float_atomic": "error", "no_pdl_launch": "error",
        "no_early_release": "error", "no_early_read": "error", "no_opaque_code": "error", "known_instruction": "error",
        "round_to_nearest": "warn", "no_implicit_contraction": "warn", "no_draft_arithmetic": "warn", "no_pdl": "warn",
    },
}


# A kernel that only the draft model launches proposes tokens and decides none, so its arithmetic is free. How it is launched is not: an
# early start or a late write would disturb the target model's kernels around it.
DRAFT_RULES = {"no_pdl_launch", "no_early_release", "no_early_read", "no_pdl", "no_opaque_code", "known_instruction"}


def rules_for(tier, op_rules=()):
    """{rule: severity} for one kernel. allow_X among the operator's rules removes no_X (a stated exception)."""
    rules, off = dict(TIER_RULES[tier]), []
    for r in op_rules:
        if r in RULES:
            rules[r] = "error"
        else:
            off.append(EXCEPTIONS.get(r, "no_" + r[len("allow_"):] if r.startswith("allow_") else ""))
            if off[-1] not in RULES:
                raise ValueError(f"unknown compiled rule {r!r}")
    return {r: s for r, s in rules.items() if r not in off}


class Build(NamedTuple):
    """one compiled kernel"""
    name: str
    isa: str
    where: str
    arch: str
    kinds: dict          # {(kind, instruction): count}
    error: str = ""      # why the file could not be read
    source: tuple = ()   # names of the source files, from the debug information
    notes: tuple = ()    # (name, text) of what could not be looked at; each becomes a warning


# ---------------------------------------------------------------------------------------------------------------------
# PTX
# ---------------------------------------------------------------------------------------------------------------------

_HALF = {"f16", "f16x2", "bf16", "bf16x2"}
_TF32 = {"tf32", "tf32x2"}
_FP8 = {t + x for t in ("e4m3", "e5m2", "e2m1", "e2m3", "e3m2", "ue8m0") for x in ("", "x2", "x4")}
_FLOAT = {"f32", "f32x2", "f64"} | _HALF | _TF32 | _FP8
_INT8 = {"s8", "u8", "s4", "u4", "b1"}
_INT = re.compile(r"[subi](4|8|16|32|64|128|1024)(x2|x4)?")
_FLOATISH = re.compile(r"(b?f|tf|u?e)\d+\w*")                # looks like a float type, known or not
_DIRECTED = {"rz", "rm", "rp", "rna"}
_TO_INTEGER = {"rni", "rzi", "rmi", "rpi"}
# instructions that never touch a float value, from the table of contents of the PTX manual
_PTX_PLAIN = set("""addc subc madc mul24 mad24 sad rem popc clz bfind fns brev bfe bfi szext bmsk dp4a dp2a and or xor not cnot
lop3 shf shl shr prmt prefetch prefetchu applypriority discard createpolicy isspacep cvta mapa getctarank cp bra brx ret exit
bar barrier membar fence vote match activemask elect mbarrier tensormap clusterlaunchcontrol setmaxnreg nanosleep pmevent trap
brkpt alloca stacksave stackrestore movmatrix""".split())
# move, select, compare: exact whatever the type
_PTX_MOVES = set("mov ld ldu st selp slct setp set abs neg min max copysign testp shfl ldmatrix stmatrix".split())
# what the matrix units do besides multiplying
_PTX_MATRIX_PLAIN = {"mma": set(), "wgmma": {"fence", "commit_group", "wait_group"}, "wmma": {"load", "store"},
                     "tcgen05": {"alloc", "dealloc", "relinquish_alloc_permit", "ld", "st", "wait", "cp", "commit"}}
_PTX_CALLS = {"__assertfail", "vprintf", "malloc", "free"}


def ptx_kinds(op):
    """kinds of one PTX instruction name, e.g. fma.rn.ftz.f32 -> {ftz}; an empty set means nothing to report"""
    p = op.replace("::", ".").split(".")
    root, words = p[0], set(p[1:])
    if root in _PTX_MATRIX_PLAIN:
        if words & _PTX_MATRIX_PLAIN[root] and not words & {"mma", "mma_async"}:
            return set()                                     # fences, waits, tensor-memory loads
        if not (root == "mma" or words & {"mma", "mma_async"}):
            return {"unknown"}
        if "kind" in p:                                      # tcgen05: kind::f16 is the 16-bit form (fp16 and bf16 alike)
            return {{"i8": "tc_int8", "f16": "tc_bf16", "tf32": "tc_tf32"}.get(p[p.index("kind") + 1], "tc_float")}
        ab = [x for x in p if x in _FLOAT or x in _INT8 or x in ("s32", "u32")][1:3]      # D, A, B(, C)
        if len(ab) < 2:
            return {"unknown"}
        return {"tc_int8" if set(ab) <= _INT8 else {"bf16": "tc_bf16", "tf32": "tc_tf32"}.get(ab[0] if ab[0] == ab[1] else "", "tc_float")}
    if root == "griddepcontrol":
        return {"pdl"}
    if root == "call" or root in _PTX_PLAIN:                 # the callee is checked in read_ptx
        return set()
    k = {"ftz"} if "ftz" in p else set()
    ftypes = [x for x in p[1:] if _FLOATISH.fullmatch(x)]
    if root in _PTX_MOVES:
        return k if ftypes else set()
    if not ftypes:                                           # integers
        ints = [x for x in p[1:] if _INT.fullmatch(x)]
        return set() if ints and root in ("add", "sub", "mul", "mad", "div", "cvt", "atom", "red", "redux") else {"unknown"}
    if not set(ftypes) <= _FLOAT:
        return {"unknown"}
    rest = words - set(ftypes) - {"ftz"}
    k |= {"directed"} if _DIRECTED & words and root in ("cvt", "add", "sub", "mul", "fma", "mad", "div", "rcp", "sqrt", "rsqrt") else set()
    if root == "cvt":                                        # cvt.<rounding>.<to>.<from>
        to, frm = p[-2], p[-1]
        if not all(x in _FLOAT or _INT.fullmatch(x) for x in (to, frm)) or rest - _DIRECTED - _TO_INTEGER - {"rn", "sat", "satfinite", "relu", to, frm}:
            return {"unknown"}
        if to == frm and rest & _TO_INTEGER:                 # floor, ceil, ...
            return {"ftz_floor"} if "ftz" in p else set()
        return k - (set() if to in _FLOAT else {"directed"}) | ({"fp8"} if to in _FP8 else {"tf32"} if to in _TF32 else set())
    if root in ("atom", "red", "redux"):
        return k | {"float_atomic"} if "add" in p else k if words & {"min", "max", "exch", "cas"} else {"unknown"}
    if root in ("add", "sub", "mul", "fma", "mad"):
        if rest - _DIRECTED - {"rn", "sat"}:
            return {"unknown"}
        # two types (sm_100, PTX 8.6): the first is the result, the 16-bit operands are widened exactly, and the result rounds once
        k |= {"half"} if ftypes[0] not in ("f32", "f32x2", "f64") or (ftypes[0] != "f32" and set(ftypes) & _HALF) else set()
        k |= {"modified"} if "sat" in p else set()
        return k | ({"unqualified"} if not ({"rn"} | _DIRECTED) & words else set())
    if root in ("div", "rcp", "sqrt", "rsqrt"):
        if rest - _DIRECTED - {"rn", "approx", "full"}:
            return {"unknown"}
        return k | ({"approx"} if {"approx", "full"} & words else set() if "directed" in k else {"div"} if "rn" in p else {"unknown"})
    if root in ("ex2", "lg2", "sin", "cos", "tanh"):
        return k | {"approx"}
    return {"unknown"}


_PTX_NOISE = re.compile(r'("(?:[^"\\\n]|\\.)*")|//[^\n]*|/\*.*?\*/', re.S)
_PTX_LINES = re.compile(r'\.(?:loc\s+\d+\s+\d+\s+\d+(?:\s*,\s*function_name\s+[\w$]+(?:\s*\+\s*\d+)?\s*,\s*inlined_at\s+\d+\s+\d+\s+\d+)?'
                        r'|file\s+\d+\s+"[^"\n]*"(?:\s*,\s*\d+\s*,\s*\d+)?)')
_PTX_TOP = re.compile(r"""\s*(?:\.version\s+\d+\.\d+|\.target\s+\w+(?:\s*,\s*\w+)*|\.address_size\s+\d+|\.section\s+[.\w]+\s*\{[^{}]*\}
    |(?P<func>(?:\.\w+\s+)*\.(?P<kind>entry|func)\b\s*(?:\.\w+\s+)*(?:\([^)]*\)\s*)?(?P<name>[\w$%]+)\s*(?:\([^)]*\))?[^{};()]*(?P<open>[{;]))
    |\.(?:"[^"]*"|[^;"])*;)""", re.X)
_PTX_STATEMENT = re.compile(r"""\s*(?:[{}]|(?P<label>[\w$]+)\s*:(?!:)|\.(?P<directive>[a-z]\w*)\b(?P<rest>(?:"[^"]*"|[^;"{}])*);
    |(?:@\s*(?P<pred>!?\s*[\w$%]+)\s+)?(?P<op>[a-z]\w*(?:\s*(?:\.|::)\s*\w+)*)(?P<args>[^;]*);)""", re.X)


class Body(NamedTuple):
    """the statements of one PTX function. A new line means nothing in PTX: only ; { } and labels separate statements."""
    insts: list          # (operation, operands, predicate or "")
    labels: dict         # label -> index of the instruction that follows it
    tables: dict         # label of a .branchtargets list -> labels in it
    bad: list            # text that is no statement


def _ptx_module(text):
    """([(name, "entry" or "func", body text)], what is wrong). Everything must be read up to the end of the file: a file that was cut
    off inside a function or inside the head of one is an error."""
    text = _PTX_LINES.sub(" ", _PTX_NOISE.sub(lambda m: m.group(1) or " ", text))
    out, at = [], 0
    while (m := _PTX_TOP.match(text, at)):
        at = m.end()
        if not m["func"]:
            if re.search(r"\.(entry|func)\b", m.group()):
                break
            continue
        if m["open"] == ";":                                 # declared here, defined elsewhere
            if m["kind"] == "entry":
                return out, f"kernel {m['name']} has no body"
            continue
        depth, start = 1, at
        for b in re.compile(r"[{}]").finditer(text, at):     # a call sequence is a block of its own, sometimes at column 0
            depth += 1 if b.group() == "{" else -1
            if not depth:
                at = b.end()
                break
        if depth:
            return out, f"{m['name']} is cut off"
        out.append((m["name"], m["kind"], text[start:at - 1]))
    rest = text[at:].strip()
    return out, f"cannot read on from: {rest[:60]!r}" if rest else "" if out else "no kernel in this PTX"


def _ptx_body(text):
    body, at, label = Body([], {}, {}, []), 0, ""
    text = text.rstrip()
    while at < len(text):
        m = _PTX_STATEMENT.match(text, at)
        if not m or m["op"] and m["args"].count("{") != m["args"].count("}"):
            body.bad.append(" ".join(text[at:at + 60].split()))
            end = re.compile(r"[;}]").search(text, at)
            at = end.end() if end else len(text)
            continue
        at = m.end()
        if m["label"]:
            label = m["label"]
            body.labels[label] = len(body.insts)
        elif m["directive"] == "branchtargets":
            body.tables[label] = re.findall(r"[\w$]+", m["rest"])
        elif m["op"]:
            body.insts.append((re.sub(r"\s+", "", m["op"]), m["args"].strip(), m["pred"] or ""))
    return body


def _fusible_pairs(insts):
    """adds without rounding modifier that read (through moves and sign changes) the result of such a multiply"""
    mul, pairs = set(), collections.Counter()
    plain = lambda op, roots: op.split(".")[0] in roots and op.split(".")[-1] in _FLOAT and not ({"rn"} | _DIRECTED) & set(op.split("."))
    for _ in range(2):                                       # twice: a loop can carry a product to an earlier line
        pairs.clear()
        for op, args, _ in insts:
            regs = re.findall(r"%\w+", args)
            if not regs:
                continue
            if plain(op, ("mul",)) or (op.split(".")[0] in ("mov", "neg") and mul & set(regs[1:])):
                mul.add(regs[0])
            elif plain(op, ("add", "sub")) and mul & set(regs[1:]):
                pairs[op] += 1
    return pairs


def _writes(insts):
    """register -> what the instructions put into it: the text of a constant, or None for anything else"""
    out = collections.defaultdict(list)
    for op, args, _ in insts:
        a = [x.strip() for x in args.split(",")]
        constant = a[1] if op.startswith("mov.") and len(a) == 2 and a[1][:2] in ("0f", "0d") else None
        for r in re.findall(r"%\w+", args[:args.find("}")] if args.startswith("{") else a[0]):
            out[r].append(constant)
    return out


def _with_constants(insts):
    """instructions with a list of operands, in which registers that hold a constant are replaced by its text (0f3F000000). A register
    holds a constant only if every write to it is that constant: the variable of a loop often starts with one."""
    const = {r: w[0] for r, w in _writes(insts).items() if w[0] and len(set(w)) == 1}
    for op, args, _ in insts:
        a = [x.strip() for x in args.split(",")]
        yield op, a[:1] + [const.get(x, x) for x in a[1:]]


def _constant(text):
    """0f40000000, 0d4000000000000000 (PTX), 2.000000e+00 or 0x4000000000000000 (LLVM IR), -2.328e-10 (SASS) -> float, else None"""
    try:
        form = {"0f": ">f", "0d": ">d", "0x": ">d"}.get(text[:2])
        return struct.unpack(form, bytes.fromhex(text[2:]))[0] if form else float(text)
    except (ValueError, struct.error):
        return None


def _power_of_two(x):
    """k if the float x is +-2^k, else None"""
    m, e = math.frexp(abs(x)) if x is not None and math.isfinite(x) else (0, 0)
    return e - 1 if m == 0.5 else None


def _exact_factor(x):
    """a product with 0, an infinity or +-2^k, k >= 0, has no rounding error (it can only overflow)"""
    if x is None or x == 0 or not math.isfinite(x):
        return x is not None
    k = _power_of_two(x)
    return k is not None and k >= 0


def _harmless(insts):
    """(kind, instruction, new label or None, count) of two forms that the instruction name alone cannot judge: a division by a power
    of two gets the divisor into its label, because the assembled code can settle it; the flushing floor of x + 0.5 is dropped,
    because x + 0.5 is 0 or at least 2^-25 and never subnormal (xv_exp2 rounds like that)."""
    out, once = [], {r for r, w in _writes(insts).items() if len(w) == 1}
    half = {a[0] for op, a in _with_constants(insts) if op == "add.rn.f32" and "0f3F000000" in a[1:] and a[0] in once}
    for op, a in _with_constants(insts):
        if op.startswith("div.") and op.endswith(".f32") and re.fullmatch(r"0f[0-9A-Fa-f]{8}", a[-1]):
            k = _power_of_two(_constant(a[-1]))
            if k is not None and k >= -126:
                out += [(kind, op, f"{op} by {_constant(a[-1]):g}", 1) for kind in ("approx", "div")]
        elif op == "cvt.rmi.ftz.f32.f32" and a[1] in half:
            out.append(("ftz_floor", op, None, 1))
    return out


_SPACES = {"const", "global", "local", "param", "shared", "sreg"}


def _global_memory(op):
    """(reads, writes) global memory. An address without a state space can be a global one."""
    p = op.replace("::", ".").split(".")
    spaces = [x for x in p if x in _SPACES]
    touches = not spaces or "global" in spaces
    if p[0] in ("ld", "ldu"):
        return touches, False
    if p[0] == "st":
        return False, touches
    if p[0] in ("atom", "red"):
        return touches, touches
    if p[0] in ("cp", "tensormap"):                          # cp.async.<to>.<from>
        return spaces[-1:] == ["global"], len(spaces) > 1 and spaces[0] == "global"
    return False, False


def _callee(args):
    """call (result), name, (arguments) -> name"""
    return re.sub(r"^\s*\([^)]*\)\s*,", "", args).split(",")[0].strip()


def _launch_order(body):
    """accesses to global memory on the wrong side of the two launch instructions: a write that some path reaches after
    griddepcontrol.launch_dependents, an access that some path reaches without griddepcontrol.wait. A wait under a predicate is no
    wait, because some threads skip it."""
    insts, end = body.insts, len(body.insts)
    names = [op for op, _, _ in insts]
    every = sorted(set(body.labels.values()))

    def after(i):
        op, args, pred = insts[i]
        root, words = op.split(".")[0], re.findall(r"[\w$%]+", args)
        on = [i + 1] if pred or root not in ("bra", "brx", "ret", "exit") else []
        if root == "bra":
            return on + ([body.labels[words[0]]] if words and words[0] in body.labels else every)
        if root == "brx":
            targets = body.tables.get(words[-1] if words else "", ())
            return on + ([body.labels[t] for t in targets] if targets and set(targets) <= set(body.labels) else every)
        return on

    def reach(start, stop=()):
        seen, todo = set(), list(start)
        while todo:
            i = todo.pop()
            if i < end and i not in seen:
                seen.add(i)
                todo += [] if i in stop else after(i)
        return seen

    kinds = collections.Counter()
    entered = reach([0])
    release = [i for i in entered if names[i] == "griddepcontrol.launch_dependents"]
    for i in reach([j for r in release for j in after(r)]):
        if names[i].split(".")[0] == "call" or _global_memory(names[i])[1]:
            kinds["early_release", names[i]] += 1
    if "griddepcontrol.wait" in names:
        for i in reach([0], {i for i, (op, _, pred) in enumerate(insts) if op == "griddepcontrol.wait" and not pred}):
            if any(_global_memory(names[i])) or names[i].split(".")[0] == "call" and _callee(insts[i][1]) not in _PTX_CALLS:
                kinds["early_read", names[i]] += 1
    return kinds


def _tally(insts, kinds_of):
    c = collections.Counter()
    for op in insts:
        for k in kinds_of(op):
            c[k, op] += 1
    return c


_ROOTS = {"fma": "fma", "mad": "fma", "mul": "mul", "add": "add", "sub": "add", "div": "div", "rcp": "div", "sqrt": "div", "rsqrt": "div"}
_TYPED = ("", ".f64", ".f16", ".bf16")                       # endings of the names in a count: fma is fp32, fma.f64 is fp64


def _typed(what, dtype):
    return what if dtype == "f32" else f"{what}.{dtype}"


def _minus_zeros(insts):
    """{register: widths} for registers that an integer fills with -0.0 in each lane of that width: mov.b32 %r1, -2147450880 is 0x80008000"""
    out, once = {}, {r for r, w in _writes(insts).items() if len(w) == 1}
    for op, args, _ in insts:
        m = re.fullmatch(r"(%\w+)\s*,\s*(-?\d+)", args) if (width := re.fullmatch(r"mov\.[bsu](16|32|64)", op)) else None
        if m and m[1] in once:
            bits = int(width[1])
            out[m[1]] = {lane for lane in (16, 32, 64) if lane <= bits and int(m[2]) % (1 << bits) == sum(1 << i for i in range(lane - 1, bits, lane))}
    return out


def _idle_lanes(insts):
    """{operation: number} of lanes that every reader throws away (mov.b64 {%r1, _}, %rd2). sm_100 packs an odd number of additions like that."""
    c, used = collections.Counter(), collections.defaultdict(set)
    packed = lambda op: re.fullmatch(r"(add|sub|mul|fma)\.[a-z.]*f32x2", op)
    for op, args, _ in insts:
        halves = re.fullmatch(r"\{([^{},]+),([^{},]+)\}\s*,\s*(%\w+)", args) if op == "mov.b64" else None
        if halves:
            used[halves[3]] |= {i for i in (1, 2) if halves[i].strip() != "_"}
        else:
            for r in re.findall(r"%\w+", args)[1 if packed(op) else 0:]:
                used[r] |= {1, 2}
    for op, args, _ in insts:
        r = args.split(",")[0].strip()
        if (m := packed(op)) and used.get(r):
            c[_ROOTS[m[1]]] += 2 - len(used[r])
    return c


def _ptx_sums(insts):
    """how often the function multiplies, adds, fuses and divides, per type of the result; a packed instruction counts its lanes.
    exact: fused operations that round like the separate ones. Their product has no rounding error, or they are fma(x, y, t) with
    t = x * y: LLVM writes 2 * t as t + t and fuses one of the two. With t = x*y + e, |e| is at most half a unit in the last place of t, too
    little to move x*y + t = 2t - e away from 2t, which is a number of the format (or an overflow in both forms)."""
    c, once, zeros = collections.Counter(), {r for r, w in _writes(insts).items() if len(w) == 1}, _minus_zeros(insts)
    products = {args.split(",")[0].strip(): (op.split(".")[-1], {x.strip() for x in args.split(",")[1:]}) for op, args, _ in insts
                if re.fullmatch(r"mul(\.rn)?\.f(32|64)", op)}

    def twice(op, a):
        return (re.fullmatch(r"fma\.rn\.f(32|64)", op) and products.get(a[3]) == (op.split(".")[-1], set(a[1:3])) and {a[3], *a[1:3]} <= once)

    for op, a in _with_constants(insts):
        p = op.split(".")
        m = next((m for x in p[1:] if (m := re.fullmatch(r"(b?f\d+)(?:x(\d))?", x))), None)
        if p[0] in _ROOTS and m:
            lanes, bits = int(m[2] or 1), int(re.sub(r"\D+", "", m[1]))
            if _ROOTS[p[0]] == "fma" and (a[3] in ("0f80000000", "0d8000000000000000") or bits in zeros.get(a[3], ())):
                c[_typed("mul", m[1])] += lanes              # x * y + (-0.0) is x * y with one rounding: sm_80 has no mul.bf16
                continue
            c[_typed(_ROOTS[p[0]], m[1])] += lanes
            if _ROOTS[p[0]] == "fma" and lanes == 1 and (any(_exact_factor(_constant(x)) for x in a[1:3]) or twice(op, a)):
                c[_typed("exact", m[1])] += 1
    for what, n in _idle_lanes(insts).items():               # only same_arithmetic leaves them out: against the machine code a lower count could hide a fusion
        c["idle." + what] += n
    return c


def read_ptx(text, where, written=True):
    """list of Build and, per function, the counts that the comparisons need. written=False: nothing says that the source wrote the
    fused operations, so each of them is reported."""
    out, sums = [], {}
    arch = (re.findall(r"^\s*\.target\s+(\w+)", text, re.M) or [""])[0]
    files = tuple(sorted({os.path.basename(f) for f in re.findall(r'^\s*\.file\s+\d+\s+"([^"]+)"', text, re.M)}))
    funcs, error = _ptx_module(text)
    if error:
        return [Build(os.path.basename(where), "ptx", where, arch, {}, error)], sums
    names = {name for name, _, _ in funcs}
    for name, kind, code in funcs:
        body = _ptx_body(code)
        insts = body.insts
        kinds = _tally((op for op, _, _ in insts), ptx_kinds)
        for x in body.bad:
            kinds["unknown", f"cannot read {x!r}"] += 1
        for op, a, _ in insts:
            if op.split(".")[0] == "call" and _callee(a) not in names | _PTX_CALLS:
                kinds["unknown", f"call {_callee(a)}"] += 1
        for op, n in _fusible_pairs(insts).items():
            kinds["fusible", op] += n
        kinds.update(_launch_order(body))
        for what, op, label, n in _harmless(insts):
            if kinds[what, op] >= n:
                kinds[what, op] -= n
                if label:
                    kinds[what, label] += n
        halves = sum(n for (_, i), n in kinds.items() if i.startswith("div.") and " by " in i)
        s = _ptx_sums(insts)
        s["mul"] += halves
        s["div"] -= halves
        s["approx"] = sum(n for (k, i), n in kinds.items() if k == "approx" and " by " not in i and i.split(".")[0] not in _ROOTS)
        s["entry"] = kind == "entry"
        sums[name] = s
        fused = sum(s["fma" + t] for t in _TYPED)
        if fused and not written:
            kinds["contracted", f"fma ({fused}), and nothing says that the source wrote them (no -fmad=false in the library or in a build line)"] += fused
        kinds = +kinds
        if kind == "entry" or kinds:
            out.append(Build(base_name(name), "ptx", where, arch, kinds, source=files))
    return out, sums


def base_name(symbol):
    """last component of an Itanium-mangled name (template arguments cut), or the symbol itself"""
    m = re.match(r"_Z(NK?)?", symbol)
    if not m:
        return symbol
    i, name = m.end(), symbol
    while (d := re.match(r"\d+", symbol[i:])):
        i += d.end()
        name, i = symbol[i:i + int(d.group())], i + int(d.group())
        if not m.group(1):                                   # not in a namespace: what follows are the parameters
            break
    return name


# ---------------------------------------------------------------------------------------------------------------------
# SASS
# ---------------------------------------------------------------------------------------------------------------------

_SASS_INST = re.compile(r"^\s+/\*[0-9a-f]{4,}\*/\s+(?:@!?U?P\w+\s+)?([A-Z][\w.]*)([^;]*);", re.M)
# integer, memory, control and synchronization instructions
_SASS_PLAIN = re.compile(r"""^(U?(IADD3?|IMAD|IMUL|IMNMX|ISETP|ISCADD|LEA|LOP3?|SHF|SHL|SHR|SEL|MOV|PLOP3|P2R|R2P|SGXT|BREV|FLO|POPC|BMSK|PRMT|
MOV32I|IADD332I|IABS|XMAD|VOTE|LDC|PRMT|BLKCP|TMALDG|TMASTG|TMACMDFLUSH|TCBAR|TCATOMSWS|TCSHFT|REDUX|VI\w+)|CREDUX|LD|LD[CGLS]|LDSM|LDGSTS|LDGDEPBAR|LDTM|STTM|
LDCU|UVIRTCOUNT|ST|ST[GLS]|STSM|ATOM|ATOMG|ATOMS|RED|REDG|CCTL|CCTLL|MEMBAR|ACQBULK|SYNCS|WARPGROUP|WARPSYNC|BAR|BRA|BRXU?|BREAK|BSSY|BSYNC|BPT|CALL|RET|EXIT|
JMP|JMX|NOP|ENDCOLLECTIVE|YIELD|KILL|PREEXIT|ELECT|NANOSLEEP|ERRBAR|CGAERRBAR|FENCE|DEPBAR|CS2R|CS2UR|S2R|S2UR|R2UR|UP2UR|UR2UP|GETLMEMBASE|LEPC|RPCMOV|WARPSYNCL|
USETMAXREG|SETCTAID|VOTEU|QSPC|RTT|SHFL|BMOV|PMTRIG|TMEM|UTMEM|UTCATOMSWS|UTCBAR|UTCSHFT)$""".replace("\n", ""))
# exact on floats: compare, select, min / max, conversion (nearest) and rounding to an integer
_SASS_MOVES = {"FMNMX", "FMNMX3", "FSEL", "FSETP", "FSET", "FCMP", "FCHK", "DMNMX", "DSETP", "HMNMX2", "HSETP2", "VHMNMX", "VFMNMX", "F2F", "F2FP", "I2F",
               "I2FP", "F2I", "FRND", "DSEL"}
# results per instruction, fp32 and fp64; the 2-forms (sm_100) hold two, FH takes one 16-bit operand and widens it exactly
_SASS_SUMS = {"FFMA": ("fma", 1), "FFMA32I": ("fma", 1), "FFMA2": ("fma", 2), "FHFMA": ("fma", 1), "FHFMA2": ("fma", 2), "FMUL": ("mul", 1), "FMUL32I": ("mul", 1),
              "FMUL2": ("mul", 2), "FADD": ("add", 1), "FADD32I": ("add", 1), "FADD2": ("add", 2), "FHADD": ("add", 1), "FHADD2": ("add", 2),
              "DFMA": ("fma.f64", 1), "DMUL": ("mul.f64", 1), "DADD": ("add.f64", 1)}
_SASS_FLOAT = _SASS_MOVES | set(_SASS_SUMS)
_SASS_MATRIX = re.compile(r"^(H|I|Q|B|UTCH|UTCQ|UTCI|UTCB|UTCT|UTCMXQ|UTCMXH)?G?MMA$|^UTC\w*MMA$")
_SASS_DIRECTED = {"RM", "RP", "RZ"}


def sass_kinds(op, args=""):
    p = op.split(".")
    root = p[0]
    if _SASS_MATRIX.match(root):
        if re.match(r"\s*RZ, gdesc\[URZ\], RZ, !UPT", args):
            return set()                                     # switched off by a false predicate: writes nothing
        if root in ("IMMA", "IGMMA", "UTCIMMA"):
            return {"tc_int8"}
        if root == "UTCHMMA":                                # Blackwell: the operand type is in the descriptor, not in the name
            return {"unknown"}
        return {"tc_bf16" if "BF16" in p else "tc_tf32" if "TF32" in p else "tc_float"}
    if re.match(r"ATOM|RED|U?C?REDUX", root):                # RED is the float add of sm_80 and older, REDG that of sm_90
        return {"float_atomic"} if {"FADD", "F32", "F16", "F64", "BF16"} & set(p) and "ADD" in op else set() if _SASS_PLAIN.match(root) else {"unknown"}
    if _SASS_PLAIN.match(root):
        return set()
    directed = {"directed"} if _SASS_DIRECTED & set(p) else set()
    if root in _SASS_MOVES:
        if root not in ("F2F", "F2FP", "I2F", "I2FP"):       # .RP of I2F often belongs to an integer division, see read_sass
            return set()
        return directed | ({"tf32"} if "TF32" in p else set()) | ({"fp8"} if any(x.lower() in _FP8 for x in p) else set())
    if root in ("HFMA2", "HADD2", "HMUL2"):
        a = [x.strip().lstrip("-") for x in args.split(",")]
        zero = {"RZ", "RRZ"}
        if root == "HFMA2" and len(a) > 2 and a[1] in zero and a[2] in zero:
            return set()                                     # 0 * 0 + constant: how ptxas loads two constants
        if root == "HADD2" and "F32" in p and len(a) > 1 and a[1] in zero:
            return set()                                     # 0 + x with an fp32 result: fp16 -> fp32 conversion
        return {"half"}
    if root in _SASS_SUMS or root == "FSWZADD":
        return ({"ftz"} if "FTZ" in p else set()) | directed | ({"modified"} if {"SAT", "M2", "M4", "M8", "D2", "D4", "D8"} & set(p) else set())
    return {"approx"} if root == "MUFU" else {"unknown"}


def _sass_functions(text):
    """(name, instructions, what cannot be read) of every function of a disassembly. sm_120 does float arithmetic on uniform registers too:
    UFFMA is FFMA there (CUDA Binary Utilities, "Uniform Datapath Instructions"), so the U is dropped."""
    for part in re.split(r"^\s*Function : ", text, flags=re.M)[1:]:
        insts = [(op[1:] if op[0] == "U" and op[1:].split(".")[0] in _SASS_FLOAT else op, args) for op, args in _SASS_INST.findall(part)]
        lines = len(re.findall(r"^\s+/\*[0-9a-f]{4,}\*/\s+[^/\s]", part, re.M))
        bad = [f"{lines - len(insts)} lines of machine code"] if lines != len(insts) else []
        yield part.split(None, 1)[0], insts, bad + ([] if re.search(r"^\s*\.{10,}\s*$", part, re.M) else ["the function is cut off"])


def sass_sums(insts):
    c = collections.Counter()
    for op, _ in insts:
        what, lanes = _SASS_SUMS.get(op.split(".")[0], ("", 0))
        c[what] += lanes
    return c


def compare_sass(ptx, insts):
    """kinds that show the assembler changed the arithmetic of the PTX, for fp32 and fp64. Fusing takes one add and one multiply away for each
    new fused operation; code that is merely duplicated adds instructions and takes none away."""
    c, k = sass_sums(insts), collections.Counter()
    for t, fused, mul in (("", "FFMA", "FMUL + FADD"), (".f64", "DFMA", "DMUL + DADD")):
        own = ptx.get("div" + t, 0) + (0 if t else ptx.get("approx", 0))
        if own:                                              # a division, or the scaling of exp2, has its own fused operations, adds and multiplies
            k["uncompared", f"{own} divisions, roots or approximate functions in {'fp64' if t else 'fp32'}"] += 1
            continue
        d = {x: c[x + t] - ptx.get(x + t, 0) for x in ("fma", "mul", "add")}
        n = min(d["fma"], -d["mul"], -d["add"])
        # x * 2^k + 0 is one rounding, or none, whether it is fused or not
        exact = min(max(n, 0), sum(1 for op, a in insts if op.split(".")[0] == fused and (x := [y.strip() for y in a.rstrip(" ;").split(",")])[-1] == "RZ"
                                   and any(_power_of_two(_constant(y)) is not None for y in x[1:-1])))
        if exact:
            k["contracted_exact", f"{fused} made by ptxas from x * 2^k + 0 ({exact})"] += exact
        if n > exact:
            k["contracted", f"{fused} made by ptxas ({c['fma' + t]} in SASS, {ptx.get('fma' + t, 0)} in PTX)"] += n - exact
        n = min(-d["fma"], d["mul"], d["add"])
        if n > 0:
            k["split", f"{mul} made by ptxas from fma ({c['fma' + t]} in SASS, {ptx.get('fma' + t, 0)} in PTX)"] += n
    return k


def _integer_division(insts):
    """MUFU.RCP that belong to integer divisions: each starts from an I2F...RP of the divisor"""
    return min(sum(op == "MUFU.RCP" for op, _ in insts), sum(op.startswith("I2F") and ".RP" in op for op, _ in insts))


def read_sass(text, where, ptx_sums=None, fmad_off=False):
    """with ptx_sums: only what the PTX cannot show. Without: the SASS itself is judged, and a fused operation needs the
    word of the build line (fmad_off) that nvcc did not make it."""
    out, seen = [], set()
    arch = (re.findall(r"(?:EF_CUDA_SM|sm_)(\d+)", text) or [""])[0]
    for name, insts, bad in _sass_functions(text):
        seen.add(name)
        k = collections.Counter()
        for op, args in insts:
            for kind in sass_kinds(op, args):
                k[kind, op] += 1
        n = _integer_division(insts)
        if n:
            k["approx", "MUFU.RCP"] -= n
            for x in [x for x in k if x[0] == "directed" and x[1].startswith("I2F") and ".RP" in x[1]]:
                taken = min(n, k[x])
                k[x] -= taken
                n -= taken
        k = +k
        fused = sum(sass_sums(insts)["fma" + t] for t in ("", ".f64"))
        if ptx_sums is None:
            if fused and not fmad_off:
                k["contracted", f"FFMA or DFMA ({fused}), and nothing says that the source wrote them"] += fused
        elif name not in ptx_sums:
            k["unknown", f"function {name} is not in the PTX"] += 1
        else:
            s = ptx_sums[name]
            # MUFU, half constants and FTZ inside a division or an approximation are explained by the PTX instruction, which
            # is judged there; a matrix or an unknown instruction is not
            keep = {"tc_float", "tc_tf32", "tc_bf16", "unknown", "float_atomic"}
            keep |= set() if s["approx"] or s["div"] or s["div.f64"] else {"approx", "directed"}
            k = collections.Counter({x: n for x, n in k.items() if x[0] in keep and not x[1].startswith("UTCHMMA")})
            k += compare_sass(s, insts)
        for x in bad:
            k["unknown", f"cannot read {x}"] += 1
        out.append(Build(base_name(name), "sass", where, f"sm_{arch}", k))
    if not out:
        return [Build(os.path.basename(where), "sass", where, "", {}, "no function in the disassembly")]
    missing = [n for n, s in (ptx_sums or {}).items() if s.get("entry") and n not in seen]
    return out + [Build(base_name(n), "sass", where, f"sm_{arch}", {("unknown", f"kernel {n} of the PTX is not in the machine code"): 1}) for n in missing]


# ---------------------------------------------------------------------------------------------------------------------
# AMDGCN
# ---------------------------------------------------------------------------------------------------------------------

_GCN_FLOAT = re.compile(r"(?:^|_)(?:b?f(?:16|32|64)|xf32|[bh]?f8)(?:_|$)")
_GCN_MOVES = re.compile(r"^v_(cmpx?|max|min|max3|min3|maxmin|minmax|med3|floor|ceil|trunc|rndne|cvt|frexp|ldexp|pk_max|pk_min|cndmask|mov)_")
_GCN_ARITH = re.compile(r"v_(?:(pk)_)?(add|sub|subrev|mul|fma|fmac|fmaak|fmamk)_(f16|bf16|f32|f64)")
_GCN_MIX = re.compile(r"v_(fma)_mix(lo|hi)?_(f16|bf16|f32)(_bf16)?")     # 16-bit operands are widened exactly, one rounding
_GCN_PLAIN = re.compile(r"^(s|v|ds|flat|global|scratch|buffer|tbuffer|image|exp)_")
_GCN_ROOTS = {"add": "add", "sub": "add", "subrev": "add", "mul": "mul", "fma": "fma", "fmac": "fma", "fmaak": "fma", "fmamk": "fma"}


def _gcn_name(op):
    return re.sub(r"_(e32|e64|sdwa|dpp|dpp8|e64_dpp)$", "", op)


def gcn_kinds(op, args=""):
    op = _gcn_name(op)
    if "atomic" in op or op.startswith("ds_"):
        return {"float_atomic"} if "fadd" in op or "add" in op and _GCN_FLOAT.search(op) else set()
    if re.match(r"s_(setreg|round_mode|denorm_mode)", op):
        return _mode_kinds(op, args)
    if re.match(r"v_(mfma|smfmac)_", op):
        if re.match(r"v_(mfma|smfmac)_i32_\w*i8$", op):
            return {"tc_int8"}
        tail = op.rsplit("_", 1)[-1]
        return {{"bf16": "tc_bf16", "xf32": "tc_tf32", "f32": "tc_fp32"}.get(tail, "tc_float")}
    if re.match(r"v_dot", op):
        return {"tc_float"} if _GCN_FLOAT.search(op) else set()
    if not _GCN_FLOAT.search(op):
        return set() if _GCN_PLAIN.match(op) else {"unknown"}
    modified = {"modified"} if re.search(r"\bclamp\b|\bmul:[24]\b|\bdiv:2\b", args) else set()
    if _GCN_MOVES.match(op):
        to = op.split("_")[2]
        return modified if not op.startswith("v_cvt_") else {"fp8"} if re.search(r"_[bh]?f8(_|$)", op) and "f8" in to else {"tf32"} if to == "xf32" else modified
    half = {"half"} if re.search(r"_b?f16$", op) else set()
    if (m := _GCN_ARITH.fullmatch(op)) or _GCN_MIX.fullmatch(op):
        return modified | ({"half"} if (m[3] if m else op.split("_")[3]) in _HALF else set())
    if re.match(r"v_(mad|mac|madak|madmk)_", op):
        return half | {"split"}
    if re.match(r"v_(rcp|rsq|sqrt|exp|log|sin|cos)(_iflag|_legacy|_clamp)?_", op):
        return {"approx"}
    if re.match(r"v_div_(scale|fmas|fixup)_", op):
        return {"div"}
    return {"unknown"}


def _mode_kinds(op, args):
    """a kernel can switch the rounding (bits 0 to 3 of the MODE register, 0 = to nearest) and the subnormals (bits 4 to 7, 15 = kept)"""
    if op.startswith("s_setreg"):
        m = re.match(r"\s*hwreg\(\s*(\w+)(?:\s*,\s*(\d+)\s*,\s*(\d+))?\s*\)\s*(?:,\s*(\w+))?", args)
        if m and m[1] not in ("HW_REG_MODE", "1"):
            return set()
        try:
            first, size, value = int(m[2] or 0), int(m[3] or 32), int(m[4], 0)
        except (TypeError, ValueError):                      # a value from a register, or a form that we do not know
            return {"unknown"}
    else:
        first, size, value = 4 if "denorm" in op else 0, 4, int(args.strip() or "-1", 0)
    if first + size <= 4:
        return {"directed"} if value else set()
    if first >= 4 and first + size <= 8:
        return {"ftz"} if value != (1 << size) - 1 else set()
    return {"unknown"}


def _gcn_statements(text):
    """[(instruction, operands)] and the lines that are none. ; and // start a comment, a statement is a line."""
    insts, bad = [], []
    for line in re.sub(r"/\*.*?\*/", " ", text, flags=re.S).splitlines():
        line = re.sub(r"(;|//).*", "", line)
        line = re.sub(r"^(\s*[\w.$@]+:)+(?=\s|$)", "", line).strip()       # labels
        m = re.fullmatch(r"([a-z][a-z0-9_]+)(?:\s+(.*))?", line)
        if m:
            insts.append((m[1], m[2] or ""))
        elif line and not re.match(r"\.(loc|file|cfi_\w+|p2align|size|type|set|globl|protected|hidden|text|end_\w+|amdhsa_\w+|Lfunc_end\w*)\b", line):
            bad.append(line[:60])                            # .long and .byte can hold machine code
    return insts, bad


def _gcn_registers(text):
    """v[4:5] -> {v4, v5}"""
    m = re.match(r"[-|]*([vs])(?:(\d+)|\[(\d+):(\d+)\])", text.strip())
    return {m[1] + str(i) for i in range(int(m[2] or m[3]), int(m[2] or m[4]) + 1)} if m else set()


def _division_seeds(insts):
    """reciprocals that start a correctly rounded division: v_rcp of a value that v_div_scale made. The fused steps after it and
    v_div_fixup give the rounded quotient, whatever the seed (LLVM writes every IEEE fdiv like that)."""
    out, writer = collections.Counter(), {}
    for op, args in insts:
        op, a = _gcn_name(op), args.split(",")
        if (m := re.fullmatch(r"v_rcp_(f32|f64)", op)) and len(a) == 2:
            out[op] += {writer.get(r) for r in _gcn_registers(a[1])} == {f"v_div_scale_{m[1]}"}
        writer.update({r: op for r in _gcn_registers(a[0])})
    for t in ("f32", "f64"):
        out[f"v_rcp_{t}"] = min(out[f"v_rcp_{t}"], sum(_gcn_name(op) == f"v_div_fixup_{t}" for op, _ in insts))
    return out


def read_amdgcn(text, where, written=True):
    """written=False: nothing says that the source wrote the fused operations, so each of them is reported"""
    out = []
    arch = (re.findall(r"amdgcn_target\s+\"[\w-]*?(gfx\w+)", text) or [""])[0]
    # functions of the assembly text (.type name,@function) or of llvm-objdump (<name>:)
    marks = [(m.start(), m.end(), m.group(1)) for m in re.finditer(r"^\s*\.type\s+([\w$.]+),@function[^\n]*", text, re.M)]
    marks += [(m.start(), m.end(), m.group(1)) for m in re.finditer(r"^[0-9a-f]+ <([\w$.]+)>:", text, re.M) if not m.group(1).startswith(".L")]
    marks.sort()
    for (_, a, name), (b, _, _) in zip(marks, marks[1:] + [(len(text), 0, "")]):
        body = text[a:b].split("\n\t.section")[0]            # the kernel descriptor and metadata follow in other sections
        insts, bad = _gcn_statements(body)
        if not any(op == "s_endpgm" or op.startswith("s_setpc") for op, _ in insts):
            out.append(Build(base_name(name), "amdgcn", where, arch, {}, "the function has no end"))
            continue
        if ".amdgcn_target" in text and f".amdhsa_kernel {name}\n" not in text and not any(op.startswith("s_setpc") for op, _ in insts):
            out.append(Build(base_name(name), "amdgcn", where, arch, {}, "the kernel has no descriptor, which holds its rounding mode"))
            continue
        k = collections.Counter((kind, op) for op, args in insts for kind in gcn_kinds(op, args))
        for x in bad:
            k["unknown", f"cannot read {x!r}"] += 1
        for op, args in insts:                               # s_swappc takes the address from a register: the callee is not known
            if op == "s_swappc_b64" or op == "s_call_b64" and args.split(",")[-1].strip() not in {name for _, _, name in marks}:
                k["unknown", f"call {args}"] += 1
        seeds = _division_seeds(insts)
        # an integer division starts from the converted divisor
        seeds["v_rcp_iflag_f32"] = sum(op.startswith("v_cvt_f32_u32") for op, _ in insts)
        for x in [x for x in k if x[0] == "approx"]:
            taken = min(k[x], seeds[_gcn_name(x[1])])
            k[x] -= taken
            seeds[_gcn_name(x[1])] -= taken
        fused = sum(_gcn_sums(insts, own=False)["fma" + t] for t in _TYPED)
        if fused and not written:
            k["contracted", f"fma ({fused}), and nothing says that the source wrote them (no LLVM IR, no build line with -ffp-contract=off)"] += fused
        desc = text[text.find(f".amdhsa_kernel {name}"):] if f".amdhsa_kernel {name}" in text else ""
        for field, good, kind in (("denorm_mode_32", "3", "ftz"), ("denorm_mode_16_64", "3", "ftz"), ("round_mode_32", "0", "directed"), ("round_mode_16_64", "0", "directed")):
            v = re.search(rf"\.amdhsa_float_{field} (\d+)", desc)
            if v and v.group(1) != good:
                k[kind, f"float_{field}={v.group(1)}"] += 1
        notes = () if ".amdgcn_target" in text else (("mode_not_read", "llvm-objdump does not print the kernel descriptor, which holds the rounding mode"),)
        out.append(Build(base_name(name), "amdgcn", where, arch, +k, notes=notes))
    known = {name for _, _, name in marks}
    lost = [n for n in re.findall(r"^\s*\.amdhsa_kernel\s+([\w$.]+)", text, re.M) if n not in known]
    if lost or ".amdhsa_kernel" in text and (text.count(".amdhsa_kernel") != text.count(".end_amdhsa_kernel") or ".amdgpu_metadata" in text and ".end_amdgpu_metadata" not in text):
        return [Build(os.path.basename(where), "amdgcn", where, arch, {}, "the assembly is cut off")]
    return out or [Build(os.path.basename(where), "amdgcn", where, arch, {}, "no function in the assembly")]


def _gcn_sums(insts, own=True):
    """fused operations, multiplies and adds per type. own=False: without the five fused operations of each correctly rounded division"""
    c = collections.Counter()
    for op, _ in insts:
        op = _gcn_name(op)
        if (m := _GCN_ARITH.fullmatch(op)):
            c[_typed(_GCN_ROOTS[m[2]], m[3])] += 2 if m[1] else 1
        elif (m := _GCN_MIX.fullmatch(op)):
            c[_typed("fma", m[3])] += 1
        elif not own and (m := re.fullmatch(r"v_div_fixup_(f32|f64)", op)):
            c[_typed("fma", m[1])] -= 5
    return c


# ---------------------------------------------------------------------------------------------------------------------
# XLA HLO
# ---------------------------------------------------------------------------------------------------------------------

# element types of xla_data.proto; a number that is not here is reported
_HLO_TYPES = dict(enumerate("""? pred s8 s16 s32 s64 u8 u16 u32 u64 f16 f32 f64 tuple opaque c64 bf16 token c128 f8e5m2 f8e4m3fn s4 u4 f8e4m3b11fnuz
f8e5m2fnuz f8e4m3fnuz s2 u2 f8e4m3 f8e3m4 s1 u1 f4e2m1fn f8e8m0fnu""".split()))
_HLO_PLAIN = set("""parameter constant tuple get-tuple-element broadcast reshape bitcast bitcast-convert transpose slice dynamic-slice
dynamic-update-slice concatenate pad reverse copy copy-start copy-done select compare maximum minimum clamp abs negate sign floor ceil
round-nearest-even round-nearest-afz convert fusion call while conditional iota gather scatter sort is-finite opt-barrier after-all
optimization-barrier async-start async-done async-update all-gather all-gather-start all-gather-done all-to-all collective-permute
collective-permute-start collective-permute-done partition-id replica-id domain get-dimension-size send send-done recv recv-done infeed
outfeed and or not xor popcnt count-leading-zeros shift-left shift-right-logical shift-right-arithmetic remainder reduce-precision map
add-dependency real imag complex""".split())
_HLO_APPROX = set("exponential exponential-minus-one log log-plus-one sqrt rsqrt cbrt power sine cosine tan tanh logistic erf atan2".split())
# custom calls that move or pack data; tpu_custom_call is a Pallas kernel, whose machine code is not part of the HLO
_HLO_CALLS = {"AllocateBuffer", "AssumeGatherIndicesInBound", "ConcatBitcast", "GatherScatterIndicesBitpacked", "Sharding", "SPMDFullToShardShape", "SPMDShardToFullShape"}
_HLO_SUMS = {"reduce", "reduce-window", "all-reduce", "all-reduce-start", "reduce-scatter", "scatter", "select-and-scatter"}
_HLO_FOUR = ("add", "subtract", "multiply", "divide")
# JAX primitive -> HLO opcode for the operations that round. The compiler keeps the primitive's name in op_name.
_HLO_ARITH = {"add": "add", "sub": "subtract", "mul": "multiply", "div": "divide", "add_any": "add", "square": "multiply", "integer_pow": "multiply"}


class Hlo(NamedTuple):
    comp: str
    name: str
    op: str
    type: str            # element type; of a tuple the most doubtful one, or "tuple" if none is a float
    operands: tuple
    calls: tuple
    prim: str            # last part of op_name: the primitive this instruction came from
    target: str = ""     # custom-call target
    value: str = ""      # literal of a scalar constant
    shape: tuple = ()
    dims: tuple = ()     # dimensions= : for a reduction, those that are summed
    site: tuple = ()     # source frames "file:function:line", innermost first


def _hlo_class(t):
    """what an element type means for rounding: "" for none, float, half, complex or unknown"""
    if re.fullmatch(r"pred|[su]\d+|token|opaque|tuple", t):
        return ""
    if t in ("c64", "c128"):
        return "complex"
    return "float" if t in ("f32", "f64") else "half" if t in _HLO_TYPES.values() and t != "?" else "unknown"


def _tuple_type(types):
    return max([t for t in types if _hlo_class(t)], key=lambda t: ("half", "float", "complex", "unknown").index(_hlo_class(t)), default="tuple")


def hlo_text(text):
    """(instructions, lines that cannot be read, what is missing) of an HLO text module"""
    quiet = lambda s: re.sub(r'"(?:[^"\\\n]|\\.)*"', '""', s)
    text = re.sub(r'("(?:[^"\\\n]|\\.)*")|/\*.*?\*/', lambda m: m.group(1) or "", text)       # XLA counts long tuples: /*index=5*/
    out, bad, roots, comps, comp, entry, line = [], [], set(), set(), "", False, ""
    for s in text.splitlines():
        s = s.strip()
        if not comp:
            m = re.match(r"(ENTRY\s+)?%?([\w.\-]+)\s*(?:\(.*)?\{$", s)
            if m and not s.startswith("HloModule"):
                comp, entry = m[2], entry or bool(m[1])
                comps.add(comp)
            elif s and not re.match(r"HloModule\s|\d+ |(FileNames|FunctionNames|FileLocations|StackFrames)$", s):
                bad.append(s)
            continue
        line = f"{line} {s}" if line else s
        if not line:
            continue
        shape = quiet(line)
        if re.match(r"\}(,.*)?$", shape):
            comp = line = ""
            continue
        if sum(map(shape.count, "({")) > sum(map(shape.count, ")}")):          # a literal of several rows
            continue
        x = _hlo_line(comp, line)
        out += [x] if x else []
        bad += [] if x else [line]
        roots |= {comp} if line.startswith("ROOT ") else set()
        line = ""
    missing = "the module is cut off" if comp or not entry else ""
    missing = missing or ", ".join([f"{c} has no ROOT" for c in sorted(comps - roots)] + [f"{c} is not in the file" for c in sorted({c for x in out for c in x.calls} - comps)])
    return out, bad, missing


def _hlo_line(comp, line):
    m = re.match(r"(?:ROOT\s+)?%?([\w.\-]+) = (\(.*?\)|\S+) ([a-z][\w\-]*)\((.*)$", line)
    if not m:
        return None
    name, typ, op, rest = m.groups()
    depth, i = 1, 0
    while i < len(rest) and depth:
        depth += {"(": 1, ")": -1}.get(rest[i], 0)
        i += 1
    args, attrs = rest[:i - 1], rest[i:]
    calls = re.findall(r"\b(?:to_apply|calls|body|condition|select|scatter|comparator|true_computation|false_computation)=%?([\w.\-]+)", attrs)
    calls += [c for g in re.findall(r"\b(?:branch_computations|called_computations)=\{([^}]*)\}", attrs) for c in re.findall(r"[\w.\-]+", g)]
    prim = (re.findall(r'op_name="([^"]*)"', attrs) or [""])[0].rsplit("/", 1)[-1]
    ints = lambda m: tuple(int(x) for x in re.findall(r"\d+", m.group(1))) if m else ()
    file = re.search(r'source_file="([^"]*)"', attrs)
    return Hlo(comp, name, op, _tuple_type(re.findall(r"([a-z]\w*)\[", typ)) if typ.startswith("(") else typ.split("[")[0],
               tuple(re.findall(r"%([\w.\-]+)", args)), tuple(calls), prim,
               (re.findall(r'custom_call_target="([^"]*)"', attrs) or [""])[0], args if op == "constant" else "",
               ints(re.match(r"\(?\w+\[([\d,]*)\]", typ)), ints(re.search(r"\bdimensions=\{([\d,]*)\}", attrs)),
               (os.path.basename(file.group(1)),) if file else ())


def _varint(b, i):
    r = s = 0
    while True:
        c = b[i]
        i += 1
        r |= (c & 127) << s
        s += 7
        if c < 128:
            return r, i


def _fields(b):
    """(field number, value) pairs of one protobuf message"""
    i, out = 0, []
    while i < len(b):
        key, i = _varint(b, i)
        wire = key & 7
        if wire == 0:
            v, i = _varint(b, i)
        elif wire in (1, 5):
            n = 8 if wire == 1 else 4
            v, i = b[i:i + n], i + n
        elif wire == 2:
            n, i = _varint(b, i)
            if i + n > len(b):
                raise ValueError("truncated message")
            v, i = b[i:i + n], i + n
        else:
            raise ValueError(f"wire type {wire}")
        out.append((key >> 3, v))
    return out


def hlo_modules(blob):
    """HloModuleProto messages inside a pickled TPU executable. The executable is a Riegeli file (64 KiB blocks, each with a
    24-byte header); the modules are stored in it uncompressed. Field numbers are those of xla/service/hlo.proto."""
    start = blob.find(b"\x83\xaf\x70\xd1\x0d\x88\x4a\x3f")
    if start < 0:
        raise ValueError("no Riegeli file inside")
    if not blob.endswith(b"."):                              # every pickle ends with its STOP code
        raise ValueError("the pickle is cut off")
    b = b"".join(blob[i + 24:i + 65536] for i in range(start, len(blob), 65536))
    seen = set()
    for m in re.finditer(rb"\x0a[\x04-\x7f](?=jit)", b):     # field 1 (name) of the module
        p = m.start()
        for n in range(2, 6):
            if b[p - n - 1] != 0x0A:
                continue
            try:
                size, end = _varint(b, p - n)
                if end != p or size < 100 or p + size > len(b):
                    continue
                f = _fields(b[p:p + size])
            except (ValueError, IndexError):
                continue
            if any(k == 3 for k, _ in f) and hash(b[p:p + size]) not in seen:
                seen.add(hash(b[p:p + size]))
                yield f


def _frames(module):
    """{stack frame id: ("file:function:line", ...)} from the StackFrameIndexProto of the module"""
    index = _fields(dict(module).get(17, b""))
    files, funcs, places, frames = ([v for k, v in index if k == n] for n in (1, 2, 3, 4))
    places, frames = [dict(_fields(v)) for v in places], [dict(_fields(v)) for v in frames]
    out = {}
    for i, f in enumerate(frames, 1):                        # a parent has a smaller number than its child, or comes later: walk up
        chain, seen = [], set()
        while f and f.get(2, 0) not in seen:
            at = places[f[1] - 1]
            chain.append(f"{os.path.basename(files[at[1] - 1].decode())}:{funcs[at[2] - 1].decode()}:{at.get(3, 0)}")
            seen.add(f.get(2, 0))
            f = frames[f[2] - 1] if f.get(2) else None
        out[i] = tuple(chain)
    return out


def hlo_proto(module):
    """instructions of a parsed HloModuleProto"""
    comps, frames = [], _frames(module)
    for k, v in module:
        if k == 3:
            f = _fields(v)
            comps.append(dict(name=dict(f)[1].decode(), id=dict(f).get(5, 0), ins=[_fields(x) for n, x in f if n == 2]))
    cname = {c["id"]: c["name"] for c in comps}
    many = lambda f, n: [x for k, v in f if k == n for x in ([v] if isinstance(v, int) else _packed(v))]       # packed or not

    def types(shape):                                        # ShapeProto: 2 element type, 4 the shapes of a tuple
        inner = [t for k, v in shape if k == 4 for t in types(_fields(v))]
        number = dict(shape).get(2, 0)
        return inner or [_HLO_TYPES.get(number, "?") if number else "?"]

    for c in comps:
        iname = {dict(f).get(35, 0): dict(f)[1].decode() for f in c["ins"]}
        for f in c["ins"]:
            g = dict(f)
            shape, meta = _fields(g.get(3, b"")), dict(_fields(g.get(7, b"")))
            lit = dict(_fields(g[8])) if g[2] == b"constant" and 8 in g else {}
            lit = lit.get(8, b"") or (b"\0\0" + lit[13] if len(lit.get(13, b"")) == 2 else b"")    # LiteralProto.f32s, .bf16s
            operands, calls = many(f, 36), many(f, 38)
            if not set(operands) <= set(iname) or not set(calls) <= set(cname):
                raise ValueError(f"{g[1].decode()} uses something that is not in the module")
            yield Hlo(c["name"], g[1].decode(), g[2].decode(), _tuple_type(types(shape)) if dict(shape).get(2) == 13 else types(shape)[0],
                      tuple(iname[i] for i in operands), tuple(cname[i] for i in calls),
                      meta.get(2, b"").decode().rsplit("/", 1)[-1], g.get(28, b"").decode(),
                      repr(struct.unpack("<f", lit)[0]) if len(lit) == 4 else "",
                      tuple(many(shape, 3)), tuple(many(f, 14)), frames.get(meta.get(15), ()))


def _packed(b):
    i, out = 0, []
    while i < len(b):
        v, i = _varint(b, i)
        out.append(v)
    return out


def hlo_kinds(instructions, source_counts=None, draft=()):
    """kinds of a whole module. source_counts {opcode: n}: float add / subtract / multiply / divide before optimization (from the
    StableHLO text, see stablehlo_counts); without it a rewrite is found from the primitive name that XLA keeps in op_name.
    draft: source files of the draft model; what comes from them is counted under one kind of its own."""
    ins = list(instructions)
    k, sums, below = collections.Counter(), collections.defaultdict(set), collections.defaultdict(set)
    byname = {(x.comp, x.name): x for x in ins}
    for x in ins:
        below[x.comp] |= set(x.calls)
        if _hlo_class(x.type):
            sums[x.comp].add(x.op)

    def called(x):                                           # and what the called computations call
        out, todo = set(), list(x.calls)
        while todo:
            c = todo.pop()
            if c not in out:
                out.add(c)
                todo += below[c]
        return out

    inner = {c for x in ins if x.op in _HLO_SUMS for c in called(x)}
    exact = {"parameter", "maximum", "minimum", "constant", "convert", "compare", "select", "tuple", "get-tuple-element", "copy", "bitcast", "fusion", "call"}
    count, doubtful = collections.Counter(), _doubtful(ins, byname, inner)
    from_draft = lambda x: any(f.split(":")[0] in draft for f in x.site)

    def add(kind, what):
        if draft and (from_draft(x) or x in doubtful and _belongs_to_draft(x, ins, byname, from_draft)):
            kind, what = "draft", x.op
        k[kind, what + (f" ({x.site[0].rsplit(':', 1)[0]})" if x.site and ":" in x.site[0] else "")] += 1

    for x in ins:
        cls = _hlo_class(x.type)
        if cls == "unknown":
            add("unknown", f"{x.op} on element type {x.type}")
        elif x.op in _HLO_SUMS and any(sums[c] - exact for c in called(x)):
            if not (x.op == "reduce" and _one_element(x, byname)):
                add("float_reduce", f"{x.op} {x.type}")
        elif x.op in ("dot", "convolution"):
            if cls or x.type == "tuple":
                add("float_reduce", f"{x.op} {x.type}")
        elif x.op == "custom-call":
            if x.target == "tpu_custom_call":
                add("opaque", "Pallas kernel")
            elif x.target not in _HLO_CALLS:
                add("unknown", f"custom-call {x.target}")
        elif x.op in _HLO_PLAIN or x.op in _HLO_SUMS:
            if x.op in ("abs", "sign") and any(_hlo_class(byname[x.comp, o].type) == "complex" for o in x.operands if (x.comp, o) in byname):
                add("unknown", f"{x.op} of a complex number: HLO does not say how it rounds")
            elif x.op == "convert" and x.type.startswith(("f8", "f4")):
                add("fp8", f"convert to {x.type}")
        elif x.op in _HLO_APPROX and cls:
            add("approx", x.op)
        elif x.op in _HLO_FOUR:
            if not cls or x.comp in inner:
                continue                                     # integers; or the body of a reduction, judged there
            count[x.op] += 1
            if cls == "complex":                             # c64: four products and two sums
                add("unknown", f"{x.op} {x.type}: HLO does not say how it rounds")
            if cls == "half":
                add("half", f"{x.op} {x.type}")
            if doubtful.get(x) == "rewritten":
                add("rewritten", f"{_HLO_ARITH[x.prim]} compiled to {x.op}")
            elif x in doubtful and source_counts is None:
                add("unnamed", f"{x.op} (op_name {re.sub(r'[.][0-9]+$', '', x.prim) or 'missing'})")
        elif not (x.op == "power" and not cls):
            add("unknown", f"{x.op} {x.type}")
    if source_counts is not None:
        for op in _HLO_FOUR:
            if count[op] != source_counts.get(op, 0):
                k["rewritten", f"{op}: {source_counts.get(op, 0)} in the source, {count[op]} compiled"] += 1
    return k


def _doubtful(ins, byname, inner):
    """{instruction: "rewritten" or "unnamed"} for the add / subtract / multiply / divide whose opcode is not the primitive that they came from, or
    that no single primitive claims: XLA turns a/b/c into a/(b*c) and gives the new product no name. A product with 0 or +-2^k has no
    rounding of its own and needs no name.
    XLA also passes a label on to a neighbour when it folds a constant away. So a call is cleared if the function has the same operations there
    as in a call with all labels right: a real rewrite changes them (two multiplies and an add become one multiply)."""
    calls = collections.defaultdict(collections.Counter)
    call = lambda x: (x.site[0].rsplit(":", 1)[0], x.site[1:], x.comp) if len(x.site) > 1 else None
    bad = {}
    for x in ins:
        if _hlo_class(x.type) and x.op in _HLO_FOUR and x.comp not in inner:
            calls[call(x)][x.op] += 1
            want = {_HLO_ARITH[p] for p in x.prim.split(";") if p in _HLO_ARITH}         # "mul;sub": XLA made one instruction out of several
            if want == {x.op} or len(want) == 1 and _same_rounding(x, *want, byname):
                continue
            if want or x.op != "multiply" or not any(_exact_factor(_hlo_constant(x.comp, o, byname)) for o in x.operands):
                bad[x] = "rewritten" if len(want) == 1 and x.prim in _HLO_ARITH else "unnamed"
    doubt = {call(x) for x in bad}
    right = {(c[0], frozenset(n.items())) for c, n in calls.items() if c and c not in doubt}
    return {x: why for x, why in bad.items() if not call(x) or (call(x)[0], frozenset(calls[call(x)].items())) not in right}


_HLO_THROUGH = {"broadcast", "copy", "reshape", "bitcast", "transpose", "convert"}


def _belongs_to_draft(x, ins, byname, from_draft):
    """for an instruction without a name of its own: it takes a float that the draft model computed, or only the draft reads its result. A
    proposed token is an integer; what the target model computes from it is the target's."""
    for o in x.operands:
        y = byname.get((x.comp, o))
        while y and not from_draft(y) and y.op in _HLO_THROUGH and y.operands:
            y = byname.get((x.comp, y.operands[0]))
        if y and from_draft(y) and _hlo_class(y.type):
            return True
    todo, seen = [x], set()
    while todo:
        y = todo.pop()
        readers = [z for z in ins if z.comp == y.comp and y.name in z.operands]
        if not readers:                                      # leaves the computation: who reads it is not known here
            return False
        for z in readers:
            if not from_draft(z):
                if z.op not in _HLO_THROUGH:
                    return False
                todo += [z] if z not in seen else []
                seen.add(z)
    return True


def _one_element(x, byname):
    """a sum over dimensions of size 1 that starts from -0.0 returns its operand: XLA writes some slices like that"""
    a, zero = (byname.get((x.comp, o)) for o in (x.operands + ("", ""))[:2])
    return bool(a and zero and x.dims and all(d < len(a.shape) and a.shape[d] == 1 for d in x.dims) and zero.op == "constant" and zero.value in ("-0.0", "-0"))


def _hlo_constant(comp, name, byname):
    """the value of an operand that is one constant for all elements, else None"""
    y = byname.get((comp, name))
    while y and y.op in ("broadcast", "copy", "reshape", "bitcast") and y.operands:
        y = byname.get((comp, y.operands[0]))
    return _constant(y.value) if y and y.op == "constant" else None


def _same_rounding(x, want, byname):
    """rewrites that keep the rounded result: a - c -> a + (-c), and x / 2^n -> x * 2^-n for a visible power of two"""
    if {want, x.op} == {"add", "subtract"}:
        return True
    return (want, x.op) == ("divide", "multiply") and any(_power_of_two(_hlo_constant(x.comp, o, byname)) is not None for o in x.operands)


def stablehlo_counts(text):
    """float add / subtract / multiply / divide in the text that JAX hands to the compiler (jit(f).lower(x).as_text())"""
    return collections.Counter(re.findall(r"= stablehlo\.(add|subtract|multiply|divide)\b[^\n]*tensor<(?:[\dx]*x)?b?f(?:16|32|64)>\s*(?:loc.*)?$", text, re.M))


def read_hlo(text, where, source=None, draft=()):
    ins, bad, missing = hlo_text(text)
    name = (re.findall(r"^HloModule (\w+)", text, re.M) or [os.path.basename(where)])[0]
    if not missing and source is not None and "stablehlo" not in source:
        missing = "the .stablehlo beside it holds no program"
    if not ins or missing:
        return [Build(name, "hlo", where, "", {}, missing or "no instructions in this HLO text")]
    k = hlo_kinds(ins, None if source is None else stablehlo_counts(source), draft)
    for line in bad:
        k["unknown", f"cannot read {line[:60]!r}"] += 1
    return [Build(name, "hlo", where, "", k)]


def read_xla_pickle(path, draft=()):
    with open(path, "rb") as f:
        mods = list(hlo_modules(f.read()))
    out = [Build(dict(m)[1].decode(), "hlo", path, "tpu", hlo_kinds(hlo_proto(m), None, draft)) for m in mods]
    return out or [Build(os.path.basename(path), "hlo", path, "tpu", {}, "no HLO module inside")]


# ---------------------------------------------------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------------------------------------------------

def _tool(name):
    """a CUDA or LLVM tool: from CUDA_HOME / ROCM_PATH, PATH, or /usr/local/cuda*"""
    env = [os.path.join(os.environ[v], "bin", name) for v in ("CUDA_HOME", "ROCM_PATH") if os.environ.get(v)]
    found = [p for p in env if os.access(p, os.X_OK)] or [shutil.which(name)] + sorted(glob.glob(f"/usr/local/cuda*/bin/{name}"))[::-1]
    return next((p for p in found if p), None)


def _run(*cmd):
    r = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
    return r.stdout if r.returncode == 0 else ""


_LLVM_TYPES = {"float": "f32", "double": "f64", "half": "f16", "bfloat": "bf16"}
_LLVM_LETTERS = {"f": "f32", "d": "f64", "h": "f16", "bf16": "bf16"}


def _split_arguments(text):
    """operands of a call or an instruction, split at the commas outside < > ( )"""
    out, depth = [""], 0
    for c in text:
        depth += {"<": 1, "(": 1, "[": 1, ">": -1, ")": -1, "]": -1}.get(c, 0)
        if depth < 0:
            break
        if c == "," and not depth:
            out.append("")
        else:
            out[-1] += c
    return out


def _lane_constants(text, lanes):
    """the constant of each lane of an operand: 2.0, <4 x float> splat (float 2.0), <float 1.0, float 2.0>, else None"""
    if (m := re.search(r"splat \(\w+ ([^)\s]+)\)", text)):
        return [_constant(m[1])] * lanes
    if "zeroinitializer" in text:
        return [0.0] * lanes
    if (m := re.search(r"<([^<>]*)>\s*$", text)) and " x " not in m[1]:
        return ([_constant(x.split()[-1]) for x in m[1].split(",")] + [None] * lanes)[:lanes]
    return [_constant(text.split()[-1]) if text.split() else None] * lanes


def _exact_lanes(a, b, lanes):
    return sum(_exact_factor(x) or _exact_factor(y) for x, y in zip(_lane_constants(a, lanes), _lane_constants(b, lanes)))


def llir_sums(llir):
    """operations written in Triton's LLVM IR, per type (a vector counts its width). tl.fma becomes llvm.fma; an fp32 tl.dot becomes a
    chain of llvm.fmuladd, which the compiler may fuse or not, so the compiled code has to show that it did. The vendor's libm calls
    each operation twice, with and without .ftz, and keeps one of the two: a pair counts once.
    exact: fused operations whose product has no rounding error; exact_mul: multiplies of that kind."""
    c, libm = collections.Counter(), collections.defaultdict(collections.Counter)
    for name, args in re.findall(r"\bcall [^\n]*?@llvm\.([\w.]*(?:fma|mul|add)[\w.]*)\(([^\n]*)", llir):
        a = _split_arguments(args)
        if (m := re.fullmatch(r"(?:fma|fmuladd)\.(?:v(\d+))?(b?f\d+)", name)):
            lanes = int(m[1] or 1)
            c[_typed("fma", m[2])] += lanes
            c[_typed("exact", m[2])] += _exact_lanes(a[0], a[1], lanes)
        elif (m := re.fullmatch(r"nvvm\.(fma|mul|add)\.r[nzmp](\.ftz)?\.(f|d|h|bf16)", name)):
            t = _LLVM_LETTERS[m[3]]
            libm[bool(m[2])][_typed(m[1], t)] += 1
            libm[bool(m[2])][_typed("exact", t)] += m[1] == "fma" and _exact_lanes(a[0], a[1], 1)
    c += libm[True] | libm[False]
    for op, lanes, typ, args in re.findall(r"= (fmul|fadd|fsub) (?:[a-z]+ )*(?:<(\d+) x )?(float|double|half|bfloat)>? ([^\n]*)", llir):
        t, lanes = _LLVM_TYPES[typ], int(lanes or 1)
        c[_typed("mul" if op == "fmul" else "add", t)] += lanes
        if op == "fmul":
            c[_typed("exact_mul", t)] += _exact_lanes(*(_split_arguments(args) + [""])[:2], lanes)
    for lanes, typ in re.findall(r"= fptosi (?:<(\d+) x )?(float|double)[^\n]* to (?:<\d+ x )?i64", llir):
        c[_typed("to_int64", _LLVM_TYPES[typ])] += int(lanes or 1)
    for asm in re.findall(r"\basm [^\n]*", llir):
        for t, lanes in re.findall(r"\bfma\.r[nzmp](?:\.ftz|\.sat)*\.(b?f\d+)(?:x(\d))?\b", asm):
            c[_typed("fma", t)] += int(lanes or 1)
    return c


def _written_by_whom(have, want, fusion):
    """kinds that show the compiler fused or split what the LLVM IR has as separate operations. A fusion counts as exact only if the numbers
    of exact products agree: as many more in the compiled code as there are new fused operations, or fewer, and not more than the IR
    has multiplies of that kind."""
    k = collections.Counter()
    for t in _TYPED:
        n, name = have["fma" + t] - want["fma" + t], "fma" + t
        if n > 0:
            exact = have["exact" + t] - want["exact" + t]
            exact = exact if 0 < exact <= min(n, want["exact_mul" + t]) else 0
            label = f"{name} ({have[name]} compiled, {want[name]} in the LLVM IR, enable_fp_fusion={fusion})"
            k["contracted_exact", label] += exact
            k["contracted", label] += n - exact
        n = min(want["fma" + t] - have["fma" + t], have["mul" + t] - want["mul" + t], have["add" + t] - want["add" + t])
        if n > 0:
            k["split", f"mul{t} + add{t} ({have[name]} {name} compiled, {want[name]} in the LLVM IR)"] += n
    return +k


def read_triton(path, sass=True):
    """one compiled Triton kernel: the .ptx or .amdgcn file, with .llir, .json and .cubin beside it"""
    stem, ext = os.path.splitext(path)
    text = open(path, errors="replace").read()
    builds, sums = read_ptx(text, path) if ext == ".ptx" else (read_amdgcn(text, path), {})
    if any(b.error for b in builds):
        return builds
    main = next((i for i, b in enumerate(builds) if b.name == os.path.basename(stem)), 0)      # not a helper function in the same file
    b, k, notes = builds[main], collections.Counter(builds[main].kinds), []
    meta = json.load(open(stem + ".json")) if os.path.exists(stem + ".json") else {}
    if meta.get("launch_pdl"):
        k["pdl_launch", "launch_pdl=True"] += 1
        if not k["pdl", "griddepcontrol.wait"]:
            k["early_read", "launch_pdl=True without griddepcontrol.wait"] += 1
    elif "launch_pdl" in meta:                               # starts after the kernel in front has ended
        for x in [x for x in k if x[0] == "early_read"]:
            del k[x]
    elif ext == ".ptx" and "NVIDIA NVVM Compiler" not in text:          # nvcc's kernels are launched by host code, Triton's as the .json says
        if meta and not any(kind == "pdl" for kind, _ in k):
            notes.append(("launch_not_stated", "launch_pdl is not in the .json: a Triton older than this option, or an edited file. The code has no launch instruction"))
        else:
            k["launch_unknown", f"launch_pdl is not in {os.path.basename(stem)}.json"] += 1
    insts = _gcn_statements(text)[0] if ext == ".amdgcn" else []
    have = sum(sums.values(), collections.Counter()) + _gcn_sums(insts)
    if os.path.exists(stem + ".llir"):
        want = llir_sums(open(stem + ".llir", errors="replace").read())
        n = collections.Counter(_gcn_name(op) for op, _ in insts)
        for t, name in (("", "f32"), (".f64", "f64")):       # float -> int64 is trunc, floor(|x| / 2^32) and one exact fma; a division has five
            want["fma" + t] += min(want["to_int64" + t], n[f"v_floor_{name}"]) + 5 * n[f"v_div_fixup_{name}"]
        k += _written_by_whom(have, want, meta.get("enable_fp_fusion"))
    elif (n := sum(have["fma" + t] for t in _TYPED)):
        k["contracted", f"fma ({n}), and no LLVM IR to say that the source wrote them"] += n
    halves = [x for x in k if x[0] == "approx" and " by " in x[1]]
    tool, cubin, machine, unread = _tool("cuobjdump"), stem + ".cubin", "", ""
    if ext == ".amdgcn":
        unread = "only the assembly text was read, not the .hsaco"
    elif not os.path.exists(cubin):
        unread = "only the PTX was read: no .cubin beside it"
    elif not tool:
        unread = "only the PTX was read: cuobjdump was not found"
    elif not sass:
        unread = "only the PTX was read: --no-sass"
    if not unread or halves and ext == ".ptx" and tool and os.path.exists(cubin):
        machine = _run(tool, "-sass", cubin)
    if halves and "FMUL" in machine and "MUFU" not in machine:     # x / 2^n became x * 2^-n, which is exact: no reciprocal is computed
        for x in halves:
            del k[x]
    notes += [("machine_code_not_read", unread)] if unread else []
    builds[main] = b._replace(kinds=+k, notes=tuple(notes))
    return builds if unread else builds + read_sass(machine, cubin, sums)


def _build_line(path, flag, value):
    """does the recorded build line have the flag, for the compiler itself? The line is in build.ninja beside the library (torch writes it),
    or in <library>.cmd. No record is no proof."""
    ninja, cmd = os.path.join(os.path.dirname(os.path.abspath(path)), "build.ninja"), path + ".cmd"
    if os.path.exists(cmd):
        text = open(cmd, errors="replace").read()
    elif os.path.exists(ninja):
        text = open(ninja, errors="replace").read()
        if os.path.basename(path) not in text:               # the record of another library
            return False
        text = "\n".join(re.findall(r"^\s*cuda_\w*cflags = .*", text, re.M))
    else:
        return False
    return set(re.findall(rf"(?<!\S)['\"]?-{{1,2}}{flag}[= ](\w+)", re.sub(r"-X(?:ptxas|assembler)[= ]\S+", "", text))) == {value}


def read_cuda_library(path):
    """a .so or .cubin: the PTX inside, if there is any, and the SASS compared with it; else the SASS alone. nvcc fuses while it writes the
    PTX, so a fused operation needs a proof that nvcc was told not to: the options that it stores with the PTX, or a recorded build line. There
    nvcc's own options follow two spaces; `-Xptxas --fmad=false` stands before them and stops only ptxas. The options that ptxas leaves in
    the machine code (.note.nv.tkinfo) have the same form in both cases."""
    tool = _tool("cuobjdump")
    if not tool:
        return [Build(os.path.basename(path), "sass", path, "", {}, "cuobjdump not found")]
    builds, sums, line = [], {}, _build_line(path, "fmad", "false")
    for part in _run(tool, "-ptx", path).split("Fatbin ptx code:")[1:]:
        head, version, code = part.partition(".version ")
        stored = re.search(r"^ptxasOptions =(.*)", head, re.M)
        told = "  --fmad false " in stored[1] if stored else line
        b, s = read_ptx(version + code.split("\nFatbin elf code:")[0], path, written=told)
        builds += b
        known = sums.setdefault(b[0].arch, {})
        for name in s.keys() & known.keys():
            if s[name] != known[name]:
                builds.append(Build(base_name(name), "ptx", path, b[0].arch, {("unknown", f"two different kernels {name} for one GPU"): 1}))
        known.update(s)
    text, sections = _run(tool, "-sass", path), collections.defaultdict(str)
    for part in re.split(r"^Fatbin elf code:", text, flags=re.M):
        if "Function : " in part:
            sections[(re.findall(r"code for (sm_\w+)", part) or [""])[0]] += part
    if not sections:
        return builds + read_sass("", path)
    for arch, part in sorted(sections.items()):
        builds += read_sass(part, path, sums.get(arch), line)
    return builds


def read_file(path, sass=True, draft=()):
    ext = os.path.splitext(path)[1]
    try:
        if ext in (".ptx", ".amdgcn"):
            return read_triton(path, sass)
        if ext in (".so", ".cubin", ".o"):
            return read_cuda_library(path)
        if ext == ".pkl":
            return read_xla_pickle(path, draft)
        if ext in (".hsaco", ".co"):
            tool = _tool("llvm-objdump")
            if not tool:
                return [Build(os.path.basename(path), "amdgcn", path, "", {}, "llvm-objdump not found")]
            return read_amdgcn(_run(tool, "-d", path), path, _build_line(path, "ffp-contract", "off"))
        text = open(path, errors="replace").read()
        if ext == ".sass":
            return read_sass(text, path)
        if ext == ".s":                                      # hipcc fuses unless it is told not to, and the text does not say
            return read_amdgcn(text, path, _build_line(path, "ffp-contract", "off"))
        if text.startswith("HloModule"):
            before = os.path.splitext(path)[0] + ".stablehlo"  # the program before optimization, if it was saved
            return read_hlo(text, path, open(before).read() if os.path.exists(before) else None, draft)
        return [Build(os.path.basename(path), "?", path, "", {}, "unknown kind of file")]
    except Exception as e:                                   # one broken file is one error in the report, not the end of the run
        return [Build(os.path.basename(path), "?", path, "", {}, f"{type(e).__name__}: {e}")]


def find_files(paths):
    """compiled files below the given files or folders, and the cache entries that hold IR alone (path of the first file). Such an entry is
    an interrupted compile, which Triton never loads, or it lost its files; the report counts them."""
    out, empty = [], []
    for p in paths:
        if not os.path.isdir(p):
            out.append(p)
            continue
        for d, _, names in os.walk(p):
            stems = {os.path.splitext(n)[0] for n in names if n.endswith((".ptx", ".amdgcn"))}
            for n in sorted(names):
                if re.match(r"(cuda_utils|hip_utils|__triton_launcher)\.", n):       # host code of Triton
                    continue
                stem, ext = os.path.splitext(n)
                if ext in (".ptx", ".amdgcn", ".so", ".pkl", ".hlo", ".s") or (ext in (".cubin", ".hsaco") and stem not in stems):
                    out.append(os.path.join(d, n))
                elif ext in (".source", ".ttir", ".ttgir", ".llir") and not {stem + x for x in (".ptx", ".amdgcn", ".cubin", ".hsaco")} & set(names):
                    empty.append(os.path.join(d, stem))
    return out, sorted(set(empty))


# ---------------------------------------------------------------------------------------------------------------------
# Judging
# ---------------------------------------------------------------------------------------------------------------------

def load_registry(path=REGISTRY):
    """{kernel name: entries}. An entry may also list the names in the compiled code under "entry"; there a * stands for any text
    (CuTe puts the argument types into the name). An entry of `runtime` or `outside` names the kernels of a file that is not scanned
    under "kernels": they have no plan operator, so the default rules of the tier hold for them, or those of a draft."""
    out = collections.defaultdict(list)
    with open(path) as f:
        data = json.load(f)
    for k in data["kernels"]:
        for n in {re.sub(r"<.*", "", x).rsplit(".", 1)[-1] for x in [k["name"], *k.get("entry", [])]}:
            out[n].append(k)
    registered = set(out)
    for e in [*data.get("runtime", ()), *data.get("outside", ())]:
        role = {"role": "draft"} if "draft" in (e.get("kind"), (e.get("assume") or "")[:5]) else {}
        for where, _, n in (x.rpartition(":") for x in e.get("kernels", ())):
            if n in registered:             # its own entry knows the tier and the GPU
                continue
            out[n].append(dict(name=n, file=where or e["file"], plan_op=None, tier=e.get("tier", ["xv", "family"]), arch=[], attrs={}, reason=e["reason"], **role))
    return dict(out)


def _runs_on(entry, arch):
    """the registry names a GPU generation (sm90, gfx942) or a vendor (nvidia, amd); an empty list means any"""
    arch = re.sub(r"^sm_(\d+).*", r"sm\1", arch)
    vendor = "nvidia" if arch.startswith("sm") else "amd" if arch.startswith("gfx") else arch
    return not entry.get("arch") or arch in entry["arch"] or vendor in entry["arch"]


def tier_of(build, entries, tier):
    """the tier a build is judged by, or None. A kernel of both tiers: the engine keeps the builds of xv in a sub-folder xa_dot* of the Triton
    cache, and the others beside it. An entry of the cache is a folder named by a hash; any other place tells nothing."""
    tiers = {t for e in entries for t in e["tier"]}
    if tier != "auto":
        return tier
    if len(tiers) == 1:
        return tiers.pop()
    paths = {os.path.abspath(build.where), os.path.realpath(build.where)}      # a relative path does not show the folder
    if any(re.search(r"/xa_dot[^/]*/", p) for p in paths):
        return "xv"
    return "family" if all(re.search(r"/[A-Z2-7]{52}/[^/]+$", p) for p in paths) else None


def op_rules(entry, tier):
    """plan operators of the entry and their compiled_rules"""
    from samepath_spec import plan
    ops = entry["plan_op"] if isinstance(entry["plan_op"], list) else [entry["plan_op"]]
    ops = [op for op in ops if op]
    return ops, sorted({r for op in ops for r in plan.get(op, tier)["compiled_rules"]})


def judge(build, registry=None, tier="auto", extra=()):
    """findings for one build. registry=None: no lookup, only the default rules of the given tier. extra: rule names that count as if
    the plan operator had named them. Kernels of one name in several files are told apart by the debug information; if that
    does not decide, the build must satisfy every candidate."""
    find = lambda sev, rule, what, op=None: {"severity": sev, "rule": rule, "where": build.where, "what": what, "plan_op": op, "kernel": build.name}
    if build.error:
        return [find("error", "unreadable", build.error)]
    if registry is None:
        if tier == "auto":
            raise ValueError("without a registry the tier must be given")
        cases = [(None, rules_for(tier, extra))]
    else:
        entries = registry.get(build.name) or [e for n, es in registry.items() if "*" in n and fnmatch.fnmatchcase(build.name, n) for e in es]
        entries = [e for e in entries if os.path.basename(e["file"] or "") in build.source] or entries
        if not entries:
            return [find("error", "unknown_kernel", "not in the registry")]
        t, cases = tier_of(build, entries, tier), []
        if t is None:
            return [find("error", "unknown_tier", "registered for several tiers, or for none, and its folder does not tell which one built it: give --tier")]
        entries = [e for e in entries if t in e["tier"]]
        if not entries:
            return [find("error", "wrong_tier", f"registered, but not for tier {t}")]
        entries = [e for e in entries if _runs_on(e, build.arch)]
        if not entries:
            return [find("error", "wrong_arch", f"registered, but not for {build.arch or 'an unknown GPU'}")]
        for e in entries:
            try:
                ops, named = op_rules(e, t)
            except KeyError as x:
                return [find("error", "unknown_plan_op", f"tier {t} has no operator {x}")]
            rules = rules_for(t, [*named, *extra])
            if e.get("role") == "draft":
                rules = {r: s for r, s in rules.items() if r in DRAFT_RULES}
            cases.append((",".join(ops) or None, rules))
    out = {}
    for op, rules in cases:
        for rule, severity in rules.items():
            hits = {x: n for x, n in build.kinds.items() if x[0] in RULES[rule] and n > 0}
            if hits and out.get(rule, {}).get("severity") != "error":
                what = "; ".join(KINDS[k] for k in sorted({k for k, _ in hits})) + ": " + ", ".join(f"{n} x {i}" for (_, i), n in sorted(hits.items()))
                out[rule] = find(severity, rule, what, op)
    return list(out.values())


def check(paths, registry=REGISTRY, tier="auto", sass=True, jobs=8, extra=(), draft=()):
    """the common report. Findings of the same kernel and rule are merged; `builds` counts them, `where` is one of them."""
    files, empty = find_files(paths)
    reg = load_registry(registry) if isinstance(registry, str) else registry
    if jobs == 1 or len(files) < 8:
        builds = [b for f in files for b in read_file(f, sass, draft)]
    else:
        with concurrent.futures.ProcessPoolExecutor(jobs) as ex:
            builds = [b for bs in ex.map(read_file, files, [sass] * len(files), [draft] * len(files), chunksize=8 if len(files) > 200 else 1) for b in bs]
    r = report(builds, " ".join(paths), reg, tier, extra)
    if empty:
        r["ok"] = False
        r["findings"].append({"severity": "error", "rule": "no_compiled_code", "where": empty[0], "what": f"{len(empty)} cache entries hold IR but no compiled code, "
                              "supply a complete compilation directory", "plan_op": None, "builds": len(empty)})
    return r


def report(builds, where, registry, tier, extra=()):
    merged, table = {}, {}
    for b in builds:
        fs = judge(b, registry, tier, extra)
        t = table.setdefault((b.name, b.isa), {"kernel": b.name, "isa": b.isa, "builds": 0, "with_error": 0, "arch": set(), "rules": collections.Counter()})
        t["builds"] += 1
        t["arch"].add(b.arch)
        t["with_error"] += any(f["severity"] == "error" for f in fs)
        for f in fs:
            t["rules"][f["rule"]] += 1
            merged.setdefault((f["kernel"], b.isa, f["severity"], f["rule"]), dict(f, isa=b.isa, builds=0))["builds"] += 1
    findings = sorted(merged.values(), key=lambda f: (f["severity"], f["rule"], f["kernel"]))
    notes = collections.defaultdict(list)
    for b in builds:
        for n in b.notes:
            notes[n].append(b.where)
    findings += [{"severity": "warn", "rule": rule, "where": w[0], "what": what, "plan_op": None, "builds": len(w)} for (rule, what), w in sorted(notes.items())]
    if not builds:
        findings = [{"severity": "error", "rule": "unreadable", "where": where, "what": "no compiled kernel found", "plan_op": None}]
    rows = [dict(t, arch=sorted(t["arch"]), rules=dict(t["rules"])) for _, t in sorted(table.items())]
    return {"check": "binary", "ok": not any(f["severity"] == "error" for f in findings), "covered": len(builds), "findings": findings,
            "stats": {"kernels": len(rows), "builds_with_error": sum(r["with_error"] for r in rows), "read": dict(collections.Counter(b.isa for b in builds))},
            "kernels": rows}


# ---------------------------------------------------------------------------------------------------------------------
# Compiling a stored Triton source for another GPU, on the CPU
# ---------------------------------------------------------------------------------------------------------------------

_RETARGET = r"""
import json, sys
from triton import compiler as c
from triton.backends.compiler import GPUTarget, Language
from triton._C.libtriton import ir
source, stem, backend, arch = sys.argv[1:]
meta = json.load(open(source[:-len(".source")] + ".json"))
target = GPUTarget(backend, int(arch) if arch.isdigit() else arch, 32 if backend == "cuda" else 64)
be, ctx = c.make_backend(target), ir.context()
ir.load_dialects(ctx); be.load_dialects(ctx)
opt = be.parse_options({k: meta[k] for k in ("num_warps", "num_ctas", "num_stages", "enable_fp_fusion") if k in meta})
stages = {}
be.add_stages(stages, opt, Language.TRITON)
m = ir.parse_mlir_module(source, ctx)
m.context = ctx
info = {"target": target, **opt.__dict__}
for ext, run in stages.items():
    m = run(m, info)
    if ext in ("llir", "ptx", "amdgcn"):
        open(f"{stem}.{ext}", "w").write(str(m))
    if ext == "cubin":                       # the machine code settles what the PTX leaves open, for example a division by 128
        open(f"{stem}.cubin", "wb").write(m)
    if ext in ("cubin", "amdgcn"):
        break
json.dump(info, open(stem + ".json", "w"), default=lambda x: getattr(x, "__dict__", str(x)))
"""


def retarget(source, arch, folder, python):
    """compile the .source file of a Triton cache entry for another GPU ("100" = sm_100, "gfx942") with the Triton of the given
    Python; returns the .ptx / .amdgcn path. No GPU is needed, so a new GPU generation can be checked before one is at hand."""
    source, stem = os.path.abspath(source), os.path.join(os.path.abspath(folder), os.path.basename(source)[:-len(".source")])
    with tempfile.TemporaryDirectory() as t:                 # MLIR takes the format from the file name
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="", TRITON_CACHE_DIR=t)
        r = subprocess.run([python, "-c", _RETARGET, source, stem, "hip" if arch.startswith("gfx") else "cuda", arch], capture_output=True, text=True, env=env, cwd=t)
    out = stem + (".amdgcn" if arch.startswith("gfx") else ".ptx")
    if r.returncode or not os.path.exists(out):
        text = (r.stderr or r.stdout).strip() or "no message"           # ptxas writes `file, line 53; error   : reason`
        reason = re.search(r"\berror\s+:.*", text) or re.search(r".*\Z", text)
        raise RuntimeError(f"does not compile for {arch}: {reason[0].strip()}")
    return out


def same_arithmetic(a, b):
    """what differs between two PTX builds of one source for two GPUs: [(kind of operation, count in a, count in b)], per type and over all
    lanes that are read. The same fused operations, additions and multiplications must be there, whatever instructions hold them."""
    sums = []
    for path in (a, b):
        with open(path, errors="replace") as f:
            builds, s = read_ptx(f.read(), path)
        if not s:
            raise ValueError(f"{path}: {builds[0].error}")
        sums.append(collections.Counter())
        for c in s.values():
            sums[-1].update({x: n - c["idle." + x] for x, n in c.items()})
    return [(x, sums[0][x], sums[1][x]) for x in [w + t for t in _TYPED for w in ("fma", "add", "mul", "div")] + ["approx"] if sums[0][x] != sums[1][x]]


def _pair_finding(a, b, name_a, name_b, where, kernel):
    """findings on the arithmetic of two builds. More multiplications alone are a warning: a packed instruction may fill an unused lane."""
    d = same_arithmetic(a, b)
    if not d:
        return []
    sev = "warn" if all(x.split(".")[0] == "mul" and n > o for x, o, n in d) else "error"
    return [{"severity": sev, "rule": "same_arithmetic_on_every_gpu", "where": where, "plan_op": None, "kernel": kernel, "isa": "ptx", "builds": 1,
             "what": ", ".join(f"{x}: {o} for {name_a}, {n} for {name_b}" for x, o, n in d)}]


def _with(r, more):
    r["findings"] = sorted(r["findings"] + more, key=lambda f: (f["severity"], f["rule"]))
    r["ok"] = r["ok"] and not any(f["severity"] == "error" for f in more)
    return r


def check_pair(a, b, registry=None, tier="xv", extra=()):
    """two PTX builds of one kernel, for two GPUs or by two compilers: the rules for each, and the same number of operations in both"""
    first, second = read_file(a), read_file(b)
    builds = first + second
    try:
        more = _pair_finding(a, b, first[0].arch, second[0].arch, f"{a} and {b}", first[0].name)
    except (OSError, ValueError) as e:
        more = [{"severity": "error", "rule": "unreadable", "where": f"{a} and {b}", "what": f"cannot compare the arithmetic: {e}", "plan_op": None}]
    return _with(report(builds, f"{a} {b}", registry, tier, extra), more)


def check_retarget(sources, arch, python, registry=None, tier="xv", base="90", extra=()):
    """compile stored Triton sources for another GPU generation, judge the result, and compare its arithmetic with the build of the
    same compiler for `base`."""
    out, builds = [], []
    with tempfile.TemporaryDirectory() as t:
        for i, src in enumerate(sources):
            dirs = [os.path.join(t, f"{i}_{x}", "xa_dot" if tier == "xv" else "base") for x in (base, arch)]
            for d in dirs:
                os.makedirs(d)
            where = f"{src} for {arch}"
            try:
                old, new = (retarget(src, x, d, python) for x, d in zip((base, arch), dirs))
            except RuntimeError as e:                        # an error, but the other kernels are still judged
                out.append({"severity": "error", "rule": "unreadable", "where": where, "what": str(e), "plan_op": None, "kernel": os.path.basename(src)[:-len(".source")]})
                continue
            builds += (made := [b._replace(where=where) for b in read_file(new)])
            if not arch.startswith("gfx"):
                out += _pair_finding(old, new, base, arch, where, made[0].name)
    return _with(report(builds, " ".join(sources), registry, tier, extra), out)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="samepath-check binary", description="look for forbidden instructions in compiled kernels", fromfile_prefix_chars="@")
    ap.add_argument("paths", nargs="+", help="files or folders: Triton cache, .ptx, .so, .cubin, .amdgcn, .s, HLO text, pickled TPU programs; @LIST reads "
                    "them from a file, one per line")
    ap.add_argument("--tier", choices=["auto", "xv", "family"], default="auto", help="auto: from the registry")
    ap.add_argument("--registry", default=REGISTRY)
    ap.add_argument("--no-registry", action="store_true", help="judge every kernel by the default rules of --tier")
    ap.add_argument("--sass", action=argparse.BooleanOptionalAction, default=True,
                    help="disassemble the .cubin of Triton kernels, which is what runs, and compare it with the PTX (on by default)")
    ap.add_argument("--rule", action="append", default=[], help="add a rule (or an exception allow_X) as if the plan operator named it")
    ap.add_argument("--draft", default="", help="TPU programs: source files of the draft model, comma separated; their arithmetic is reported, not judged")
    ap.add_argument("--pair", action="store_true", help="PATHS are two PTX builds of one kernel, for two GPUs: also compare their arithmetic")
    ap.add_argument("--retarget", metavar="ARCH", help="compile the .source of each Triton entry (give the .source or the .ptx) for this GPU (100, gfx942) and judge that instead")
    ap.add_argument("--triton-python", default=os.environ.get("SAMEPATH_TRITON_PYTHON"), help="Python with Triton for --retarget")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    if a.no_registry and a.tier == "auto":
        ap.error("--no-registry needs --tier xv or --tier family")
    reg = None if a.no_registry else load_registry(a.registry)
    if a.pair:
        if len(a.paths) != 2:
            ap.error("--pair needs two PTX files")
        r = check_pair(*a.paths, reg, a.tier, a.rule)
    elif a.retarget:
        if not a.triton_python or a.tier == "auto":
            ap.error("--retarget needs --tier and --triton-python (or SAMEPATH_TRITON_PYTHON)")
        given = [f for f in a.paths if f.endswith(".source")]
        rest = [f for f in a.paths if f not in given]
        sources = given + [f[:-4] + ".source" for f in find_files(rest)[0] if f.endswith(".ptx")]
        r = check_retarget(sources, a.retarget, a.triton_python, reg, a.tier, extra=a.rule)
    else:
        r = check(a.paths, reg, a.tier, a.sass, a.jobs, a.rule, tuple(x for x in a.draft.split(",") if x))
    if a.json:
        print(json.dumps(r, indent=1))
    else:
        for t in r["kernels"]:
            print(f"{t['kernel'][:48]:48s} {t['isa']:6s} builds {t['builds']:5d}  with errors {t['with_error']:5d}  {' '.join(f'{k}={n}' for k, n in sorted(t['rules'].items()))}")
        for f in r["findings"]:
            print(f"{f['severity']}: [{f['rule']}] {f.get('kernel', '')} ({f.get('builds', 1)} builds): {f['what'][:300]}\n    {f['where']}")
        read = " + ".join(f"{n} {isa}" for isa, n in sorted(r["stats"]["read"].items()))
        print(f"binary: {'ok' if r['ok'] else 'FAILED'}, {r['covered']} compiled kernels read ({read}), {sum(f['severity'] == 'error' for f in r['findings'])} errors")
    return 0 if r["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
