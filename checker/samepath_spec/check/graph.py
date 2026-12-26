"""Check the text target graph exported from a Hugging Face configuration.

torch.export captures prefill and a cache step at the requested prompt length.
Rules assign each rounding operation to a plan operator and record differences
in rounding boundaries in formula_differs. A separate model definition checks
the wiring, operand order, slices and cache updates using value identities.

Use --layers all for full-depth export. Exercise sampling, draft execution and
communication through runtime and response checks."""
from __future__ import annotations

import argparse
import contextlib
import copy
import functools
import hashlib
import json
import math
import operator
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field

import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx import Node

F32_T = torch.float32
INTEGERS = {torch.bool, torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64}
FLOATS = {torch.bfloat16, torch.float16, torch.float32, torch.float64}


# ------------------------------------------------------------------------------------------- 1. from a config to a graph

@dataclass
class Model:
    module: torch.nn.Module      # parameters on the meta device: real shapes, no memory
    config: object               # the text config
    buffers: dict                # real values of the buffers (inv_freq, embed_scale), read by the guards
    mode: object = field(default_factory=lambda: FakeTensorMode(allow_non_fake_inputs=True))        # see _shapes_on_cpu


@contextlib.contextmanager
def _parameters_on_meta():
    register = torch.nn.Module.register_parameter

    def patched(self, name, p):
        if p is not None and p.device.type != "meta":        # a tied weight comes twice and must stay one object
            p = torch.nn.Parameter(p.to("meta"), requires_grad=False)
        register(self, name, p)
    torch.nn.Module.register_parameter = patched
    try:
        yield
    finally:
        torch.nn.Module.register_parameter = register


def layer_kinds(module, config):
    """One hashable description per decoder layer: its type and the names and shapes of its weights."""
    types = getattr(config, "layer_types", None) or ["full_attention"] * config.num_hidden_layers
    return [(t, tuple((n, tuple(p.shape)) for n, p in layer.named_parameters()))
            for t, layer in zip(types, module.model.layers)]


def build(source, layers=None, attn="eager", experts="batched_mm", window=None):
    """`source`: a directory with config.json, or a dict with the same keys. `layers`: None = all, "kinds" = the shortest prefix
    that has every kind of layer, or a number. `window`: another sliding window than the config's.

    `experts`: under export transformers uses grouped_mm, one opaque operation for all experts. `batched_mm` is the same formula in
    visible steps.
    """
    from transformers import AutoConfig, AutoModelForCausalLM
    if isinstance(source, dict):
        source = dict(source)
        config = AutoConfig.for_model(source.pop("model_type"), **source)
    else:
        config = AutoConfig.from_pretrained(source, local_files_only=True)
    config = copy.deepcopy(config.get_text_config())
    config._attn_implementation, config._experts_implementation = attn, experts
    if window is not None:
        config.sliding_window = window
    dtype = config.dtype if isinstance(config.dtype, torch.dtype) else getattr(torch, str(config.dtype or "bfloat16"))

    def make(n):
        if n is not None and n < config.num_hidden_layers:
            config.num_hidden_layers = n
            if getattr(config, "layer_types", None):
                config.layer_types = config.layer_types[:n]
        with _parameters_on_meta():
            return AutoModelForCausalLM.from_config(config, dtype=dtype).eval()
    if layers == "kinds":
        module = make(None)
        kinds = layer_kinds(module, config)
        layers = max(kinds.index(k) for k in set(kinds)) + 1
        module = make(layers) if layers < len(kinds) else module
    else:
        module = make(layers)
    buffers = {n: b.clone() for n, b in module.named_buffers(remove_duplicate=False) if b.device.type != "meta"}
    return Model(module.to("meta"), config, buffers)


class _Prefill(torch.nn.Module):
    def __init__(self, lm):
        super().__init__()
        self.lm = lm

    def forward(self, prompt):
        return self.lm(input_ids=prompt, use_cache=False).logits


class _PrefillDecode(_Prefill):
    def forward(self, prompt, token):
        from transformers import DynamicCache
        cache = DynamicCache(config=self.lm.config)
        first = self.lm(input_ids=prompt, cache=cache, use_cache=True).logits
        return first, self.lm(input_ids=token, cache=cache, use_cache=True).logits


TORCH = torch.__file__.rsplit("/", 1)[0] + "/"


class _AnyUserFunction:
    """Stands in for torch's list of functions whose source lines are kept: every function outside torch itself."""

    def __contains__(self, frame):
        return not frame[0].startswith(TORCH) and frame[0] != __file__


@contextlib.contextmanager
def _keep_source_lines():
    """By default an exported node remembers only the lines in functions called `forward`. An error should name the line in the
    helper (eager_attention_forward, l2norm). The list is private to torch; without it the line of the innermost forward is shown."""
    from torch.fx import proxy
    before = getattr(proxy, "_STACK_TRACE_ANCHORS", None)
    if before is not None:
        proxy._STACK_TRACE_ANCHORS = _AnyUserFunction()
    try:
        yield
    finally:
        if before is not None:
            proxy._STACK_TRACE_ANCHORS = before


def _shapes_on_cpu(model):
    """Give every weight and buffer a stand-in without memory that says device="cpu". Model code can ask for the device; on "meta" it could
    take a branch that no real run takes. Tied weights stay tied."""
    done = {}
    for m in model.module.modules():
        for table in (m._parameters, m._buffers):
            for name, t in table.items():
                if t is None or getattr(t, "fake_mode", None) is model.mode:
                    continue
                if id(t) not in done:
                    with model.mode:
                        new = torch.empty(t.shape, dtype=t.dtype)
                    done[id(t)] = t, torch.nn.Parameter(new, requires_grad=False) if table is m._parameters else new
                table[name] = done[id(t)][1]


@contextlib.contextmanager
def _as_in_a_normal_call():
    """transformers asks torch.compiler.is_exporting() and then runs other formulas (a loop in place of solve_triangular). The check is
    about the formulas of a normal call, so the answer is no. Only torch itself, which needs it for the export, gets the true answer."""
    names = ("is_exporting", "is_compiling")
    before = [getattr(torch.compiler, n) for n in names]
    for n, f in zip(names, before):
        setattr(torch.compiler, n, lambda f=f: f() and sys._getframe(1).f_code.co_filename.startswith(TORCH))
    try:
        yield
    finally:
        for n, f in zip(names, before):
            setattr(torch.compiler, n, f)


def export(model, decode=True, tokens=5):
    """The functional ATen graph of one prefill of `tokens` tokens, followed (decode=True) by one step with the cache.

    `lost_regions` of the result: regions of the first graph that the decomposition removes. An autocast region is the case that matters:
    its operations are inlined without the casts that it makes in a real run."""
    _shapes_on_cpu(model)
    with model.mode:
        ids = [torch.zeros((1, n), dtype=torch.long) for n in ([tokens, 1] if decode else [tokens])]
    wrapper = (_PrefillDecode if decode else _Prefill)(model.module)
    with torch.no_grad(), _keep_source_lines(), _as_in_a_normal_call():
        first = torch.export.export(wrapper, tuple(ids), strict=False)
        ep = first.run_decompositions({})
    kept = {n.target for n in ep.graph.nodes} | {torch.ops.higher_order.wrap_with_set_grad_enabled}
    ep.lost_regions = [n for part in first.graph_module.modules() if isinstance(part, torch.fx.GraphModule) for n in part.graph.nodes
                       if isinstance(n.target, torch._ops.HigherOrderOperator) and n.target not in kept]
    return ep


# ------------------------------------------------------------------------------------- 2. nodes and what needs no owner

RENAME = {"_to_copy": "cast", "to": "cast", "type_as": "cast", "_unsafe_view": "view", "reshape": "view"}
IGNORED = {"device", "layout", "pin_memory", "memory_format", "non_blocking", "copy", "generator"}

# Move or repeat values, never change one (if the dtype stays, see Graph.free). `pad` with zeros also adds a constant.
LAYOUT = {"view", "transpose", "permute", "unsqueeze", "squeeze", "expand", "slice", "select", "split", "split_with_sizes", "getitem",
          "cat", "clone", "alias", "contiguous", "repeat_interleave", "index", "copy", "slice_scatter", "select_scatter", "pad"}
# Tensors whose value is known when the graph is made.
CONSTANT = {"zeros", "ones", "eye", "zeros_like", "new_ones", "new_zeros"}
# Integer and bool arithmetic (positions, masks). Exact, but listed one by one: an unknown operation is an error.
INTEGER = {"arange", "add", "sub", "diff", "cumsum", "eq", "ne", "le", "lt", "gt", "ge", "__and__", "triu", "tril", "cast"}
# Read only shape and dtype of their tensor argument.
SHAPE_ONLY = {"_assert_tensor_metadata", "zeros_like", "new_ones", "new_zeros"}
ZERO = -1                # the number that Graph.carry gives to a constant zero


def tensors(value):
    items = value if isinstance(value, (list, tuple)) else [value]
    return [t for t in items if isinstance(t, torch.Tensor)]


def is_float(value):
    """Everything that is not a plain integer counts: complex numbers, too, can carry a sum."""
    return any(t.dtype not in INTEGERS for t in tensors(value))


def holds(new, old):
    """Does dtype `new` represent every value of dtype `old`?"""
    return new == old or new in FLOATS and (old == torch.bool or old in FLOATS and torch.promote_types(old, new) == new)


class Graph:
    """An exported graph plus the questions that rules ask about it."""

    def __init__(self, ep, model=None):
        self.config, self.buffers = (model.config, model.buffers) if model else (None, {})
        self.nodes, self.lost_regions = list(ep.graph.nodes), getattr(ep, "lost_regions", [])
        self.position = {n: i for i, n in enumerate(self.nodes)}
        self.parameters = list(model.module.parameters()) if model else []
        self.store = self.parameters[0].dtype if self.parameters else None      # dtype between operators
        sig = ep.graph_signature
        by_name = {n.name: n for n in self.nodes}
        self.weights = {by_name[k]: v.removeprefix("lm.") for m in (sig.inputs_to_parameters, sig.inputs_to_buffers)
                        for k, v in m.items() if k in by_name}
        first, same = {}, {}             # a tied weight has several names; the first one counts
        for name, p in model.module.named_parameters(remove_duplicate=False) if model else ():
            same[name] = first.setdefault(id(p), name)
        self.weights = {n: same.get(name, name) for n, name in self.weights.items()}
        self.inputs = [by_name[k] for k in sig.user_inputs if k in by_name]
        self.mutated = list(sig.buffers_to_mutate.values()) + list(sig.user_inputs_to_mutate.values())
        self.miss = None         # the furthest point that a failed pattern reached: (matched nodes, node, reason)
        self._args, self._free = {}, {}
        # values that are fixed before the model runs: the buffers, and counters that the cache starts with
        self._known = {n: self.buffers[name] for n, name in self.weights.items() if name in self.buffers}
        self._known |= {by_name[k]: ep.constants[v] for k, v in sig.inputs_to_lifted_tensor_constants.items()
                        if k in by_name and ep.constants[v].device.type != "meta" and not hasattr(ep.constants[v], "fake_mode")}
        self.second = min((self.position[u] for n in self.inputs[1:2] for u in n.users), default=len(self.nodes))

    def dtype(self, n):
        v = n.meta.get("val")
        return v.dtype if isinstance(v, torch.Tensor) else None

    def shape(self, n):
        v = n.meta.get("val")
        return tuple(v.shape) if isinstance(v, torch.Tensor) else None

    def op(self, n):
        if n.op != "call_function":
            return n.op
        if n.target is operator.getitem:
            return "getitem"
        schema = getattr(n.target, "_schema", None)
        if schema is None or not schema.name.startswith("aten::"):
            return str(n.target)
        name = schema.name.removeprefix("aten::")
        if name == "view" and schema.overload_name == "dtype":
            return "view_dtype"          # reads the bits of one type as another
        return RENAME.get(name, name)

    def args(self, n):
        """All arguments by name with the defaults filled in, so that no argument can hide from a rule."""
        if n not in self._args:
            if n.target is operator.getitem:
                a = {"self": n.args[0], "index": n.args[1]}
            else:
                schema = n.target._schema.arguments
                a = {s.name: s.default_value if s.has_default_value() else None for s in schema}
                a.update(zip([s.name for s in schema], n.args), **n.kwargs)
            self._args[n] = a
        return self._args[n]

    def default(self, n, name):
        s = next(s for s in n.target._schema.arguments if s.name == name)
        return s.default_value if s.has_default_value() else None

    def dim(self, d, rank):
        """A dimension or a list of dimensions, counted from the front. None means all of them (sum without a dimension)."""
        if d is None:
            return tuple(range(rank))
        return tuple(x % rank for x in d) if isinstance(d, (list, tuple)) else d % rank

    def copy_of(self, n):
        """The node whose value `n` repeats bit for bit with the same shape and dtype, or None."""
        op = self.op(n)
        if op == "copy":
            src = self.args(n)["src"]
        elif op == "cat":            # the cache starts as an empty tensor
            full = [x for x in n.args[0] if 0 not in (self.shape(x) or (0,))]
            src = full[0] if len(full) == 1 else None
        elif op in ("mul", "div") and not isinstance(self.args(n)["other"], Node):
            if self.args(n)["other"] != 1 or self.args(n).get("rounding_mode"):
                return None
            src = n.args[0]
        elif op in ("clone", "alias", "contiguous", "view", "expand", "squeeze", "slice", "cast"):
            src = n.args[0]
        else:
            return None
        same = isinstance(src, Node) and self.dtype(src) == self.dtype(n) and self.shape(src) == self.shape(n)
        return src if same else None

    def value(self, n):
        """`n` without the copies in front of it."""
        while (src := self.copy_of(n)) is not None:
            n = src
        return n

    def widening(self, n):
        """A cast that represents every value of its input exactly."""
        src = self.dtype(n.args[0]) if self.op(n) == "cast" else None
        return src is not None and src != self.dtype(n) and holds(self.dtype(n), src)

    def free(self, n):
        """Why `n` needs no owner, or None if it needs one."""
        if n not in self._free:
            self._free[n] = self._why_free(n)
        return self._free[n]

    def _why_free(self, n):
        if n.op in ("placeholder", "output"):
            return n.op
        op = self.op(n)
        if n.op != "call_function":
            return None
        if op == "_assert_tensor_metadata":
            return "assertion"
        inputs = [] if op in SHAPE_ONLY else n.all_input_nodes
        if not is_float(n.meta.get("val")) and not any(is_float(i.meta.get("val")) for i in inputs):
            return "integer" if op in INTEGER | LAYOUT | CONSTANT else None
        if self.copy_of(n) is not None:
            return "copy"
        if op == "index" and not all(i is None or self.dtype(i) == torch.int64 for i in self.args(n)["indices"]):
            return None
        if op == "pad" and (self.args(n)["mode"] != "constant" or self.args(n)["value"]):
            return None
        if op in LAYOUT:
            return "layout" if self.keeps_values(n) else None
        if op in CONSTANT:
            return "constant"
        if op == "where":        # a mask: chooses between two constants
            sides = [self.args(n)["self"], self.args(n)["other"]]
            if all(self.constant(s, self.dtype(n)) for s in sides):
                return "constant"
        return "widening" if self.widening(n) else None

    def keeps_values(self, n):
        """A copy or a concatenation can change the dtype. It is a move only if the new dtype holds every value of the old one."""
        op = self.op(n)
        if op == "getitem":                                  # one of the results of an operation, with its own dtype
            return True
        read = {"copy": "src", "index": "self"}.get(op)      # `copy` replaces all of `self`; the indices are not values
        moved = [self.args(n)[read]] if read else n.all_input_nodes
        new = tensors(n.meta["val"])[0].dtype
        return all(holds(new, self.dtype(i)) for i in moved)

    def constant(self, v, dtype):
        if isinstance(v, Node):
            return self.op(v) in CONSTANT
        return torch.tensor(v, dtype=dtype).item() == v

    def users(self, n, stop=()):
        """The nodes that compute with the value of `n`: users of `n`, seen through everything that needs no owner."""
        out, todo, seen = [], [n], set()
        while todo:
            for u in todo.pop().users:
                if u in seen or self.op(u) in SHAPE_ONLY:
                    continue
                seen.add(u)
                if u in stop:
                    out.append(u)
                elif self.free(u) and u.op != "output":
                    todo.append(u)
                else:
                    out.append(u)
        return out

    def known(self, n):
        """The value of a node that depends on no input (positions, masks), computed on the CPU. ValueError if it does depend on one."""
        if n not in self._known:
            if n.op != "call_function":
                raise ValueError(f"{n} is not known before the model runs")
            shape_only = self.op(n) in SHAPE_ONLY
            args = torch.fx.node.map_arg(n.args, lambda i: torch.empty(self.shape(i), dtype=self.dtype(i)) if shape_only else self.known(i))
            self._known[n] = n.target(*args, **{k: "cpu" if k == "device" else x for k, x in n.kwargs.items()})
        return self._known[n]

    def carry(self, n, made):
        """`made` has a tensor of numbers for some nodes, one number per element. Returns the numbers of `n`, which must be made of these nodes
        and of zeros by moves alone. The moves are done by torch itself, on the numbers. ValueError if there is anything else on the way."""
        done = {}

        def numbers(n):
            n = self.value(n)
            if n in made:
                return made[n]
            if n not in done:
                done[n] = moved(n)
            return done[n]

        def moved(n):
            op, shape = self.op(n), self.shape(n)
            if op in ("zeros", "zeros_like", "new_zeros"):
                return torch.full(shape, ZERO)
            if op == "cast" and self.widening(n):
                return numbers(n.args[0])
            if n.op != "call_function" or op not in LAYOUT or not self.free(n):
                name = self.weights.get(n) or (self.text(n) if n.op == "call_function" else str(n))
                raise ValueError(f"{name} is neither a move nor the result of an operator that may be read here")
            a = self.args(n)
            if op == "index":
                return n.target(numbers(a["self"]), [i if i is None else self.known(i) for i in a["indices"]])
            if op == "copy":
                return numbers(a["src"]).expand(shape)
            if op == "pad":
                return torch.nn.functional.pad(numbers(a["self"]), a["pad"], value=ZERO)
            if op == "view":
                return numbers(n.args[0]).reshape(shape)
            args = torch.fx.node.map_arg(n.args, numbers)
            try:
                return n.target(*args, **n.kwargs)
            except (RuntimeError, IndexError) as e:      # a move that torch refuses to do
                raise ValueError(f"{self.text(n)}: {str(e).splitlines()[0]}") from None
        return numbers(n)

    def phase(self, n):
        return "prefill" if self.position[n] < self.second else "decode"

    def past(self, n):
        """How many tokens the cache holds when `n` runs."""
        return 0 if self.phase(n) == "prefill" else self.shape(self.inputs[0])[1]

    # ---- where a node comes from
    def module(self, n):
        stack = list((n.meta.get("nn_module_stack") or {}).values())
        path = stack[-1][0].removeprefix("lm").lstrip(".") if stack else ""
        return re.sub(r"\.slice\([^)]*\)", "", path)         # torch's name for `layers[:n]`, which appears if a module is used twice

    def module_class(self, n):
        stack = list((n.meta.get("nn_module_stack") or {}).values())
        return stack[-1][1].rsplit(".", 1)[-1] if stack else ""

    def line(self, n):
        frames = re.findall(r'File "([^"]+)", line (\d+), in (\S+)\n\s*(.*)', n.meta.get("stack_trace") or "")
        if not frames:
            return "source line unknown"
        path, line, _, text = frames[-1]
        path = path.split("site-packages/")[-1] if "site-packages/" in path else path.rsplit("/", 1)[-1]
        return f"{path}:{line}: {text.strip()}"

    def where(self, n):
        return f"{self.module(n) or 'model'} | {self.line(n)}"

    def text(self, n):
        shown = [("tensor" if isinstance(a, Node) else "[...]" if isinstance(a, (list, tuple)) and any(isinstance(x, Node) for x in a)
                  else str(a)) for a in n.args]
        return f"{self.op(n)}({', '.join(shown)})"


# --------------------------------------------------------------------------------------------------------- 3. patterns

class Pat:
    """A pattern. `match(g, value, m)` yields every way to extend the match `m` (bindings by name; "#" = the claimed nodes)."""

    def fail(self, g, node, m, reason):
        if g.miss is None or len(m["#"]) > g.miss[0]:
            g.miss = (len(m["#"]), node, reason)


def match(g, p, value, m):
    if isinstance(p, Pat):
        yield from p.match(g, value, m)
    elif isinstance(p, (list, tuple)):
        if isinstance(value, (list, tuple)) and len(p) == len(value):
            found = [m]
            for q, v in zip(p, value):
                found = [f2 for f in found for f2 in match(g, q, v, f)]
            yield from found
    elif not isinstance(value, Node) and type(value) in (type(p), int, float) and value == p:
        yield m


class V(Pat):
    """Any value, bound to a name. The same name twice means the same value."""

    def __init__(self, name):
        self.name = name

    def match(self, g, v, m):
        if isinstance(v, Node):
            v = self.resolve(g, v)
            if v is not None and m.get(self.name, v) is v:
                yield {**m, self.name: v}

    def resolve(self, g, v):
        return g.value(v)


class W(V):
    """A weight or buffer of the model, possibly widened to fp32."""

    def resolve(self, g, v):
        v = g.value(v)
        while g.op(v) == "cast" and g.widening(v):
            v = g.value(v.args[0])
        return v if v in g.weights else None


class N(Pat):
    """A literal argument (number, dtype, list of dimensions), bound to a name. Guards decide whether it is right."""

    def __init__(self, name):
        self.name = name

    def match(self, g, v, m):
        if not isinstance(v, Node) and m.get(self.name, v) == v:
            yield {**m, self.name: v}


class Op(Pat):
    """One ATen operation. Every argument that the pattern does not mention must have its default value."""

    def __init__(self, name, *args, **named):
        self.names, self.args, self.named = name.split("|"), args, named

    def match(self, g, v, m):
        if not isinstance(v, Node):
            return
        n = g.value(v)
        if g.op(n) not in self.names:
            return self.fail(g, n, m, f"expected {'|'.join(self.names)}, found {g.text(n)}")
        given = dict(g.args(n))
        first = [given.pop(k) for k in list(given)[:len(self.args)]]
        named = {k: given.pop(k, None) for k in self.named}
        for k, x in given.items():
            if k not in IGNORED and x != g.default(n, k):
                return self.fail(g, n, m, f"argument {k}={x} of {g.op(n)} is not covered by the rule")
        m = m if g.free(n) else {**m, "#": m["#"] | {n}}
        orders = [first, first[::-1]] if g.op(n) in ("mul", "add") and len(first) == 2 else [first]
        for order in orders:
            yield from match(g, list(self.args) + list(self.named.values()), order + list(named.values()), m)


class L(Pat):
    """The inner pattern, possibly behind operations that only rearrange one tensor. The pair (what is read, the inner node) is noted in
    "_moves". Coverage.guard refuses the match if the order of the elements changes in between."""

    def __init__(self, inner):
        self.inner = inner

    def match(self, g, v, m):
        read = v
        while isinstance(v, Node):
            v = g.value(v)
            yield from match(g, self.inner, v, {**m, "_moves": (*m.get("_moves", ()), (read, v))})
            v = v.args[0] if g.free(v) == "layout" and g.op(v) not in ("cat", "getitem", "copy", "slice_scatter", "select_scatter") else None


class Wide(Pat):
    """The inner pattern in fp32: behind a widening cast, or already fp32."""

    def __init__(self, inner):
        self.inner = inner

    def match(self, g, v, m):
        n = g.value(v) if isinstance(v, Node) else None
        if n is None or g.dtype(n) != F32_T:
            return self.fail(g, n or v, m, "expected a value in fp32") if isinstance(v, Node) else None
        yield from match(g, self.inner, n.args[0] if g.op(n) == "cast" and g.widening(n) else n, m)


class Round(Pat):
    """One rounding from fp32 to the dtype between operators (bf16)."""

    def __init__(self, inner):
        self.inner = inner

    def match(self, g, v, m):
        n = g.value(v) if isinstance(v, Node) else None
        if n is None or g.op(n) != "cast" or g.dtype(n) != g.store or g.dtype(n.args[0]) != F32_T:
            return self.fail(g, n, m, f"expected a rounding fp32 -> {g.store}, found {g.text(n)}") if n else None
        yield from match(g, self.inner, n.args[0], {**m, "#": m["#"] | {n}})


class As(Pat):
    """The inner pattern, with the node itself bound to a name (for an operator with a second output)."""

    def __init__(self, name, inner):
        self.name, self.inner = name, inner

    def match(self, g, v, m):
        if isinstance(v, Node) and m.get(self.name, g.value(v)) is g.value(v):
            yield from match(g, self.inner, v, {**m, self.name: g.value(v)})


class Alt(Pat):
    def __init__(self, *inner):
        self.inner = inner

    def match(self, g, v, m):
        for p in self.inner:
            yield from match(g, p, v, m)


class Any(Pat):
    def match(self, g, v, m):
        yield m


ANY = Any()


# ------------------------------------------------------------------------------------------------------------ 4. rules

@dataclass
class Rule:
    name: str
    op: object                   # plan operator, or {form: plan operator}
    forms: list                  # [(form, pattern)], the most specific first; the first one that matches counts
    guard: object = None         # guard(g, m, form) -> None if fine, else what is wrong
    when: object = None          # when(g, m) -> False: the rule does not apply here (no error)
    outputs: object = None       # outputs(g, m) -> nodes that others may use, besides the last node of the pattern
    group: object = None         # group(g, m) -> key; claims with the same operator and key are one plan operator
    find: object = None          # own search instead of `forms`
    wide: tuple = ()             # forms whose result stays in fp32; every other result is handed over in the storage dtype
    reads: dict = field(default_factory=dict)   # operand, or (form, operand) -> dtype; every other operand is read in the storage dtype
    note: str = ""               # where the exported formula differs from the plan


@dataclass
class Claim:
    rule: Rule
    form: str
    root: Node
    m: dict
    inner: set = field(default_factory=set)     # nodes without an owner that lie inside (only for long templates)
    id: int = -1                                # number of the plan operator

    @property
    def nodes(self):
        return self.m["#"]

    @property
    def op(self):
        return self.rule.op[self.form] if isinstance(self.rule.op, dict) else self.rule.op


def origins(g, n):
    """The operations or graph inputs that made the value `n`, seen through everything that needs no owner."""
    out, todo, seen = [], [n], set()
    while todo:
        x = g.value(todo.pop())
        if x in seen:
            continue
        seen.add(x)
        if g.free(x) in (None, "placeholder", "constant") or not x.all_input_nodes or g.op(x) == "pad":      # a pad adds zeros
            out.append(x)
        if g.free(x) not in (None, "placeholder", "constant"):
            todo += x.all_input_nodes
    return out


def last_axis(g, n, d):
    return d is not None and g.dim(d, len(g.shape(n))) in (len(g.shape(n)) - 1, (len(g.shape(n)) - 1,))


def eps_ok(g, m):
    want = g.config.rms_norm_eps
    return None if m["eps"] == want else f"eps is {m['eps']}, the config says {want}"


def fp32_of(x, eps="eps", axis="axis"):
    """x / sqrt(mean(x^2) + eps) in fp32."""
    x = Wide(x)
    s = Op("add", Op("mean", Op("pow", x, 2), N(axis), True), N(eps))
    return Op("mul", x, Alt(Op("rsqrt", s), Op("pow", s, -0.5)))


def weighted_norm(x, weight):
    return Round(Op("mul", fp32_of(x), W(weight)))


NORMS = [
    ("round_then_weight", Op("mul", W("weight"), Round(fp32_of(V("x"))))),                       # Qwen3
    ("weight_plus_one", Round(Op("mul", fp32_of(V("x")), Op("add", W("weight"), 1.0)))),         # Qwen3.5 / 3.6
    ("weight_in_fp32", weighted_norm(V("x"), "weight")),                                         # Gemma
    ("no_weight", Round(fp32_of(V("x")))),                                                       # Gemma v_norm
]
ROUTER_NORM = ("router_scale", Op("mul", Op("mul", Round(fp32_of(V("x"))), W("weight")), N("root_size")))


def norm_guard(g, m, form):
    x, w = m["x"], m.get("weight")
    if not last_axis(g, x, m["axis"]):
        return f"the mean is over dimension {m['axis']}, not over the last one"
    if w is not None and g.shape(w) != g.shape(x)[-1:]:
        return f"weight {g.weights[w]} has shape {g.shape(w)}, the input ends with {g.shape(x)[-1]}"
    if form == "router_scale" and m["root_size"] != g.config.hidden_size ** -0.5:
        return f"router scale is {m['root_size']}, expected 1/sqrt(hidden_size)"
    return eps_ok(g, m)


def is_heads(g, m):
    return len(g.shape(m["x"])) == 4


def projection(g, n):
    """"q", "k" or "v" if the value `n` is the output of that projection."""
    names = {g.weights.get(g.value(g.args(o)["weight"]), "") if g.op(o) == "linear" else "" for o in origins(g, n)}
    found = {m.group(1) if (m := re.search(r"\.([qkv])_proj\.weight$", x)) else None for x in names}
    return found.pop() if len(found) == 1 else None


def qk_guard(g, m, form):
    source = projection(g, m["x"])
    if form == "no_weight":
        m["role"] = "v"
        ok = source == "v" or source == "k" and getattr(g.config, "attention_k_eq_v", False)
        return norm_guard(g, m, form) or (None if ok else f"norm without a weight on the {source} projection")
    m["role"] = source
    if source not in ("q", "k") or not g.weights[m["weight"]].endswith(f".{source}_norm.weight"):
        return f"weight {g.weights[m['weight']]} is applied to the {source} projection"
    return norm_guard(g, m, form)


def in_attention(g, m):
    return re.match(r".*layers\.\d+\.[^.]+|", g.module(m["root"])).group(0)


def rope_frequencies(g, name):
    """1 / theta^(2i/d), from the config."""
    kind = name.rsplit(".", 1)[-1].removesuffix("inv_freq").strip("_")
    p = g.config.rope_parameters
    p = p[kind] if kind else p
    layer = g.config.per_layer_config[kind] if kind and hasattr(g.config, "per_layer_config") else g.config
    d = getattr(layer, "head_dim", None) or g.config.hidden_size // g.config.num_attention_heads
    turned = int(d * p.get("partial_rotary_factor", 1.0))
    base = d if p["rope_type"] == "proportional" else turned
    still = (d - turned) // 2 if p["rope_type"] == "proportional" else 0
    return [p["rope_theta"] ** (-2.0 * i / base) for i in range(turned // 2)] + [0.0] * still


def rope_table_guard(g, m, form):
    if form == "angle":
        if g.dtype(m["position"]) != torch.int64 or g.config.max_position_embeddings > 2 ** 24:
            return "positions must be integers that fp32 holds exactly"
        p = g.known(m["position"]).squeeze(-1)
        start = g.past(m["root"])
        if not torch.equal(p, torch.arange(start, start + p.shape[-1]).expand_as(p)):
            return f"positions are {p.flatten().tolist()}, expected {p.shape[-1]} tokens from {start} on"
        name = g.weights[m["inv_freq"]]
        have, want = g.buffers.get(name), rope_frequencies(g, name)
        if have is None or have.dtype != F32_T or len(have) != len(want):
            return f"no fp32 table {name} with {len(want)} frequencies"
        if any(abs(a - b) > 2 ** -23 * b for a, b in zip(have.tolist(), want)):
            return f"{name} is not theta^(-2i/d) of the config"
    elif angle(g, m["root"]) is None:
        return "not made from position x frequency"


def angle(g, n):
    """The product position x inv_freq behind an entry of the rotary table (rounded or not), or None."""
    made = origins(g, n)
    if len(made) != 1:
        return None
    if g.op(made[0]) in ("cast", "cos", "sin"):
        return angle(g, made[0].args[0])
    is_product = g.op(made[0]) == "mul" and any(g.weights.get(g.value(i), "").endswith("inv_freq") for i in made[0].all_input_nodes)
    return made[0] if is_product else None


def trig(g, n):
    """{"cos"} or {"sin"} if `n` comes only from that half of the rotary table."""
    return {g.op(o) for r in origins(g, n) for o in (origins(g, r.args[0]) if g.op(r) == "cast" else [r])}


def one_table(g, m):
    return angle(g, m["root"])


X = V("x")
ROTATED = Op("cat", [Op("neg", Op("slice", X, N("dim"), N("half"), N("end"))), Op("slice", X, N("dim"), 0, N("half"))], N("dim_cat"))


def rope_guard(g, m, form):
    size = g.shape(m["x"])[-1]
    if not last_axis(g, m["x"], m["dim"]) or not last_axis(g, m["x"], m["dim_cat"]) or m["half"] * 2 != size:
        return f"the rotated halves are not the two halves of the last dimension ({size})"
    if trig(g, m["cos"]) != {"cos"} or trig(g, m["sin"]) != {"sin"}:
        return "x must be multiplied by cos and rotate_half(x) by sin of the rotary table"


def attention_scores():
    s = Op("matmul", V("q"), Op("transpose", V("k"), N("k_dim0"), N("k_dim1")))
    s = Alt(Op("mul", s, N("scale")), s)                     # x 1.0 (Gemma) is a copy, not an operation
    return Alt(Op("add", s, V("mask")), s)


def attention_guard(g, m, form):
    q, k, v = (g.shape(m[x]) for x in "qkv")
    if len(q) != 4 or k != v or q[:2] != k[:2] or q[3] != k[3] or q[1] != g.config.num_attention_heads:
        return f"shapes of q, k, v do not fit: {q}, {k}, {v}"
    if {g.dim(m["k_dim0"], 4), g.dim(m["k_dim1"], 4)} != {2, 3}:
        return "k is not transposed over tokens and head dimension"
    if g.dim(m["axis"], 4) != 3:
        return f"softmax over dimension {m['axis']}, the plan sums over the key tokens (-1)"
    if m["softmax_dtype"] != F32_T:
        return f"softmax in {m['softmax_dtype']}, not fp32"
    want = 1.0 if g.config.model_type.startswith("gemma4") else q[3] ** -0.5
    if m.setdefault("scale", 1.0) != want:
        return f"scores are scaled by {m['scale']}, expected {want}"
    return mask_guard(g, m, q[2], k[2])


def sliding_window(config, layer):
    types = getattr(config, "layer_types", None)
    return config.sliding_window if types and types[layer] == "sliding_attention" else None


def mask_guard(g, m, tokens, keys):
    """Token i sees the keys up to itself, with a sliding window the last `window` of them. The mask is 0 there and the lowest number elsewhere.
    With a window the cache may drop keys outside the visible window."""
    layer = int(re.search(r"layers\.(\d+)", g.module(m["root"])).group(1))
    total, window = g.past(m["root"]) + tokens, sliding_window(g.config, layer)
    if not min(total, tokens + (window or total) - 1) <= keys <= total:
        return f"{keys} keys for {tokens} tokens after {total - tokens}" + (f", window {window}" if window else "")
    age = torch.arange(keys - tokens, keys)[:, None] - torch.arange(keys)
    sees = (age >= 0) & (age < (window or keys))
    if "mask" not in m:
        return None if sees.all() else "no causal mask"
    mask = g.known(m["mask"])
    if mask.shape[-2:] != sees.shape or not torch.equal(mask == 0, sees.expand_as(mask)) or (mask[mask != 0] > torch.finfo(g.store).min).any():
        return "the mask is not 0 for the visible keys and the lowest number for the others"


def linear_role(g, m):
    name = g.weights[m["weight"]]
    return "lm_head_call" if g.module(m["root"]) == "lm_head" else "gdn_inproj" if ".in_proj_" in name else "linear_call"


def linear_guard(g, m, form):
    if m["bias"] is not None:
        return f"{g.weights[m['weight']]} comes with a bias, the operator has none"
    if len(g.shape(m["weight"])) != 2 or g.dtype(m["weight"]) != g.store or g.dtype(m["x"]) != g.store:
        return "expected a 2-D weight and an input, both in the storage dtype"


def linear(name, op, note="", group=None):
    form = ("matrix_product", Op("linear", V("x"), W("weight"), Alt(N("bias"), W("bias"))))
    return Rule(name, op, [form], linear_guard, lambda g, m: linear_role(g, m) == name, group=group, note=note)


def act_guard(g, m, form):
    act = getattr(g.config, "hidden_act", None) or g.config.hidden_activation
    want = {"silu": "silu", "gelu_pytorch_tanh": "gelu_tanh"}.get(act)
    have = "silu" if "approximate" not in m else "gelu_" + m["approximate"]
    return None if have == want else f"activation is {have}, the config says {act}"


def gate_guard(g, m, form):
    same = g.shape(m["gate"]) == g.shape(m["up"])
    return act_guard(g, m, form) if same else f"shapes differ: {g.shape(m['gate'])}, {g.shape(m['up'])}"


def depends(g, n, on):
    """Does the value `n` depend on the value `on`?"""
    todo, seen = [n], set()
    while todo:
        x = todo.pop()
        if x is on:
            return True
        if x not in seen and g.position[x] > g.position[on]:
            seen.add(x)
            todo += x.all_input_nodes
    return False


def residual_guard(g, m, form):
    if g.shape(m["x"]) != g.shape(m["residual"]) or g.dtype(m["root"]) != g.store:
        return "residual and update must have the same shape and the storage dtype"


def is_residual(g, m):
    return all(isinstance(m[x], Node) and g.shape(m[x]) for x in ("x", "residual")) and depends(g, m["x"], m["residual"])


def norm_scale_guard(g, m, form):
    return eps_ok(g, m) or (None if g.shape(m["layer_scalar"]) in ((), (1,)) else "layer_scalar is not one number")


def softcap_guard(g, m, form):
    want = getattr(g.config, "final_logit_softcapping", None)
    return None if m["cap"] == want else f"cap is {m['cap']}, the config says {want}"


def embed_guard(g, m, form):
    if form == "scaled":
        name = g.weights[m["embed_scale"]]
        want = torch.tensor(g.config.hidden_size ** 0.5, dtype=g.store)
        if name not in g.buffers or not torch.equal(g.buffers[name].to(g.store), want):
            return f"{name} is not sqrt(hidden_size) in the storage dtype"
    if g.shape(m["weight"]) != (g.config.vocab_size, g.config.hidden_size):
        return f"embedding table has shape {g.shape(m['weight'])}"


TOPK = As("_topk", Op("topk", Op("softmax", V("logits"), N("axis"), N("softmax_dtype")), N("k")))
TOP = Op("getitem", TOPK, 0)
SHARE = Op("div", TOP, Op("sum", TOP, N("sum_axis"), True))


def router_guard(g, m, form):
    k = getattr(g.config, "num_experts_per_tok", None) or getattr(g.config, "top_k_experts", None)
    logits = g.shape(m["logits"])
    if not last_axis(g, m["logits"], m["axis"]) or not last_axis(g, m["logits"], m["sum_axis"]) or m["softmax_dtype"] != F32_T:
        return "softmax and renormalization must be over the experts, in fp32"
    if m["k"] != k or logits[-1] != g.config.num_experts:
        return f"top-{m['k']} of {logits[-1]} experts, the config says top-{k} of {g.config.num_experts}"


UP = Op("bmm", Op("index", W("gate_up"), [V("ids")]), V("x"))
PARTS = As("_parts", Op("split", L(UP), N("split"), N("split_axis")))


def experts(act):
    return Op("bmm", Op("index", W("down"), [V("ids")]), L(Op("mul", act(Op("getitem", PARTS, 0)), Op("getitem", PARTS, 1))))


def experts_guard(g, m, form):
    e, up, h = g.shape(m["gate_up"])
    if g.shape(m["down"]) != (e, h, up // 2) or m["split"] * 2 != up or not last_axis(g, m["_parts"].args[0], m["split_axis"]):
        return f"expert weights do not fit: {g.shape(m['gate_up'])}, {g.shape(m['down'])}, split {m['split']}"
    if not all(g.op(o) == "topk" for o in origins(g, m["ids"])):
        return "the expert numbers do not come from the router's top-k"
    return act_guard(g, m, form)


COMBINE = Op("sum", Op("mul", V("y"), V("w")), N("axis"))


def combine_guard(g, m, form):
    y, w = g.shape(m["y"]), g.shape(m["w"])
    if len(y) != 3 or g.dim(m["axis"], 3) not in (1, (1,)) or w != (*y[:2], 1):
        return f"expected a sum over the experts of y [T, k, N] x w [T, k, 1], got {y}, {w}, dimension {m['axis']}"
    if {g.op(o) for o in origins(g, m["y"])} != {"bmm"}:
        return "y is not the output of the experts"


def shared_guard(g, m, form):
    ok = g.shape(m["weight"]) == (1, g.config.hidden_size) and g.shape(m["routed"]) == g.shape(m["shared"]) == g.shape(m["h"])
    return None if ok else "shapes do not fit"


def conv_guard(g, m, form):
    ch = g.shape(m["x"])[1]
    one = all(m[x] in (1, [1]) for x in ("stride", "dilation"))
    pad = m["padding"][0] if isinstance(m["padding"], list) else m["padding"]
    if not one or m["groups"] != ch or g.shape(m["weight"]) != (ch, 1, g.config.linear_conv_kernel_dim) or pad not in (0, g.shape(m["weight"])[2] - 1):
        return "not a depthwise causal convolution with the kernel size of the config"


def gdn_gate_guard(g, m, form):
    if form == "decay" and not (g.weights[m["a_log"]].endswith(".A_log") and g.weights[m["dt_bias"]].endswith(".dt_bias")):
        return f"decay uses {g.weights[m['a_log']]} and {g.weights[m['dt_bias']]}"


def l2norm_guard(g, m, form):
    if m["eps"] != 1e-6 or not last_axis(g, m["x"], m["axis"]) or g.shape(m["x"])[-1] != g.config.linear_key_head_dim:
        return f"expected x / sqrt(sum(x^2) + 1e-6) over the key dimension, got eps {m['eps']}, dimension {m['axis']}"


def from_input_projection(g, m):
    x = m.get("b", m.get("a"))
    return all(g.op(o) == "linear" and ".in_proj_" in g.weights.get(g.value(g.args(o)["weight"]), "") for o in origins(g, x))


def gdn_out_guard(g, m, form):
    return norm_guard(g, m, form) or (None if g.shape(m["z"]) == g.shape(m["x"]) else "gate and value have different shapes")


# ---- the gated delta rule. Hugging Face unrolls it (one step per token or per chunk), so its pattern is a function: it is exported with
# the shapes found in the model and compared with the model's graph node by node.

def gdn_step(q, k, v, beta, decay, state):
    """Token by token: S = S exp(g) + k (v - S^T k) beta, y = S^T q. Everything in fp32, heads first. Returns y and S."""
    q = q / q.shape[-1] ** 0.5
    y = torch.zeros_like(v)
    for i in range(q.shape[2]):
        kt = k[:, :, i]
        state = state * decay[:, :, i].exp()[..., None, None]
        delta = (v[:, :, i] - (state * kt.unsqueeze(-1)).sum(dim=-2)) * beta[:, :, i].unsqueeze(-1)
        state = state + kt.unsqueeze(-1) * delta.unsqueeze(-2)
        y[:, :, i] = (state * q[:, :, i].unsqueeze(-1)).sum(dim=-2)
    return y, state


def gdn_chunk(q, k, v, beta, decay, state=None, size=64):
    """The same recurrence, `size` tokens at a time: inside a chunk a unit triangular system is solved."""
    tokens = q.shape[2]
    q = q * q.shape[-1] ** -0.5
    pad = torch.nn.functional.pad
    extra = -tokens % size
    q, k, v = (pad(x, (0, 0, 0, extra)) for x in (q, k, v))
    beta, decay = (pad(x, (0, extra)) for x in (beta, decay))
    vb, kb = v * beta.unsqueeze(-1), k * beta.unsqueeze(-1)
    q, k, kb, vb = (x.reshape(*x.shape[:2], -1, size, x.shape[-1]) for x in (q, k, kb, vb))
    total = decay.reshape(*decay.shape[:2], -1, size).cumsum(dim=3)
    later = torch.ones(size, size, dtype=torch.bool, device=q.device).triu(1)
    between = (total.unsqueeze(4) - total.unsqueeze(3)).masked_fill(later, float("-inf")).exp()
    system = (kb @ k.transpose(-1, -2)) * between
    inside = (q @ k.transpose(-1, -2)) * between
    kb = kb * total.exp().unsqueeze(-1)
    vn, kn = (torch.linalg.solve_triangular(system, x, upper=False, unitriangular=True) for x in (vb, kb))
    if state is None:
        state = torch.zeros((*k.shape[:2], k.shape[-1], v.shape[-1]), dtype=F32_T, device=q.device)
    y = torch.zeros_like(vn)
    q = q * total.exp().unsqueeze(-1)
    k = k * (total[..., -1:] - total).exp().unsqueeze(-1)
    whole = total[..., -1].exp()[..., None, None]
    for i in range(vn.shape[2]):
        new = vn[:, :, i] - kn[:, :, i] @ state
        y[:, :, i] = q[:, :, i] @ state + inside[:, :, i] @ new
        state = state * whole[:, :, i] + k[:, :, i].transpose(-1, -2) @ new
    return y.reshape(*y.shape[:2], -1, y.shape[-1])[:, :, :tokens], state


class _Function(torch.nn.Module):
    def __init__(self, f, dtype):
        super().__init__()
        self.f, self.dtype = f, dtype

    def forward(self, q, k, v, beta, decay, state=None):
        y, state = self.f(q, k, v, beta, decay, state)
        return y.transpose(1, 2).to(self.dtype), state


@functools.lru_cache(None)
def gdn_template(form, tokens, heads, kd, vd, dtype):
    def t(*shape):
        return torch.zeros((1, heads, *shape), dtype=F32_T, device="meta")
    args = [t(tokens, kd), t(tokens, kd), t(tokens, vd), t(tokens), t(tokens)] + ([] if form == "chunk64" else [t(kd, vd)])
    with torch.no_grad():
        ep = torch.export.export(_Function(gdn_step if form == "step" else gdn_chunk, dtype), tuple(args), strict=False)
        return Graph(ep.run_decompositions({}))


def same_operation(g, n, t, p, same_node):
    """Is `n` in graph `g` the operation `p` of graph `t`: same name, shape, dtype and constants? `same_node(a, b)` decides on tensors."""
    def same(a, b):
        if isinstance(b, Node):
            return isinstance(a, Node) and same_node(a, b)
        if isinstance(b, (list, tuple)):
            return isinstance(a, (list, tuple)) and len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
        return a == b
    if g.op(n) != t.op(p) or g.shape(n) != t.shape(p) or g.dtype(n) != t.dtype(p):
        return False
    skip = IGNORED | ({"size"} if t.op(p) in ("view", "expand") else set())       # the shape was compared; the list may contain -1
    return all(same(g.args(n)[k], x) for k, x in t.args(p).items() if k not in skip)


def lockstep(g, root, t, troot):
    """Compare two graphs backwards from their outputs. Returns {template node: model node}, or None (and sets g.miss)."""
    bound, todo = {}, [(root, troot)]
    later = lambda a, b: todo.append((a, b)) or True
    while todo:
        n, p = todo.pop()
        n, p = g.value(n), t.value(p)
        if p in bound:
            ok = bound[p] is n
        else:
            bound[p] = n
            if p.op == "placeholder":
                ok = g.shape(n) == t.shape(p) and g.dtype(n) == t.dtype(p)
            else:
                ok = n.op == "call_function" and same_operation(g, n, t, p, later)
        if not ok:
            if g.miss is None or len(bound) > g.miss[0]:
                g.miss = (len(bound), n, f"the recurrence has {t.text(p)} here, the model has {g.text(n)}")
            return None
    return bound


def find_recurrence(g, root):
    c = g.config
    if not hasattr(c, "linear_num_value_heads") or g.op(root) != "cast" or g.dtype(root) != g.store or len(g.shape(root)) != 4 \
            or g.shape(root)[2:] != (c.linear_num_value_heads, c.linear_value_head_dim) or g.op(g.value(root.args[0])) != "transpose":
        return
    tokens = g.shape(root)[1]
    for form in ["step"] * (tokens == 1) + ["chunk64", "chunk64_with_state"]:
        t = gdn_template(form, tokens, c.linear_num_value_heads, c.linear_key_head_dim, c.linear_value_head_dim, g.store)
        out, state = (t.value(x) for x in t.nodes[-1].args[0])
        bound = lockstep(g, root, t, out)
        if bound is None:
            continue
        for p in t.nodes:        # the new state is not needed for y: walk forward to it, if the model keeps it
            p = t.value(p)
            if p not in bound and p.op == "call_function" and all(t.value(i) in bound for i in p.all_input_nodes):
                first = bound[t.value(p.all_input_nodes[0])]
                for u in same_value_users(g, first):
                    if same_operation(g, u, t, p, lambda a, b: g.value(a) is bound[t.value(b)]):
                        bound[p] = g.value(u)
                        break
        m = {p.name: n for p, n in bound.items() if p.op == "placeholder"}
        inner = {n for p, n in bound.items() if p.op != "placeholder"}
        m.update({"#": frozenset(n for n in inner if not g.free(n)), "root": root, "_state": bound.get(state)})
        yield form, m, inner
        return


def same_value_users(g, n):
    """Users of `n` and of its copies."""
    out, todo = [], [n]
    while todo:
        for u in todo.pop().users:
            todo.append(u) if g.copy_of(u) is not None and g.value(u) is g.value(n) else out.append(u)
    return out


LONG = Wide(V("x"))
RULES = [
    Rule("embedding_lookup", "embed", [
        ("scaled", Op("mul", Op("embedding", W("weight"), V("ids"), padding_idx=ANY), W("embed_scale"))),
        ("plain", Op("embedding", W("weight"), V("ids"), padding_idx=ANY))], embed_guard, reads={"ids": torch.int64},
        note="Gemma: Hugging Face rounds sqrt(hidden_size) to the storage dtype first (53.066 becomes 53.0 for 2816). The plan multiplies with the "
             "fp32 value."),
    Rule("rope_table", "rope_table", [
        ("angle", Op("mul", Op("cast", V("position"), dtype=F32_T), W("inv_freq"))),
        ("cos", Op("cos", V("angle"))), ("sin", Op("sin", V("angle")))], rope_table_guard, group=one_table,
         wide=("angle", "cos", "sin"), reads={"position": torch.int64, "angle": F32_T}),
    Rule("rope_table_rounding", "rope_table", [("round", Round(V("table")))], rope_table_guard,
         lambda g, m: trig(g, m["table"]) in ({"cos"}, {"sin"}), group=one_table, reads={"table": F32_T},
         note="Hugging Face computes the angle, cos and sin in fp32 and rounds the table to the storage dtype. The plan computes them in fp64 on "
              "the host and keeps the table in fp32. Hugging Face also computes the frequencies in fp32, so that some are not the nearest fp32 "
              "number (24 of 64 in Qwen3-8B); the rule accepts a relative error of 2^-23."),
    Rule("rmsnorm_pattern", "rmsnorm", [ROUTER_NORM] + NORMS, norm_guard, lambda g, m: not is_heads(g, m),
         note="Hugging Face leaves the order of the sum of squares to the library. Form round_then_weight (Qwen3) rounds twice, before and "
              "after the weight; the plan rounds once, after the weight. Router norm of Gemma: Hugging Face multiplies by scale and by "
              "1/sqrt(hidden) one after the other; the plan folds both into one bf16 weight."),
    Rule("qk_norm_pattern", "qk_norm_rope", NORMS, qk_guard, is_heads, group=in_attention),
    Rule("rope_apply", "qk_norm_rope", [("rotation", Op("add", Op("mul", X, V("cos")), Op("mul", ROTATED, V("sin"))))],
         rope_guard, lambda g, m: projection(g, m["x"]) is None, group=in_attention,
         note="Hugging Face computes both products and the sum in the storage dtype (three roundings). The plan computes in fp32 with one "
              "fused multiply-add and rounds once."),
    Rule("rope_apply", "rope", [("rotation", Op("add", Op("mul", X, V("cos")), Op("mul", ROTATED, V("sin"))))],
         rope_guard, lambda g, m: projection(g, m["x"]) is not None, note="As qk_norm_rope."),
    Rule("attention_core", "attention", [
        ("softmax_attention", Op("matmul", Round(Op("softmax", attention_scores(), N("axis"), N("softmax_dtype"))), V("v")))],
        attention_guard,
        note="Hugging Face computes scores and output in the storage dtype and normalizes over the whole row. The plan works in fp32 in fixed "
             "blocks of tokens and merges the blocks."),
    linear("linear_call", "linear", "Hugging Face leaves the order of the sum to the library. The plan fixes it."),
    linear("lm_head_call", "lm_head"),
    linear("gdn_inproj", "gdn_inproj", group=in_attention),
    Rule("silu_gate", "silu_mul", [("silu", Op("mul", Op("silu", V("gate")), V("up")))], gate_guard,
         note="Hugging Face rounds the activation to the storage dtype before the product. The plan rounds once, after it."),
    Rule("gelu_gate", "gelu_mul", [("gelu", Op("mul", Op("gelu", V("gate"), approximate=N("approximate")), V("up")))], gate_guard,
         note="As silu_gate."),
    Rule("sigmoid_gate", "sigmoid_gate_mul", [("sigmoid", Op("mul", V("x"), Op("sigmoid", V("gate"))))],
         lambda g, m, form: None if g.shape(m["x"]) == g.shape(m["gate"]) else "gate and value have different shapes",
         lambda g, m: {g.op(o) for o in origins(g, m["x"])} == {"matmul"},
         note="As silu_gate."),
    Rule("residual_add", "residual_add", [("add", Op("add", V("residual"), V("x")))], residual_guard, is_residual,
         note="In Hugging Face the next norm reads the rounded sum. In the plan it reads the fp32 sum before the rounding."),
    Rule("norm_residual_scale", "norm_residual_scale", [
        ("two_norms", Op("mul", Op("add", V("residual"), weighted_norm(Op("add", weighted_norm(V("a"), "weight_a"), weighted_norm(V("b"), "weight_b")),
                                                                      "weight")), W("layer_scalar"))),
        ("one_norm", Op("mul", Op("add", V("residual"), weighted_norm(V("x"), "weight")), W("layer_scalar")))], norm_scale_guard,
        note="Hugging Face rounds to the storage dtype after every norm, after each sum and after the scale. The plan rounds once, at the end."),
    Rule("softcap", "softcap", [("tanh", Op("mul", Op("tanh", Op("div", V("x"), N("cap"))), N("cap")))], softcap_guard,
         note="Hugging Face rounds after each of the three steps. The plan computes in fp32."),
    Rule("moe_router", {"softmax_topk": "moe_router", "softmax_topk_expert_scale": "moe_router_gemma4"}, [
        ("softmax_topk_expert_scale", Op("mul", SHARE, Op("index", W("expert_scale"), [Op("getitem", TOPK, 1)]))),
        ("softmax_topk", Round(SHARE))], router_guard,
        wide=("softmax_topk_expert_scale",), outputs=lambda g, m: [u for u in m["_topk"].users if g.op(u) == "getitem" and g.args(u)["index"] == 1],
        note="Qwen: Hugging Face rounds the weights to the storage dtype, the plan keeps fp32. Gemma: Hugging Face takes the softmax over all "
             "experts, then the k largest, then renormalizes; the plan takes the k largest logits first and normalizes over them (equal in "
             "exact arithmetic). torch.topk does not say which of two equal values comes first; the plan takes the smaller expert number."),
    Rule("moe_experts", "moe_experts", [
        ("silu", experts(lambda x: Op("silu", x))), ("gelu", experts(lambda x: Op("gelu", x, approximate=N("approximate"))))], experts_guard,
        reads={"ids": torch.int64},
        note="As linear_call and silu_gate."),
    Rule("moe_combine", "moe_combine", [("fp32", Round(COMBINE)), ("storage", COMBINE)], combine_guard, reads={("fp32", "w"): F32_T},
         note="Qwen (form storage): Hugging Face rounds every product output x weight to the storage dtype. The plan sums in fp32 in rank order, in "
              "four parts of the row that are then added as a tree."),
    Rule("moe_shared_gate", "moe_shared_gate_add", [
        ("sigmoid", Op("add", V("routed"), Op("mul", Op("sigmoid", Op("linear", V("h"), W("weight"))), V("shared"))))], shared_guard,
        note="Hugging Face rounds the gate logit, the sigmoid, the product and the sum to the storage dtype."),
    Rule("gdn_conv", "gdn_conv", [
        ("depthwise_silu", Op("silu", As("_kept", L(As("_conv", Op("conv1d", V("x"), L(W("weight")), None, N("stride"), N("padding"), N("dilation"),
                                                                    N("groups")))))))], conv_guard),
    Rule("gdn_recurrence", {"beta": "gdn_gate", "decay": "gdn_gate"}, [
        ("beta", Op("sigmoid", V("b"))),
        ("decay", Op("mul", Op("neg", Op("exp", W("a_log"))), Op("softplus", Op("add", Wide(V("a")), W("dt_bias")))))],
        gdn_gate_guard, from_input_projection, group=in_attention, wide=("decay",)),
    Rule("gdn_recurrence", "gdn_l2norm", [("fp32", Op("mul", LONG, Op("rsqrt", Op("add", Op("sum", Op("mul", LONG, LONG), N("axis"), True), N("eps")))))],
         l2norm_guard, wide=("fp32",), note="Hugging Face keeps the result in fp32 and uses a reciprocal square root. The plan divides by the root and rounds to bf16."),
    Rule("gdn_recurrence", "gdn_recurrence", [], find=find_recurrence, outputs=lambda g, m: [m["_state"]] if m["_state"] else [],
         note="Form chunk64 is the same recurrence as form step, but solved 64 tokens at a time with torch.linalg.solve_triangular, whose order "
              "of operations is the library's: equal in exact arithmetic, not in bits, so Hugging Face's prefill and decode do not agree bit "
              "for bit. The plan uses chunks of 64 at absolute positions for both, and rounds intermediate results to bf16 where Hugging Face "
              "keeps fp32."),
    Rule("gdn_out", "gdn_out", [
        ("norm_gate", Round(Op("mul", Op("mul", W("weight"), Round(fp32_of(V("x")))), Op("silu", Wide(V("z"))))))], gdn_out_guard,
        note="Hugging Face rounds three times (norm, weight, gate)."),
]


# --------------------------------------------------------------------------------------- 5. what the engine expects to run

# Per model type: which rule forms may occur, and how many plan operators each kind of layer has. A model can consist of known
# operators only and still not be the model that the engine implements (another activation, a missing norm): this catches it.
_MOE = {"moe_router": 1, "moe_experts": 1, "moe_combine": 1}
_DENSE_FFN = {"rmsnorm": 2, "residual_add": 2, "silu_mul": 1}
_MOE_FFN = {**_DENSE_FFN, "moe_shared_gate_add": 1, **_MOE}
_HYBRID_FORMS = {
    "embedding_lookup/plain", "rmsnorm_pattern/weight_plus_one", "qk_norm_pattern/weight_plus_one", "sigmoid_gate/sigmoid", "silu_gate/silu",
    "gdn_inproj/matrix_product", "gdn_conv/depthwise_silu", "gdn_recurrence/beta", "gdn_recurrence/decay", "gdn_recurrence/fp32",
    "gdn_recurrence/chunk64", "gdn_recurrence/step", "gdn_out/norm_gate"}
_MOE_FORMS = {"moe_router/softmax_topk", "moe_experts/silu", "moe_combine/storage", "moe_shared_gate/sigmoid"}
_ENDS = {"embed": 1, "rope_table": 1, "rmsnorm": 1, "lm_head": 1}
_COMMON = {"rope_table/angle", "rope_table/cos", "rope_table/sin", "rope_table_rounding/round", "rope_apply/rotation",
           "attention_core/softmax_attention", "linear_call/matrix_product", "lm_head_call/matrix_product", "residual_add/add"}


def _hybrid(ffn, linears, forms=frozenset()):
    """Qwen3.5 / 3.6 / 3.8: full attention in some layers, Gated DeltaNet in the others"""
    return {"forms": _COMMON | _HYBRID_FORMS | forms, "outside": _ENDS, "layers": {
        "full_attention": {"qk_norm_rope": 1, "attention": 1, "sigmoid_gate_mul": 1, "linear": 4 + linears, **ffn},
        "linear_attention": {"gdn_inproj": 1, "gdn_conv": 1, "gdn_gate": 1, "gdn_l2norm": 2, "gdn_recurrence": 1, "gdn_out": 1,
                             "linear": 1 + linears, **ffn}}}


_QWEN_MOE = _hybrid(_MOE_FFN, 3 + 1, _MOE_FORMS)        # the shared expert has three matrices, the router one
_GEMMA4 = {"qk_norm_rope": 1, "attention": 1, "rmsnorm": 5, "residual_add": 1, "gelu_mul": 1, "norm_residual_scale": 1, "moe_router_gemma4": 1,
           "moe_experts": 1, "moe_combine": 1}
PROFILES = {
    "qwen3": {
        "forms": _COMMON | {"embedding_lookup/plain", "rmsnorm_pattern/round_then_weight", "qk_norm_pattern/round_then_weight", "silu_gate/silu"},
        "outside": _ENDS,
        "layers": {"full_attention": {"rmsnorm": 2, "linear": 7, "qk_norm_rope": 1, "attention": 1, "silu_mul": 1, "residual_add": 2}}},
    "qwen3_5_moe_text": _QWEN_MOE, "qwen3_5_text": _hybrid(_DENSE_FFN, 3),
    "gemma4_text": {
        "forms": _COMMON | {
            "embedding_lookup/scaled", "rmsnorm_pattern/weight_in_fp32", "rmsnorm_pattern/router_scale", "qk_norm_pattern/weight_in_fp32",
            "qk_norm_pattern/no_weight", "gelu_gate/gelu", "norm_residual_scale/two_norms", "moe_router/softmax_topk_expert_scale",
            "moe_experts/gelu", "moe_combine/fp32", "softcap/tanh"},
        "outside": {**_ENDS, "softcap": 1}, "table_per_kind_of_layer": True,
        # the layers with full attention use the k projection for v as well
        "layers": {"sliding_attention": {**_GEMMA4, "linear": 4 + 3 + 1}, "full_attention": {**_GEMMA4, "linear": 3 + 3 + 1}}},
}


# --------------------------------------------------------------------------------------- 6. every operation needs an owner

class Coverage:
    """Assigns every operation to a rule and builds the plan-level graph."""

    def __init__(self, g):
        self.g, self.findings, self.claims, self.owner = g, [], [], {}
        self.explained = set()           # nodes that an error about their rule already covers

    def error(self, rule, node, what, op=None):
        where = node if isinstance(node, str) else self.g.where(node)
        self.findings.append({"severity": "error", "rule": rule, "where": where, "what": what, "plan_op": op})

    def run(self):
        g = self.g
        for m in g.mutated:
            self.error("mutation", str(m), "the model writes to a buffer or an input in place")
        for n in g.lost_regions:
            what = "a region that the export removes"
            if "autocast" in str(n.target):
                what = "an autocast region: a real run computes in other dtypes there"
            self.error("region", n, f"{n.target}({', '.join(str(a) for a in n.args if not isinstance(a, Node))}) is {what}")
        self.need = [n for n in g.nodes if not g.free(n)]
        for n in reversed(self.need):          # from the outputs: the largest pattern that ends here comes first
            schema = getattr(n.target, "_schema", None)
            if n.target is not operator.getitem and (schema is None or not schema.name.startswith("aten::")):
                self.error("unknown_operation", n, f"{g.text(n)} is not an ATen operation (control flow or a custom operator)")
            elif schema is not None and schema.is_mutable:
                self.error("mutation", n, f"{g.text(n)} writes in place")
            elif n not in self.owner and n not in self.explained:
                self.assign(n)
        self.claims.reverse()                  # in execution order
        self.findings.reverse()
        self.escapes()
        self.group()
        self.flow()
        self.weights_used()
        return self

    def candidates(self, n):
        g = self.g
        for r in RULES:
            if r.find:
                for form, m, inner in r.find(g, n):
                    yield Claim(r, form, n, m, inner), None
                continue
            best = None
            for form, pattern in r.forms:
                for m in match(g, pattern, n, {"#": frozenset()}):
                    if n not in m["#"]:
                        continue
                    m = {**m, "root": n}
                    if r.when and not r.when(g, m):
                        continue
                    wrong = self.guard(r, m, form)
                    if best is None or wrong is None:
                        best = Claim(r, form, n, m), wrong
                    if wrong is None:
                        break
                if best:
                    break
            if best:
                yield best

    def guard(self, r, m, form):
        """The reason why this match is refused, or None. A guard that meets something it was not written for refuses it."""
        g, want = self.g, F32_T if form in r.wide else self.g.store
        try:
            wrong = r.guard(g, m, form) if r.guard else None
            wrong = wrong or self.moves(m)
        except (TypeError, ValueError, LookupError, AttributeError) as e:
            return f"the guard cannot decide ({type(e).__name__}: {e})"
        if wrong:
            return wrong
        for k, v in m.items():
            if isinstance(v, Node) and v not in g.weights and not k.startswith("_") and k != "root":
                have, fits = g.dtype(v), r.reads.get((form, k), r.reads.get(k, g.store))
                if have != fits:
                    return f"operand {k} is {have}, expected {fits}"
        return None if g.dtype(m["root"]) == want else f"the result is {g.dtype(m['root'])}, expected {want}"

    def moves(self, m):
        """Inside an operator nothing may change places: a reshape between two of its steps is fine, a transposition is not. The one
        exception is the output of the convolution, which is cut to the tokens; Reader.gdn_conv checks which part is kept."""
        for read, inner in m.get("_moves", ()):
            if inner is not m.get("_conv") and self.g.value(read) is not inner:
                numbers = torch.arange(math.prod(self.g.shape(inner)))
                there = self.g.carry(read, {inner: numbers.reshape(self.g.shape(inner))})
                if not torch.equal(there.flatten(), numbers):
                    return f"elements change places between {self.g.text(inner)} and the next step"

    def assign(self, n):
        """Find the rule that owns `n`."""
        g = self.g
        g.miss = None
        found = list(self.candidates(n))
        right = [c for c, wrong in found if wrong is None]
        if len(right) > 1:
            self.error("ambiguous", n, f"{g.text(n)} fits several rules: {', '.join(c.rule.name + '/' + c.form for c in right)}")
            return
        if not right:
            if found:
                c, wrong = max(found, key=lambda f: len(f[0].nodes))
                self.error(c.rule.name, n, wrong, c.op)
                self.explained |= c.nodes
                return
            what = f"{g.text(n)} belongs to no rule"
            if g.miss and g.miss[0] >= 2:
                what += f"; the closest pattern stops at {g.where(g.miss[1])}: {g.miss[2]}"
            self.error("unclaimed", n, what)
            return
        c = right[0]
        twice = [x for x in c.nodes if x in self.owner]
        if twice:
            self.error("ambiguous", twice[0], f"{g.text(twice[0])} is claimed by {self.owner[twice[0]].rule.name} and by {c.rule.name}", c.op)
            return
        self.claims.append(c)
        self.owner.update({x: c for x in c.nodes})

    def escapes(self):
        """A value inside a rule must not be used outside: the plan's operator does not produce it."""
        for c in self.claims:
            out = {c.root, *(c.rule.outputs(self.g, c.m) if c.rule.outputs else [])}
            stop = set(c.nodes) | c.inner | out
            for n in c.nodes - out:
                for u in self.g.users(n, stop):
                    if u not in stop:
                        self.error("inner_value_used", u, f"{self.g.text(u)} uses the result of {self.g.text(n)}, which is inside {c.rule.name}", c.op)

    def group(self):
        """Number the plan operators. Claims with the same key (q and k side of one kernel) share a number."""
        g = self.g
        members = {}
        for c in self.claims:
            members.setdefault((c.op, self.g.phase(c.root), c.rule.group(g, c.m)) if c.rule.group else id(c), []).append(c)
        last = lambda cs: max(g.position[c.root] for c in cs)
        for i, cs in enumerate(sorted(members.values(), key=last)):      # execution order: an operator runs when all its operands exist
            for c in cs:
                c.id = i

    def sources(self, n):
        """What made the value `n`: numbers of plan operators, "ids", "constant", the name of a weight, or "unknown"."""
        def label(o):
            if o in self.owner:
                return self.owner[o].id
            if o.op == "placeholder":
                return "ids" if o in self.g.inputs else self.g.weights.get(o, "constant")
            return "constant" if self.g.free(o) else "unknown"
        return list(dict.fromkeys(label(o) for o in origins(self.g, n)))

    def role(self, n):
        """"q", "k", "v": which side of the attention made the value `n`."""
        g, roles = self.g, set()
        for o in origins(g, n):
            c = self.owner.get(o)
            if c is not None and c.rule.name == "rope_apply":
                roles.add(self.role(c.m["x"]))
            else:
                roles.add(c.m.get("role") if c is not None and c.rule.name == "qk_norm_pattern" else projection(g, o))
        return roles.pop() if len(roles) == 1 else None

    def flow(self):
        """Operands must be results of plan operators. Constants (zeros put in place of a head, say) are fine only where listed."""
        fine = {("embedding_lookup", "ids"): "ids", ("rope_table", "position"): "constant", ("attention_core", "mask"): "constant",
                ("gdn_conv", "x"): "constant", ("gdn_recurrence", "state"): "constant"}
        for c in self.claims:
            for k, v in c.m.items():
                if isinstance(v, Node) and v not in self.g.weights and not k.startswith("_") and k != "root":
                    for s in self.sources(v):
                        if isinstance(s, str) and s != "unknown" and s != fine.get((c.rule.name, k)):
                            self.error("operand", c.root, f"operand {k} of {c.rule.name} is made of {s}, not only of results of operators", c.op)
            if c.rule.name == "attention_core":
                for x in "qkv":
                    if self.role(c.m[x]) != x:
                        self.error("attention_core", c.root, f"operand {x} of the attention does not come from the {x} projection", c.op)

    def weights_used(self):
        """A weight that no operator reads means that a part of the model is gone."""
        used = {n for c in self.claims for v in c.m.values() for n in (v if isinstance(v, (set, frozenset)) else [v]) if isinstance(n, Node)}
        used |= {self.g.value(i) for n in self.explained | set(self.owner) for i in n.all_input_nodes}
        names = {self.g.weights[n] for n in used if n in self.g.weights}         # by name: a tied weight can be two inputs of the graph
        for n, name in self.g.weights.items():
            if n.name.startswith("p_") and name not in names:
                self.error("weight_not_used", name, "no operator reads this weight")

    def plan_graph(self):
        """The list of plan operators in execution order: what to compute, without saying how."""
        g, ops = self.g, {}
        types = getattr(g.config, "layer_types", None) or ["full_attention"] * g.config.num_hidden_layers
        for c in self.claims:
            module = g.module(c.root)
            layer = re.search(r"layers\.(\d+)", module)
            layer = int(layer.group(1)) if layer else None
            nodes = {k: v for k, v in c.m.items() if isinstance(v, Node) and not k.startswith("_") and k != "root"}
            part = {"rule": c.rule.name, "form": c.form, "module": module,
                    "inputs": {k: [s for s in self.sources(v) if s != c.id] for k, v in nodes.items() if v not in g.weights},
                    "weights": {k: g.weights[v] for k, v in nodes.items() if v in g.weights},
                    "attributes": {k: v if isinstance(v, (int, float, str)) else str(v) for k, v in c.m.items()
                                   if not isinstance(v, (Node, frozenset)) and not k.startswith("_") and v is not None},
                    "shape": list(g.shape(c.root) or ())}
            op = ops.setdefault(c.id, {"id": c.id, "op": c.op, "phase": self.g.phase(c.root), "layer": layer,
                                       "layer_type": types[layer] if layer is not None else None, "parts": []})
            op["parts"].append(part)
        return {"model_type": g.config.model_type, "layers": g.config.num_hidden_layers, "ops": [ops[i] for i in sorted(ops)]}


def check_profile(graph, cover, profiles=PROFILES):
    """Compare with what the engine implements for this model type."""
    profile = profiles.get(graph["model_type"])
    if profile is None:
        cover.error("profile", "config", f"no profile for model type {graph['model_type']!r}; known: {sorted(profiles)}")
        return
    other = {str(p.dtype) for p in cover.g.parameters} - {"torch.bfloat16"}
    if other:
        cover.error("profile", "config", f"weights in {', '.join(sorted(other))}; the plan is written for bf16 weights")
    counts = defaultdict(Counter)
    for op in graph["ops"]:
        counts[op["phase"], op["layer"]][op["op"]] += 1
        for p in op["parts"]:
            if f"{p['rule']}/{p['form']}" not in profile["forms"]:
                cover.error("profile", p["module"], f"{p['rule']}/{p['form']} is not part of {graph['model_type']}", op["op"])
        forms = sorted(p["form"] for p in op["parts"] if p["rule"] == "rope_table")
        if op["op"] == "rope_table" and forms != ["angle", "cos", "sin"]:
            cover.error("profile", op["parts"][0]["module"], f"a rotary table made of {', '.join(forms)}, not of one cos and one sin", op["op"])
    types = {op["layer"]: op["layer_type"] for op in graph["ops"]}
    outside = dict(profile["outside"])
    if profile.get("table_per_kind_of_layer"):
        outside["rope_table"] = len(set(types.values()) - {None})
    for (phase, layer) in sorted({(p, l) for p, _ in counts for l in (None, *range(graph["layers"]))}, key=str):
        want = outside if layer is None else profile["layers"].get(types.get(layer), {})
        have = counts[phase, layer]
        for op in sorted(set(want) | set(have)):
            if want.get(op, 0) != have[op]:
                cover.error("profile", "outside the layers" if layer is None else f"model.layers.{layer}",
                            f"{phase}: {have[op]} x {op}, the engine runs {want.get(op, 0)}", op)


def check_plan(cover, plan):
    """The rules and the plan must name each other."""
    operators = {e["op"]: set(e["graph_rules"]) for e in plan.operators("xv")}
    for r in RULES:
        for op in (r.op.values() if isinstance(r.op, dict) else [r.op]):
            if op not in operators:
                cover.error("plan", f"rule {r.name}", f"the plan has no operator {op}", op)
            elif r.name not in operators[op]:
                cover.error("plan", f"rule {r.name}", f"operator {op} does not list this rule in graph_rules", op)
    known = {r.name for r in RULES} | {"not_in_graph"}
    for op, names in operators.items():
        for name in sorted(names - known):
            cover.error("plan", f"operator {op}", f"graph_rules names {name}, which does not exist", op)


# ------------------------------------------------------------------------------------------- 7. wiring: who reads what

# Every element of every tensor gets a 64-bit number that says how it was computed: a hash of the operator, its weights and the numbers of
# the elements that it reads. Two elements with the same number come from the same computation. `Definition` runs a model as it is
# written there by hand, `Reader` runs the exported graph, both on numbers and with the same `Operators`. Dtypes, epsilons and other
# parameters are not part of a number: the guards of the rules have checked them.

def signed(x):
    x %= 2 ** 64
    return x - 2 ** 64 if x >= 2 ** 63 else x


def scramble(x):
    """The mixing steps of splitmix64: x ^= x >> n, x *= odd number. In place where it can be, the logits of a long prompt are large."""
    x = (x >> 30).bitwise_xor_(x).mul_(signed(0xBF58476D1CE4E5B9))
    x = (x >> 27).bitwise_xor_(x).mul_(signed(0x94D049BB133111EB))
    return (x >> 31).bitwise_xor_(x)


def mix(name, *values):
    """The number of "operator `name` applied to these numbers, in this order", element by element. Integers may stand for numbers."""
    h = torch.tensor(signed(int.from_bytes(hashlib.sha256(repr(name).encode()).digest()[:8], "little")))
    for v in values:
        h = scramble(h * 31 + v)
    return h


def row(x):
    """One number for each row: which numbers it holds and in which order."""
    return scramble(x + scramble(torch.arange(1, x.shape[-1] + 1))).sum(-1)


def digest(name, x):
    """One integer for the numbers in a tensor, in their order but whatever its shape. For messages, not for the comparison. Graph and
    definition arrange the operands of an operator alike, except around the rotary table, where only the set of numbers counts: Qwen3.5 / 3.6
    has three equal copies of the table, and heads come before tokens in Qwen and after them in Gemma."""
    return row(torch.unique(x) if name in ("angle", "cos", "sin", "rope") else x.flatten()).item()


class Operators:
    """The operators of the plan on numbers. The last dimension is the one that an operator sums over or that its row has; the others may
    be arranged in any way. With `log`, every call notes what it read and made."""

    def __init__(self, log=False):
        self.log = [] if log else None

    def done(self, name, weights, reads, result):
        if self.log is not None:
            made = result[0] if isinstance(result, tuple) else result
            self.log.append((name, weights, {k: digest(name, v) for k, v in reads.items()}, digest(name, made)))
        return result

    def of_rows(self, name, weights, width, **reads):
        """An operator in which every output element depends on complete rows of its operands."""
        h = mix((name, weights), *(row(x) for x in reads.values()))
        return self.done(name, weights, reads, mix("element", h[..., None], torch.arange(width)))

    def of_elements(self, name, weights=(), **reads):
        """An operator that treats every element on its own."""
        return self.done(name, weights, reads, mix((name, weights), *reads.values()))

    def embed(self, weight, ids, width):
        return self.done("embed", weight, {"ids": ids}, mix(("embed", weight), ids[..., None], torch.arange(width)))

    def angle(self, table, position, width):
        """`position` [..., 1]: the positions themselves, not numbers for them."""
        return self.done("angle", table, {"position": position}, mix(("angle", table), position, torch.arange(width)))

    def rope(self, x, cos, sin):
        half = x.shape[-1] // 2
        other = torch.cat([mix("minus", x[..., half:]), x[..., :half]], -1)
        return self.done("rope", (), {"x": x, "cos": cos, "sin": sin}, mix("rope", x, cos, other, sin))

    def add(self, residual, x):
        return self.done("residual_add", (), {"residual": residual, "x": x}, mix("residual_add", scramble(residual) + scramble(x)))

    def attention(self, q, k, v, first, count):
        """q [..., T, D], k and v [..., K, D]. Token t reads the keys first[t] ... first[t] + count[t] - 1, in this order. The sum over a run of
        keys is a polynomial hash, so that it needs one pass over the keys."""
        base = signed(0x9E3779B97F4A7C15)
        pairs, total = mix("key and value", row(k), row(v)), [torch.zeros(k.shape[:-2], dtype=torch.int64)]
        for i in range(k.shape[-2]):
            total.append(total[-1] * base + pairs[..., i])
        total = torch.stack(total, -1)
        power = torch.tensor([signed(pow(base, n, 2 ** 64)) for n in count.tolist()])
        read = total[..., first + count] - total[..., first] * power
        h = mix("attention", row(q), read, count)
        return self.done("attention", (), {"q": q, "k": k, "v": v}, mix("element", h[..., None], torch.arange(v.shape[-1])))

    def router(self, weights, logits, k):
        """The k largest: their weights and their expert numbers, by rank."""
        h, rank = mix(("router", weights), row(logits))[..., None], torch.arange(k)
        return self.done("moe_router", weights, {"logits": logits}, (mix("weight", h, rank), mix("expert", h, rank)))

    def experts(self, weights, ids, x, width):
        """ids [...], x [..., N]: one expert for each row of x."""
        h = mix(("moe_experts", weights), ids, row(x))
        return self.done("moe_experts", weights, {"ids": ids, "x": x}, mix("element", h[..., None], torch.arange(width)))

    def combine(self, y, w):
        """y [T, k, N], w [T, k, 1]: the sum over the experts in the order of their ranks."""
        return self.done("moe_combine", (), {"y": y, "w": w}, mix("moe_combine", *(z for r in range(y.shape[1]) for z in (y[:, r], w[:, r]))))

    def shared_gate(self, weight, h, routed, shared):
        return self.done("moe_shared_gate", weight, {"h": h, "routed": routed, "shared": shared},
                         mix(("moe_shared_gate", weight), row(h)[..., None], routed, shared))

    def norm_residual_scale(self, weights, scalar, residual, a, b):
        h = mix(("norm_residual_scale", weights, scalar), row(a), row(b))[..., None]
        return self.done("norm_residual_scale", weights, {"residual": residual, "a": a, "b": b}, mix("sum", h, residual, torch.arange(a.shape[-1])))

    def conv(self, weight, x):
        """x [C, T, taps]: for every output the numbers that it reads, oldest first. Channel c uses row c of the weight."""
        channel = torch.arange(len(x))[:, None]
        return self.done("gdn_conv", weight, {"x": x}, mix(("gdn_conv", weight), channel, *x.unbind(-1)))

    def decay(self, weights, a):
        return self.done("decay", weights, {"a": a}, mix(("decay", weights), a, torch.arange(a.shape[-1])))

    def recurrence(self, q, k, v, beta, decay, state):
        """q, k, v [H, T, D], beta and decay [H, T], state [H, Dk, Dv]. Returns the outputs [T, H, Dv] and the new state."""
        reads = {"q": q, "k": k, "v": v, "beta": beta, "decay": decay, "state": state}
        h, out = row(state.flatten(1)), []
        q, k, v = row(q), row(k), row(v)
        for t in range(q.shape[1]):
            h = mix("step", h, k[:, t], v[:, t], beta[:, t], decay[:, t])
            out.append(mix("output", h, q[:, t]))
        y = mix("element", torch.stack(out)[..., None], torch.arange(state.shape[2]))
        return self.done("gdn_recurrence", (), reads, (y, mix("state", h[:, None], torch.arange(state[0].numel())).reshape(state.shape)))

    def gdn_out(self, weight, x, z):
        return self.done("gdn_out", weight, {"x": x, "z": z}, mix(("gdn_out", weight), row(x)[..., None], z, torch.arange(z.shape[-1])))


def tokens_from(start, n):
    """The numbers of the token ids at positions start ... start + n - 1."""
    return mix("token", torch.arange(start, start + n))


class Definition:
    """The models by hand: which operator reads what. One call of `run` per phase; `cache` keeps keys, values and recurrent states."""
    LAYER = {"qwen3": "qwen", "qwen3_5_moe_text": "qwen", "qwen3_5_text": "qwen", "gemma4_text": "gemma"}

    def __init__(self, config, ops):
        self.c, self.ops, self.cache, self.position = config, ops, {}, torch.arange(0)

    def run(self, tokens):
        c, o = self.c, self.ops
        start = len(self.position) and int(self.position[-1]) + 1
        self.position = torch.arange(start, start + tokens)
        layer = getattr(self, self.LAYER[c.model_type])
        table = "model.embed_tokens.weight"
        h = o.embed(table, tokens_from(start, tokens), c.hidden_size)
        for i in range(c.num_hidden_layers):
            h = layer(f"model.layers.{i}.", i, h)
        head = table if c.tie_word_embeddings else "lm_head.weight"
        logits = self.linear(head, self.norm("model.norm", h), c.vocab_size, "lm_head")
        return o.of_elements("softcap", x=logits) if c.model_type == "gemma4_text" else logits

    # ---- parts
    def linear(self, weight, x, width, name="linear"):
        return self.ops.of_rows(name, weight, width, x=x)

    def norm(self, module, x):
        """The norm without a weight has no name."""
        return self.ops.of_rows("rmsnorm", module and module + ".weight", x.shape[-1], x=x)

    def mlp(self, p, x, width, act="silu"):
        gate, up = (self.linear(f"{p}{w}_proj.weight", x, width) for w in ("gate", "up"))
        return self.linear(p + "down_proj.weight", self.ops.of_elements(act, gate=gate, up=up), self.c.hidden_size)

    def moe(self, p, x, logits, k, scale=()):
        weights, ids = self.ops.router(scale, logits, k)
        y = self.ops.experts((p + "gate_up_proj", p + "down_proj"), ids, x[:, None].expand(-1, k, -1), self.c.hidden_size)
        return self.ops.combine(y, weights[..., None])

    def keep(self, name, new):
        self.cache[name] = torch.cat([self.cache[name], new]) if name in self.cache else new
        return self.cache[name]

    def attention(self, p, q, k, v, turned, kind="", window=None):
        """q, k, v [T, heads, D]. The first `turned` values of each row of q and k are rotated."""
        angle = self.ops.angle(f"model.rotary_emb.{kind}inv_freq", self.position[:, None], turned // 2).repeat(1, 2)[:, None]
        cos, sin = (self.ops.of_elements(f, angle=angle) for f in ("cos", "sin"))
        q, k = (self.norm(f"{p}{n}_norm", x) for n, x in (("q", q), ("k", k)))
        q, k = (torch.cat([self.ops.rope(x[..., :turned], cos, sin), x[..., turned:]], -1) for x in (q, k))
        k, v = self.keep(p + "k", k), self.keep(p + "v", v)
        shared = q.shape[1] // k.shape[1]                    # so many heads of q read the same head of k and v
        q, k, v = q.transpose(0, 1), k.transpose(0, 1).repeat_interleave(shared, 0), v.transpose(0, 1).repeat_interleave(shared, 0)
        first = (self.position + 1 - (window or len(self.cache[p + "k"]))).clamp(min=0)
        return self.ops.attention(q, k, v, first, self.position + 1 - first).transpose(0, 1).flatten(1)

    # ---- Qwen3, Qwen3.5 / 3.6 / 3.8
    def qwen(self, p, i, h):
        c = self.c
        x = self.norm(p + "input_layernorm", h)
        linear = getattr(c, "layer_types", None) and c.layer_types[i] == "linear_attention"
        y = self.gated_delta_net(p + "linear_attn.", x) if linear else self.qwen_attention(p + "self_attn.", x, sliding_window(c, i))
        h = self.ops.add(h, y)
        x = self.norm(p + "post_attention_layernorm", h)
        if not getattr(c, "num_experts", None):
            return self.ops.add(h, self.mlp(p + "mlp.", x, c.intermediate_size))
        logits = self.linear(p + "mlp.gate.weight", x, c.num_experts)
        routed = self.moe(p + "mlp.experts.", x, logits, c.num_experts_per_tok)
        shared = self.mlp(p + "mlp.shared_expert.", x, c.shared_expert_intermediate_size)
        return self.ops.add(h, self.ops.shared_gate(p + "mlp.shared_expert_gate.weight", x, routed, shared))

    def qwen_attention(self, p, x, window):
        c, T = self.c, len(x)
        H, HK, D = c.num_attention_heads, c.num_key_value_heads, c.head_dim
        gated = c.model_type != "qwen3"
        q = self.linear(p + "q_proj.weight", x, H * D * (1 + gated)).view(T, H, -1)          # gated: each head has D values of q, then D of the gate
        k, v = (self.linear(f"{p}{n}_proj.weight", x, HK * D).view(T, HK, D) for n in "kv")
        turned = int(D * c.rope_parameters.get("partial_rotary_factor", 1.0))
        y = self.attention(p, q[..., :D], k, v, turned, window=window)
        if gated:
            y = self.ops.of_elements("sigmoid", gate=q[..., D:].flatten(1), up=y)
        return self.linear(p + "o_proj.weight", y, c.hidden_size)

    def gated_delta_net(self, p, x):
        c, T = self.c, len(x)
        H, HK, D, DK = c.linear_num_value_heads, c.linear_num_key_heads, c.linear_value_head_dim, c.linear_key_head_dim
        n = H // HK  # value heads sharing each key head
        lin = lambda name, width: self.linear(f"{p}{name}.weight", x, width, "gdn_inproj")
        qkv, z, b, a = lin("in_proj_qkv", 2 * HK * DK + H * D), lin("in_proj_z", H * D), lin("in_proj_b", H), lin("in_proj_a", H)
        taps = c.linear_conv_kernel_dim
        seen = torch.nn.functional.pad(self.keep(p + "conv", qkv).T, (taps - 1, 0), value=ZERO).unfold(-1, taps, 1)[:, -T:]
        q, k, v = self.ops.conv(p + "conv1d.weight", seen).T.split([HK * DK, HK * DK, H * D], 1)
        beta, decay = self.ops.of_elements("beta", b=b), self.ops.decay((p + "A_log", p + "dt_bias"), a)
        q, k = (self.ops.of_rows("gdn_l2norm", (), DK, x=y.reshape(T, HK, DK).repeat_interleave(n, 1).transpose(0, 1)) for y in (q, k))
        state = self.cache.get(p + "state", torch.full((H, DK, D), ZERO))
        y, self.cache[p + "state"] = self.ops.recurrence(q, k, v.reshape(T, H, D).transpose(0, 1), beta.T, decay.T, state)
        y = self.ops.gdn_out(p + "norm.weight", y, z.reshape(T, H, D))
        return self.linear(p + "out_proj.weight", y.flatten(1), c.hidden_size)

    # ---- Gemma 4 with experts
    def gemma(self, p, i, h):
        c, T, a = self.c, len(h), p + "self_attn."
        kind = c.layer_types[i]
        full = kind == "full_attention"
        layer = c.per_layer_config[kind]                     # head size and number of key heads differ between the two kinds
        H, HK, D = c.num_attention_heads, layer.num_key_value_heads, layer.head_dim
        x = self.norm(p + "input_layernorm", h)
        q, k = self.linear(a + "q_proj.weight", x, H * D).view(T, H, D), self.linear(a + "k_proj.weight", x, HK * D).view(T, HK, D)
        v = k if full and c.attention_k_eq_v else self.linear(a + "v_proj.weight", x, HK * D).view(T, HK, D)
        turned = D                                           # full attention rotates a part: the other frequencies of its table are 0
        y = self.attention(a, q, k, self.norm(None, v), turned, kind + "_", sliding_window(c, i))
        h = self.ops.add(h, self.norm(p + "post_attention_layernorm", self.linear(a + "o_proj.weight", y, c.hidden_size)))
        dense = self.mlp(p + "mlp.", self.norm(p + "pre_feedforward_layernorm", h), c.intermediate_size, "gelu")
        logits = self.linear(p + "router.proj.weight", self.ops.of_rows("rmsnorm", p + "router.scale", c.hidden_size, x=h), c.num_experts)
        routed = self.moe(p + "experts.", self.norm(p + "pre_feedforward_layernorm_2", h), logits, c.top_k_experts, p + "router.per_expert_scale")
        weights = tuple(f"{p}post_feedforward_layernorm{s}.weight" for s in ("", "_1", "_2"))
        return self.ops.norm_residual_scale(weights, p + "layer_scalar", h, dense, routed)


class Reader:
    """Runs the exported graph on numbers: every claim of `cover` with the operator that its rule stands for."""

    def __init__(self, cover, ops):
        self.g, self.ops, self.made, self.entry = cover.g, ops, {}, {}
        self.claims = sorted(cover.claims, key=lambda c: self.g.position[c.root])
        start = 0
        for n in self.g.inputs:
            self.made[n] = tokens_from(start, self.g.shape(n)[1])[None]
            start += self.g.shape(n)[1]
        used = {}                # numbers are dropped after the last claim that reads them
        for i, c in enumerate(self.claims):
            used.update({o: i for v in self.operands(c).values() for o in origins(self.g, v)})
        self.last = defaultdict(list)
        for o, i in used.items():
            self.last[i].append(o)

    def operands(self, c):
        return {k: v for k, v in c.m.items() if isinstance(v, Node) and v not in self.g.weights and not k.startswith("_") and k != "root"}

    def run(self):
        """ValueError (with the claim) if an operand is made of anything but moves, zeros and results of claims."""
        final = {o for out in self.g.nodes[-1].args[0] for o in origins(self.g, out)}
        for i, c in enumerate(self.claims):
            before = len(self.ops.log or ())
            try:
                result = self.one(c)
            except ValueError as e:
                raise ValueError(c, str(e)) from None
            if len(self.ops.log or ()) > before:
                self.entry[c.root] = self.ops.log[-1]
            for n, x in result.items():
                if x.shape != self.g.shape(n):
                    raise ValueError(c, f"the checker made {tuple(x.shape)} numbers for a result of shape {self.g.shape(n)}")
                self.made[n] = x
            for o in self.last[i]:
                if o not in final:
                    self.made.pop(o, None)
        return self

    def output(self, i):
        """The numbers of the logits of one phase, [tokens, vocabulary]."""
        return self.g.carry(self.g.nodes[-1].args[0][i], self.made).squeeze(0)

    def one(self, c):
        """{node: numbers} for the results of one claim."""
        g, m, o, name, form = self.g, c.m, self.ops, c.rule.name, c.form
        read = lambda k: g.carry(m[k], self.made)
        weight = lambda k="weight": g.weights[m[k]]
        width = (g.shape(c.root) or (0,))[-1]
        if name == "gdn_conv":
            return {c.root: self.gdn_conv(c)}
        if name == "gdn_recurrence" and form not in ("beta", "decay", "fp32"):
            state = read("state")[0] if "state" in m else torch.full((g.shape(m["k"])[1], g.shape(m["k"])[3], g.shape(m["v"])[3]), ZERO)
            y, state = o.recurrence(*(read(k)[0] for k in ("q", "k", "v", "beta", "decay")), state)
            return {c.root: y[None]} | ({m["_state"]: state[None]} if m["_state"] else {})
        if name == "moe_router":
            weights, ids = o.router(weight("expert_scale") if form == "softmax_topk_expert_scale" else (), read("logits"), m["k"])
            return {c.root: weights} | {n: ids for n in c.rule.outputs(g, m)}
        if name == "moe_experts":
            return {c.root: o.experts((weight("gate_up"), weight("down")), read("ids"), read("x")[..., 0], g.shape(c.root)[1])[..., None]}
        if name == "attention_core":
            return {c.root: o.attention(read("q"), read("k"), read("v"), *self.visible(m))}
        if name == "norm_residual_scale":
            if form != "two_norms":
                raise ValueError(f"no definition reads the form {form}")
            sides = sorted((weight("weight_" + s), s) for s in "ab")             # the pattern may find the two sides in either order
            weights = (weight(), *(w for w, _ in sides))
            return {c.root: o.norm_residual_scale(weights, weight("layer_scalar"), read("residual"), *(read(s) for _, s in sides))}
        if name == "embedding_lookup":
            return {c.root: o.embed(weight(), read("ids"), width)}
        if name == "rope_table" and form == "angle":
            return {c.root: o.angle(weight("inv_freq"), g.known(m["position"]), width)}
        if name == "rope_table":
            return {c.root: o.of_elements(form, angle=read("angle"))}
        if name == "rope_table_rounding":
            return {c.root: read("table")}
        if name in ("rmsnorm_pattern", "qk_norm_pattern"):
            return {c.root: o.of_rows("rmsnorm", weight() if "weight" in m else None, width, x=read("x"))}
        if name in ("linear_call", "lm_head_call", "gdn_inproj"):
            return {c.root: o.of_rows({"linear_call": "linear", "lm_head_call": "lm_head"}.get(name, name), weight(), width, x=read("x"))}
        if name in ("silu_gate", "gelu_gate", "sigmoid_gate"):
            return {c.root: o.of_elements(form, gate=read("gate"), up=read("x" if name == "sigmoid_gate" else "up"))}
        if name == "gdn_recurrence":
            return {c.root: o.of_elements("beta", b=read("b")) if form == "beta" else
                    o.decay((weight("a_log"), weight("dt_bias")), read("a")) if form == "decay" else o.of_rows("gdn_l2norm", (), width, x=read("x"))}
        simple = {"rope_apply": (o.rope, "x", "cos", "sin"), "residual_add": (o.add, "residual", "x"), "moe_combine": (o.combine, "y", "w")}
        if name in simple:
            f, *operands = simple[name]
            return {c.root: f(*map(read, operands))}
        if name == "softcap":
            return {c.root: o.of_elements("softcap", x=read("x"))}
        if name == "moe_shared_gate":
            return {c.root: o.shared_gate(weight(), read("h"), read("routed"), read("shared"))}
        if name == "gdn_out":
            return {c.root: o.gdn_out(weight(), read("x"), read("z"))}
        raise ValueError(f"no operator on numbers for the rule {name}")

    def visible(self, m):
        """For every query token the first key that the mask leaves and how many follow. They must be one run."""
        tokens, keys = self.g.shape(m["q"])[2], self.g.shape(m["k"])[2]
        sees = torch.ones(tokens, keys, dtype=torch.bool)
        if "mask" in m:
            mask = self.g.known(m["mask"]) == 0
            sees = mask.reshape(-1, *mask.shape[-2:])[0].expand(tokens, keys)
            if not torch.equal(mask, sees.expand_as(mask)):
                raise ValueError("the mask differs between heads")
        first, count = sees.int().argmax(1), sees.sum(1)
        at = torch.arange(keys)
        if not torch.equal(sees, (at >= first[:, None]) & (at < (first + count)[:, None])):
            raise ValueError("the keys that a token sees are not one run")
        return first, count

    def gdn_conv(self, c):
        """The convolution makes more outputs than there are tokens if it pads its input. What counts is what each kept output reads."""
        g, m = self.g, c.m
        x, taps = g.carry(m["x"], self.made)[0], g.shape(m["weight"])[2]
        pad = m["padding"][0] if isinstance(m["padding"], list) else m["padding"]
        windows = torch.nn.functional.pad(x, (pad, pad), value=ZERO).unfold(-1, taps, 1)
        place = torch.arange(windows[..., 0].numel()).reshape(1, *windows.shape[:2])
        kept = g.carry(m["_kept"], {m["_conv"]: place})[0]
        channels, per = len(x), windows.shape[1]
        if not torch.equal(kept // per, torch.arange(channels)[:, None].expand_as(kept)):
            raise ValueError("channels of the convolution change places")
        out = self.ops.conv(g.weights[m["weight"]], windows.flatten(0, 1)[kept.flatten()].reshape(channels, -1, taps))
        return out.reshape(g.shape(c.root))


def check_wiring(cover):
    """Compare the logits of the graph with those of the definition. If they differ, blame the first operators that read something else."""
    g = cover.g
    if g.config.model_type not in Definition.LAYER:
        cover.error("wiring", "config", f"no definition for model type {g.config.model_type!r}; known: {sorted(Definition.LAYER)}")
        return
    if not compare_wiring(cover, log=False):
        compare_wiring(cover, log=True)


def compare_wiring(cover, log):
    """True if the logits have the same numbers. With `log`, report the reasons if not."""
    g, want, have = cover.g, Operators(log), Operators(log)
    definition, reader = Definition(g.config, want), Reader(cover, have)
    right = [definition.run(g.shape(n)[1]) for n in g.inputs]
    try:
        reader.run()
    except ValueError as e:
        c, text = e.args
        cover.error("wiring", c.root, f"{c.rule.name}: {text}", c.op)
        return True
    outputs = g.nodes[-1].args[0]
    try:
        wrong = [i for i in range(max(len(outputs), len(right))) if i >= min(len(outputs), len(right)) or not torch.equal(reader.output(i), right[i])]
    except ValueError as e:
        cover.error("wiring", "output", f"the logits: {e}")
        return True
    if not wrong or not log:
        return not wrong
    made, later, blamed = {e[3]: e for e in want.log}, set(), 0
    feeds = lambda values: {cover.owner[o].root for v in values for o in origins(g, v) if o in cover.owner}
    live = feeds(outputs)
    for c in reversed(reader.claims):
        if c.root in live:
            live |= feeds(reader.operands(c).values())
    for i, c in enumerate(reader.claims):
        if c.root not in live or c.root not in reader.entry or reader.entry[c.root][3] in made:
            continue
        if not feeds(reader.operands(c).values()) & later:
            nth = sum(x.rule.name == c.rule.name for x in reader.claims[:i])
            cover.error("wiring", c.root, blame(cover, c, reader.operands(c), reader.entry[c.root], nth, want.log, made), c.op)
            blamed += 1
        later.add(c.root)
    if not blamed:
        phases = ", ".join(["prefill", "decode"][i] for i in wrong)
        cover.error("wiring", outputs[wrong[0]], f"{phases}: the logits are not the complete result of the last operator, in its order")
    return False


def blame(cover, c, operands, entry, nth, log, made):
    """What the claim `c` reads and what the definition gives to the operator with the same name and weights. Among several without weights
    the one with the most operands in common counts, then the one at the same place in the order (`nth`)."""
    g, (name, weights, reads, _) = cover.g, entry
    named = lambda op, w, where="": op + (f" with {' and '.join([w] if isinstance(w, str) else w)}" if w else where)
    same = [e for e in log if e[:2] == (name, weights)]
    if not same:
        return f"{c.rule.name}: the definition of {g.config.model_type} has no {named(name, weights)}"

    def source(o):
        x = cover.owner.get(o)
        if x is None:
            return "zeros" if g.op(o) in CONSTANT | {"pad"} else str(o)
        return named(x.op, [g.weights[v] for v in x.m.values() if isinstance(v, Node) and v in g.weights], f" in {g.module(x.root)}")
    best = max(enumerate(same), key=lambda e: (sum(e[1][2][k] == reads[k] for k in reads), -abs(e[0] - nth)))[1]
    text = []
    for k in reads:
        if reads[k] != best[2][k]:
            v = operands["x" if k == "up" and "up" not in operands else k]
            right = made.get(best[2][k])
            text.append(f"operand {k} is made of {', '.join(dict.fromkeys(map(source, origins(g, v))))}; the definition has "
                        + (f"the result of {named(*right[:2])}" if right else "other elements or another order"))
    return f"{c.rule.name}: " + ("; ".join(text) or "its operands are right, but it combines them in another way")


# --------------------------------------------------------------------------------------------------------- 8. the check

def analyse(model, decode=True, tokens=5, profile=True, plan=None):
    """Export `model` and check it. Never returns ok=True if a step could not be done."""
    report = {"check": "graph", "ok": False, "covered": 0, "findings": [], "stats": {}, "plan_graph": None}
    try:
        g = Graph(export(model, decode, tokens), model)
    except Exception as e:           # data-dependent control flow, unsupported Python, ...
        text = str(e).strip().splitlines()
        what = f"torch.export: {type(e).__name__}: {text[0] if text else ''}"
        if decode and not {"full_attention", "sliding_attention"} & set(getattr(model.config, "layer_types", None) or ["full_attention"]):
            what += (" (none of the chosen layers has attention, and without one the cache of transformers cannot count tokens for the next step: "
                     "use --layers kinds, more layers, or --prefill-only)")
        report["findings"] = [{"severity": "error", "rule": "export_failed", "where": "model", "plan_op": None, "what": what}]
        return report
    cover, wiring = Coverage(g), "not compared"
    try:
        graph = cover.run().plan_graph()
        if profile:
            check_profile(graph, cover)
            if cover.findings:
                wiring = "not compared: the other errors come first"
            else:
                check_wiring(cover)
                wiring = "compared"
        if plan is not None:
            check_plan(cover, plan)
    except Exception as e:           # a graph so different that the code above does not know what to do with it
        cover.error("checker_failed", "model", f"the check stopped: {type(e).__name__}: {e}")
        report["findings"] = cover.findings
        return report
    used = {(c.rule.name, c.form) for c in cover.claims}
    complete = set(cover.owner) == set(cover.need)
    report.update(findings=cover.findings, ok=complete and not cover.findings, covered=len(cover.owner), plan_graph=graph, stats={
        "operations": sum(n.op == "call_function" for n in g.nodes), "need_an_owner": len(cover.need), "claimed": len(cover.owner),
        "need_no_owner": dict(Counter(g.free(n) for n in g.nodes if n.op == "call_function" and g.free(n))),
        "plan_operators": len(graph["ops"]), "forms": sorted(f"{r}/{f}" for r, f in used),
        "wiring": wiring, "formula_differs": {c.op: c.rule.note for c in cover.claims if c.rule.note}})
    return report


SHORT_WINDOW = 3


def check(source, layers="kinds", decode=True, tokens=5, plan=None, profile=True):
    """L0 for one config. `plan`: the module samepath_spec.plan (or a stand-in) to cross-check the rule names.

    A sliding window does nothing in a prompt that is shorter. If that is the case, the same model is checked once more with a window of
    SHORT_WINDOW tokens; its errors are added."""
    model = build(source, layers)
    report = analyse(model, decode, tokens, profile, plan)
    window = max([sliding_window(model.config, i) or 0 for i in range(model.config.num_hidden_layers)])
    if report["ok"] and window and tokens <= window:
        again = analyse(build(source, layers, window=SHORT_WINDOW), decode, max(tokens, SHORT_WINDOW + 2), profile, plan)
        report["stats"]["short_window"] = f"checked once more with a window of {SHORT_WINDOW} tokens, because {tokens} tokens do not fill {window}"
        report["findings"] = [{**f, "what": f"with a window of {SHORT_WINDOW} tokens: {f['what']}"} for f in again["findings"]]
        report["ok"] = again["ok"]
    return report


# -------------------------------------------------------------------------------------------------------- 9. output

def markdown(report):
    """Plan operators per layer, one column per kind of layer."""
    graph, lines = report["plan_graph"], []
    if graph is None:
        return "no graph: " + report["findings"][0]["what"]
    layers = defaultdict(set)
    counts = defaultdict(Counter)
    for op in graph["ops"]:
        kind = op["layer_type"] or "outside the layers"
        layers[kind].add(op["layer"])
        counts[op["phase"], kind][op["op"]] += 1
    phases = sorted({p for p, _ in counts}, key=["prefill", "decode"].index)
    order = list(dict.fromkeys(op["op"] for op in graph["ops"]))
    for phase in phases:
        lines += [f"{graph['model_type']}, {phase}: plan operators per layer", "",
                  "| operator | " + " | ".join(f"{k}" + (f" ({len(layers[k])} layers)" if k != "outside the layers" else "") for k in layers) + " |",
                  "|---|" + "---:|" * len(layers)]
        for op in order:
            cells = []
            for kind in layers:
                n, per = counts[phase, kind][op], len(layers[kind])
                cells.append("" if not n else str(n // per) if n % per == 0 else f"{n} in {per}")
            lines.append(f"| {op} | " + " | ".join(cells) + " |")
        lines.append("")
    s = report["stats"]
    lines.append(f"{s['claimed']} of {s['need_an_owner']} operations that can round have an owner; {s['operations'] - s['need_an_owner']} others "
                 f"need none ({', '.join(f'{v} {k}' for k, v in s['need_no_owner'].items())}).")
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(prog="samepath-check graph", description="L0: every floating-point operation of a model has a plan operator")
    p.add_argument("config", nargs="+", help="directory with config.json, or the file itself")
    p.add_argument("--layers", default="kinds", help="all | kinds (default: the first layers, until every kind of layer was there) | a number")
    p.add_argument("--prefill-only", action="store_true", help="do not check the step with the cache")
    p.add_argument("--tokens", type=int, default=5, help="prompt length of the exported graph")
    p.add_argument("--no-profile", action="store_true",
                   help="do not compare the number of operators and their wiring with what the engine runs for this model type")
    p.add_argument("--json", metavar="FILE", help="write the full reports, with the plan graph")
    p.add_argument("--md", action="store_true", help="print the table of operators per layer")
    a = p.parse_args(argv)
    from samepath_spec import plan
    layers = {"all": None, "kinds": "kinds"}.get(a.layers) if a.layers in ("all", "kinds") else int(a.layers)
    reports = []
    for path in a.config:
        r = check(path, layers, not a.prefill_only, a.tokens, plan, not a.no_profile)
        reports.append(r)
        if a.md:
            print(markdown(r) + "\n")
        print(json.dumps({k: v for k, v in r.items() if k != "plan_graph"}, indent=1))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(reports, f, indent=1)
    return 0 if all(r["ok"] for r in reports) else 1


if __name__ == "__main__":
    sys.exit(main())
