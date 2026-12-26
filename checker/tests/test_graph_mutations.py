"""Measure graph-rule coverage by mutating a single operator, attribute, input
or connection. Run changed graphs on compact models and compare the logits.
Set SAMEPATH_SWEEP=1 to exercise every candidate site."""
import logging
import operator
import os
import sys
from collections import Counter
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HF_HUB_OFFLINE"] = "1"
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
from torch.fx import Node
from torch.fx.node import map_arg

from samepath_spec.check import graph
from test_graph_small import config, prompt, random_weights, run_graph, tied

A = torch.ops.aten
logging.getLogger("torch._subclasses.fake_tensor").setLevel(logging.CRITICAL)      # it logs every change that is not a program
INSERT = [(A.mul.Scalar, (1.0000001,)), (A.add.Scalar, (0.0,)), (A.relu.default, ())]
UNARY = [A.silu.default, A.sigmoid.default, A.tanh.default, A.exp.default, A.expm1.default, A.cos.default, A.sin.default, A.neg.default,
         A.rsqrt.default, A.sqrt.default, A.softplus.default, A.gelu.default]
BINARY = [A.add.Tensor, A.sub.Tensor, A.mul.Tensor, A.div.Tensor, A.maximum.default]
SIBLINGS = [UNARY, BINARY, [A.softmax.int, A.log_softmax.int], [A.mean.dim, A.sum.dim_IntList]]


L, F, S = "linear_attention", "full_attention", "sliding_attention"
# config, prompt length, with decode step, every n-th place. Two layers, so that a value of another layer has the same shape.
CASES = {
    "qwen3": (config("qwen3-8b"), 5, True, 3),
    "gemma4": (config("gemma-4-26b-a4b", S, F), 5, True, 13),
    "qwen3.6-attention": (config("qwen3.6-35b-a3b", F, F), 5, True, 13),
    "qwen3.6-linear": (config("qwen3.6-35b-a3b", L, F), 5, True, 19),
    "qwen3.8": (config("qwen3.8-27b", L, F), 5, True, 19),
}


def variants(v):
    """Values close to the constant `v`."""
    if isinstance(v, bool):
        return [not v]
    if isinstance(v, int):
        return [v + 1, v - 1]
    if isinstance(v, float):
        return [w for w in [v * (1 + 1e-7) if v else 1e-7] if w != v]            # -inf stays -inf
    if isinstance(v, torch.dtype):
        return [d for d in (torch.float32, torch.bfloat16, torch.float16, torch.float64) if d != v]
    if isinstance(v, str):
        return [{"tanh": "none", "none": "tanh"}.get(v, v + "?")]
    if isinstance(v, (list, tuple)) and v and all(isinstance(x, int) for x in v):
        return [type(v)([v[0] + d, *v[1:]]) for d in (1, -1)]
    return []


class Sweep:
    def __init__(self, source, tokens, decode):
        self.model = graph.build(source)
        self.ep = graph.export(self.model, decode, tokens)
        self.fx = self.ep.graph
        g, cover = self.check()
        assert cover.findings == []
        self.need, self.view = set(cover.need), g
        self.mode = next(n.meta["val"].fake_mode for n in self.fx.nodes if hasattr(n.meta.get("val"), "fake_mode"))
        self.tried, self.missed, self.elsewhere = Counter(), [], []
        self.weights, self.ids = tied(self.model, random_weights(self.model.module)), prompt(tokens)[:1 + decode]
        self.logits = self.execute()

    def check(self):
        g = graph.Graph(self.ep, self.model)
        cover = graph.Coverage(g).run()
        graph.check_profile(cover.plan_graph(), cover)
        if not cover.findings:
            graph.check_wiring(cover)
        return g, cover

    def execute(self):
        try:
            return [x.contiguous().view(torch.int16) for x in run_graph(self.ep, self.model, self.weights, self.ids)]
        except (RuntimeError, IndexError):
            return None                                     # not a program after all: the kernels are stricter than their shape functions

    def values_after(self, first):
        """Compute shapes and dtypes again from `first` on, as far as they change. Returns the old values, or None if a step is impossible."""
        old, changed, n = {}, {first}, first
        while n.op != "root":
            if n.op == "call_function" and (n in changed or any(i in changed for i in n.all_input_nodes)):
                args, kwargs = map_arg((n.args, n.kwargs), lambda x: x.meta["val"])
                try:
                    with self.mode, torch.no_grad():
                        new = n.target(*args, **kwargs)
                except Exception:
                    for m, v in old.items():
                        m.meta["val"] = v
                    return None
                was = n.meta.get("val")
                old[n] = was
                n.meta["val"] = new
                if [(t.shape, t.dtype) for t in graph.tensors(was)] != [(t.shape, t.dtype) for t in graph.tensors(new)]:
                    changed.add(n)
            n = n.next
        return old

    def attempt(self, kind, node, what):
        """The change is in place: is it refused, and is an error reported in the module where it was made?"""
        old = self.values_after(node)
        if old is None:
            self.tried[kind, "not a program"] += 1
            return
        g, cover = self.check()
        here = g.module(node) or "model"
        self.tried[kind, "tried"] += 1
        if not cover.findings:
            logits = self.execute()
            if logits is None:
                self.tried[kind, "accepted, does not run"] += 1
            elif all(torch.equal(a, b) for a, b in zip(logits, self.logits)):
                self.tried[kind, "accepted, no effect"] += 1
            else:
                self.missed.append((kind, g.where(node), g.text(node), what))
        elif not any(f["where"].split(" | ")[0] == here for f in cover.findings):
            self.elsewhere.append((kind, g.where(node), g.text(node), what, cover.findings[0]))
        for n, v in old.items():
            n.meta["val"] = v

    def insert(self, n):
        for target, extra in INSERT:
            with self.fx.inserting_after(n):
                new = self.fx.call_function(target, (n, *extra))
            new.meta = {k: v for k, v in n.meta.items() if k != "val"}
            n.replace_all_uses_with(new, delete_user_cb=lambda u: u is not new)
            self.attempt("insert", new, "")
            new.replace_all_uses_with(n)
            self.fx.erase_node(new)

    def constants(self, n):
        args = graph.Graph.args(self.view, n)
        for name, v in args.items():
            if name in graph.IGNORED | {"padding_idx", "scale_grad_by_freq", "sparse"}:          # no effect on the result
                continue
            for w in variants(v):
                self.with_arguments(n, {**args, name: w}, "constant", f"{name}: {v} -> {w}")

    def swap(self, n):
        args = graph.Graph.args(self.view, n)
        a, b = ([k for k, v in args.items() if isinstance(v, Node)] + [None, None])[:2]
        if b and args[a] is not args[b] and self.view.op(n) not in ("add", "mul"):
            self.with_arguments(n, {**args, a: args[b], b: args[a]}, "swap", "")

    def moves(self, n):
        args = graph.Graph.args(self.view, n)
        changes = [(k, w) for k, v in args.items() for w in variants(v)]
        changes += [(k, list(v)[::-1]) for k, v in args.items()
                    if isinstance(v, (list, tuple)) and len(v) > 1 and all(isinstance(x, Node) for x in v)]
        for k, w in changes:
            self.with_arguments(n, {**args, k: w}, "move", f"{k}: {args[k]} -> {w}")

    def rewire(self, n, earlier):
        for old in dict.fromkeys(n.all_input_nodes):
            v = old.meta.get("val")
            key = isinstance(v, torch.Tensor) and (tuple(v.shape), v.dtype)
            other = next((x for x in reversed(earlier.get(key, [])) if x is not old and self.view.value(x) is not self.view.value(old)), None)
            if other is not None:
                before = n.args, n.kwargs
                n.args, n.kwargs = map_arg(before, lambda x: other if x is old else x)
                self.attempt("rewire", n, f"{old} -> {other}")
                n.args, n.kwargs = before

    def with_arguments(self, n, args, kind, what):
        old = n.args, n.kwargs
        only_kw = set() if n.target is operator.getitem else {s.name for s in n.target._schema.arguments if s.kwarg_only}
        n.args, n.kwargs = tuple(v for k, v in args.items() if k not in only_kw), {k: v for k, v in args.items() if k in only_kw}
        self.attempt(kind, n, what)
        n.args, n.kwargs = old

    def operation(self, n):
        old = n.target
        for other in next((s for s in SIBLINGS if old in s), []):
            if other is not old:
                n.target = other
                self.attempt("operation", n, f"was {old}")
                n.target = old

    def run(self, step):
        values = [n for n in self.fx.nodes if n.op != "output" and graph.is_float(n.meta.get("val")) and isinstance(n.meta["val"], torch.Tensor)]
        owned = [n for n in self.fx.nodes if n in self.need and n.target is not operator.getitem]
        moving = [n for n in self.fx.nodes if self.view.free(n) == "layout" and any(graph.is_float(i.meta.get("val")) for i in n.all_input_nodes)]
        for n in values[::step]:
            self.insert(n)
        for n in owned[::step]:
            self.constants(n)
            self.operation(n)
            self.swap(n)
        for n in moving[::step]:
            self.moves(n)
        earlier = {}
        for i, n in enumerate(self.fx.nodes):
            if n in self.need or n in moving:
                if i % step == 0:
                    self.rewire(n, earlier)
            if isinstance(n.meta.get("val"), torch.Tensor) and graph.is_float(n.meta["val"]):
                earlier.setdefault((tuple(n.meta["val"].shape), n.meta["val"].dtype), []).append(n)
        assert self.check()[1].findings == []                # every change was undone


@pytest.mark.parametrize("name", CASES)
def test_no_change_passes(name):
    source, tokens, decode, step = CASES[name]
    s = Sweep(source, tokens, decode)
    s.run(1 if os.environ.get("SAMEPATH_SWEEP") else step)
    print(name, dict(s.tried), "reported elsewhere:", len(s.elsewhere))
    assert s.missed == []
    assert sum(n for (_, what), n in s.tried.items() if what == "tried") > 100
