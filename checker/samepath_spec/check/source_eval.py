"""Evaluate the engine's switch conditions under a preset, without importing the engine.

A condition such as `if _XV:` is followed through names, imports and small functions down to os.environ.get(...) and a few
declared facts (registry "facts": what is_cuda(), enable_deterministic_inference, ... return in the checked deployment).
A fact named "f()" is the result of a call of f, ".a" is the value of attribute a, "a.b.c" of that name. Everything else is UNKNOWN,
and UNKNOWN is never taken as False: only a condition that evaluates to False makes code unreachable.
"""
import ast
import os

from .source_scan import _MUTATORS, _name

UNKNOWN = type("Unknown", (), {"__repr__": lambda self: "UNKNOWN"})()
OFF_OR_ABSENT = 0                                      # an int, so `is False` tells it from a switch that is surely given as False
_PURE = {"int": int, "float": float, "bool": bool, "str": str, "len": len, "min": min, "max": max, "abs": abs}
_STR = ("lower", "upper", "strip", "split", "startswith", "endswith")


TIERS = ("xv", "family")


def preset_settings(engine, given=()):
    """{(tier, arch): environment} from the tables of _det_preset.py, plus the values the engine forces.
    arch is sm90, sm80, other (every other NVIDIA GPU) or amd. `given`: settings from outside. As in apply() of that file, they win over
    the preset, but not over a forced value."""
    path = os.path.join(engine.root, "_det_preset.py")
    with open(path, encoding="utf-8") as f:
        tree = ast.parse(f.read())
    tables = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            try:
                tables[node.targets[0].id] = _table(node.value, tables)
            except ValueError:
                pass                                   # not a table; a missing PRESETS is an error below
    out = {}
    for tier in TIERS:
        groups = tables["PRESETS"].get(tier, {})
        for arch, use in (("sm90", ("nvidia", "sm90")), ("sm80", ("nvidia", "sm80")), ("other", ("nvidia",)), ("amd", ("amd",))):
            if not groups.get(use[0]):
                continue                               # the engine refuses this tier on this vendor
            env = {"SGLANG_DET_PRESET": tier}
            for g in use:
                env.update(groups.get(g) or {})
            env.update(dict(given))
            env.update(tables.get("_FORCED", {}).get(tier, {}))
            out[tier, arch] = env
    return out


def _table(node, names):
    """a literal in which a name or **name may stand for a table above it"""
    if isinstance(node, ast.Name) and node.id in names:
        return names[node.id]
    if isinstance(node, ast.Dict):
        out = {}
        for k, v in zip(node.keys, node.values):
            value = _table(v, names)
            out.update(value if k is None else {ast.literal_eval(k): value})
        return out
    return ast.literal_eval(node)


class Evaluator:
    """Three-valued evaluation of expressions in one environment."""

    def __init__(self, engine, env, facts):
        self.engine, self.env = engine, env
        self.facts = {k: tuple(v) if isinstance(v, list) else v for k, v in facts.items()}
        self.cache, self.busy = {}, set()

    # -- entry points -----------------------------------------------------------------------------------------------
    def truth(self, module, func, node):
        v = self.value(module, func, node)
        return UNKNOWN if v is UNKNOWN else bool(v)

    def reachable(self, module, func, path):
        """False if some condition on the way to a statement is known not to hold; else UNKNOWN or True"""
        result = True
        for node, wanted in path:
            t = self.truth(module, func, node)
            if t is UNKNOWN:
                result = UNKNOWN
            elif t is not wanted:
                return False
        return result

    def blocker(self, module, func, path):
        """the first condition of a path that is known to have the wrong value, or None"""
        return next((node for node, wanted in path if self.truth(module, func, node) not in (UNKNOWN, wanted)), None)

    def unknown_part(self, module, func, n):
        """the smallest part of an expression that has no value here, for a message"""
        for part in ast.iter_child_nodes(n):
            if isinstance(part, ast.expr) and part is not getattr(n, "func", None) and self.value(module, func, part) is UNKNOWN:
                return self.unknown_part(module, func, part)
        return n

    # -- values -----------------------------------------------------------------------------------------------------
    def value(self, module, func, n):
        if isinstance(n, ast.Constant):
            return n.value
        if isinstance(n, ast.Name):
            return self.name(module, func, n.id)
        if isinstance(n, (ast.Tuple, ast.List, ast.Set)):
            items = [self.value(module, func, e) for e in n.elts]
            return UNKNOWN if any(i is UNKNOWN for i in items) else tuple(items)
        if isinstance(n, ast.Dict):
            return self.dict(module, func, n)
        if isinstance(n, ast.UnaryOp):
            v = self.value(module, func, n.operand)
            if v is UNKNOWN:
                return v
            return not v if isinstance(n.op, ast.Not) else -v if isinstance(n.op, ast.USub) else UNKNOWN
        if isinstance(n, ast.BoolOp):
            return self.bool_op(module, func, n)
        if isinstance(n, ast.IfExp):
            t = self.truth(module, func, n.test)
            return UNKNOWN if t is UNKNOWN else self.value(module, func, n.body if t else n.orelse)
        if isinstance(n, ast.Compare):
            return self.compare(module, func, n)
        if isinstance(n, ast.Call):
            return self.call(module, func, n)
        if isinstance(n, ast.Subscript):
            if self.dotted(module, n.value) == "os.environ":
                key = self.value(module, func, n.slice)
                return self.env.get(key, UNKNOWN) if key is not UNKNOWN else key
            base, key = self.value(module, func, n.value), self.value(module, func, n.slice)
            try:
                return UNKNOWN if base is UNKNOWN or key is UNKNOWN else base[key]
            except (TypeError, KeyError, IndexError):
                return UNKNOWN
        if isinstance(n, ast.Attribute):
            return self.attribute(module, n)
        return UNKNOWN

    def dotted(self, module, node):
        d = module.dotted(node)
        return self.engine.absolute(module, d) if d else ""

    def bool_op(self, module, func, n):
        """`and` is False as soon as one operand is, whatever the others are; `or` likewise with True"""
        stop, unknown, last = isinstance(n.op, ast.Or), False, None
        for v in n.values:
            last = self.value(module, func, v)
            if last is UNKNOWN:
                unknown = True
            elif bool(last) is stop:
                return last
        return UNKNOWN if unknown else last

    def compare(self, module, func, n):
        left, result = self.value(module, func, n.left), True
        for op, right in zip(n.ops, n.comparators):
            right = self.value(module, func, right)
            if left is UNKNOWN or right is UNKNOWN:
                return UNKNOWN
            try:
                ok = {ast.Eq: lambda a, b: a == b, ast.NotEq: lambda a, b: a != b, ast.Is: lambda a, b: a is b,
                      ast.IsNot: lambda a, b: a is not b, ast.In: lambda a, b: a in b, ast.NotIn: lambda a, b: a not in b,
                      ast.Lt: lambda a, b: a < b, ast.LtE: lambda a, b: a <= b, ast.Gt: lambda a, b: a > b,
                      ast.GtE: lambda a, b: a >= b}[type(op)](left, right)
            except TypeError:
                return UNKNOWN
            result, left = result and ok, right
        return result

    def dict(self, module, func, n):
        out = {}
        for k, v in zip(n.keys, n.values):
            if k is None:                              # {**other}
                part = self.value(module, func, v)
                if not isinstance(part, dict):
                    return UNKNOWN
                out.update(part)
            else:
                key = self.value(module, func, k)
                if key is UNKNOWN:
                    return UNKNOWN
                out[key] = self.value(module, func, v)
        return out

    def attribute(self, module, n):
        dotted = self.dotted(module, n)
        for name in (dotted, "." + n.attr):
            if name in self.facts:
                return self.facts[name]
        hit = self.engine.find(dotted)
        return self.name(hit[0], None, hit[1]) if hit else UNKNOWN

    # -- names -----------------------------------------------------------------------------------------------------
    def name(self, module, func, name):
        if name in ("True", "False", "None"):
            return {"True": True, "False": False, "None": None}[name]
        if func is not None:
            local = module.local_values(func).get(name)
            if local is not None:
                v = self.value(module, func, local[0]) if len(local) == 1 and local[0] is not None else UNKNOWN
                return UNKNOWN if isinstance(v, (dict, tuple)) and name in module.changed_in_place() else v
            full = module.imported(func, name)
            if full is None and name in module.local_imports.get(id(func), {}):
                return UNKNOWN
            if full != module.imports.get(name):
                return self.imported(module, full)
        key = (module.rel, name)
        if key in self.cache:
            return self.cache[key]
        if key in self.busy:
            return UNKNOWN
        self.busy.add(key)
        v = self.module_name(module, name)
        if isinstance(v, (dict, tuple)) and (not v or name in module.changed_in_place()):
            v = UNKNOWN                                # an empty table at module level is there to be filled, maybe by another file
        self.cache[key] = v
        self.busy.discard(key)
        return v

    def module_name(self, module, name):
        assigned = module.module_values().get(name)
        if assigned:
            if name in module.globals_written:
                return UNKNOWN
            result = UNKNOWN
            for path, value in assigned:               # the last assignment that is executed wins
                reached = self.reachable(module, None, path)
                if reached is False:
                    continue
                v = self.value(module, None, value) if value is not None else UNKNOWN
                result = v if reached is True else UNKNOWN
            return result
        return self.imported(module, module.imports.get(name) if name not in module.unsure else None)

    def imported(self, module, full):
        hit = self.engine.find(self.engine.absolute(module, full)) if full else None
        return self.name(hit[0], None, hit[1]) if hit and hit[0] is not module else UNKNOWN

    # -- calls ----------------------------------------------------------------------------------------------------
    def call(self, module, func, n):
        d = self.dotted(module, n.func)
        args = [self.value(module, func, a) for a in n.args]
        kw = {k.arg: self.value(module, func, k.value) for k in n.keywords}
        last = d.split(".")[-1] if d else n.func.attr if isinstance(n.func, ast.Attribute) else ""
        if d in ("os.environ.get", "os.getenv"):
            if not args or args[0] is UNKNOWN:
                return UNKNOWN
            return self.env[args[0]] if args[0] in self.env else args[1] if len(args) > 1 else kw.get("default")
        for name in (f"{d}()", last + "()"):           # torch.cuda.is_available(), or is_cuda() whatever it is called on
            if name in self.facts:
                return self.facts[name]
        if d == "getattr" and len(args) > 1 and isinstance(args[1], str):
            return self.attribute(module, ast.Attribute(n.args[0], args[1], ast.Load()))
        if last == "get_bool_env_var" and args:
            raw = self.env.get(args[0], args[1] if len(args) > 1 else kw.get("default", "false"))
            return UNKNOWN if raw is UNKNOWN else str(raw).lower() in ("true", "1")
        if last == "get" and isinstance(n.func, ast.Attribute) and isinstance(n.func.value, ast.Attribute):
            field = self.dotted(module, n.func.value)
            if ".envs." in "." + field or field.startswith("envs."):
                return self.env_field(field.split(".")[-1])
        if d == "dict" and not args:
            return kw if None not in kw else UNKNOWN
        if d in _PURE and args and UNKNOWN not in args:
            try:
                return _PURE[d](*args)
            except (TypeError, ValueError):
                return UNKNOWN
        if isinstance(n.func, ast.Attribute) and n.func.attr in _STR:
            base = self.value(module, func, n.func.value)
            if isinstance(base, str) and UNKNOWN not in args:
                return getattr(base, n.func.attr)(*args)
            return UNKNOWN
        return self.function(module, n, args, kw)

    def env_field(self, name):
        """envs.NAME.get() of srt/environ.py: EnvBool / EnvInt / EnvStr with a literal default"""
        environ = self.engine.modules.get(os.path.join("srt", "environ.py"))
        for node in ast.walk(environ.tree) if environ else ():
            if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and node.targets[0].id == name:
                call = node.value
                if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.args):
                    return UNKNOWN
                raw = self.env.get(name)
                if raw is None:
                    return call.args[0].value if isinstance(call.args[0], ast.Constant) else UNKNOWN
                if call.func.id == "EnvBool":
                    return raw.lower() in ("true", "1", "yes", "y")
                return int(raw) if call.func.id == "EnvInt" else raw if call.func.id == "EnvStr" else UNKNOWN
        return UNKNOWN

    def function(self, module, n, args, kw):
        """run a small function of the tree: imports, plain assignments, if and return only"""
        d = self.dotted(module, n.func)
        hit = (module, d) if d and "." not in d and any(q == d for q, _ in module.units) else self.engine.find(d)
        node = next((u for q, u in hit[0].units if q == hit[1]), None) if hit else None
        if not isinstance(node, ast.FunctionDef) or node.args.vararg or node.args.kwarg or (hit[0].rel, hit[1]) in self.busy:
            return UNKNOWN
        if None in kw or any(isinstance(x, ast.Starred) for x in n.args):
            return UNKNOWN                             # f(*x, **y): which parameters get a value is not known
        self.busy.add((hit[0].rel, hit[1]))
        names = [a.arg for a in node.args.args]
        scope = dict(zip(names[len(names) - len(node.args.defaults):],
                         [self.value(hit[0], None, x) for x in node.args.defaults]))
        scope.update(zip(names, args))
        scope.update(kw)
        try:
            done, value = self.run(_WithLocals(hit[0], scope), node, node.body)
        finally:
            self.busy.discard((hit[0].rel, hit[1]))
        return value if done else None

    def run(self, module, func, body):
        """(True, value) at a return, (False, None) at the end of the block"""
        for i, s in enumerate(body):
            if isinstance(s, ast.Return):
                return True, None if s.value is None else self.value(module, func, s.value)
            if isinstance(s, ast.If):
                t = self.truth(module, func, s.test)
                if t is UNKNOWN:
                    return self.either(module, func, s, body[i + 1:])
                done, v = self.run(module, func, s.body if t else s.orelse)
                if done:
                    return True, v
            elif isinstance(s, ast.Assign) and isinstance(s.targets[0], ast.Name):
                module.scope[s.targets[0].id] = self.value(module, func, s.value)
            elif isinstance(s, ast.Assign) and isinstance(s.targets[0], ast.Tuple):
                value, names = self.value(module, func, s.value), s.targets[0].elts
                known = isinstance(value, tuple) and len(value) == len(names)
                for j, t in enumerate(names):
                    if isinstance(t, ast.Name):
                        module.scope[t.id] = value[j] if known else UNKNOWN
            elif isinstance(s, ast.Try) and not s.finalbody and not s.orelse:
                results = [self.run(module, func, s.body)] + [self.run(module, func, h.body) for h in s.handlers]
                if any(r != results[0] for r in results) or any(r[1] is UNKNOWN for r in results):
                    return True, UNKNOWN               # whether the handler runs is not known
                if results[0][0]:
                    return results[0]
                module.scope.update(_stored(s))
            elif isinstance(s, (ast.Import, ast.ImportFrom)) or isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant):
                continue
            else:
                return True, UNKNOWN
        return False, None

    def either(self, module, func, s, rest):
        """run() of an `if` whose test is not known, and of the statements after it: known only if every way returns the same"""
        results = []
        for block in (s.body, s.orelse):
            scope = dict(module.scope)
            results.append(self.run(module, func, block))
            module.scope.clear()
            module.scope.update(scope)
        if not all(done for done, _ in results):       # one way goes on after the `if`
            module.scope.update(_stored(s))
            results = [r for r in results if r[0]] + [self.run(module, func, rest)]
        first = results[0]
        same = all(r[0] == first[0] and type(r[1]) is type(first[1]) and r[1] == first[1] for r in results)
        return first if same and first[1] is not UNKNOWN else (True, UNKNOWN)

    # -- keyword dictionaries ---------------------------------------------------------------------------------------
    def entries(self, module, func, n, match, seen=()):
        """Values that a dictionary (the x of f(**x)) can hold under the keys that match, on any way through the function.
        UNKNOWN is among them if a key cannot be told."""
        again = lambda x, m=module, f=func: self.entries(m, f, x, match, seen)
        if isinstance(n, ast.Dict):
            out = []
            for k, v in zip(n.keys, n.values):
                key = self.value(module, func, k) if k is not None else None
                out += again(v) if k is None else [self.value(module, func, v)] if key is UNKNOWN or match(str(key)) else []
                out += [UNKNOWN] if key is UNKNOWN else []
            return out
        if isinstance(n, ast.IfExp):
            t = self.truth(module, func, n.test)
            return again(n.body) if t is True else again(n.orelse) if t is False else _maybe(again(n.body) + again(n.orelse))
        if isinstance(n, ast.BoolOp):
            return _maybe([v for x in n.values for v in again(x)])
        if isinstance(n, ast.Constant) and n.value is None:
            return []
        if isinstance(n, ast.DictComp) and len(n.generators) == 1 and _name(n.key) == _name(getattr(n.generators[0].target, "elts", [None])[0]):
            return again(n.generators[0].iter)         # {k: v for k, v in x.items() if ...}: a part of x
        if isinstance(n, ast.Call):
            return self.returned(module, func, n, match, seen)
        if isinstance(n, (ast.Name, ast.Attribute)):
            return self.named(module, func, n, match, seen)
        return [UNKNOWN]

    def returned(self, module, func, n, match, seen):
        """entries() of a call: dict(...), x.items(), x.copy() or a function of the engine"""
        d = self.dotted(module, n.func)
        if d == "dict":
            out = [v for a in n.args for v in self.entries(module, func, a, match, seen)]
            for k in n.keywords:
                out += self.entries(module, func, k.value, match, seen) if k.arg is None else [self.value(module, func, k.value)] if match(k.arg) else []
            return out
        if isinstance(n.func, ast.Attribute) and n.func.attr in ("items", "copy") and not n.args:
            return self.entries(module, func, n.func.value, match, seen)
        hit = self.engine.function(module, n.func)
        unit = next((u for q, u in hit[0].units if q == hit[1]), None) if hit else None
        if not isinstance(unit, ast.FunctionDef) or id(unit) in seen:
            return [UNKNOWN]
        results = [r.value for r in ast.walk(unit) if isinstance(r, ast.Return) and r.value is not None]
        out = [v for r in results for v in self.entries(hit[0], unit, r, match, (*seen, id(unit)))]
        return out if len(results) < 2 else _maybe(out)

    def named(self, module, func, n, match, seen):
        """entries() of a name: all its assignments, and what is written into it"""
        local = module.local_values(func).get(n.id) if func is not None and isinstance(n, ast.Name) else None
        if local is None:                              # a table at module level, here or in another file
            hit = (module, n.id) if isinstance(n, ast.Name) and n.id in module.module_values() else self.engine.function(module, n)
            if hit is None and isinstance(n, ast.Name):
                full = module.imported(func, n.id)
                hit = self.engine.find(self.engine.absolute(module, full)) if full else None
            if hit is None or hit[1] not in hit[0].module_values() or hit[1] in hit[0].changed_in_place() | hit[0].globals_written:
                return [UNKNOWN]
            return [v for path, x in hit[0].module_values()[hit[1]] if self.reachable(hit[0], None, path) is not False
                    for v in (self.entries(hit[0], None, x, match, seen) if x is not None else [UNKNOWN])]
        key = (id(func), n.id)
        if key in seen:
            return []                                  # x = {**x, ...}: the other assignments of x are looked at anyway
        out = [v for x in local for v in (self.entries(module, func, x, match, (*seen, key)) if x is not None else [UNKNOWN])]
        for x in ast.walk(func):
            if isinstance(x, ast.Assign) and isinstance(x.targets[0], ast.Subscript) and _name(x.targets[0].value) == n.id:
                name = self.value(module, func, x.targets[0].slice)
                out += [UNKNOWN] if name is UNKNOWN else [self.value(module, func, x.value)] if match(str(name)) else []
            elif isinstance(x, ast.Call) and isinstance(x.func, ast.Attribute) and _name(x.func.value) == n.id and x.func.attr in ("update", "setdefault", "__setitem__"):
                out.append(UNKNOWN)
            elif isinstance(x, ast.Call) and any(_name(a) == n.id for a in x.args) and not self.only_reads(module, x, n.id):
                out.append(UNKNOWN)
        return out if len(local) < 2 else _maybe(out)

    def only_reads(self, module, call, name):
        """a call f(.., name, ..) that does not write into its argument, as far as the text of f shows"""
        if self.dotted(module, call.func) in ("bool", "len", "dict", "str", "print", "sorted", "min", "max"):
            return True
        hit = self.engine.function(module, call.func)
        unit = next((u for q, u in hit[0].units if q == hit[1]), None) if hit else None
        if not isinstance(unit, ast.FunctionDef):
            return False
        names = [a.arg for a in unit.args.posonlyargs + unit.args.args]
        mine = {names[i] for i, a in enumerate(call.args) if _name(a) == name and i < len(names)}
        return len(names) >= len(call.args) and not any(
            isinstance(x, ast.Subscript) and not isinstance(x.ctx, ast.Load) and _name(x.value) in mine
            or isinstance(x, ast.Call) and isinstance(x.func, ast.Attribute) and x.func.attr in _MUTATORS and _name(x.func.value) in mine
            for x in ast.walk(unit))


def _stored(node):
    """the names that a statement may set, as not known"""
    return {x.id: UNKNOWN for x in ast.walk(node) if isinstance(x, ast.Name) and isinstance(x.ctx, ast.Store)}


def _maybe(values):
    """values found on one of several ways: a switch that is on there may be on, and one that is off there may be off or not given"""
    return [UNKNOWN if v else OFF_OR_ABSENT for v in values]


class Reachable:
    """Is a function or a statement unreachable under one preset?

    A function is unreachable when every mention of its name in the tree is: the mention's own path is False, or the
    function that contains it is unreachable, or it is the definition itself. Names are compared without types, so an
    unrelated function of the same name keeps this one alive (safe direction)."""

    def __init__(self, engine, evaluator, references):
        self.engine, self.ev, self.references = engine, evaluator, references
        self.known = {}

    def site(self, module, func, unit, path):
        """'path' or 'callers' if the site cannot be reached, else None"""
        if self.ev.reachable(module, unit, path) is False:
            return "path"
        return "callers" if self.dead(module, func) else None

    def dead(self, module, func):
        if func.endswith("<module>"):
            return False
        key = (module.rel, func)
        if key not in self.known:
            self.known[key] = False                    # a cycle of functions that only call each other stays alive
            self.known[key] = self._dead(module, func)
        return self.known[key]

    def why(self, module, func):
        """(module, function, condition) of one condition that keeps a dead function from being called; for the registry"""
        for name in reversed(func.split(".")):
            uses = [u for u in self.references.get(name, []) + self.references.get(f"{module.rel}:{name}", []) if not (u[0] is module and u[1].startswith(func))]
            for u in uses:
                node = self.ev.blocker(u[0], u[2], u[3])
                if node is not None:
                    return u[0], u[1], node
            for u in uses:
                if self.known.get((u[0].rel, u[1])):
                    found = self.why(u[0], u[1])
                    if found:
                        return found
        return None

    def _dead(self, module, func):
        parts = func.split(".")
        for i in range(len(parts), 0, -1):             # the method itself, then the class around it
            name = parts[i - 1]
            if name.startswith("__") or name not in self.references:
                continue
            uses = [u for u in self.references[name] + self.references.get(f"{module.rel}:{name}", [])
                    if not (u[0] is module and ".".join(u[1].split(".")[:i]) == ".".join(parts[:i]))]
            if uses and all(self.ev.reachable(u[0], u[2], u[3]) is False or self.dead(u[0], u[1]) for u in uses):
                return True
        return False


class _WithLocals:
    """a module seen from inside one call: argument and local values come first"""

    def __init__(self, module, scope):
        self.module, self.scope = module, scope

    def __getattr__(self, name):
        return getattr(self.module, name)

    def local_values(self, _func):
        return {k: [None if v is UNKNOWN else _Value(v)] for k, v in self.scope.items()}


class _Value(ast.Constant):
    """an already evaluated value in the place of an expression"""

    def __init__(self, value):
        super().__init__(value=value)
