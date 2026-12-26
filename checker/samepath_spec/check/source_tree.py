"""Track source identities, state changes and dependencies.

Units fingerprint functions, layout and constants in the site scan. Files
outside that scope carry raw and normalized digests. State writes and external
dependencies bind to the registry through the writes and reached tables.
Auxiliary files under hidden directories use path digests in the inventory."""
import ast
import fnmatch
import hashlib
import os
import re

from .source_scan import _hash, _is_doc, _name, c_fingerprint, normalised, parse, scan_module, short

CODE = (".py", ".pyc", ".so", ".pyd", ".pth", ".c", ".cc", ".cpp", ".cu", ".cuh", ".h", ".hpp", ".hip", ".inl", ".s", ".S", ".mu", ".muh", ".metal", ".ll",
        ".ptx", ".cubin", ".fatbin", ".hsaco", ".co", ".cl")
_BINARY = (".pyc", ".so", ".pyd", ".cubin", ".fatbin", ".hsaco", ".co")

# ---------------------------------------------------------------------------------------------------------------------
# Hashes
# ---------------------------------------------------------------------------------------------------------------------

def unit_prints(module):
    """{name: (hash, line)} for everything in a file. Statements that bind the same name, or none (`<module>`), share one hash."""
    parts, lines = {}, {}

    def unit(key, node):
        parts.setdefault(key, []).append(normalised(node))
        lines.setdefault(key, node.lineno)
        return key

    def block(body, prefix):
        layout = []
        for s in body:
            if _is_doc(s):
                continue
            if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef)):
                layout.append(unit(prefix + s.name, s))
            elif isinstance(s, ast.ClassDef):
                head = normalised([*s.decorator_list, *s.bases, *s.keywords])
                layout.append(f"class {prefix}{s.name}({head})[{block(s.body, f'{prefix}{s.name}.')}]")
            elif isinstance(s, (ast.Import, ast.ImportFrom)):
                unit("<imports>", s)
                layout.append("import")
            elif isinstance(s, ast.If):
                layout.append(f"if {normalised(s.test)}[{block(s.body, prefix)}]else[{block(s.orelse, prefix)}]")
            elif isinstance(s, (ast.Try, getattr(ast, "TryStar", ast.Try))):
                handlers = "".join(f"except {normalised([h.type, h.name])}[{block(h.body, prefix)}]" for h in s.handlers)
                layout.append(f"try[{block(s.body, prefix)}]{handlers}else[{block(s.orelse, prefix)}]finally[{block(s.finalbody, prefix)}]")
            else:
                targets = s.targets if isinstance(s, ast.Assign) else [s.target] if isinstance(s, (ast.AnnAssign, ast.AugAssign)) else []
                names = [_name(x) for t in targets for x in (t.elts if isinstance(t, (ast.Tuple, ast.List)) else [t])]
                layout.append(unit(prefix + (",".join(n for n in names if n) or "<module>"), s))
        return ",".join(layout)

    layout = block(module.tree.body, "")
    prints = {key: (_hash("\n".join(text)), lines[key]) for key, text in parts.items()}
    prints["<layout>"] = (_hash(layout), 1)
    return prints


def inventory_key(rel):
    """Index auxiliary scripts and out-of-scope model files by stable path digest."""
    if rel.startswith(("srt/models/", "srt/configs/")):
        folder, name = rel.rsplit("/", 1)
        return folder + "/@" + hashlib.sha256(name.encode()).hexdigest()
    if any(part.startswith(".") for part in rel.split("/")[:-1]):
        return "@aux/" + hashlib.sha256(rel.encode()).hexdigest()
    return rel


def code_files(root):
    """(relative paths of all code files, symbolic links to folders). A linked folder can be imported, but is not walked."""
    files, links = [], []
    for folder, dirs, names in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d != "__pycache__")
        links += [os.path.relpath(os.path.join(folder, d), root) for d in dirs if os.path.islink(os.path.join(folder, d))]
        files += [os.path.relpath(os.path.join(folder, f), root) for f in names if f.endswith(CODE) or _numbered_library(f)]
    return sorted(files), links


def _numbered_library(name):
    return re.search(r"\.so\.\d", name) is not None                    # libx.so.1


def raw_print(root, rel):
    with open(os.path.join(root, rel), "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()[:16]


def text_print(engine, rel):
    """a hash that comments and layout do not change; for a binary file or one that cannot be read, that of its bytes"""
    if rel.endswith(_BINARY) or _numbered_library(rel):
        return raw_print(engine.root, rel)
    if rel.endswith(".py"):
        try:
            with open(os.path.join(engine.root, rel), "rb") as f:
                return _hash(normalised(parse(f.read())))
        except (SyntaxError, ValueError):
            return raw_print(engine.root, rel)
    return c_fingerprint(engine.native_text(rel))

# ---------------------------------------------------------------------------------------------------------------------
# What a file changes outside itself
# ---------------------------------------------------------------------------------------------------------------------

_ENV_READS = {"get", "items", "keys", "values", "copy", "__contains__", "__getitem__"}
_ENV_WRITES = {"update", "setdefault", "pop", "popitem", "clear", "__setitem__", "__delitem__"}
_SETTERS = re.compile(r"torch\.(set_\w+|use_deterministic_algorithms|autocast_\w+|_C\._?set_\w+|cuda\.set_(?!device|stream)\w+|backends\.[\w.]*(set|enable|allow)\w*)$")
_READERS = {"dict", "len", "list", "sorted", "print", "str", "repr", "bool", "set", "iter"}


def writes(module):
    """[(line, function, what)], for example "env SGLANG_X='1'", "torch.backends.cuda.matmul.allow_tf32=True", "sglang.srt.x.LIMIT=4".
    An object that is not known by an import (self.model.norm.forward = f) is not seen here; the hash of its function covers it."""
    found = []
    for func, unit in module.units:
        parents = {id(c): p for p in ast.walk(unit) for c in ast.iter_child_nodes(p)}
        for n in ast.walk(unit):
            text = _write(module, unit, n, parents)
            if text:
                found.append((n.lineno, func, text))
    return sorted(set(found))


def _write(module, unit, n, parents):
    up = parents.get(id(n))
    if isinstance(n, (ast.Attribute, ast.Name)) and module.dotted(n) in ("os.environ", "os.environb"):
        return _environment(n, up, parents)
    if isinstance(n, (ast.Attribute, ast.Subscript)) and not isinstance(n.ctx, ast.Load):
        name = _imported(module, unit, n)
        return name and not name.startswith("os.environ") and f"{name}={_value(up, n)}" or None
    if isinstance(n, ast.Call):
        name = module.dotted(n.func) or ""
        if name in ("os.putenv", "os.unsetenv"):
            return f"env {_key(n.args[:1])}={_text(n.args[1:2])}"
        if name in ("setattr", "delattr") and n.args and (target := _imported(module, unit, n.args[0])):
            return f"{target}.{_text(n.args[1:2])}={_text(n.args[2:3])}"
        if _SETTERS.match(name):
            return f"{name}({_text(n.args)})"
        if isinstance(n.func, ast.Attribute) and n.func.attr in ("set", "override", "clear", "unset") and re.search(r"\benvs\.\w+$", module.dotted(n.func.value) or ""):
            return f"env {n.func.value.attr}={_text(n.args) or '?'}"       # srt/environ.py: envs.SGLANG_X.set(value)
    return None


def _environment(n, up, parents):
    """a use of os.environ that may write: an item, a method, or handing the whole table to somebody"""
    if isinstance(up, ast.Subscript) and up.value is n:
        return None if isinstance(up.ctx, ast.Load) else f"env {_key([up.slice])}={_value(parents.get(id(up)), up)}"
    if isinstance(up, ast.Attribute):
        call = parents.get(id(up))
        args = call.args if isinstance(call, ast.Call) and call.func is up else []
        if up.attr in _ENV_READS:
            return None
        if up.attr not in _ENV_WRITES:
            return f"env .{up.attr}"
        return f"env {_key(args[:1])}={_text(args[1:2]) if up.attr == 'setdefault' or up.attr.startswith('__') else ''}"
    if isinstance(up, ast.AugAssign) and up.target is n:
        return f"env {_key([up.value])}="
    if isinstance(up, (ast.Compare, ast.Dict, ast.DictComp, ast.For, ast.comprehension)):
        return None                                    # "X" in os.environ, {**os.environ}
    if isinstance(up, ast.Call) and _name(up.func) in _READERS:
        return None
    return f"env passed on in {short(up, 60)}" if up is not None else None


def _key(nodes):
    """the name of an environment variable; <expression> if the text does not show it"""
    constant = nodes and isinstance(nodes[0], ast.Constant) and isinstance(nodes[0].value, str)
    return nodes[0].value if constant else f"<{_text(nodes[:1])}>"


def _imported(module, unit, node):
    """the full name of a.b[c].d if a is imported and not a local name, else None"""
    parts = []
    while isinstance(node, (ast.Attribute, ast.Subscript)):
        parts.append("." + node.attr if isinstance(node, ast.Attribute) else f"[{_text([node.slice])}]")
        node = node.value
    if not isinstance(node, ast.Name):
        return None
    function = unit if isinstance(unit, (ast.FunctionDef, ast.AsyncFunctionDef)) else None
    if function and node.id in module.local_values(function) and node.id not in module.local_imports.get(id(function), {}):
        return None
    several = module.meanings(node)
    known = module.imported(function, node.id) or (several[0] if several and "." in several[0] else None)
    return known + "".join(reversed(parts)) if known else None


def _value(statement, target):
    """what a statement assigns to the target, as far as the text shows"""
    if isinstance(statement, ast.Delete):
        return ""
    if isinstance(statement, ast.Assign) and target in statement.targets or isinstance(statement, (ast.AnnAssign, ast.AugAssign)):
        return _text([statement.value]) if statement.value is not None else "?"
    return "?"


def _text(nodes):
    return ", ".join(short(n, 40) for n in nodes)

# ---------------------------------------------------------------------------------------------------------------------
# Files that the scanned code reaches
# ---------------------------------------------------------------------------------------------------------------------

def imports(engine, module):
    """the engine files that a file imports, anywhere in it, with the packages around them"""
    out = set()
    for n in ast.walk(module.tree):
        names = [a.name for a in n.names] if isinstance(n, ast.Import) else []
        if isinstance(n, ast.ImportFrom):
            base = engine.absolute(module, "." * n.level + (n.module or "") + ".x")[:-2]
            names = [base, *(f"{base}.{a.name}" for a in n.names)]
        for name in names:
            while name:
                if name in engine.by_name:
                    out.add(engine.by_name[name])
                name = name.rpartition(".")[0]
    return out


def reached(engine, scope):
    """{file: the file that imports it} for unscanned files with tensor operations. The walk goes on through files without any."""
    seen, todo, out = set(scope), sorted(scope), {}
    while todo:
        rel = todo.pop(0)
        for target in sorted(imports(engine, engine.modules[rel]) - seen):
            seen.add(target)
            if _computes(engine, target):
                out[target] = rel
            else:
                todo.append(target)
    return out


def _computes(engine, rel):
    """torch operations, launches, sums over GPUs, casts, or arithmetic that is known to be on tensors. `arith?` alone is mostly sizes,
    and a mere mention of sglang.kernels.x leads to a file that the walk looks at next."""
    return any(s["kind"] in ("torch", "launch", "comm", "cast") or s["kind"] == "vendor" and not s["call"].startswith("sglang.") or s["call"] == "arith"
               for s in scan_module(engine, engine.modules[rel]))

# ---------------------------------------------------------------------------------------------------------------------
# The table
# ---------------------------------------------------------------------------------------------------------------------

def build(engine, scope):
    """the whole table for the engine as it is"""
    files, links = code_files(engine.root)
    table = dict(units={}, files={}, writes={}, reached=reached(engine, scope))
    for rel in files:
        if rel in scope:
            table["units"][rel] = {key: print_ for key, (print_, _) in unit_prints(engine.modules[rel]).items()}
        else:
            table["files"][inventory_key(rel)] = [raw_print(engine.root, rel), text_print(engine, rel)]
        if rel in engine.modules and (what := writes(engine.modules[rel])):
            table["writes"][rel if rel in scope else inventory_key(rel)] = [f"{func}: {text}" for _, func, text in what]
    return table


def accept(old, new, patterns):
    """The stored table with the present state of the named files (FILE) or functions (FILE:NAME), and the patterns that name nothing.
    `writes` and `reached` are always the present ones: their decisions stand in the registry, so nothing is decided here."""
    out = dict(units={f: dict(u) for f, u in old.get("units", {}).items()}, files=dict(old.get("files", {})), writes=new["writes"], reached=new["reached"])
    idle = []
    for pattern in patterns:
        file, _, name = pattern.partition(":")
        hits = 0
        for part in ("units", "files"):
            for rel in sorted(set(out[part]) | set(new[part])):
                if not (fnmatch.fnmatchcase(rel, file) or rel == inventory_key(file)) or name and part == "files":
                    continue
                now = new[part].get(rel)
                if name:
                    units = out[part].setdefault(rel, {})
                    for key in sorted(set(units) | set(now or {})):
                        if fnmatch.fnmatchcase(key, name):
                            hits += 1
                            _put(units, key, (now or {}).get(key))
                else:
                    hits += 1
                    _put(out[part], rel, now)
        if not hits:
            idle.append(pattern)
    return out, idle


def _put(table, key, value):
    if value is None:
        table.pop(key, None)
    else:
        table[key] = value
