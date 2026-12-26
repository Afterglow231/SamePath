"""Record Python-visible engine calls and compare them with the operator registry.

Set SAMEPATH_RECORD before importing the engine. Each worker emits a PID-specific
log of Triton, native, CuTe, dispatcher and collective calls. Counts describe
Python calls. Graph capture records launches once and tracks replay counts.
Use --gpus to validate the process count and --engine for source fingerprints.

The recorder reports opaque library boundaries separately. Use device traces for
internal launches and operator fixtures for overlapping writes or index choices.
During recording the file carries a .partial suffix until the next completed flush."""
import argparse
import ast
import atexit
import base64
import ctypes
import fnmatch
import functools
import glob
import hashlib
import importlib.abc
import importlib.util
import inspect
import itertools
import json
import linecache
import os
import re
import sys
import threading
import time

FORMAT = "samepath-launch-log/2"
NOT_SHOWN = "(value not shown)"                    # a path or another long text; the checker takes such a switch for one that is on
REGISTRY = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "registry", "sglang.json")

# ATen operators that cannot round, whatever the input: allocation, layout, indexing, comparison, selection. Same principle as
# the list in source_scan.py, but with ATen names. They are only counted. An operator that is not in this list needs a registered site.
_EXACT = set("""
empty empty_like empty_strided new_empty new_empty_strided zeros zeros_like new_zeros ones ones_like new_ones full full_like
new_full fill zero scalar_tensor set resize detach detach_copy alias lift lift_fresh clone contiguous view _unsafe_view reshape
_reshape_alias view_as t transpose permute movedim swapaxes swapdims select slice narrow squeeze unsqueeze expand expand_as
broadcast_to as_strided unfold unbind split split_with_sizes unsafe_split unsafe_split_with_sizes unsafe_chunk chunk tensor_split
diagonal flatten unflatten repeat repeat_interleave tile flip roll cat concat stack hstack vstack constant_pad_nd pad tril triu
index index_select gather take take_along_dim masked_select masked_fill masked_scatter index_copy index_fill where nonzero
nonzero_static embedding eq ne lt le gt ge equal isnan isinf isfinite isposinf isneginf signbit logical_and logical_or logical_not
logical_xor any all max min amax amin aminmax maximum minimum fmax fmin
searchsorted bucketize clamp clamp_min clamp_max clip abs neg sign count_nonzero is_nonzero item _local_scalar_dense numel size
stride is_same_size pin_memory _pin_memory is_pinned record_stream _has_compatible_shallow_copy_type
""".split())
# They do not round either, but which of two equal values wins is a choice of the implementation, and equal bf16 logits are common.
_CHOICE = set("argmax argmin sort argsort msort topk kthvalue cummax cummin".split())
_CASTS = {"to", "_to_copy", "copy", "type_as"}      # exact when the target type holds every source value
_QUIET_NAMESPACES = ("prim", "profiler")            # dtype / device queries, profiler ranges
_REDUCING = re.compile(r"reduce")                   # c10d operators that add floats; the others only move them
# A call site is the innermost line outside these packages: the engine line that asked for the kernel, not the wrapper around it.
_SKIP_FRAMES = {"importlib", "torch", "triton", "tokenspeed_triton", "ctypes", "contextlib", "functools", "cutlass", "tvm_ffi", "flashinfer", "sgl_kernel",
                "aiter", "deep_gemm", "triton_kernels"}
_LOADER = "sglang.kernels.jit."                     # the engine's own wrapper around tvm_ffi
_WRAPPERS = (_LOADER, "sglang._xa_mode")            # _xa_mode.py replaces JITFunction.run: every Triton launch of the xv tier passes through it
_UNSEEN = ("deep_gemm", "aiter")                    # packages that may launch kernels from an extension of their own


# ---------------------------------------------------------------------------------------------------------------------
# Naming a call site
# ---------------------------------------------------------------------------------------------------------------------

def _caller():
    """(code, instruction) of the innermost frame outside _SKIP_FRAMES and this file"""
    frame = sys._getframe(1)
    while frame is not None:
        names = frame.f_globals
        module = str(names.get("__name__"))
        if names is not globals() and module.partition(".")[0] not in _SKIP_FRAMES and not module.startswith(_WRAPPERS):
            return frame.f_code, frame.f_lasti
        frame = frame.f_back
    return None, 0


def _vendor_pdl():
    """The value of `enable_pdl` in the vendor function that is launching a kernel now, None if it has no such variable"""
    frame = sys._getframe(1)
    while frame is not None and (frame.f_globals is globals() or str(frame.f_globals.get("__name__")).partition(".")[0] in _SKIP_FRAMES):
        if "enable_pdl" in frame.f_code.co_varnames and isinstance(frame.f_locals.get("enable_pdl"), (bool, int)):
            return bool(frame.f_locals["enable_pdl"])
        frame = frame.f_back
    return None


def _relative(path):
    """engine files relative to the sglang package (as in the registry), other packages from site-packages on, never a full path"""
    path = path.replace(os.sep, "/")
    for mark, prefix in (("/sglang/", ""), ("/site-packages/", "site-packages/")):
        head, found, tail = path.rpartition(mark)
        if found:
            return prefix + tail
    return "other/" + path.rpartition("/")[2]


_SYMBOL = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/", ast.Pow: "**", ast.FloorDiv: "//", ast.Mod: "%", ast.MatMult: "@"}


def _position(code, instruction):
    """(first line, last line, first column, end column) of an instruction. Python 3.11+ keeps them."""
    return next(itertools.islice(code.co_positions(), instruction // 2, None), (None,) * 4)


@functools.lru_cache(maxsize=None)
def _only_values(code, instruction):
    """is it x.max(dim=1).values or x.max(1)[0]? Then the positions, which are a choice, are not used."""
    if code is None:
        return False
    _, end, _, last = _position(code, instruction)
    rest = linecache.getline(code.co_filename, end or 0).encode()[last:].decode() if last is not None else ""
    return bool(re.match(r"\s*(\.values\b|\[0\])", rest))


@functools.lru_cache(maxsize=None)
def _site(code, instruction):
    """file, line, function and the expression being evaluated"""
    if code is None:
        return dict(file=None, line=None, func=None, call=None)
    line, end, first, last = _position(code, instruction)
    call = None
    lines = [s.encode() for s in linecache.getlines(code.co_filename)[(line or 1) - 1:end or 0]]
    if lines and first is not None and last is not None:
        lines[-1] = lines[-1][:last]
        lines[0] = lines[0][first:]
        call = _callee(b"".join(lines).decode())
    return dict(file=_relative(code.co_filename), line=line, func=code.co_qualname, call=call)


def _callee(text):
    """`torch.softmax` for torch.softmax(x, dim=-1), `+` for a + b and a += b"""
    for source in ("(" + text + "\n)", text.strip()):
        try:
            node = ast.parse(source).body[0]
        except SyntaxError:
            continue
        node = node.value if isinstance(node, ast.Expr) else node
        if isinstance(node, ast.Call):
            return re.sub(r"\s+", " ", ast.unparse(node.func))[-80:]
        if isinstance(node, (ast.BinOp, ast.AugAssign)):
            return _SYMBOL.get(type(node.op), type(node.op).__name__)
        return type(node).__name__
    return None


# ---------------------------------------------------------------------------------------------------------------------
# Recorder
# ---------------------------------------------------------------------------------------------------------------------

class _AfterImport(importlib.abc.MetaPathFinder):
    """Calls hooks[name](module) right after `name` is imported, so that the recorder itself imports neither torch nor the engine."""

    def __init__(self, hooks):
        self.hooks, self.asking = hooks, threading.local()

    def find_spec(self, name, path=None, target=None):
        if name not in self.hooks or getattr(self.asking, "name", None) == name:
            return None
        self.asking.name = name                     # the next line comes back here
        try:
            spec = importlib.util.find_spec(name)
        finally:
            self.asking.name = None
        if spec is None:
            return None
        execute = spec.loader.exec_module

        def exec_module(module):
            execute(module)
            self.hooks.pop(name, lambda _: None)(module)       # only now: many packages ask find_spec whether a module exists, and import it later
        spec.loader.exec_module = exec_module
        return spec


class _Row:
    __slots__ = ("count", "describe", "sizes", "text")

    def __init__(self, describe):
        self.count, self.describe, self.sizes, self.text = 0, describe, set(), None


class _Recorded:
    """Stands in for a compiled kernel (CuTe; is_module False) or a module of kernels (extension, FlashInfer) and records every call."""

    def __init__(self, target, record, name=None, is_module=True):
        self.__dict__.update(_target=target, _record=record, _name=name, _is_module=is_module)

    def __getitem__(self, name):                            # module["function"], as TVM modules and CuTe's stored kernels allow
        return _Recorded(self._target[name], self._record, name)

    def __getattr__(self, name):
        value = getattr(self._target, name)
        if not (self._is_module and callable(value)):       # a method of a compiled kernel, such as export_to_c, launches nothing
            return value
        self.__dict__[name] = _Recorded(value, self._record, name)      # found directly from the second call on
        return self.__dict__[name]

    def __call__(self, *args, **kwargs):
        self._record(self._name, args)                      # first, so that a launch that fails is in the log too
        return self._target(*args, **kwargs)


class Recorder:
    def __init__(self, path, interval=2.0):
        self.base, self.interval = os.path.splitext(os.path.abspath(path))[0], interval
        os.makedirs(os.path.dirname(self.base), exist_ok=True)
        self.phase = "load"                 # "serve" once the engine has loaded its model (see _hook_model_runner)
        self.late = [m for m in ("sglang", "sglang.srt") if m in sys.modules]     # imported too early: calls may be missed
        self.capturing, self.replays, self.unknown_replays = 0, 0, 0
        self.exact, self.libraries, self.opened = {}, set(), set()      # opened: operators and packages whose inside is logged
        self.kind_of, self.watched, self.local = {}, set(), threading.local()
        self._start()
        os.register_at_fork(after_in_child=self._start)
        atexit.register(self.close)

    def _start(self):
        self.rows, self.events, self.settled, self.lock = {}, 0, True, threading.Lock()
        self.path = f"{self.base}.{os.getpid()}.json"
        threading.Thread(target=self._write_when_quiet, daemon=True, name="samepath-record").start()

    # -- counting ---------------------------------------------------------------------------------------------------
    def add(self, key, describe, size=None):
        """The hot path. Threads may lose an increment of `count`; a row itself is never lost."""
        key = (key, self.phase, self.capturing > 0, getattr(self.local, "model", None))
        row = self.rows.get(key)
        if row is None:
            row = self.rows.setdefault(key, _Row(describe))
        row.count += 1
        if size is not None and len(row.sizes) < 8:
            row.sizes.add(size)
        self.events += 1
        if self.settled:
            self._unsettle()

    def _unsettle(self):
        with self.lock:
            if self.settled:
                self.settled = False
                if os.path.exists(self.path):
                    os.replace(self.path, self.path + ".partial")
                else:
                    open(self.path + ".partial", "w").close()

    def _write_when_quiet(self):
        written = seen = 0
        while True:
            time.sleep(self.interval)
            events = self.events
            if events != written and events == seen:
                self.write()
                written = events
            seen = events

    def write(self):
        with self.lock:
            self.settled = True             # set first: a launch from here on takes the file name away again
            text = json.dumps(self.document(), indent=1, default=str)
            with open(self.path + ".tmp", "w") as f:
                f.write(text)
            os.replace(self.path + ".tmp", self.path)
            if os.path.exists(self.path + ".partial"):
                os.remove(self.path + ".partial")

    def close(self):
        if self.rows:
            self.write()

    def document(self):
        out = dict(kernels=[], torch_ops=[], collectives=[])
        files = {}
        for (_key, phase, captured, model), row in list(self.rows.items()):
            if row.text is None:
                row.text = row.describe()
            table, text = row.text
            sizes = {"grids" if table == "kernels" else "elements": sorted(row.sizes.copy(), key=str)} if row.sizes else {}
            out[table].append(dict(text, phase=phase, captured=captured, model=model, count=row.count, **sizes))
        for code, _ in [k[0][1:3] for k in list(self.rows)]:
            if code is not None and "/sglang/" in code.co_filename:
                files.setdefault(_relative(code.co_filename), set()).add(_sha256(code.co_filename))
        versions = {m: str(getattr(sys.modules[m], "__version__", "?")) for m in ("torch", "triton") if m in sys.modules}
        gates = {k: v if re.fullmatch(r"[\w.,:+-]{0,64}", v) else NOT_SHOWN for k, v in sorted(os.environ.items()) if k.startswith("SGLANG_")}
        return dict(format=FORMAT, arch=_gpu_arch(), versions=versions, env=gates, engine_pdl=_engine_pdl(), installed_after=self.late,
                    unseen_packages=[m for m in _UNSEEN if m in sys.modules and m not in self.opened],
                    files={k: sorted(v) for k, v in files.items()},
                    graphs=dict(replays=self.replays, replays_of_unrecorded_graphs=self.unknown_replays),
                    note="Python-level log. A captured row was logged when its CUDA graph was captured; replays do not run Python.",
                    exact_ops=dict(sorted(self.exact.items())), other_libraries=sorted(self.libraries), **out)

    # -- kernels ----------------------------------------------------------------------------------------------------
    def kernel(self, key, code, instruction, size, describe):
        """describe() returns the kernel's own fields; it runs once, when the log is written"""
        watched = threading.get_ident() in self.watched or "torch" not in sys.modules
        self.add(("kernel", code, instruction, key, watched), lambda: ("kernels", dict(
            describe(), site=_site(code, instruction), torch_ops_logged=watched)), size)

    def triton_launch(self, function, kernel, grid, options):
        code, instruction = _caller()
        gates = tuple((k, v) for k, v in options.items() if isinstance(v, bool))      # PDL, USE_GDC, ... of the specialization
        grid = "computed" if callable(grid) else tuple(grid)

        def describe():
            compiled = getattr(kernel, "metadata", None)

            def option(name):               # what the kernel was compiled with; without metadata, what the caller asked for
                return getattr(compiled, name) if hasattr(compiled, name) else options.get(name, _TRITON_DEFAULTS[name])
            fn = function.fn
            return dict(name=fn.__name__, qualname=fn.__qualname__, file=_relative(fn.__code__.co_filename), lang="triton",
                        attrs=dict(pdl=option("launch_pdl"), is_debug=bool(option("debug") or function.debug),
                                   fp_fusion=option("enable_fp_fusion")),
                        flags=dict(gates), hash=_cache_folder(getattr(kernel, "hash", None)))
        self.kernel((id(kernel), id(function), gates), code, instruction, grid, describe)      # describe keeps both alive

    def native_launch(self, lang, file, name, pdl):
        """a function of a compiled library; pdl is None when Python cannot see whether the library uses it"""
        code, instruction = _caller()
        self.kernel((lang, file, name, pdl), code, instruction, None, lambda: dict(
            name=name, qualname=name, file=file, lang=lang, attrs=dict(pdl=pdl), flags={}, hash=None))

    # -- torch ------------------------------------------------------------------------------------------------------
    def torch_op(self, func, args, kwargs, out):
        kind = self.kind_of.get(func)
        if kind is None:
            kind = self.kind_of[func] = "quiet" if str(func).rpartition(".")[0] in self.opened else _kind(func)
        if kind == "quiet":
            return
        inputs, outputs = _dtypes(args), _dtypes(out)
        if kwargs:
            inputs = tuple(dict.fromkeys(inputs + _dtypes(tuple(kwargs.values()))))
        if kind not in ("custom", "collective") and not any(d.is_floating_point or d.is_complex for d in inputs + outputs):
            return
        code = None
        name = str(func)
        if kind == "cast":
            source = args[1] if name.startswith("aten.copy") else args[0]
            kind = "exact" if not outputs or _holds(outputs[0], source) else "cast"
        elif kind == "accumulate":          # index_put adds only when its last argument says so
            kind = "compute" if (kwargs or {}).get("accumulate", args[3] if len(args) > 3 else False) else "exact"
        elif kind == "extreme":             # max and min along a dimension return the positions too
            code, instruction = _caller()
            kind = "exact" if _only_values(code, instruction) else "choice"
        if kind == "exact":
            self.exact[name] = self.exact.get(name, 0) + 1
            return
        if code is None:
            code, instruction = _caller()
        if kind == "collective":
            reduce_op = getattr(self.local, "reduce_op", None) if _REDUCING.search(name) else None
            self.add(("c10d", code, instruction, func, inputs, reduce_op), lambda: ("collectives", dict(
                op=name, reduce_op=reduce_op, dtypes=[str(d) for d in inputs], site=_site(code, instruction))), _elements(args))
        else:
            pdl = _pdl_argument(func, args, kwargs) if kind == "custom" else None
            self.add(("op", code, instruction, func, inputs, outputs, kind, pdl), lambda: ("torch_ops", dict(
                op=name, kind=kind, inputs=[str(d) for d in inputs], outputs=[str(d) for d in outputs], pdl=pdl,
                site=_site(code, instruction))))

    def compiled_call(self, function, args, out):
        """Code from torch.compile may fuse float operations as it likes, and its kernels bypass JITFunction.run."""
        code = inspect.unwrap(function).__code__
        inputs, outputs = _dtypes(args), _dtypes(out)
        self.add(("compile", code, 0, inputs, outputs), lambda: ("torch_ops", dict(
            op="torch.compile", kind="compiled", inputs=[str(d) for d in inputs], outputs=[str(d) for d in outputs], pdl=None,
            site=dict(file=_relative(code.co_filename), line=code.co_firstlineno, func=code.co_qualname, call="torch.compile"))))

    # -- hooks ------------------------------------------------------------------------------------------------------
    def install(self):
        if sys.version_info < (3, 11):
            raise RuntimeError("the launch recorder needs Python 3.11 or newer (code.co_positions)")
        hooks = {"torch": self._hook_torch, "torch.distributed.distributed_c10d": self._hook_collectives,
                 "torch.utils.cpp_extension": self._hook_extensions, "tvm_ffi": self._hook_tvm, "triton.runtime.jit": self._hook_triton,
                 "tokenspeed_triton.runtime.jit": self._hook_triton, "cutlass.cute": self._hook_cute,
                 "flashinfer.jit.core": self._hook_flashinfer, "sglang.srt.utils.common": self._hook_custom_operators,
                 "sglang.srt.model_executor.model_runner": self._hook_model_runner}
        self._hook_ctypes()
        for name in [n for n in hooks if n in sys.modules]:
            hooks.pop(name)(sys.modules[name])
        sys.meta_path.insert(0, _AfterImport(hooks))

    def _hook_triton(self, module):
        run = module.JITFunction.run

        @functools.wraps(run)
        def recorded(function, /, *args, grid=None, warmup=False, **kwargs):
            kernel = run(function, *args, grid=grid, warmup=warmup, **kwargs)
            if not warmup:                  # a warmup call only compiles
                self.triton_launch(function, kernel, grid, kwargs)
            return kernel
        module.JITFunction.run = recorded

    def _hook_ctypes(self):
        init = ctypes.CDLL.__init__
        recorder = self

        def recorded(library, name, *args, **kwargs):
            init(library, name, *args, **kwargs)
            code, _ = _caller()
            if not name or code is None or "/sglang/" not in code.co_filename:      # libc, NVML, torch's own libraries
                recorder.libraries.add(os.path.basename(str(name)))
                return
            home = _relative(code.co_filename)

            class Function(library._FuncPtr):
                _flags_, _restype_ = library._FuncPtr._flags_, library._FuncPtr._restype_      # ctypes wants them in every class

                def __call__(self, *a):
                    out = super().__call__(*a)
                    pdl = bool(a[0]) if a and "pdl" in self.__name__.lower() else None      # a setter such as set_pdl(1)
                    recorder.native_launch("ctypes", home, self.__name__, pdl)
                    return out
            library._FuncPtr = Function
        ctypes.CDLL.__init__ = recorded

    def _hook_extensions(self, module):
        for loader in ("load_inline", "load"):
            build = getattr(module, loader)
            signature = inspect.signature(build)

            def recorded(*args, _build=build, _signature=signature, **kwargs):
                extension = _build(*args, **kwargs)
                home = _home()
                prototypes = _signature.bind(*args, **kwargs).arguments.get("cpp_sources") or ""
                prototypes = prototypes if isinstance(prototypes, str) else "\n".join(prototypes)
                position = functools.lru_cache(None)(lambda name: _pdl_position(prototypes, name))

                def record(name, a):
                    at = position(name)
                    self.native_launch("extension", home, name, bool(a[at]) if at is not None and at < len(a) else None)
                return _Recorded(extension, record)
            setattr(module, loader, functools.wraps(build)(recorded))

    def _hook_tvm(self, module):
        """The engine's JIT modules. FlashInfer loads its own the same way; _hook_flashinfer knows their names."""
        load = module.load_module

        @functools.wraps(load)
        def recorded(*args, **kwargs):
            loaded = load(*args, **kwargs)
            package = str(sys._getframe(1).f_globals.get("__name__")).partition(".")[0]
            if package == "flashinfer":
                return loaded
            self.opened.add(package)
            home = package if package in _SKIP_FRAMES else _home()
            return _Recorded(loaded, lambda name, _: self.native_launch("jit", home, name, None))
        module.load_module = recorded

    def _hook_flashinfer(self, module):
        build = module.JitSpec.build_and_load

        def recorded(spec):
            return _Recorded(build(spec), lambda name, _: self.native_launch(
                "flashinfer", "flashinfer", f"flashinfer.{getattr(spec, 'name', '?')}.{name}", _vendor_pdl()))
        module.JitSpec.build_and_load = recorded

    def _hook_cute(self, module):
        compiler, recorder = module.compile, self

        class Compile:
            def __getattr__(self, name):
                return getattr(compiler, name)

            def __call__(self, function, *args, **kwargs):
                pdl = _argument_like("pdl", function, args)
                home, name = _cute_name(function)
                return _Recorded(compiler(function, *args, **kwargs), lambda _n, _a: recorder.native_launch("cute", home, name, pdl), is_module=False)
        module.compile = Compile()
        if hasattr(module, "runtime"):
            load = module.runtime.load_module

            @functools.wraps(load)
            def loaded(path, *args, **kwargs):
                """A kernel that an earlier process compiled and stored: the file does not say which kernel it is, so no entry will match.
                With SGLANG_CUTE_AOT_CACHE_DIR="" the engine compiles again and the log has the name."""
                return _Recorded(load(path, *args, **kwargs), lambda name, _: recorder.native_launch("cute", _home(), "from a cache file: " + name, None))
            module.runtime.load_module = loaded

    def _hook_torch(self, torch):
        self._watch_torch_ops()
        compile_ = torch.compile

        @functools.wraps(compile_)
        def recorded(model=None, **kwargs):
            if model is None:
                return lambda function: recorded(function, **kwargs)
            compiled = compile_(model, **kwargs)
            if kwargs.get("disable"):       # plain Python: its operators are logged one by one
                return compiled
            if isinstance(model, torch.nn.Module):
                compiled.register_forward_hook(lambda _m, args, out: self.compiled_call(type(model).forward, args, out))
                return compiled

            @functools.wraps(model)
            def call(*args, **kw):
                out = compiled(*args, **kw)
                self.compiled_call(model, args, out)
                return out
            return call
        torch.compile = recorded
        self._hook_graphs(torch)

    def _hook_graphs(self, torch):
        graph = torch.cuda.CUDAGraph
        begin, end, replay = graph.capture_begin, graph.capture_end, graph.replay

        def capture_begin(g, *args, **kwargs):
            begin(g, *args, **kwargs)
            g._samepath_recorded = True
            self.capturing += 1

        def capture_end(g):
            self.capturing -= 1
            end(g)

        def replayed(g):
            self.replays += 1
            self.unknown_replays += not getattr(g, "_samepath_recorded", False)
            replay(g)
        graph.capture_begin, graph.capture_end, graph.replay = capture_begin, capture_end, replayed

    def _watch_torch_ops(self):
        """Enter a dispatch mode for good. It covers the importing thread only; a kernel launched elsewhere is marked in its row."""
        from torch.utils._python_dispatch import TorchDispatchMode
        recorder = self

        class LogTorchOps(TorchDispatchMode):
            supports_higher_order_operators = True

            @classmethod
            def ignore_compile_internals(cls):
                return True                 # otherwise torch.compile'd functions would run uncompiled, unlike without the recorder

            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                out = func(*args, **(kwargs or {}))
                recorder.torch_op(func, args, kwargs, out)
                return out
        self.mode = LogTorchOps()
        self.mode.__enter__()
        self.watched.add(threading.get_ident())

    def _hook_custom_operators(self, module):
        """The dispatcher pauses a mode while an operator runs. For an operator that the engine wrote in Python, the mode is entered
        again inside: a kernel launch or an all-reduce in it must not look like one opaque call."""
        register = module.direct_register_custom_op

        @functools.wraps(register)
        def recorded(op_name, op_func, *args, **kwargs):
            @functools.wraps(op_func)
            def body(*a, **k):
                if threading.get_ident() not in self.watched:
                    return op_func(*a, **k)
                with self.mode:
                    return op_func(*a, **k)
            body.__signature__ = inspect.signature(op_func, eval_str=True)      # the schema is read from it, and names in it belong there
            self.opened.add("sglang." + op_name)
            return register(op_name, body, *args, **kwargs)
        module.direct_register_custom_op = recorded

    def _hook_collectives(self, module):
        """The dispatcher sees every collective but not its reduce operation; keep that from the Python call around it."""
        for name in ("all_reduce", "all_reduce_coalesced", "reduce", "reduce_scatter", "reduce_scatter_tensor"):
            original = getattr(module, name)

            def recorded(*args, _original=original, _signature=inspect.signature(original), **kwargs):
                self.local.reduce_op = str(_signature.bind(*args, **kwargs).arguments.get("op", "SUM")).rpartition(".")[2]
                try:
                    return _original(*args, **kwargs)
                finally:
                    self.local.reduce_op = None
            for place in (module, sys.modules.get("torch.distributed")):
                if hasattr(place, name):
                    setattr(place, name, functools.wraps(original)(recorded))

    def _hook_model_runner(self, module):
        """Weight loading converts and slices tensors; only what runs after it can change an answer from one request to the next."""
        load = module.ModelRunner.load_model

        @functools.wraps(load)
        def load_model(runner, *args, **kwargs):
            self.phase = "load"             # a draft model is loaded after the target model has been
            try:
                out = load(runner, *args, **kwargs)
                self._name_model(getattr(runner, "model", None), "draft" if getattr(runner, "is_draft_worker", False) else "target")
                return out
            finally:
                self.phase = "serve"
        module.ModelRunner.load_model = load_model

    def _name_model(self, model, name):
        """While a module of this model runs, rows carry its name. The outermost module decides, so a module that the draft model borrows
        from the target model (embedding, lm_head) counts as the draft's only when the draft model calls it."""
        state = self.local

        def enter(_module, _args):
            state.depth = getattr(state, "depth", 0) + 1
            if state.depth == 1:
                state.model = name

        def leave(_module, _args, _out):
            state.depth -= 1
            if state.depth == 0:
                state.model = None
        if isinstance(model, sys.modules["torch"].nn.Module):
            for m in model.modules():
                m.register_forward_pre_hook(enter)
                m.register_forward_hook(leave, always_call=True)


_TRITON_DEFAULTS = dict(launch_pdl=False, debug=False, enable_fp_fusion=True)


def _kind(func):
    schema = getattr(func, "_schema", None)
    namespace, _, name = (schema.name if schema else str(func)).partition("::")
    if namespace in _QUIET_NAMESPACES:
        return "quiet"
    if namespace == "c10d":
        return "quiet" if name == "barrier" else "collective"
    if namespace != "aten":
        return "custom"
    name = name[:-1] if name.endswith("_") and not name.endswith("__") else name
    if name in _CASTS:
        return "cast"
    if name in _CHOICE:
        return "choice"
    if name in ("max", "min") and "dim" in schema.overload_name:
        return "extreme"
    if name in ("index_put", "_index_put_impl"):
        return "accumulate"
    if name == "scatter":
        return "compute" if "reduce" in schema.overload_name else "exact"
    return "exact" if name in _EXACT else "compute"


def _tensors(value):
    """tensors in an argument or result, lists included (cat, foreach and c10d operators take lists, some of them nested)"""
    if isinstance(value, (tuple, list)):
        for v in value:
            yield from _tensors(v)
    elif isinstance(value, sys.modules["torch"].Tensor):
        yield value


def _dtypes(value):
    return tuple(dict.fromkeys(t.dtype for t in _tensors(value)))


def _elements(args):
    return sum(t.numel() for t in _tensors(args))


def _holds(target, source):
    """does dtype `target` represent every value of tensor `source` exactly?"""
    import torch
    source = getattr(source, "dtype", source)
    if source == target:
        return True
    if not isinstance(source, torch.dtype) or not target.is_floating_point or source.is_complex:
        return False                        # to an integer: truncation
    if source.is_floating_point:
        a, b = torch.finfo(source), torch.finfo(target)
        return b.eps <= a.eps and b.max >= a.max and b.smallest_normal <= a.smallest_normal
    return source == torch.bool or torch.iinfo(source).max <= 2 / torch.finfo(target).eps


def _home():
    """the engine file that is loading a library now, as the registry names it"""
    code, _ = _caller()
    return code and _relative(code.co_filename)


def _cute_name(function):
    """(file, name) of a CuTe kernel, which is a function or an object of a class with a method `kernel`. A vendor's file is the
    package: its kernels are compiled on first use, by whichever engine file comes first."""
    name = getattr(function, "__name__", None)
    home = function if name else type(function)
    package = str(home.__module__).partition(".")[0]
    file = package if package in _SKIP_FRAMES else _relative(getattr(sys.modules.get(home.__module__), "__file__", None) or "?")
    return file, name or home.__name__ + ".kernel"


def _engine_pdl():
    """what the engine's is_arch_support_pdl() answers; its JIT modules are compiled with PDL if it is True"""
    torch, module = sys.modules.get("torch"), sys.modules.get(_LOADER + "utils.arch")
    if torch is None or module is None or not torch.cuda.is_initialized():
        return None
    return bool(module.is_arch_support_pdl())


@functools.lru_cache(maxsize=None)
def _pdl_name(func):
    """(position, name) of the argument of a custom operator that switches PDL on, or None"""
    return next(((i, a.name) for i, a in enumerate(func._schema.arguments) if "pdl" in a.name.lower()), None)


def _pdl_argument(func, args, kwargs):
    at = _pdl_name(func)
    if at is None:
        return None
    value = args[at[0]] if at[0] < len(args) else (kwargs or {}).get(at[1])
    return None if value is None else bool(value)


def _pdl_position(prototypes, name):
    """index of the parameter called pdl in the C++ prototype of `name`, or None"""
    found = re.search(rf"\b{re.escape(name)}\s*\(([^)]*)\)", prototypes)
    names = [p.split()[-1] for p in found.group(1).split(",") if p.split()] if found else []
    return next((i for i, p in enumerate(names) if "pdl" in p.lower()), None)


def _argument_like(word, function, args):
    try:
        bound = inspect.signature(function).bind_partial(*args).arguments
    except (TypeError, ValueError):
        return None
    return next((bool(v) for k, v in bound.items() if word in k.lower()), None)


def _gpu_arch():
    """sm90, gfx942, ...; None while the process has not used a GPU"""
    torch = sys.modules.get("torch")
    if torch is None or not torch.cuda.is_initialized():
        return None
    if torch.version.hip:
        return torch.cuda.get_device_properties(0).gcnArchName.partition(":")[0]
    return "sm%d%d" % torch.cuda.get_device_capability()


def _cache_folder(digest):
    """the name of the folder in the Triton cache that holds this kernel's PTX and cubin, so that L1b can check the binaries that ran"""
    if isinstance(digest, str) and re.fullmatch(r"[0-9a-f]{64}", digest):
        return base64.b32encode(bytes.fromhex(digest)).decode().rstrip("=")
    return digest


@functools.lru_cache(maxsize=None)
def _sha256(path):
    try:
        with open(path, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()
    except OSError:
        return "unreadable"


# ---------------------------------------------------------------------------------------------------------------------
# Checker
# ---------------------------------------------------------------------------------------------------------------------

_PRESET_TIER = {"xv": "xv", "family": "family"}


def _find(path):
    """(finished logs, unfinished logs) for a log file, a pattern, or the value SAMEPATH_RECORD had"""
    base, ext = os.path.splitext(path)
    names = [path] if os.path.isfile(path) else glob.glob(path) or _of_run(base, ext or ".json")
    partial = glob.glob(path + ".partial") + _of_run(base, (ext or ".json") + ".partial")
    return sorted(n for n in names if not n.endswith(".partial")), sorted(set(partial) | {n for n in names if n.endswith(".partial")})


def _of_run(base, end):
    """<base>.<pid><end>, and not the logs of a run whose name continues this one, such as <base>.mtp.<pid><end>"""
    return [n for n in glob.glob(glob.escape(base) + ".*" + end) if n[len(base) + 1:-len(end)].isdigit()]


def _in_package(path):
    """python/sglang/srt/a.py, sglang/srt/a.py and srt/a.py name the same file"""
    return path.rpartition("sglang/")[2] if path and "sglang/" in path else path


def _runs_on(entry, arch):
    """a kernel entry names a GPU generation (sm90, gfx942) or a vendor (nvidia, amd)"""
    vendor = "nvidia" if arch.startswith("sm") else "amd" if arch.startswith("gfx") else arch
    return arch in entry["arch"] or vendor in entry["arch"]


def _group(arch):
    """a torch site names one of the four groups of GPUs that have settings of their own"""
    return arch if arch in ("sm90", "sm80") else "amd" if arch.startswith(("gfx", "amd")) else "other"


def _last(name):
    """xa_kernel for make.<locals>.xa_kernel, file:xa_kernel and xa_kernel<4, true>; sum for .sum"""
    return re.split(r"[.:]", re.sub(r"<(?!locals>).*", "", name))[-1]


def _kernel_name(name, lang):
    """flashinfer.<module>.run and <class>.kernel need their first part: the last one is the same for every kernel"""
    return name if lang in ("flashinfer", "cute") else _last(name)


def _same_function(registered, seen):
    seen = seen or ""
    outer = seen.split(".<locals>")[0]              # the source scan attributes nested functions to the outermost one
    return registered in (seen, outer, _last(outer), _last(seen))


def _floating(dtypes):
    return any("float" in d or "complex" in d for d in dtypes)


def _same_call(registered, seen, row=None):
    """`call ?norm` says only that the call itself adds nothing: what `norm` computes has entries of its own, and the log, which skips the
    frames of torch, may show it at this line. So such an entry explains a row without floating-point numbers and nothing else."""
    if seen in _SYMBOL.values() and seen != "@":
        return registered.rstrip("?") == "arith" or registered == seen
    if (seen or "").startswith("launch C:"):         # the name of a launched function, not of a call in the text
        return registered == seen
    if registered.startswith("call ?"):
        values = [*row.get("inputs", row.get("dtypes", ())), *row.get("outputs", ())] if row and row.get("op") else []
        return bool(values) and not _floating(values) and _last(registered.removeprefix("call ?")) == _last(seen or "")
    return bool(seen) and any(_last(r) == _last(seen) for r in registered.split("|"))      # a|b: the name may stand for either


def _named(names, file, seen_file, seen):
    """names: `kernel`, defined in `file`, or `other file:kernel`"""
    return any((n.rpartition(":")[0] or file, n.rpartition(":")[2]) == (seen_file, seen) for n in names)


def _on_host(entry, row):
    """a function of a C library, or a setter: it starts nothing on the GPU"""
    return row["lang"] in ("ctypes", "jit") and _named(entry.get("host", ()), entry["file"], _in_package(row["file"] or ""), _last(row["name"]))


def _draft_problem(row, draft_runs):
    """The draft model only proposes tokens, so its arithmetic is free. Code registered for the draft alone must really run for it.
    draft_runs: the log also holds rows that are marked as the draft model's."""
    if row["model"] == "draft":
        return None
    if row["model"] == "target":
        return "draft_in_target", "registered for the draft model alone, but the target model called it"
    if draft_runs and (_in_package(row["site"]["file"] or "").startswith("srt/speculative/") or "Draft" in (row["site"]["func"] or "")):
        return None                         # outside any model, but the place shows that it is the draft
    return "draft_or_target", "registered for the draft model alone, and the log does not say which model called it"


def _switched_on(value):
    return value not in (None, "", "0")


class _Registry:
    """The registry, indexed the way a log names things. `engine` (a source tree) tells equal calls of one function apart."""

    def __init__(self, data, tier, arch=None, engine=None):
        self.data, self.tier, self.arch, self.given_arch, self.engine = data, tier, arch, arch, None
        self.draft_runs = False             # does the log that is read now hold rows of a draft model?
        self.by_kernel, self.by_file, self.scanned = {}, {}, {}
        self.gates = data.get("pdl_gates", {})
        self.pdl_switches = {v for g in self.gates.values() for v in g.get("env", ())}
        self.default_on = {_last(name): d.get("env") for name, d in data.get("pdl_default_on", {}).items()}
        for k in data["kernels"]:
            for name in {k["name"], *k.get("entry", [])}:
                self.by_kernel.setdefault((_in_package(k["file"]), _kernel_name(name, k["lang"])), []).append(k)
        for s in data["torch_sites"]:
            self.by_file.setdefault(_in_package(s["file"]), []).append(s)
        if engine:
            from . import source
            self.source, self.engine = source, source.Engine(engine)

    def beside(self, row):
        """The entry of `runtime` or, for the draft model, of `outside` for a place that a run passes without touching the target's numbers:
        integers, copies, calls of host libraries, a warm-up whose result serves only as a warmup, or the draft model. None if there is none.
        An entry names what may run there; only a file that holds nothing but a draft model may launch any kernel."""
        file, func = _in_package(row["site"]["file"] or ""), (row["site"]["func"] or "").split(".<locals>")[0]
        drafts = (dict(e, kind="draft", kernels=e.get("kernels", [])) for e in self.data.get("outside", ()) if e.get("assume") == "draft_only")
        for e in [*self.data.get("runtime", ()), *drafts]:
            if self.tier in e.get("tier", [self.tier]) and fnmatch.fnmatchcase(file, e["file"]) and fnmatch.fnmatchcase(func, e.get("func", "*")):
                if self._allowed(e, row):
                    return e
        return None

    def _allowed(self, e, row):
        if e["kind"] == "draft" and not (row["model"] == "draft" or row["model"] is None and self.draft_runs):
            return False
        if "lang" in row:
            if "kernels" not in e and e["kind"] == "draft":
                return True
            full = row["qualname"].replace(".<locals>", "") if row["lang"] == "triton" else _last(row["name"])       # two factories may both define a kernel `k`
            return _named(e.get("kernels", ()), e["file"], _in_package(row["file"] or ""), full) or _on_host(e, row)
        if e["kind"] == "draft":
            return True
        named, values = (row["op"] or "").rpartition(".")[0] in e.get("operators", ()), [*row["inputs"], *row["outputs"]]
        return named and (e["kind"] == "no_arithmetic" or row["model"] is None) or e["kind"] == "no_arithmetic" and bool(values) and not _floating(values)

    def rounds_inside(self, row):
        """a float turned into int64 inside an expression that is registered as a step of the plan (the source scan does not list such a cast)"""
        return row["outputs"] == ["torch.int64"] and any(s["disposition"] == "plan_op" and s["call"].startswith("arith") and s["line"] == row["site"]["line"] for s in
                                                                     filter(None, map(self._for_this_gpu, self._here(row["site"]))))

    def kernel(self, row):
        """(entry, None) or (None, (rule, reason))"""
        entry, problem = self._kernel_entry(row)
        if entry is None and row["lang"] != "triton":       # a C function may stand among the call sites: a setter of launch options,
            site, _ = self.torch_site(dict(row, op=None, site=dict(row["site"], call="launch C:" + row["name"])))     # or an entry per GPU type
            if site:
                return dict(site, attrs=dict(pdl=False)), None
        return entry, problem

    def _kernel_entry(self, row):
        name = _kernel_name(row["name"], row["lang"])
        found = self.by_kernel.get((_in_package(row["file"]), name), [])
        full = row["qualname"].replace(".<locals>", "")
        found = [k for k in found if k["name"] == full] or found      # two factories of one file may both define a kernel `k`
        if not found:
            elsewhere = sorted({str(f) for f, n in self.by_kernel if n == name})
            return None, ("unknown_kernel", "not in the registry" + (f" (a kernel of this name is registered in {elsewhere})" if elsewhere else ""))
        found = [k for k in found if self.tier in k["tier"]]
        if not found:
            return None, ("wrong_tier", f"registered, but not for tier {self.tier}")
        if self.arch:
            found = [k for k in found if _runs_on(k, self.arch)]
            if not found:
                return None, ("wrong_arch", f"registered, but not for {self.arch}")
        site = row["site"]
        passed = {s.get("plan_op") for s in map(self._for_this_gpu, self._here(site)) if s and s["call"].startswith("launch ?") and s["disposition"] == "plan_op"}
        found = [k for k in found if k.get("plan_op") in passed or       # a function that launches the kernel it is given
                 any(_in_package(s["file"]) == site["file"] and _same_function(s["func"], site["func"]) for s in k["launch_sites"])]
        if not found:
            return None, ("unknown_launch_site", f"a registered kernel, launched from an unregistered place ({site['func']})")
        entry = min(found, key=lambda k: k.get("role") == "draft")
        problem = _draft_problem(row, self.draft_runs) if entry.get("role") == "draft" else None
        return (None, problem) if problem else (entry, None)

    def pdl(self, row, entry, log):
        """True, False or None (cannot tell) for a launch. The registry's value stands for a compiled kernel only if no switch can change it."""
        seen = row["attrs"]["pdl"]
        if seen is not None:
            return bool(seen)
        gate = self.gates.get(_in_package(row["file"]), {})
        if row["file"] in _SKIP_FRAMES:     # a vendor package chooses PDL by itself, unless the registry names settings that keep it off
            off = self.default_on.get(_last(row["name"]))
            return False if off and all(log["env"].get(name) == value for name, value in off.items()) else None
        if gate.get("guards"):
            return log["engine_pdl"]
        if any(_switched_on(log["env"].get(v)) for v in gate.get("env", ())):
            return True
        return None if entry is None else entry["attrs"].get("pdl")

    def _here(self, site):
        return [s for s in self.by_file.get(site["file"], ()) if self.tier in s.get("tier", [self.tier]) and _same_function(s["func"], site["func"])]

    def _for_this_gpu(self, entry):
        """an entry may hold another decision for other GPU types; None: it has none for this one"""
        if self.arch is None or _group(self.arch) in entry.get("arch", [_group(self.arch)]):
            return entry
        same = {k: entry[k] for k in ("file", "func", "call", "n", "line") if k in entry}
        return next((dict(same, **other) for other in entry.get("elsewhere", ()) if _group(self.arch) in other["arch"]), None)

    def torch_site(self, row):
        """(entry, None) or (None, (rule, reason))"""
        site = row["site"]
        here = self._here(site)
        found = [s for s in here if _same_call(s["call"], site["call"], row)]
        renamed = not found and row.get("kind") == "custom"
        if renamed:                         # norm = sgl_kernel.rmsnorm; norm(x): only the operator still has the registered name
            found = [s for s in here if _same_call(s["call"], row["op"].rpartition(".")[0])]
        if not found:
            return None, ("unknown_torch_site", "not in the registry")
        found = [s for s in map(self._for_this_gpu, found) if s]
        if not found:
            return None, ("wrong_arch", f"registered, but not for {self.arch}")
        if len(found) > 1 and self.engine and not renamed:
            found = self._by_line(row, found)
            if not found:
                return None, ("unknown_torch_site", "no registered call stands on this line")
        ran = [s for s in found if s["disposition"] in ("plan_op", "exact")]
        if (len(ran) == len(found) or renamed and ran) and len({s.get("plan_op") for s in ran}) == 1:
            return ran[0], None
        if ran:
            return None, ("ambiguous_site", f"{len(found)} registered calls look like this one and they differ in disposition or plan "
                          "operator" + ("" if self.engine else "; pass --engine to tell them apart by line"))
        if all(s.get("assume") == ["draft_only"] for s in found):
            problem = _draft_problem(row, self.draft_runs)
            return (None, problem) if problem else (dict(found[0], disposition="draft"), None)
        return None, ("ran_against_registry", f"the registry says this path is excluded or unclassified ({found[0]['disposition']}: "
                      f"{found[0].get('reason') or 'no reason given'})")

    def _by_line(self, row, found):
        """equal calls are numbered in source order, so the line of the log gives the number"""
        site = row["site"]
        module = self.engine.modules.get(site["file"])
        if module is None:
            return found
        if site["file"] not in self.scanned:
            self.scanned[site["file"]] = self.source.scan_module(self.engine, module)
        near = [s for s in self.scanned[site["file"]] if _same_function(s["func"], site["func"]) and _same_call(s["call"], site["call"], row)
                and s["line"] <= (site["line"] or 0)]
        line = max((s["line"] for s in near), default=None)
        numbers = {(s["func"], s["call"], s["n"]) for s in near if s["line"] == line}
        return [s for s in found if (s["func"], s["call"], s.get("n", 0)) in numbers]


class _Judge:
    """Reads the logs of one run and collects findings. Every rule that cannot decide reports an error or, where another check covers the
    question, a warning; none stays silent."""

    def __init__(self, registry, tier, arch, engine):
        self.registry_only = set()
        self.book, self.findings, self.covered = _Registry(registry, tier, arch, engine), {}, 0
        self.launched, self.operators, self.unstated, self.idle, self.target_launches = set(), set(), {}, [], 0
        self.stats = dict(logs=0, gpu_processes=0, kernels=0, beside=0, torch_sites=0, collectives=0, rounding_casts=0, draft=0, load_phase=0, graph_replays=0,
                          registered_but_not_launched=0)

    def report(self, severity, rule, where, what, plan_op=None):
        self.findings.setdefault((severity, rule, where, what), dict(severity=severity, rule=rule, where=where, what=what, plan_op=plan_op))

    def file(self, name):
        short = os.path.basename(name)
        try:
            with open(name) as f:
                log = json.load(f)
            if log.get("format") != FORMAT:
                raise ValueError(f"format is {log.get('format')!r}, expected {FORMAT!r}")
            before = self.target_launches
            self.book.draft_runs = any(row["model"] == "draft" for row in [*log["kernels"], *log["torch_ops"]])
            self.header(log)
            for row in log["kernels"]:
                self.kernel(row, log)
            for row in log["torch_ops"]:
                self.torch_op(row)
            for row in log["collectives"]:
                self.collective(row)
            self.engine_files(log)
            self.stats["logs"] += 1
            if self.target_launches > before:       # kernels of the draft and copies do not show that the hooks saw the target
                self.stats["gpu_processes"] += 1
            else:
                self.idle.append(short)
        except (ValueError, KeyError, TypeError, AttributeError, OSError) as e:
            self.report("error", "bad_log", short, f"{type(e).__name__}: {e}")

    def header(self, log):
        book, report = self.book, self.report
        arch = log["arch"] if book.given_arch is None else book.given_arch
        if arch is None and log["kernels"]:
            report("error", "unknown_arch", "log", "the log does not say which GPU ran, so pass --arch")
        elif log["arch"] not in (None, arch):
            report("error", "other_arch", "log", f"the log is from {log['arch']}, --arch says {arch}")
        book.arch = arch or book.arch       # a process without a GPU does not know it
        if log["installed_after"]:
            report("error", "recorder_too_late", ", ".join(log["installed_after"]), "imported before the recorder; earlier launches are not in the log")
        if log["graphs"]["replays_of_unrecorded_graphs"]:
            report("error", "unrecorded_graph", "CUDA graph", "a graph was replayed whose capture the recorder did not see")
        if log["unseen_packages"]:
            report("warn", "unseen_packages", ", ".join(log["unseen_packages"]), "opaque library calls require device-level tracing")
        self.stats["graph_replays"] += log["graphs"]["replays"]
        for name, value in log["env"].items():
            if _switched_on(value) and (name in book.pdl_switches or re.search(r"PDL$", name)):
                report("error", "pdl_gate", name, f"this switch turns PDL on, and it is {value!r}")
        preset = log["env"].get("SGLANG_DET_PRESET")
        if not preset:
            report("warn", "no_preset", "SGLANG_DET_PRESET", "Record the preset to verify the serving tier")
        elif _PRESET_TIER.get(preset) != book.tier:
            report("error", "other_preset", "SGLANG_DET_PRESET", f"the engine ran with the preset {preset!r}, the check is for tier {book.tier}")

    def pdl(self, pdl, where, name, plan_op=None):
        if pdl:
            self.report("error", "pdl_on", where, f"{name}: launched with PDL", plan_op)
        elif pdl is None:
            self.report("error", "pdl_unknown", where, f"{name}: cannot tell whether PDL is on; neither the log nor the registry says it", plan_op)
        return pdl is False

    def kernel(self, row, log):
        serving, where = row["phase"] == "serve", _where(row["site"])
        entry, problem = self.book.kernel(row)
        beside = problem and self.book.beside(row)
        on_gpu = not beside or not _on_host(beside, row)
        plan_op = entry and entry.get("plan_op")
        fine = self.pdl(self.book.pdl(row, entry, log), where, row["name"], plan_op) if entry or beside and on_gpu or row["attrs"]["pdl"] else True
        if serving and on_gpu and not row["torch_ops_logged"]:
            self.report("error", "unwatched_thread", where, f"{row['name']} was launched from a thread whose torch operations are not logged")
        if beside:
            self.stats["beside" if serving else "load_phase"] += 1
            self.stats["draft"] += serving and "draft" in (beside["kind"], row["model"])
            self.covered += serving and fine
            return
        if problem:
            self.report("error" if serving else "warn", problem[0], where, f"{row['name']} from {row['file']}: {problem[1]}")
        self.stats["kernels" if serving else "load_phase"] += 1
        if entry is None:
            self.target_launches += serving         # an error already; not a second one that nothing was seen
            return
        self.launched.add(id(entry))
        draft = "draft" in (entry.get("role"), entry.get("disposition"), row["model"])
        if serving:
            self.stats["draft"] += draft
            self.target_launches += bool(plan_op) and not draft and "launch_sites" in entry         # a C setter is a site, not a kernel
            self.operators |= set() if draft else {plan_op}
        for name, value in row["attrs"].items():
            if name == "pdl" or value is None:
                continue
            if name in entry["attrs"]:
                right = entry["attrs"][name]
                if value not in (right if isinstance(right, list) else [right]):
                    self.report("error", "attribute_differs", where, f"{row['name']}: {name} is {value}, the registry says {right}", plan_op)
                    fine = False
            elif name == "is_debug":
                if value:
                    self.report("warn", "debug_kernel", where, f"{row['name']} was compiled in debug mode", plan_op)
            else:
                self.unstated.setdefault(name, set()).add(row["name"])
        if (entry.get("evidence") or {}).get("status") == "registry":
            self.registry_only.add(row["name"])
        self.covered += serving and fine

    def torch_op(self, row):
        what = f"{row['op']} {'/'.join(row['inputs'])}"
        where = _where(row["site"])
        fine = True
        if row["kind"] == "custom":         # an operator of a compiled package, such as sgl_kernel
            name = _last(row["op"].rpartition(".")[0])
            if row["pdl"] or row["pdl"] is None and name in self.book.default_on:
                fine = self.pdl(row["pdl"], where, row["op"])
        if row["phase"] != "serve":
            self.stats["load_phase"] += 1
            return
        entry, problem = self.book.torch_site(row)
        beside = problem and self.book.beside(row)
        if beside and fine:
            if beside.get("shared") and row["model"] is None:
                self.report("warn", "shared_helper", where, f"{what}: taken for the draft model's, because one runs; other code may call {beside['func']} too, "
                            "and the log does not say who did. The source check lists its callers")
            self.stats["rounding_casts" if row["kind"] == "cast" else "torch_sites"] += 1
            self.stats["draft"] += "draft" in (beside["kind"], row["model"])
            self.covered += 1
            return
        if row["kind"] == "cast":
            # One IEEE rounding, or a truncation: the same on every device. But a rounding that the plan does not have changes the answer.
            self.stats["rounding_casts"] += 1
            if problem and problem[0] == "unknown_torch_site" and self.book.rounds_inside(row):
                self.covered += 1
                return
            if problem and problem[0] in ("unknown_torch_site", "ambiguous_site", "wrong_arch"):
                self.report("warn", "unregistered_rounding", where, f"rounds {'/'.join(row['inputs'])} to {'/'.join(row['outputs'])}; "
                            "no registry entry says that the plan rounds here")
            elif problem:
                self.report("error", problem[0], where, f"{what}: {problem[1]}")
            return
        self.stats["torch_sites"] += 1
        if problem:
            self.report("error", problem[0], where, f"{what}: {problem[1]}")
            return
        draft = "draft" in (entry["disposition"], row["model"])
        self.stats["draft"] += draft
        self.operators |= set() if draft else {entry.get("plan_op")}
        self.covered += fine
        if row["kind"] == "custom":         # the kernels behind an operator of sgl_kernel: registered with the name Python calls
            for k in self.book.data["kernels"]:
                if any(_last(c) == name for c in k.get("called_as", ())) and any(_in_package(s["file"]) == row["site"]["file"] for s in k["launch_sites"]):
                    self.launched.add(id(k))

    def collective(self, row):
        if row["phase"] != "serve":
            self.stats["load_phase"] += 1
            return
        self.stats["collectives"] += 1
        if not _floating(row["dtypes"]) or not _REDUCING.search(row["op"]):       # nothing is added
            self.covered += 1
            return
        entry, problem = self.book.torch_site(row)
        allowed = entry and (entry.get("plan_op") == "all_reduce_tree" or entry["disposition"] == "draft")
        if not allowed:
            why = problem[1] if problem else f"registered as {entry.get('plan_op') or entry['disposition']}, not all_reduce_tree"
            self.report("error", "float_collective", _where(row["site"]), f"{row['op']} {row['reduce_op'] or ''} on {'/'.join(row['dtypes'])}: {why}")
        elif row["model"] != "draft":
            self.operators.add(entry.get("plan_op"))
        self.covered += bool(allowed)

    def engine_files(self, log):
        """the registry describes one version of the engine; a log of another version proves nothing about it"""
        if self.book.engine is None:
            self.report("warn", "engine_not_compared", "log", "Pass --engine DIR to compare source fingerprints")
            return
        for name, hashes in log["files"].items():
            if hashes != [_sha256(os.path.join(self.book.engine.root, name))]:
                self.report("error", "other_engine_version", name, "the file that ran is not the file in the --engine tree")

    def whole_run(self, gpus):
        self.stats["registry_only_kernels"] = sorted(self.registry_only)
        if not self.target_launches:
            self.report("error", "nothing_recorded", "log", "Capture a target-model generation after loading")
        for name in self.idle if gpus != self.stats["gpu_processes"] else ():
            self.report("warn", "log_without_kernels", name, "this process launched no kernel of the target model after loading; correct only for a process without a GPU")
        if gpus is None:
            self.report("warn", "gpus_not_stated", "log", "Pass --gpus N to verify the process count")
        elif gpus != self.stats["gpu_processes"]:
            self.report("error", "other_gpu_count", "log", f"{self.stats['gpu_processes']} logs hold kernel launches, --gpus says {gpus}")
        for name, kernels in sorted(self.unstated.items()):
            self.report("warn", "attribute_not_registered", name, f"expected value missing for {len(kernels)} kernels: "
                        + ", ".join(sorted(kernels)[:6]) + (" ..." if len(kernels) > 6 else ""))
        registered = [k for k in self.book.data["kernels"] if self.book.tier in k["tier"] and (self.book.arch is None or _runs_on(k, self.book.arch))]
        self.stats["registered_but_not_launched"] = sum(id(k) not in self.launched for k in registered)
        for op in sorted({k["plan_op"] for k in registered if k.get("plan_op") and k.get("role") != "draft"} - self.operators):
            self.report("warn", "never_launched", op, "no kernel of this plan operator was launched for the target model; correct only if the model does not have it", op)


def check(paths, registry, tier, arch=None, engine=None, gpus=None):
    """compare the launch logs of one run with the registry. gpus: how many processes of the run had a GPU"""
    judge = _Judge(registry, tier, arch, engine)
    for path in paths:
        complete, partial = _find(path)
        for name in partial:
            judge.report("error", "unfinished_log", os.path.basename(name), "the process stopped before its last launches were written")
        if not complete:
            judge.report("error", "no_log", os.path.basename(path), "no finished log found")
        for name in complete:
            judge.file(name)
    judge.whole_run(gpus)
    found = list(judge.findings.values())
    return dict(check="runtime", ok=not any(f["severity"] == "error" for f in found), covered=judge.covered, findings=found, stats=judge.stats)


def _where(site):
    return f"{site['file']}:{site['line']} {site['func']} `{site['call']}`"


def main(argv=None):
    p = argparse.ArgumentParser(prog="samepath-check runtime", description="Check the launch logs of one run against the registry.")
    p.add_argument("logs", nargs="+", help="log files, patterns, or the value SAMEPATH_RECORD had")
    p.add_argument("--tier", required=True, choices=["xv", "family"])
    p.add_argument("--gpus", type=int, metavar="N", help="number of GPU processes of the run; as many logs must hold kernel launches")
    p.add_argument("--arch", help="GPU of the run (sm90, sm100, gfx942, ...); needed only if the log does not say it")
    p.add_argument("--registry", default=REGISTRY)
    p.add_argument("--engine", help="engine source tree of the registered version")
    a = p.parse_args(argv)
    with open(a.registry) as f:
        registry = json.load(f)
    report = check(a.logs, registry, a.tier, a.arch, a.engine, a.gpus)
    print(json.dumps(report, indent=1))
    return 0 if report["ok"] else 1


recorder = None
if __name__ == "__main__":
    sys.exit(main())
elif os.environ.get("SAMEPATH_RECORD"):
    recorder = Recorder(os.environ["SAMEPATH_RECORD"], float(os.environ.get("SAMEPATH_RECORD_INTERVAL", "2")))
    recorder.install()
