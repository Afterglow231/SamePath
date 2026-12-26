"""The scanner of the source check: finds every kernel launch and every torch operation that can round in the engine source.

It reads Python files with the standard-library ast module and never imports the engine. It finds
  * kernels:   @triton.jit functions, `__global__ void` functions in CUDA / HIP text (also behind a macro, or launched from a text whose
               kernel stands in a header), CuTe kernels, compile-at-load modules
  * launches:  f[grid](...), a kernel passed on by name, a call of an exported C function, a call into a vendor kernel package or any
               other package that is neither the standard library nor known to be harmless
  * torch ops: every torch / F function that can round or that chooses among equal values (argmax, topk, sort), matmul operators,
               tensor arithmetic, casts to fewer bits, writes of torch settings, torch.compile, all-reduce calls
  * the same operations reached another way: a method that is stored, passed on or fetched with getattr, operator.x, torch.Tensor.x
A name that is in none of the lists below is reported, so a torch function the lists do not know is a site too.
A site is identified by (file, function, call, n-th such call in the function). The fingerprint is a hash of the whole
enclosing top-level function, so any edit of that function asks for a new review of its sites. source.py compares the
sites with the registry; source_tree.py hashes the code that has no site.

What the scan cannot do: it does not run the engine, so it does not know types. Arithmetic is reported when an operand is
known to be a tensor or cannot be told (see `_Types`). A call through a value the scan cannot resolve is reported too.
Two things are left to the hashes: a call of an engine function (its sites are found where it is defined), and the cast that copy_ or
x[i] = y does without saying so.
"""
import ast
import builtins
import collections.abc
import hashlib
import importlib.util
import os
import re
import sys
import warnings

# ---------------------------------------------------------------------------------------------------------------------
# Names. A torch name in none of these lists is reported, so a new torch function is never missed silently.
# ---------------------------------------------------------------------------------------------------------------------

# No rounding whatever the input: allocation, layout, copies, indexing, comparison, selection, bit operations, queries.
_EXACT = """
empty empty_like empty_strided zeros zeros_like ones ones_like full full_like tensor as_tensor asarray from_numpy frombuffer
scalar_tensor new_empty new_zeros new_ones new_full new_tensor arange eye clone detach cat concat concatenate stack hstack
vstack dstack column_stack row_stack chunk split split_with_sizes tensor_split hsplit vsplit unbind reshape view view_as
flatten unflatten unfold ravel squeeze unsqueeze transpose permute movedim moveaxis swapaxes swapdims t expand expand_as
broadcast_to broadcast_tensors broadcast_shapes contiguous repeat repeat_interleave tile flip fliplr flipud roll narrow
select index_select gather take take_along_dim masked_select masked_fill masked_fill_ masked_scatter masked_scatter_ scatter
scatter_ index_copy index_copy_ index_fill index_fill_ index_put index_put_ copy_ fill_ zero_ where nonzero argwhere eq ne
lt le gt ge equal greater less greater_equal less_equal not_equal isin isnan isinf isfinite isclose allclose any all
logical_and logical_or logical_not logical_xor bitwise_and bitwise_or bitwise_xor bitwise_not bitwise_left_shift
bitwise_right_shift max min maximum minimum amax amin aminmax fmax fmin unique
unique_consecutive searchsorted bucketize count_nonzero bincount tril triu tril_indices triu_indices diag meshgrid clamp
clamp_ clamp_min clamp_min_ clamp_max clamp_max_ clip abs neg sign signbit numel is_tensor is_floating_point cartesian_prod
combinations unravel_index view_as_real view_as_complex resolve_conj cummax cummin set_ resize_ pin_memory block_diag
""".split()

# Tensor methods that do not round either: the in-place forms of the above, views, casts to integers, storage and autograd queries.
_EXACT_METHODS = """
H T mH mT abs_ absolute absolute_ adjoint as_strided as_strided_ as_strided_scatter as_subclass backward bitwise_and_
bitwise_left_shift_ bitwise_not_ bitwise_or_ bitwise_right_shift_ bitwise_xor_ bool byte ccol_indices char clip_ coalesce
col_indices conj conj_physical conj_physical_ const_data_ptr copysign copysign_ cpu crow_indices cuda data data_ptr dense_dim
detach_ device diag_embed diagflat diagonal diagonal_scatter dim dim_order dsplit dtype element_size eq_ fill_diagonal_ gcd gcd_
ge_ get_device grad grad_dtype grad_fn greater_ greater_equal_ gt_ hash_tensor heaviside heaviside_ imag index indices int
int_repr ipu is_coalesced is_complex is_conj is_contiguous is_cpu is_cuda is_distributed is_inference is_ipu is_leaf is_maia
is_meta is_mkldnn is_mps is_mtia is_neg is_nested is_nonzero is_pinned is_quantized is_same_size is_set_to is_shared is_signed
is_sparse is_sparse_csr is_vulkan is_xla is_xpu isneginf isposinf isreal item itemsize layout lcm lcm_ le_ less_ less_equal_
logical_and_ logical_not_ logical_or_ logical_xor_ long lt_ module_load mtia name narrow_copy nbytes ndim ndimension ne_ neg_
negative negative_ nelement new new_empty_strided nonzero_static not_equal_ numpy output_nr positive q_per_channel_axis
q_per_channel_scales q_per_channel_zero_points q_scale q_zero_point qscheme real record_stream register_hook
register_post_accumulate_grad_hook reinforce requires_grad requires_grad_ reshape_as resize resize_as resize_as_
resize_as_sparse_ resolve_neg retain_grad retains_grad rot90 row_indices select_scatter sgn sgn_ shape share_memory_ short sign_
size slice_inverse slice_scatter sparse_dim sparse_mask sparse_resize_ sparse_resize_and_clear_ squeeze_ storage storage_offset
storage_type stride swapaxes_ swapdims_ t_ to_dense to_mkldnn to_padded_tensor to_sparse to_sparse_bsc to_sparse_bsr to_sparse_coo
put put_ to_sparse_csc to_sparse_csr tolist transpose_ tril_ triu_ unsafe_chunk unsafe_split unsafe_split_with_sizes unsqueeze_
untyped_storage values volatile xpu
""".split()

# Casts between float types, decided by `_Scan._cast`; put_ rounds only with accumulate=True (`_Scan._accumulates`).
_CAST_METHODS = "to type type_as half bfloat16 float double cfloat cdouble chalf".split()
_ACCUMULATE = {"scatter": 3, "scatter_": 3, "index_put": 2, "index_put_": 2, "put": 2, "put_": 2}     # arguments without reduce / accumulate
_NARROW = {"float16", "half", "bfloat16", "float8_e4m3fn", "float8_e5m2", "float8_e4m3fnuz", "float8_e5m2fnuz", "chalf", "complex32", "HalfTensor",
           "BFloat16Tensor"}

# No rounding, but they return a position: which one, among equal values, is a choice of the implementation. bf16 logits are often equal.
_CHOICE = "argmax argmin sort argsort msort topk kthvalue mode nanmedian".split()

# torch names that are not tensor operations at all: types, dtypes, modes, devices, profiling, seeds.
_NOT_OPS = """
Tensor dtype device Size Generator nn cuda distributed Event Stream inference_mode no_grad enable_grad set_grad_enabled
is_grad_enabled is_inference_mode_enabled float float16 float32 float64 bfloat16 half double float8_e4m3fn float8_e5m2 int
int8 int16 int32 int64 uint8 uint16 uint32 uint64 long short bool uint4 int4 complex64 finfo iinfo get_default_dtype
version fx library hub mps xpu npu utils profiler autograd testing multiprocessing manual_seed
initial_seed get_rng_state set_rng_state Storage UntypedStorage typename memory_format contiguous_format channels_last
preserve_format strided load save get_num_threads promote_types can_cast result_type is_storage
FloatTensor LongTensor IntTensor BoolTensor HalfTensor BFloat16Tensor ByteTensor SymInt accelerator serialization
_dynamo compiler are_deterministic_algorithms_enabled strided_layout layout classes __version__
from_dlpack to_dlpack OutOfMemoryError _utils cpu __config__ musa hip
""".split()

# Tensor methods that can round. Checked only as method names, because the receiver's type is unknown. Every public method of
# torch.Tensor is in one of these lists (tests/test_source_scan.py compares them with the installed torch).
_METHODS = """
sum mean prod std var norm dist cumsum cumprod logcumsumexp matmul mm bmm mv dot vdot inner outer addmm addmm_ addbmm baddbmm
baddbmm_ addmv addr addcmul addcmul_ addcdiv addcdiv_ add add_ sub sub_ subtract mul mul_ multiply multiply_ div div_ divide
divide_ true_divide floor_divide remainder fmod pow pow_ square square_ sqrt sqrt_ rsqrt rsqrt_ reciprocal reciprocal_ exp
exp_ exp2 expm1 log log_ log2 log10 log1p logsumexp softmax log_softmax sigmoid sigmoid_ tanh tanh_ sin cos tan sinh cosh
asin acos atan atan2 erf erfc erfinv lerp lerp_ renorm renorm_ nansum nanmean quantile median scatter_add scatter_add_
scatter_reduce scatter_reduce_ index_add index_add_ index_reduce index_reduce_ cross trace det inverse cholesky solve
float_power relu relu_ prelu round round_ floor floor_ ceil ceil_ trunc frac multinomial normal_ uniform_ exponential_
bernoulli bernoulli_ nan_to_num nan_to_num_ conv1d conv2d einsum masked_fill_add xlogy logaddexp hypot
acos_ acosh acosh_ addbmm_ addmv_ addr_ angle apply_ arccos arccos_ arccosh arccosh_ arcsin arcsin_ arcsinh arcsinh_ arctan arctan2
arctan2_ arctan_ arctanh arctanh_ asin_ asinh asinh_ atan2_ atan_ atanh atanh_ cauchy_ cholesky_inverse cholesky_solve corrcoef cos_
cosh_ cov cumprod_ cumsum_ deg2rad deg2rad_ dequantize diff digamma digamma_ eig erf_ erfc_ erfinv_ exp2_ expm1_ fix fix_
float_power_ floor_divide_ fmod_ frac_ frexp geometric_ geqrf ger hardshrink histc histogram hypot_ i0 i0_ igamma igamma_ igammac
igammac_ istft kron ldexp ldexp_ lgamma lgamma_ log10_ log1p_ log2_ log_normal_ logaddexp2 logdet logit logit_ lstsq lu lu_solve map2_
map_ matrix_exp matrix_power mvlgamma mvlgamma_ nanquantile nextafter nextafter_ orgqr ormqr pinverse polygamma polygamma_ qr rad2deg
rad2deg_ random_ remainder_ sin_ sinc sinc_ sinh_ slogdet smm sspaddmm stft subtract_ sum_to_size svd symeig tan_ triangular_solve
true_divide_ trunc_ xlogy_
""".split() + _CHOICE

# numpy functions that move numbers or make constants; any other numpy call is reported.
_NUMPY_EXACT = """
save load array asarray ascontiguousarray frombuffer fromiter empty zeros ones full arange repeat tile concatenate stack hstack vstack
split array_split reshape broadcast_to expand_dims squeeze transpose where nonzero argwhere unique isin in1d searchsorted all any
array_equal issubdtype dtype ndarray integer floating bool_ int8 int16 int32 int64 uint8 uint16 uint32 uint64 float16 float32 float64
iinfo finfo pad flip roll copy copyto ndindex ndenumerate zeros_like ones_like empty_like full_like generic number
""".split()
# Third-party packages without arithmetic on tensors. A name of any other package outside the standard library is reported.
_PLAIN_PACKAGES = set("""
triton cuda msgspec ray safetensors modelscope huggingface_hub mooncake tqdm psutil pydantic packaging orjson zmq filelock requests yaml
typing_extensions prometheus_client
""".split())
# torch submodules that _NOT_OPS would skip and that hold operations or switches all the same.
_TORCH_JIT = {"script", "trace", "trace_module", "freeze", "fuser", "optimize_for_inference", "optimized_execution", "enable_onednn_fusion"}
_TORCH_QUERY = {"is_available", "is_built", "version", "torch_version"}               # torch.backends.<x>.is_available()

# Packages whose functions launch GPU kernels that are not in the engine tree.
_VENDOR = ("sgl_kernel", "flashinfer", "aiter", "deep_gemm", "cutlass", "torch_npu", "torch_musa", "triton_kernels")
_ENGINE_KERNELS = "sglang.kernels"
_COMM = re.compile(r"(all_?reduce|reduce_scatter)", re.I)

# ---------------------------------------------------------------------------------------------------------------------
# Fingerprints
# ---------------------------------------------------------------------------------------------------------------------

def normalised(node):
    """A text form of a syntax tree: no positions, comments or docstrings, the same for every Python version (ast.dump is not)."""
    if isinstance(node, ast.AST):
        fields = []
        for name, value in ast.iter_fields(node):
            if name in ("ctx", "type_comment", "kind") or value is None or value == []:
                continue
            if name == "body" and isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and _is_doc(value[0]):
                value = value[1:]
            fields.append(name + "=" + normalised(value))
        return type(node).__name__ + "(" + ",".join(fields) + ")"
    if isinstance(node, list):
        return "[" + ",".join(normalised(x) for x in node) + "]"
    return ascii(node)                                 # not repr: it prints a new character as it is only if this Python knows it


def _is_doc(stmt):
    return isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str)


def _hash(text):
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def fingerprint(node):
    return _hash(normalised(node))


def expression(text):
    """The tree of an expression that the registry stores as text, or of an argument: name=value, **value. Compare trees, not texts:
    ast.unparse writes the same tree in another way in another Python version."""
    call = ast.parse(f"f({text})", mode="eval").body
    return call.keywords[0] if call.keywords else call.args[0]


# ---------------------------------------------------------------------------------------------------------------------
# A rough type inference, only to tell shape arithmetic from tensor arithmetic
# ---------------------------------------------------------------------------------------------------------------------

_NUM_CALLS = {"len", "int", "float", "round", "ord", "hash", "id", "ceil_div", "divide", "cdiv", "next_power_of_2"}
_NUM_METHODS = {"size", "dim", "numel", "item", "stride", "element_size", "ndimension", "nelement", "data_ptr", "storage_offset",
                "count", "index", "bit_length", "time", "perf_counter", "monotonic", "tell", "stat"}
_NUM_ATTRS = {"shape", "ndim", "nbytes", "itemsize", "world_size", "rank"}
_TENSOR_WORDS = {"Tensor", "FloatTensor", "Parameter"}


def _join(a, b):
    if a == b or b is None:
        return a
    if a is None:
        return b
    return "tensor" if "tensor" in (a, b) else "?"


class _Types:
    """num / other / tensor / ? for expressions. One flow-insensitive table per top-level function plus self.* and module names."""

    def __init__(self, resolve, outer=None):
        self.resolve, self.names, self.outer = resolve, {}, outer

    def bind(self, name, kind):
        self.names[name] = _join(kind, self.names.get(name))

    def annotation(self, node):
        if node is None:
            return None
        words = set(re.findall(r"\w+", ast.unparse(node)))
        if words & _TENSOR_WORDS:
            return "tensor"
        if words & {"int", "float", "bool"} and not words & {"List", "list", "Dict", "dict", "Tuple", "tuple", "Any"}:
            return "num"
        if words & {"str", "dict", "Dict", "Callable", "bytes"}:
            return "other"
        return "?"

    def of(self, n):
        if isinstance(n, ast.Constant):
            return "num" if isinstance(n.value, (int, float)) else "other"
        if isinstance(n, ast.Compare):                 # x > 0 is a mask if x is a tensor; `is` and `in` give a bool
            if any(isinstance(op, (ast.Is, ast.IsNot, ast.In, ast.NotIn)) for op in n.ops):
                return "num"
            kinds = {self.of(x) for x in [n.left, *n.comparators]}
            return "tensor" if "tensor" in kinds else "?" if kinds == {"?"} else "num"
        if isinstance(n, (ast.JoinedStr, ast.Dict, ast.Set, ast.Lambda)):
            return "other"
        if isinstance(n, (ast.List, ast.Tuple, ast.ListComp, ast.GeneratorExp, ast.DictComp, ast.SetComp)):
            return "other"
        if isinstance(n, ast.Name):
            return self.names.get(n.id) or (self.outer.of(n) if self.outer else "?")
        if isinstance(n, ast.Attribute):
            if n.attr in _NUM_ATTRS:
                return "num"
            dotted = self.resolve(n)
            if dotted and dotted.split(".")[0] in ("math", "np", "numpy", "sys", "os"):
                return "num"
            if isinstance(n.value, ast.Name) and n.value.id == "self":
                return self.names.get("self." + n.attr) or (self.outer.of(n) if self.outer else "?")
            return "tensor" if n.attr in ("data", "T", "mT") else "?"
        if isinstance(n, ast.Subscript):
            base = self.of(n.value)
            return base if base in ("num", "tensor") else "?"
        if isinstance(n, ast.UnaryOp):
            return self.of(n.operand)
        if isinstance(n, ast.BinOp):
            a, b = self.of(n.left), self.of(n.right)
            if "other" in (a, b):
                return "other"
            if isinstance(n.op, (ast.FloorDiv, ast.Mod)) and "tensor" not in (a, b):
                return "num"                           # // and % on unknown operands: sizes and indices, not tensors
            return _join(a, b)
        if isinstance(n, ast.BoolOp):
            kinds = {self.of(v) for v in n.values}
            return kinds.pop() if len(kinds) == 1 else "tensor" if "tensor" in kinds else "?"
        if isinstance(n, ast.IfExp):
            return _join(self.of(n.body), self.of(n.orelse))
        if isinstance(n, ast.NamedExpr):
            return self.of(n.value)
        if isinstance(n, ast.Call):
            return self.call(n)
        return "?"

    def call(self, n):
        dotted = self.resolve(n.func) or ""
        head, last = dotted.split(".")[0], dotted.split(".")[-1]
        if head in ("torch", "F") and last not in _NOT_OPS:
            return "tensor"
        if head == "math" or last in _NUM_CALLS:
            return "num"
        if last in ("max", "min", "sum", "abs") and "." not in dotted:
            kinds = {self.of(a) for a in n.args if not isinstance(a, ast.Starred)}
            return "num" if kinds == {"num"} else "?"
        if last in ("str", "repr", "range", "list", "tuple", "dict", "set", "sorted", "zip", "enumerate", "isinstance"):
            return "other"
        if head == "time":
            return "num"
        if isinstance(n.func, ast.Attribute):
            if n.func.attr in _NUM_METHODS:
                return "num"
            if n.func.attr in ("get", "getenv") and "environ" in ast.unparse(n.func):
                return "other"
            return "tensor" if self.of(n.func.value) == "tensor" else "?"
        return "?"


# ---------------------------------------------------------------------------------------------------------------------
# One file
# ---------------------------------------------------------------------------------------------------------------------

def parse(text):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)                 # "\(" in a plain string is the engine's business
        return ast.parse(text)


class Module:
    """Imports, top-level units (functions, methods, loose statements) and kernel definitions of one Python file."""

    def __init__(self, rel, text):
        self.rel, self.text, self.tree = rel, text, parse(text)
        self.units, self.unit_path, self.classes = [], {}, set()
        self._units(self.tree.body, "", [])
        self._imports()
        self._module_values, self._local_values, self._changed = None, {}, None
        self.globals_written = {name for n in ast.walk(self.tree) if isinstance(n, ast.Global) for name in n.names}
        self.kernels, self.lang = {}, {}
        for q, n in self.units:                        # a kernel defined inside another function (a factory) counts too
            for sub in ast.walk(n):
                lang = self.kernel_language(sub)
                if lang:
                    name = q if sub is n else q + "." + sub.name
                    self.kernels[name], self.lang[name] = sub, lang

    def _imports(self):
        """name -> imported name, for the file and for each function. A function may import another module under a name that a
        second function uses too, so the names in its body are resolved one by one. `unsure`: name -> all that it may stand for,
        when several import statements bind it (one for each back end, say)."""
        self.unsure, self.local_imports, self._resolved, self._several = {}, {}, {}, {}
        inner = {id(x) for q, n in self.units if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) for x in ast.walk(n)}
        self.imports = self._import_table((n for n in ast.walk(self.tree) if id(n) not in inner), self.unsure)
        for _, unit in self.units:
            if isinstance(unit, (ast.FunctionDef, ast.AsyncFunctionDef)):
                unsure = {}
                table = self._import_table(ast.walk(unit), unsure)
                table.update({n: None for n in unsure})            # imported twice from different places: not known which
                if table:
                    self.local_imports[id(unit)] = table
                    names = [x for x in ast.walk(unit) if isinstance(x, ast.Name) and x.id in table]
                    self._resolved.update({id(x): table[x.id] or "?." + x.id for x in names})
                    self._several.update({id(x): unsure[x.id] for x in names if x.id in unsure})

    @staticmethod
    def _import_table(nodes, unsure):
        table = {}
        for node in nodes:
            pairs = []
            if isinstance(node, ast.Import):
                pairs = [(a.asname or a.name.split(".")[0], a.name if a.asname else a.name.split(".")[0]) for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                base = "." * node.level + (node.module or "")
                pairs = [(a.asname or a.name, base + "." + a.name) for a in node.names]
            for name, full in pairs:
                if table.get(name, full) != full:
                    unsure[name] = sorted({full, table[name], *unsure.get(name, ())})
                table[name] = full
        return table

    def imported(self, func, name):
        """what an import statement binds the name to inside a function (or in the file, func = None); None if nothing or not known"""
        table = self.local_imports.get(id(func), {})
        return table[name] if name in table else self.imports.get(name)

    def _units(self, body, prefix, path):
        """split into functions, methods and loose statements; `path` is the list of (condition, wanted value) around them"""
        def unit(name, node, where):
            self.units.append((prefix + name, node))
            self.unit_path[id(node)] = where

        for node in body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                unit(node.name, node, path)
            elif isinstance(node, ast.ClassDef):
                self.classes.add(prefix + node.name)
                self._units(node.body, prefix + node.name + ".", path)
            elif isinstance(node, ast.If):
                unit("<module>", ast.copy_location(ast.Expr(node.test), node), path)
                self._units(node.body, prefix, path + [(node.test, True)])
                self._units(node.orelse, prefix, path + [(node.test, False)])
            elif isinstance(node, ast.Try):
                for block, why in [(node.body, []), (node.orelse, []), (node.finalbody, [])] + [(h.body, [(h, True)]) for h in node.handlers]:
                    self._units(block, prefix, path + why)             # whether a handler runs is never known
            elif _star(node) or not isinstance(node, (ast.Import, ast.ImportFrom, ast.Pass)) and not _is_doc(node):
                unit("<module>", node, path)

    def changed_in_place(self):
        """names of dicts, lists and other objects that some statement of the file may fill or change after their definition"""
        if self._changed is None:
            self._changed = set()
            for n in ast.walk(self.tree):
                if isinstance(n, ast.Subscript) and not isinstance(n.ctx, ast.Load):
                    self._changed.add(_name(n.value))
                elif isinstance(n, ast.AugAssign):
                    self._changed.add(_name(n.target))
                elif isinstance(n, ast.Call):
                    if isinstance(n.func, ast.Attribute) and n.func.attr in _MUTATORS:
                        self._changed.add(_name(n.func.value))
                    self._changed |= {_name(a) for a in n.args if self.dotted(n.func) not in ("len", "bool", "dict", "print", "str")}
        return self._changed

    def module_values(self):
        """name -> [(path, value expression or None)] for the names bound at module level"""
        if self._module_values is None:
            self._module_values = {}
            for q, n in self.units:
                if q == "<module>":
                    for name, value in _bindings(n):
                        self._module_values.setdefault(name, []).append((self.unit_path[id(n)], value))
        return self._module_values

    def local_values(self, func):
        """name -> [value expression or None, ...] for the arguments and local names of one top-level function"""
        if id(func) not in self._local_values:
            table = {}
            for name, value in _bindings(func):
                table.setdefault(name, []).append(value)
            for n in ast.walk(func):
                if isinstance(n, ast.arg):
                    table.setdefault(n.arg, []).append(None)
                elif isinstance(n, ast.Global):
                    for name in n.names:
                        table.pop(name, None)
            self._local_values[id(func)] = table
        return self._local_values[id(func)]

    @staticmethod
    def expressions(unit):
        return (n for n in ast.walk(unit) if isinstance(n, ast.expr))

    def dotted(self, node):
        """a.b.c as the full imported name, e.g. F.softmax -> torch.nn.functional.softmax; None if it is not a name chain"""
        parts = []
        while isinstance(node, ast.Attribute):
            parts.append(node.attr)
            node = node.value
        if isinstance(node, ast.Call) and parts and isinstance(node.func, ast.Name) and node.func.id == "__import__" \
                and len(node.args) == 1 and isinstance(node.args[0], ast.Constant):
            return ".".join([node.args[0].value] + parts[::-1])      # __import__("os").environ.get
        if not isinstance(node, ast.Name):
            return None
        root = self._resolved.get(id(node)) or self.imports.get(node.id, node.id)
        return ".".join([root] + parts[::-1])

    def meanings(self, node):
        """like dotted(), but all names if several import statements bind the first part"""
        root = node
        while isinstance(root, ast.Attribute):
            root = root.value
        name = self.dotted(node)
        if name and isinstance(root, ast.Name):
            several = self._several.get(id(root)) or (self.unsure.get(root.id) if id(root) not in self._resolved else None)
            if several:
                own = self._resolved.get(id(root)) or self.imports.get(root.id, root.id)
                return [x + name[len(own):] for x in several]
        return [name] if name else []

    def kernel_language(self, fn):
        """triton | cute if the node is a function that compiles to GPU code, else None"""
        if not isinstance(fn, ast.FunctionDef):
            return None
        for d in fn.decorator_list:
            name = self.dotted(d.func if isinstance(d, ast.Call) else d) or ""
            if name.endswith("triton.jit") or name == "triton.runtime.jit.jit":
                return "triton"
            if name.endswith(("cute.kernel", "cute.jit")):
                return "cute"
        return None


_MUTATORS = ("append", "extend", "insert", "add", "update", "setdefault", "pop", "popitem", "remove", "discard", "clear", "__setitem__")


def _star(node):
    return isinstance(node, ast.ImportFrom) and any(a.name == "*" for a in node.names)


def _name(node):
    return node.id if isinstance(node, ast.Name) else None


def _bindings(root):
    """(name, value) of every binding below a node; value is None when it is not a plain assignment"""
    for n in ast.walk(root):
        if isinstance(n, ast.Assign):
            for t in n.targets:
                for x in ast.walk(t):
                    if isinstance(x, ast.Name) and isinstance(x.ctx, ast.Store):
                        yield x.id, n.value if x is t else None
        elif isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name):
            yield n.target.id, n.value
        elif isinstance(n, ast.NamedExpr):
            yield n.target.id, n.value
        elif isinstance(n, (ast.AugAssign, ast.For, ast.comprehension)):
            for x in ast.walk(n.target):
                if isinstance(x, ast.Name):
                    yield x.id, None
        elif isinstance(n, ast.withitem) and n.optional_vars is not None:
            for x in ast.walk(n.optional_vars):
                if isinstance(x, ast.Name):
                    yield x.id, None


_DEFINE = re.compile(r"(?m)^[ \t]*#[ \t]*define[ \t]+(\w+)(.*)$")
_LAUNCHED = re.compile(r"\b(\w+)\s*(?:<(?:[^<>;{}]|<[^<>;{}]*>)*>)?\s*<<<|cudaLaunchKernelEx\w*\(\s*&?\w+\s*,\s*(\w+)")


def _no_comments(text):
    return re.sub(r"/\*.*?\*/", " ", re.sub(r"//[^\n]*", " ", text), flags=re.S)


def c_kernels(text):
    """Names of the CUDA / HIP kernels in C text: declared with __global__ or with a macro that holds it, or launched. A source text that
    is put together from pieces shows some names only at the launch."""
    text, names = _no_comments(text).replace("\\\n", " "), set()
    macros, marks = dict(_DEFINE.findall(text)), {"__global__", "KERNEL_ATTR"}
    while more := {m for m, body in macros.items() if m not in marks and marks & set(re.findall(r"\w+", body))}:
        marks |= more
    text = re.sub(r"(?m)^[ \t]*#[ \t]*define.*$", "", text)
    for m in re.finditer(r"\b(" + "|".join(sorted(marks)) + r")\b(\s*\()?", text):
        at = _closing(text, m.end()) if m[2] else m.end()
        if m[2] and re.search(r"\bvoid\s+[\w#]+\s*\(", macros.get(m[1], "")):
            names.add(re.sub(r"\s+", " ", text[m.start():at]))         # DECLARE_KERNEL(name, 256): the macro writes the whole function
            continue
        while word := re.compile(r"\s*(\w+)\s*(\()?").match(text, at):
            at = word.end()
            if not word[2]:
                continue                               # static, inline, void
            if not re.match(r"__launch_bounds__|__attribute__|__declspec", word[1]):
                names.add(word[1])
                break
            at = _closing(text, at)                    # step over the attribute's arguments
    names -= marks
    names |= {n for pair in _LAUNCHED.findall(text) for n in pair if n.endswith("_kernel")}     # else a template parameter
    return sorted(names)


def _closing(text, at):
    """the position after the parenthesis that closes the one before `at`"""
    depth = 1
    while depth and at < len(text):
        depth += {"(": 1, ")": -1}.get(text[at], 0)
        at += 1
    return at


def c_fingerprint(text):
    return _hash(re.sub(r"\s+", " ", _no_comments(text)))


def c_text(module):
    """the string constants of a Python file, where CUDA / HIP source sits"""
    return "\n".join(n.value for n in ast.walk(module.tree) if isinstance(n, ast.Constant) and isinstance(n.value, str))


# ---------------------------------------------------------------------------------------------------------------------
# The engine tree
# ---------------------------------------------------------------------------------------------------------------------

class _Files(collections.abc.Mapping):
    """relative path -> Module, parsed at the first use (the engine has more than 2,700 Python files)"""

    def __init__(self, root):
        self.root, self.parsed, self.unreadable, self._text = root, {}, {}, {}
        self.names = sorted(f for f in os.listdir(root) if f.endswith(".py"))
        for top in ("srt", "kernels"):
            for folder, dirs, files in os.walk(os.path.join(root, top)):
                dirs[:] = sorted(d for d in dirs if d != "__pycache__" and not d.startswith("."))
                self.names += [os.path.relpath(os.path.join(folder, f), root) for f in sorted(files) if f.endswith(".py")]
        self.known = set(self.names)

    def data(self, rel):
        with open(os.path.join(self.root, rel), "rb") as f:
            return f.read()

    def text(self, rel):
        if rel not in self._text:
            try:                                       # as Python reads it: a first line such as `# coding: utf-7` changes what the code says
                self._text[rel] = importlib.util.decode_source(self.data(rel))
            except (SyntaxError, ValueError, LookupError) as e:
                self.unreadable[rel], self._text[rel] = str(e), ""
        return self._text[rel]

    def __getitem__(self, rel):
        if rel not in self.known:
            raise KeyError(rel)
        if rel not in self.parsed:
            try:
                self.parsed[rel] = Module(rel, self.text(rel))
            except (SyntaxError, ValueError) as e:     # reported by check(): a file that cannot be read is not a file without sites
                self.unreadable[rel] = str(e)
                self.parsed[rel] = Module(rel, "")
        return self.parsed[rel]

    def __iter__(self):
        return iter(self.names)

    def __len__(self):
        return len(self.names)

    def with_words(self, words):
        """the files whose text holds one of the words"""
        found = re.compile(r"\b(?:" + "|".join(map(re.escape, sorted(words))) + r")\b").search
        return [self[rel] for rel in self.names if found(self.text(rel))]


class Engine:
    """The Python files under srt/ and kernels/ of one engine tree, with an index of kernels and C exports."""

    def __init__(self, root):
        self.root = find_package(root)
        self.modules = _Files(self.root)
        self.by_name = {_module_name(rel): rel for rel in self.modules}
        self.c_exports = {}            # exported C function name -> files that bind it
        self.wrappers = {m.rel: _wrappers(m) for m in self.modules.with_words(("cuda_wrappers",))}
        for m in self.modules.with_words(("functions", "argtypes", "restype")):
            for name in _exports(m):
                self.c_exports.setdefault(name, set()).add(m.rel)

    def references(self, names):
        """{name: [(module, function, unit, path)]} for every place that mentions one of the names. A mention that is known to
        mean the function f of one file is listed under "file:f", any other mention under the bare name."""
        out = {n: [] for n in names}
        for m in self.modules.with_words(names):
            for name, *place in _References(self, m, names).found:
                out.setdefault(name, []).append(tuple(place))
        return out

    def absolute(self, module, dotted):
        """resolve the leading dots of a relative import"""
        if not dotted or not dotted.startswith("."):
            return dotted
        level = len(dotted) - len(dotted.lstrip("."))
        package = _module_name(module.rel).split(".")
        if not module.rel.endswith("__init__.py"):
            package = package[:-1]
        package = package[:len(package) - (level - 1)]
        return ".".join(package + [x for x in dotted.split(".") if x])

    def find(self, dotted, depth=0):
        """(module, name) that a full dotted name is defined in, following re-exports; None if it is outside the tree"""
        if not dotted or "." not in dotted or depth > 8:
            return None
        head, name = dotted.rsplit(".", 1)
        if head not in self.by_name:
            return None
        m = self.modules[self.by_name[head]]
        if name in m.imports and not any(q == name for q, _ in m.units):
            return self.find(self.absolute(m, m.imports[name]), depth + 1) or None
        return m, name

    def function(self, module, node):
        """(module, name) of the engine function that a name or a.b.c stands for, or None"""
        dotted, root = module.dotted(node), node
        while isinstance(root, ast.Attribute):
            root = root.value
        if isinstance(root, ast.Name) and root.id in module.unsure:
            return None                                # e.g. imported from another package in each branch of an if
        if dotted and "." not in dotted:
            return (module, dotted) if any(q == dotted for q, _ in module.units) else None
        return self.find(self.absolute(module, dotted)) if dotted else None

    def native_files(self, module):
        """the .hip / .cu / .cuh files a module names, and the engine headers they include"""
        jit = os.path.join("kernels", "jit")
        found, todo = [], [(n.value, os.path.dirname(module.rel)) for n in ast.walk(module.tree)
                           if isinstance(n, ast.Constant) and isinstance(n.value, str) and re.fullmatch(r"[\w./-]+\.(hip|cuh?)", n.value)]
        while todo:
            name, folder = todo.pop(0)
            for f in (folder, os.path.join(jit, "csrc"), os.path.join(jit, "include")):
                rel = os.path.normpath(os.path.join(f, name))
                if rel not in found and os.path.isfile(os.path.join(self.root, rel)):
                    found.append(rel)
                    todo += [(i, os.path.dirname(rel)) for i in re.findall(r'#include\s*[<"]([^>"]+)[>"]', self.native_text(rel))]
                    break
        return found

    def native_text(self, rel):
        with open(os.path.join(self.root, rel), encoding="utf-8", errors="replace") as f:
            return f.read()

    def kernel(self, module, node):
        """'file:name' if the expression names a Triton kernel of this tree"""
        dotted = module.dotted(node)
        if dotted is None:
            return None
        if "." not in dotted:
            return f"{module.rel}:{dotted}" if dotted in module.kernels else None
        hit = self.find(self.absolute(module, dotted))
        return f"{hit[0].rel}:{hit[1]}" if hit and hit[1] in hit[0].kernels else None


def find_package(root):
    """accept the repository, its python/ folder or the sglang package itself"""
    for sub in ("", "sglang", "python/sglang"):
        p = os.path.join(root, sub)
        if os.path.isdir(os.path.join(p, "srt")):
            return os.path.normpath(p)
    raise FileNotFoundError(f"no sglang package (a folder with srt/) under {root}")


def _module_name(rel):
    parts = rel[:-3].split(os.sep)
    return ".".join(["sglang"] + (parts[:-1] if parts[-1] == "__init__" else parts))


def _wrappers(module):
    """{name: C++ function} of load_jit(cuda_wrappers=[(name, "Class<..>::function"), ...])"""
    found = {}
    for n in ast.walk(module.tree):
        if isinstance(n, ast.keyword) and n.arg == "cuda_wrappers":
            for t in ast.walk(n.value):
                if isinstance(t, ast.Tuple) and len(t.elts) == 2 and isinstance(t.elts[0], ast.Constant):
                    text = "".join(str(c.value) for c in ast.walk(t.elts[1]) if isinstance(c, ast.Constant))
                    found[t.elts[0].value] = re.findall(r"\w+", text)[-1]
    return found


def _exports(module):
    """C functions a module makes callable: load_inline(functions=[...]) and lib.NAME.argtypes / restype = ..."""
    names = set()
    for node in ast.walk(module.tree):
        if isinstance(node, ast.keyword) and node.arg == "functions":
            names |= {e.value for e in ast.walk(node.value) if isinstance(e, ast.Constant) and isinstance(e.value, str)}
        if isinstance(node, ast.Attribute) and node.attr in ("argtypes", "restype"):
            bound = [node.value]
            if isinstance(node.value, ast.Name):       # f = lib.name; f.argtypes = [...]
                bound = [v for n, v in _bindings(module.tree) if n == node.value.id]
            names |= {b.attr for b in bound if isinstance(b, ast.Attribute)}
    return names - {"read", "write", "open", "close"}      # libc calls, also the names of file methods


# ---------------------------------------------------------------------------------------------------------------------
# Sites
# ---------------------------------------------------------------------------------------------------------------------

_ARITH = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/", ast.Pow: "**", ast.FloorDiv: "//", ast.Mod: "%"}
_OPERATORS = {"add", "sub", "mul", "matmul", "truediv", "floordiv", "mod", "pow"}         # operator.add, x.__add__, x.__iadd__, x.__radd__
_KINDS = ["comm", "torch", "vendor", "build", "arith", "foreign"]                       # a name with several meanings takes the first that fits
_LOADERS = {"load_inline", "load_jit", "CDLL", "PyDLL", "LoadLibrary", "load_library"}


class _Paths(ast.NodeVisitor):
    """Visits code in execution order and keeps self.path: the (condition, wanted value) pairs that lead to the current node."""

    path = []

    def _block(self, body):
        """statements in order; what follows `if x: return` is reached only when x is false"""
        depth = len(self.path)
        for s in body:
            self.visit(s)
            if isinstance(s, ast.If):
                if _leaves(s.body):
                    self.path.append((s.test, False))
                if s.orelse and _leaves(s.orelse):
                    self.path.append((s.test, True))
            elif isinstance(s, ast.Assert):
                self.path.append((s.test, True))
        del self.path[depth:]

    def _under(self, node, wanted, visit):
        self.path.append((node, wanted))
        visit()
        self.path.pop()

    def visit_If(self, node):
        self.visit(node.test)
        self._under(node.test, True, lambda: self._block(node.body))
        self._under(node.test, False, lambda: self._block(node.orelse))

    def visit_IfExp(self, node):
        self.visit(node.test)
        self._under(node.test, True, lambda: self.visit(node.body))
        self._under(node.test, False, lambda: self.visit(node.orelse))

    def visit_BoolOp(self, node):
        depth, wanted = len(self.path), isinstance(node.op, ast.And)
        for v in node.values:
            self.visit(v)
            self.path.append((v, wanted))              # the next operand is evaluated only after this one
        del self.path[depth:]

    def _loop_body(self, node):
        for field in ("iter", "test", "target"):
            if getattr(node, field, None) is not None:
                self.visit(getattr(node, field))
        self._block(node.body)
        self._block(node.orelse)

    visit_For = visit_While = visit_AsyncFor = _loop_body

    def visit_With(self, node):
        for i in node.items:
            self.visit(i)
        self._block(node.body)

    def visit_Try(self, node):
        self._block(node.body)
        for h in node.handlers:
            self._under(h, True, lambda: self._block(h.body))
        self._block(node.orelse)
        self._block(node.finalbody)


class _References(_Paths):
    """every place a module mentions one of the given names (functions, methods or classes of the scanned files)"""

    def __init__(self, engine, module, names):
        self.engine, self.module, self.names, self.found = engine, module, names, []
        for q, n in module.units:
            self.func, self.unit, self.path = q, n, list(module.unit_path[id(n)])
            self.visit(n)

    def note(self, name, node=None):
        if name in self.names:
            hit = self.engine.function(self.module, node) if node is not None else None
            self.found.append((f"{hit[0].rel}:{name}" if hit and hit[1] == name else name, self.module, self.func, self.unit, list(self.path)))

    def visit_FunctionDef(self, node):
        for x in node.decorator_list + node.args.defaults + [d for d in node.args.kw_defaults if d is not None]:
            self.visit(x)
        self._block(node.body)

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_Name(self, node):
        if isinstance(node.ctx, ast.Load):
            for name in {x.split(".")[-1] for x in self.module.meanings(node)}:
                self.note(name, node)

    def visit_Attribute(self, node):
        self.note(node.attr, node)
        self.visit(node.value)

    def visit_Constant(self, node):                    # getattr(self, "name") and registration by name
        if isinstance(node.value, str):
            self.note(node.value)


class _CallsOut(_References):
    """every mention of an engine function that lives in none of the files `inside`"""

    def __init__(self, engine, module, inside):
        self.inside = inside
        super().__init__(engine, module, ())

    def look(self, node):
        names = [self.engine.absolute(self.module, x) for x in self.module.meanings(node) if "." in x]
        hits = [h for h in (self.engine.find(x) for x in names if x.startswith("sglang.")) if h]
        self.found += [(self.func, self.unit, node, list(self.path), m, name) for m, name in hits if m.rel not in self.inside]
        return hits

    def visit_Name(self, node):
        self.look(node)

    def visit_Attribute(self, node):
        if not self.look(node):
            self.visit(node.value)

    def visit_Constant(self, node):
        pass


def calls_out(engine, module, inside):
    """[(function, unit, node, path, target module, target function)] for the functions a file names outside the files `inside`"""
    return _CallsOut(engine, module, inside).found


class _Scan(_Paths):
    def __init__(self, engine, module, func, node, types):
        self.engine, self.module, self.func, self.types = engine, module, func, types
        self.wrappers = engine.wrappers.get(module.rel, ())
        self.foreign = _foreign(module)
        self.sites, self.aliases, self.parent = [], {}, []
        self.path, self.unit = list(module.unit_path[id(node)]), node
        self.inner = {n.name for n in ast.walk(node) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and n is not node}
        self._bind(node)
        self.visit(node)

    # -- names -------------------------------------------------------------------------------------------------------
    def _bind(self, root):
        for n in ast.walk(root):
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                a = n.args
                defaults = [None] * (len(a.posonlyargs + a.args) - len(a.defaults)) + a.defaults + a.kw_defaults
                for arg, default in zip(a.posonlyargs + a.args + a.kwonlyargs, defaults):
                    kind = self.types.annotation(arg.annotation)
                    if kind is None and default is not None and not (isinstance(default, ast.Constant) and default.value is None):
                        kind = self.types.of(default)
                    self.types.bind(arg.arg, kind or "?")
        # two passes, so that a name bound late in a loop is known at its first use
        for _ in range(2):
            for n in ast.walk(root):
                if isinstance(n, ast.Assign):
                    for t in n.targets:
                        self._assign(t, n.value)
                elif isinstance(n, (ast.AnnAssign, ast.NamedExpr)) and n.value is not None:
                    self._assign(n.target, n.value)
                elif isinstance(n, (ast.For, ast.comprehension)):
                    self._loop(n.target, n.iter)

    def _assign(self, target, value):
        if isinstance(target, ast.Name):
            self.types.bind(target.id, self.types.of(value))
            for k in self._kernels_in(value):
                self.aliases.setdefault(target.id, set()).add(k)
        elif isinstance(target, (ast.Tuple, ast.List)):
            shape = isinstance(value, ast.Attribute) and value.attr == "shape"
            pairs = value.elts if isinstance(value, (ast.Tuple, ast.List)) and len(value.elts) == len(target.elts) else None
            for i, t in enumerate(target.elts):
                if pairs:
                    self._assign(t, pairs[i])
                elif isinstance(t, ast.Name):
                    self.types.bind(t.id, "num" if shape else "?")

    def _loop(self, target, it):
        name = self.module.dotted(it.func) if isinstance(it, ast.Call) else None
        if isinstance(target, ast.Name):
            self.types.bind(target.id, "num" if name in ("range", "reversed") else "?")
        elif name == "enumerate" and isinstance(target, ast.Tuple) and isinstance(target.elts[0], ast.Name):
            self.types.bind(target.elts[0].id, "num")

    def _kernels_in(self, value):
        """kernels a value may stand for: k, a if c else b, (a, b)[i], {..}[i], choose(..) with a `return k` in the function"""
        found = set()
        for n in ast.walk(value):
            if isinstance(n, ast.Subscript) and isinstance(n.value, (ast.Name, ast.Attribute)) and self._launch_parent(value, n):
                continue
            if isinstance(n, (ast.Name, ast.Attribute)):
                k = self.engine.kernel(self.module, n)
                if k:
                    found.add(k)
                elif isinstance(n, ast.Name):
                    found |= self.aliases.get(n.id, set())
            elif isinstance(n, ast.Call):
                hit = self.engine.function(self.module, n.func)
                for r in (x for q, u in hit[0].units if q == hit[1] for x in ast.walk(u)) if hit else ():
                    if isinstance(r, ast.Return) and r.value is not None:
                        found |= {self.engine.kernel(hit[0], x) for x in ast.walk(r.value) if isinstance(x, (ast.Name, ast.Attribute))} - {None}
        return found

    @staticmethod
    def _launch_parent(root, sub):
        return any(isinstance(c, ast.Call) and c.func is sub for c in ast.walk(root))

    # -- sites ------------------------------------------------------------------------------------------------------
    def add(self, node, kind, call, **extra):
        self.sites.append(dict(kind=kind, call=call, line=getattr(node, "lineno", 0), col=getattr(node, "col_offset", 0),
                               node=node, path=list(self.path), **extra))

    def visit(self, node):
        if self.module.kernel_language(node):
            return                                     # GPU code: covered by the kernel's own fingerprint
        self.parent.append(node)
        super().visit(node)
        self.parent.pop()

    def visit_arg(self, node):
        pass                                           # annotations

    def visit_AnnAssign(self, node):
        if node.value is not None:
            self.visit(node.value)

    def visit_ImportFrom(self, node):
        """from torch import *: the names it brings in cannot be told from local ones"""
        if _star(node) and (node.level or self._known_package(node.module + ".") or node.module.split(".")[0] == "sglang"):
            self.add(node, "dynamic", f"from {'.' * node.level}{node.module or ''} import *", text=short(node))

    def _function(self, node):
        for d in node.decorator_list:
            self.visit(d)
        for d in node.args.defaults + [x for x in node.args.kw_defaults if x is not None]:
            self.visit(d)
        self._block(node.body)

    visit_FunctionDef = visit_AsyncFunctionDef = _function

    def visit_Call(self, node):
        f = node.func
        handled = False
        if isinstance(f, ast.Subscript):
            handled = self._launch(node, f)
        elif isinstance(f, ast.Call):
            inner = self.module.dotted(f.func)
            if inner in ("getattr", "operator.attrgetter", "functools.partial"):
                self.add(node, "dynamic", f"{inner}()()", text=short(node))
        elif isinstance(f, ast.Attribute):
            handled = self._method(node, f)
        name = self.module.dotted(f) or ""
        if name in ("getattr", "eval", "exec", "__import__", "importlib.import_module", "globals", "locals", "vars"):
            self._dynamic(node, name)
        if name == "operator.methodcaller":
            self.add(node, "dynamic", name + "()", text=short(node))
        if name in ("sum", "pow", "math.prod"):        # these work on tensors too
            self.add(node, "arith", name + "()", text=short(node))
        if name.split(".")[-1] in _LOADERS or name == "torch.utils.cpp_extension.load":
            self.add(node, "build", name.split(".")[-1], text=short(node))
        if name.split(".")[-1] in _ACCUMULATE and self._accumulates(node, name.split(".")[-1], name.startswith("torch.")):
            self.add(node, "torch", "." + name.split(".")[-1], text=short(node))
        if isinstance(f, ast.Name) and "." not in name and self._unknown_callable(f.id) and self._may_hold_tensor(node):
            self.add(node, "call", "call ?" + f.id, text=short(node))
        if handled:                                    # the callee is already a site: look only at what it is called on
            if not isinstance(f, ast.Subscript):
                self.visit(f.value)
            else:
                if not isinstance(f.value, (ast.Name, ast.Attribute)):
                    self.visit(f.value)
                self.visit(f.slice)
        else:
            before = len(self.sites)
            self.visit(f)
            for s in self.sites[before:]:
                if s["node"] is f:                     # a function of a kernel package, called here
                    s["keywords"] = node.keywords
        for a in node.args:
            self.visit(a)
        for k in node.keywords:
            self.visit(k)

    def _launch(self, node, f):
        """f[grid](...). An unresolved base is reported as well: it may be a kernel under a name the scan cannot follow."""
        kernels = {self.engine.kernel(self.module, f.value)} - {None}
        if isinstance(f.value, ast.Name):
            kernels |= self.aliases.get(f.value.id, set())
        if not kernels:
            named = self.module.module_values().get(f.value.id, ()) if isinstance(f.value, ast.Name) else [(None, f.value)]
            for _, value in named:                     # name = triton.autotune(...)(kernel) at module level, or an expression
                kernels |= self._kernels_in(value) if value is not None else set()
        base = short(f.value, 60)
        call = "launch " + ("|".join(sorted(k.split(":")[1] for k in kernels)) if kernels else "?" + base)
        self.add(node, "launch", call, kernels=sorted(kernels), keywords=node.keywords, text=short(f))
        return True

    def _method(self, node, f):
        dotted = self.module.dotted(f) or ""
        if dotted in ("torch.max", "torch.min") and self._position(node, "torch"):
            self.add(node, "torch", dotted + "(dim)", text=short(node))
            return True
        if self._known_package(dotted):
            return False                               # visit_Attribute reports it under its full name
        if (f.attr in self.engine.c_exports or f.attr in self.wrappers) and not dotted.startswith("self."):
            self.add(node, "launch", "launch C:" + f.attr, kernels=["C:" + f.attr], text=short(f))
            return True
        if _COMM.search(f.attr):
            self.add(node, "comm", "." + f.attr, text=short(node))
            return True
        if _operator(f.attr):
            self.add(node, "torch", "." + f.attr, text=short(node))
            return True
        if f.attr == "__getitem__":
            self.add(node, "dynamic", ".__getitem__()", text=short(node))
            return False
        if f.attr in _CAST_METHODS:
            to = self._cast(node, f)
            if to:
                self.add(node, "cast", to, text=short(node))
            return bool(to)
        if f.attr in ("max", "min") and self._position(node, f.attr):
            self.add(node, "torch", f".{f.attr}(dim)", text=short(node))
            return True
        if f.attr in _METHODS and not self._not_tensor(node, f):
            self.add(node, "torch", "." + f.attr, text=short(node))
            return True
        return False

    def _cast(self, node, f):
        """The name of a cast that may lose bits: to a float type of 16 or 8 bits, or to a type that the text does not show. A cast to fp32
        rounds only a value that is fp64 or a large integer; it is not reported."""
        if f.attr in ("half", "bfloat16", "chalf"):
            return "." + f.attr
        if f.attr not in ("to", "type", "type_as") or self.types.of(f.value) in ("num", "other"):
            return None
        for k in [ast.keyword(None, a) for a in node.args] + [k for k in node.keywords if k.arg in ("dtype", "other", None)]:
            to = self.module.dotted(k.value) or ""
            last = to.split(".")[-1]
            if to.startswith("torch."):
                if last in _NARROW:
                    return "." + f.attr
                continue                               # fp32, fp64, integers, torch.device(..)
            if isinstance(k.value, ast.Constant) and not (f.attr == "type" and isinstance(k.value.value, str)):
                continue                               # a device name, non_blocking
            if k.arg != "dtype" and f.attr == "to" and re.search(r"(^|_)(device|dev|cpu|cuda)$", last or _callee(k.value)):
                continue
            return "." + f.attr
        return None

    @staticmethod
    def _accumulates(node, name, function):
        """scatter_ and index_put_ add values up, in an order of their own, if they are told to"""
        said = [k for k in node.keywords if k.arg in ("reduce", "accumulate", None)]
        off = [k for k in said if isinstance(k.value, ast.Constant) and not k.value.value]
        return len(said) > len(off) or len(node.args) - function > _ACCUMULATE[name] or any(isinstance(a, ast.Starred) for a in node.args)

    def _unknown_callable(self, name, seen=()):
        """a name that is bound here, to something the text does not tell: an argument, an element of a list, the result of a call"""
        if name in seen:
            return False
        local = self.module.local_values(self.unit).get(name) if isinstance(self.unit, (ast.FunctionDef, ast.AsyncFunctionDef)) else None
        if local is None:
            if any((q + ".").startswith(name + ".") for q, _ in self.module.units) or name in self.module.classes or hasattr(builtins, name):
                return False
            local = [v for _, v in self.module.module_values().get(name, ())]
        elif name in self.inner:
            local = [v for v in local if v is not None]
        return any(self._unknown_value(v, (*seen, name)) for v in local)

    def _unknown_value(self, v, seen):
        if isinstance(v, ast.IfExp):
            return self._unknown_value(v.body, seen) or self._unknown_value(v.orelse, seen)
        if isinstance(v, ast.BoolOp):
            return any(self._unknown_value(x, seen) for x in v.values)
        if isinstance(v, ast.Name):
            full = self.module.dotted(v)
            return "." not in full and self._unknown_callable(full, seen)
        if isinstance(v, ast.Attribute):               # torch.x and engine functions are looked at where they are named
            full = self.engine.absolute(self.module, self.module.dotted(v)) or ""
            return full.split(".")[0] not in ("torch", "sglang")
        if isinstance(v, ast.Call):
            name = self.module.dotted(v.func) or ""
            return not (name == "functools.partial" and v.args and not self._unknown_value(v.args[0], seen))
        return not (isinstance(v, ast.Lambda) or isinstance(v, ast.Constant))

    def _may_hold_tensor(self, node):
        return any(self.types.of(a.value if isinstance(a, (ast.Starred, ast.keyword)) else a) in ("tensor", "?") for a in [*node.args, *node.keywords])

    def _not_tensor(self, node, f):
        if self.types.of(f.value) in ("num", "other") or (self.module.dotted(f) or "").split(".")[0] in ("math", "np", "numpy"):
            return True                                # host arithmetic (Python, numpy)
        if f.attr == "topk" and _name(f.value) == "self":
            return True                                # self.topk(x) is a layer: a module is no tensor
        if f.attr == "norm" and node.args and not isinstance(node.args[0], ast.Constant):
            return True                                # self.norm(x) is a layer; Tensor.norm takes the order p first
        # x.add(y) as a statement changes nothing on a tensor: the receiver is a set, a counter or a metric
        return isinstance(self.parent[-2], ast.Expr) and not f.attr.endswith("_")

    def _position(self, node, kind):
        """max / min along one dimension also return the position (see _CHOICE), unless only the values are taken"""
        at = node.args[1:] if kind == "torch" else node.args
        along = any(k.arg in ("dim", "axis", "out") for k in node.keywords) or bool(at) and isinstance(at[0], (ast.Constant, ast.UnaryOp))
        up = self.parent[-2] if len(self.parent) > 1 else None
        values = isinstance(up, ast.Attribute) and up.attr == "values" or isinstance(up, ast.Subscript) and getattr(up.slice, "value", None) == 0
        return along and not values and (kind == "torch" or not self._not_tensor(node, node.func))

    def _dynamic(self, node, name):
        if name == "getattr":
            at = node.args[1] if len(node.args) > 1 else None
            called = isinstance(self.parent[-2], ast.Call) and self.parent[-2].func is node
            if isinstance(at, ast.Constant) and at.value in _METHODS:
                self.add(node, "dynamic", f"getattr(.{at.value})", text=short(node))
            elif not isinstance(at, ast.Constant) and not called:
                self.add(node, "dynamic", "getattr(?)", text=short(node))
            targets = [t for t in self.module.meanings(node.args[0]) if self._known_package(t + ".x")] if node.args else []
            constant = len(node.args) > 1 and isinstance(node.args[1], ast.Constant)
            if not targets or constant and not any(self._reportable(f"{t}.{node.args[1].value}") for t in targets):
                return
        elif name in ("globals", "locals", "vars", "importlib.import_module", "__import__") and self.parent and isinstance(
                self.parent[-2], (ast.Expr, ast.Assign)) and name not in ("importlib.import_module", "__import__"):
            return
        elif name == "__import__" and node.args and isinstance(node.args[0], ast.Constant) and not self._known_package(
                str(node.args[0].value)):
            return                                     # a constant name outside torch and the kernel packages
        self.add(node, "dynamic", name + "()", text=short(node))

    @staticmethod
    def _known_package(dotted):
        return dotted.split(".")[0] in ("torch",) + _VENDOR or dotted.startswith(_ENGINE_KERNELS + ".")

    @staticmethod
    def _reportable(dotted):
        parts = dotted.split(".")
        if parts[0] != "torch":
            return True
        if len(parts) == 1:
            return False
        if parts[1:3] == ["nn", "modules"] and len(parts) > 4:         # torch.nn.modules.activation.Tanh is torch.nn.Tanh
            parts = ["torch", "nn", *parts[4:]]
        if parts[1] == "nn":
            if len(parts) >= 3 and parts[2] == "functional":
                return len(parts) > 3 and parts[3] not in ("pad", "embedding", "one_hot")
            return len(parts) > 2 and parts[2] not in ("Module", "Parameter", "ModuleList", "ModuleDict", "Identity", "init", "utils",
                                                       "parameter", "modules", "Embedding", "ParameterList", "ParameterDict")
        if parts[1] == "distributed":
            return bool(len(parts) > 2 and _COMM.search(parts[-1])) or parts[-1] == "reduce"
        if parts[1] in ("ops", "_C", "special", "linalg", "fft", "library"):
            return True
        if parts[1] == "Tensor":                       # torch.Tensor.sum(x), torch.Tensor.__mul__(x, y)
            return len(parts) > 2 and (parts[2] in _METHODS or parts[2] in ("half", "bfloat16") or _operator(parts[2]))
        if parts[1] == "backends":
            return parts[-1] not in _TORCH_QUERY
        if parts[1] == "jit":
            return len(parts) > 2 and parts[2] in _TORCH_JIT
        if parts[1] == "cuda" and len(parts) > 3 and parts[2] in ("amp", "comm"):
            return True
        if parts[1] in _NOT_OPS or parts[1] in _EXACT:
            return parts[1] == "_dynamo" and parts[-1] == "optimize"
        return not re.match(r"(float|int|uint|bfloat|complex)\d", parts[1])

    def _named(self, node):
        """a Name or a.b.c in value position"""
        kernel = self.engine.kernel(self.module, node)
        if kernel:
            self.add(node, "launch", "kernel passed on " + kernel.split(":")[1], kernels=[kernel], text=short(node))
            return True
        found = [x for name in self.module.meanings(node) for x in [self._site(node, self.engine.absolute(self.module, name))] if x]
        if found:
            self.add(node, min((kind for kind, _ in found), key=_KINDS.index), "|".join(sorted({call for _, call in found})), text=short(node))
        return bool(found)

    def _site(self, node, dotted):
        """(kind, name of the call) if this full name is a function to report"""
        last = dotted.split(".")[-1]
        if dotted.startswith("sglang.") and self.types.outer is not None:
            hit = self.engine.find(dotted)
            if _COMM.search(last):
                return "comm", last
            if hit is None and self._known_package(dotted) or hit and hit[0].rel.startswith("kernels" + os.sep):
                return "vendor", dotted
        elif self._known_package(dotted) and self._reportable(dotted):
            return "comm" if _COMM.search(last) else "torch" if dotted.startswith("torch.") else "vendor", dotted
        elif "." not in dotted and _COMM.search(dotted) and self._is_function(node):
            return "comm", dotted
        elif dotted.split(".")[0] in ("operator", "_operator") and last.strip("_") in _OPERATORS:
            return "torch", dotted                     # reduce(operator.add, tensors)
        elif dotted.startswith(("ctypes.cdll", "ctypes.pydll", "ctypes.windll")):
            return "build", "ctypes.cdll"
        elif dotted.startswith("numpy.") and last not in _NUMPY_EXACT and not isinstance(self.parent[-2], ast.Attribute):
            return "arith", dotted
        elif dotted.split(".")[0] in self.foreign:
            return "foreign", dotted
        return None

    def _is_function(self, name):
        """called here, or defined as a function in this file; otherwise it is a variable, e.g. all_reduce_method="..." """
        up = self.parent[-2] if len(self.parent) > 1 else None
        return isinstance(up, ast.Call) and up.func is name or any(q == name.id for q, _ in self.module.units)

    def visit_Attribute(self, node):
        if isinstance(node.ctx, ast.Load) and self._named(node):
            return
        if node.attr in _TORCH_QUERY and (self.module.dotted(node) or "").startswith("torch.backends."):
            return                                     # torch.backends.cuda.is_built(): torch.backends.cuda itself would be a site
        up = self.parent[-2] if len(self.parent) > 1 else None
        if node.attr in self.engine.c_exports and isinstance(node.ctx, ast.Load) and not isinstance(up, ast.Attribute):
            self.add(node, "launch", "launch C:" + node.attr, kernels=["C:" + node.attr], text=short(node))      # fn = lib.name
        elif node.attr in _METHODS and isinstance(node.ctx, ast.Load) and self._stored(node, up):
            self.add(node, "torch", "stored ." + node.attr, text=short(up))
        self.generic_visit(node)

    def _stored(self, node, up):
        """op = x.mul: a method that is kept or passed on, to be called later. `mode`, `topk` and `norm` are also names of settings and layers."""
        if isinstance(up, (ast.Attribute, ast.Compare, ast.BinOp, ast.Subscript, ast.FormattedValue)) or isinstance(up, ast.Call) and up.func is node:
            return False
        if node.attr == "mode" or node.attr in ("topk", "norm") and (_root(node) in ("self", "cls") or node.attr == "topk" and isinstance(up, (ast.Call, ast.keyword))):
            return False
        return self.types.of(node.value) not in ("num", "other") and (self.module.dotted(node) or "").split(".")[0] not in ("torch", "math", "numpy", "triton", "sglang")

    def visit_Name(self, node):
        if isinstance(node.ctx, ast.Load):
            self._named(node)

    def visit_BinOp(self, node):
        if isinstance(node.op, ast.MatMult):
            self.add(node, "torch", "@", text=short(node))
        elif type(node.op) in _ARITH and not self._inside_arith():
            kind = self.types.of(node)
            if kind in ("tensor", "?"):
                self.add(node, "arith", "arith" if kind == "tensor" else "arith?", text=short(node))
        self.generic_visit(node)

    def _inside_arith(self):
        up = self.parent[-2]
        return isinstance(up, ast.BinOp) and type(up.op) in _ARITH and self.types.of(up) != "other"

    def visit_AugAssign(self, node):
        if isinstance(node.op, ast.MatMult):
            self.add(node, "torch", "@", text=short(node))
        elif type(node.op) in _ARITH:
            kind = self.types.of(node.target)
            kind = kind if kind in ("num", "other") else _join(kind, self.types.of(node.value))
            if kind in ("tensor", "?"):
                self.add(node, "arith", "arith" if kind == "tensor" else "arith?", text=short(node))
        self.generic_visit(node)


def _root(node):
    """the first name of a.b[c].d, or None"""
    while isinstance(node, (ast.Attribute, ast.Subscript)):
        node = node.value
    return _name(node)


def _callee(node):
    """the last name of the function in f(...), else an empty string"""
    f = node.func if isinstance(node, ast.Call) else None
    return f.attr if isinstance(f, ast.Attribute) else f.id if isinstance(f, ast.Name) else ""


def _operator(name):
    """__mul__, __rmul__, __imul__"""
    core = name.strip("_")
    return name.startswith("__") and (core in _OPERATORS or core[1:] in _OPERATORS)


def _foreign(module):
    """the packages outside the standard library that a file imports and that are in none of the lists above"""
    roots = {full.split(".")[0] for table in [module.imports, *module.local_imports.values()] for full in table.values() if full and not full.startswith(".")}
    return roots - {"torch", "sglang", "numpy", ""} - set(_VENDOR) - _PLAIN_PACKAGES - set(sys.stdlib_module_names)


def _leaves(body):
    """the block always ends in return / raise / continue / break"""
    last = body[-1] if body else None
    if isinstance(last, ast.If):
        return _leaves(last.body) and _leaves(last.orelse)
    return isinstance(last, (ast.Return, ast.Raise, ast.Continue, ast.Break))


def short(node, n=110):
    text = re.sub(r"\s+", " ", ast.unparse(node)).replace("lambda :", "lambda:")         # Python 3.10 writes the space
    return text if len(text) <= n else text[:n - 3] + "..."


# ---------------------------------------------------------------------------------------------------------------------
# Kernels with everything they use
# ---------------------------------------------------------------------------------------------------------------------

def kernel_fingerprint(engine, module, name):
    """Hash of a Triton / CuTe kernel and of all engine code it names: helper functions, constants, and what those name.
    A changed helper (say, the exp of xv_math) changes the bits of every kernel that calls it."""
    done, parts, todo = set(), [], [(module, name.split(".")[0])]
    while todo:
        m, n = todo.pop()
        if (m.rel, n) in done:
            continue
        done.add((m.rel, n))
        nodes = [u for q, u in m.units if q == n or q.startswith(n + ".")]             # a function, or a class with its methods
        if not nodes:
            nodes = [x for path, value in m.module_values().get(n, []) for x in [c for c, _ in path] + [value] if x is not None]
        parts.append(f"{m.rel}:{n}=" + "|".join(normalised(x) for x in nodes))
        for x in (x for node in nodes for x in ast.walk(node)):
            if isinstance(x, (ast.Name, ast.Attribute)) and isinstance(x.ctx, ast.Load):
                dotted = m.dotted(x)
                if dotted and "." not in dotted:
                    if any((q + ".").startswith(dotted + ".") for q, _ in m.units) or dotted in m.module_values():
                        todo.append((m, dotted))
                elif dotted:
                    hit = engine.find(engine.absolute(m, dotted))
                    if hit:
                        todo.append(hit)
    return _hash("\n".join(sorted(parts)))


def native_fingerprint(engine, module):
    """Hash of a module that builds CUDA / HIP code, of its .hip / .cuh files and of the modules it takes source text from"""
    done, parts, todo = set(), [], [module]
    while todo:
        m = todo.pop()
        if m.rel in done:
            continue
        done.add(m.rel)
        parts.append(m.rel + "=" + normalised(m.tree))
        parts += [rel + "=" + c_fingerprint(engine.native_text(rel)) for rel in engine.native_files(m)]
        todo += _text_sources(engine, m)
    return _hash("\n".join(sorted(parts)))


def _text_sources(engine, module):
    """modules of the same folder that this one imports and that hold C kernels: some build their source from another's text"""
    names = [f for table in [module.imports, *module.local_imports.values()] for f in table.values() if f]
    files = {engine.by_name.get(engine.absolute(module, full)) for full in names} - {None, module.rel}
    return [engine.modules[rel] for rel in sorted(files)
            if os.path.dirname(rel) == os.path.dirname(module.rel) and c_kernels(c_text(engine.modules[rel]))]


def native_kernels(engine, module):
    """{kernel name: exported functions that can launch it} for one module that builds CUDA / HIP code.

    The C text is split into function bodies; an export reaches the kernels that its body names, directly or through other
    functions. An export whose body is not in this file is looked up in the module the text comes from; if that finds nothing
    either (text put together from pieces), it stands for every kernel of the file."""
    text = _no_comments("\n".join([c_text(module)] + [engine.native_text(r) for r in engine.native_files(module)]))
    kernels = set(c_kernels(text))
    exports = {n: n for n, files in engine.c_exports.items() if module.rel in files}
    exports.update(engine.wrappers.get(module.rel, {}))
    calls = {}
    for m in re.finditer(r"\b(\w+)\s*\([^;{}]*\)\s*(?:->\s*[\w:]+\s*)?\{", text):
        if m[1] in ("if", "for", "while", "switch"):
            continue
        depth, at = 1, m.end()
        while depth and at < len(text):
            depth += {"{": 1, "}": -1}.get(text[at], 0)
            at += 1
        calls.setdefault(m[1], set()).update(re.findall(r"\w+", text[m.end():at]))
    reach = {}
    for e, start in exports.items():
        seen, todo = set(), [start]
        while todo:
            for n in calls.get(todo.pop(), ()):
                if n not in seen and (n in calls or n in kernels):
                    seen.add(n)
                    if n not in kernels:
                        todo.append(n)
        reach[e] = seen & kernels
        if not reach[e] and start not in calls:
            for m in _text_sources(engine, module):
                reach[e] |= {k for k, users in native_kernels(engine, m).items() if e in users}
    kernels |= {k for found in reach.values() for k in found}
    return {k: sorted(e for e in exports if k in reach[e]) or sorted(e for e in exports if not reach[e]) for k in sorted(kernels)}


# ---------------------------------------------------------------------------------------------------------------------

def scan_module(engine, module):
    """every site of a module, in source order, with its fingerprint and its number among equal calls of the function"""
    top = _Types(module.dotted)
    for q, n in module.units:                          # module names and self.* attributes, for the type table
        for a in ast.walk(n):
            if isinstance(a, ast.Assign):
                for t in a.targets:
                    if isinstance(t, ast.Name) and q == "<module>":
                        top.bind(t.id, top.of(a.value))
                    elif isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name) and t.value.id == "self":
                        local = _Types(module.dotted, top)
                        if isinstance(n, ast.FunctionDef):
                            for arg in n.args.args + n.args.kwonlyargs:
                                local.bind(arg.arg, local.annotation(arg.annotation) or "?")
                        top.bind("self." + t.attr, local.of(a.value))
    counts, sites = {}, []
    for q, n in module.units:
        found = _Scan(engine, module, q, n, _Types(module.dotted, top)).sites
        if not found:
            continue
        fp = fingerprint(n)
        for s in sorted(found, key=lambda s: (s["line"], s["col"])):
            key = (q, s["call"])
            s.update(file=module.rel, func=q, fingerprint=fp, n=counts.get(key, 0), unit=n)
            counts[key] = s["n"] + 1
            s.pop("col")
            sites.append(s)
    return sites
