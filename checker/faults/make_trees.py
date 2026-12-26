"""Writes the small engine trees of faults/ (<fault>/engine_good and engine_bad), one correct and one faulty version of the same call.

    python faults/make_trees.py

The files have the form of the engine's files, reduced to the call at fault. The switches SGLANG_DET_EXAMPLE_* and the file
example_cuda.py stand for engine code; the engine has no such names. The trees are read by the source check only; they do not run.
"""
import pathlib

HERE = pathlib.Path(__file__).resolve().parent

XV_KERNELS = '''import torch
import triton
import triton.language as tl


@triton.jit
def _xv_log_softmax_kernel(x_ptr, y_ptr, V):
    pass


def xv_log_softmax(x):
    out = torch.empty(x.shape, dtype=torch.float32, device=x.device)
    _xv_log_softmax_kernel[(x.shape[0],)](x, out, x.shape[1], num_warps=8, enable_fp_fusion=False)
    return out
'''

KGRID = '''import torch
import triton


@triton.jit
def _tree_sum_kernel(x_ptr, y_ptr, H):
    pass


def tree_all_reduce(group, x):
    out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    parts = group.all_gather(x)
    _tree_sum_kernel[(x.shape[0],)](parts, out, x.shape[1], enable_fp_fusion=False)
    return out
'''

GROUP = '''import os

import torch

_DET_CANON_AR = os.environ.get("SGLANG_DET_CANON_AR", "0") == "1"


class GroupCoordinator:
    def all_gather(self, x):
        parts = torch.empty((self.world_size, *x.shape), dtype=x.dtype, device=x.device)
        torch.distributed.all_gather_into_tensor(parts, x, group=self.device_group)
        return parts

    def all_reduce(self, input_):
        if _DET_CANON_AR:
            from sglang.srt.batch_invariant_ops.kgrid_ops import tree_all_reduce

            return tree_all_reduce(self, input_)
        torch.distributed.all_reduce(input_, group=self.device_group)
        return input_
'''

SPEC_LOGPROBS = '''import torch


def compute_spec_logprobs(batch, logits_output, gathered_logits, accepted_token_ids):
    {}
    logits_output.next_token_logprobs = gathered_logprobs.gather(1, accepted_token_ids.unsqueeze(-1)).squeeze(-1)
'''

SAMPLER = '''import torch


class Sampler(torch.nn.Module):
    def forward(self, logits, sampling_info, return_logprob):
        if sampling_info.is_all_greedy:
            batch_next_token_ids = torch.argmax(logits, -1)
            if return_logprob:
                {}
        return batch_next_token_ids, logprobs
'''

PRESET = '''"""The settings of a tier, as in the engine: a switch in the code is on only if the preset sets it."""
_XV = {{"SGLANG_DET_XV": "1", {canon_ar}"SGLANG_DET_EXAMPLE_EARLY": "{early}"}}
PRESETS = {{
    "xv": {{"nvidia": {{**_XV}}, "amd": {{**_XV}}}},
    "family": {{"nvidia": {{"SGLANG_DET_EXAMPLE_PDL": "{pdl}"}}}},
}}
'''


def preset(early="0", pdl="0", canon_ar=False):
    return PRESET.format(early=early, pdl=pdl, canon_ar='"SGLANG_DET_CANON_AR": "1", ' if canon_ar else "")


BIM = '''import os

import torch
import triton

_LAUNCH_KW = dict(PDL=True, launch_pdl=True) if os.environ.get("SGLANG_DET_EXAMPLE_PDL", "0") == "1" else {}


@triton.jit
def matmul_kernel_persistent(a_ptr, b_ptr, c_ptr, M, N, K):
    pass


def bim_matmul(a, b):
    c = torch.empty((a.shape[0], b.shape[1]), dtype=a.dtype, device=a.device)
    matmul_kernel_persistent[(1,)](a, b, c, a.shape[0], b.shape[1], a.shape[1], **_LAUNCH_KW)
    return c
'''

ROUTER = '''import torch
import triton

from sglang.kernels.jit.utils import is_arch_support_pdl


@triton.jit
def router_gate_matvec_kernel(h_ptr, w_ptr, o_ptr, K, E):
    pass


def router_gate_matvec(hidden_states, weight):
    M, K = hidden_states.shape
    out = torch.empty((M, weight.shape[0]), dtype=torch.float32, device=hidden_states.device)
    pdl_kwargs = {"USE_GDC": True, "launch_pdl": True} if is_arch_support_pdl() else {}
    router_gate_matvec_kernel[(M,)](hidden_states, weight, out, K, weight.shape[0], num_warps=4, **pdl_kwargs)
    return out
'''

ARCH = '''import os


def is_arch_support_pdl() -> bool:
{}    return get_jit_cuda_arch().major >= 9
'''

MOE_GATE = '''from sglang.kernels.ops.moe.router import router_gate_matvec


class MoEGate:
    def forward(self, hidden_states):
        return router_gate_matvec(hidden_states, self.weight)
'''

CUDA = '''import os

import torch

_EARLY = os.environ.get("SGLANG_DET_EXAMPLE_EARLY", "0")
_SRC = r"""
__global__ void example_kernel(const float* __restrict__ x, float* __restrict__ y, int n) {
  asm volatile("griddepcontrol.wait;" ::: "memory");
#if EARLY
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
  y[threadIdx.x] = x[threadIdx.x];
#if !EARLY
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}
"""


def _ext():
    return torch.utils.cpp_extension.load_inline(name="example_kernel_ext", cpp_sources=[""], cuda_sources=[_SRC], functions=["example_kernel"],
                                                 extra_compile_args={"nvcc": ["-DEARLY=" + _EARLY]})


def example_kernel(x, y):
    _ext().example_kernel(x, y, x.shape[0])
'''

TREES = {                                                 # fault: (the file at fault, its text, the other files, the correct part, the faulty part)
    # the same code, and a preset without the switch of the all-reduce
    "03_sum_order_4gpu": ("_det_preset.py", "{}", {"srt/distributed/parallel_state.py": GROUP, "srt/batch_invariant_ops/kgrid_ops.py": KGRID},
                          preset(canon_ar=True), preset()),
    "04_spec_logprob_softmax": ("srt/layers/logprob_processor.py", SPEC_LOGPROBS, {"srt/batch_invariant_ops/xv_kernels.py": XV_KERNELS},
                               "from sglang.srt.batch_invariant_ops.xv_kernels import xv_log_softmax\n\n    gathered_logprobs = xv_log_softmax(gathered_logits)",
                               "gathered_logprobs = torch.nn.functional.log_softmax(gathered_logits, dim=-1)"),
    "05_greedy_logprob_softmax": ("srt/layers/sampler.py", SAMPLER, {"srt/batch_invariant_ops/xv_kernels.py": XV_KERNELS},
                                  "from sglang.srt.batch_invariant_ops.xv_kernels import xv_log_softmax\n\n                logprobs = xv_log_softmax(logits)",
                                  "logprobs = torch.nn.functional.log_softmax(logits, dim=-1)"),
    "08_early_launch": ("_det_preset.py", "{}", {"srt/batch_invariant_ops/batch_invariant_ops.py": BIM}, preset(), preset(pdl="1")),
    "09_early_launch_by_default": ("kernels/jit/utils/__init__.py", ARCH, {"kernels/ops/moe/router.py": ROUTER, "srt/models/qwen2_moe.py": MOE_GATE},
                                  '    if os.environ.get("SGLANG_DET_PRESET"):\n        return False\n', ""),
    "12_early_release_in_text": ("_det_preset.py", "{}", {"srt/batch_invariant_ops/example_cuda.py": CUDA}, preset(), preset(early="1")),
}

if __name__ == "__main__":
    for fault, (path, text, others, good, bad) in TREES.items():
        for tree, part in (("engine_good", good), ("engine_bad", bad)):
            files = {"_det_preset.py": preset(), **others, path: text.format(part)}
            for rel, content in files.items():
                f = HERE / fault / tree / "sglang" / rel
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_text(content)
