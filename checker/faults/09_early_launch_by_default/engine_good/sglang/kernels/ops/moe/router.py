import torch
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
