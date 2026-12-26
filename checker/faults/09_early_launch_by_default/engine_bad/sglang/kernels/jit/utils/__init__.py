import os


def is_arch_support_pdl() -> bool:
    return get_jit_cuda_arch().major >= 9
