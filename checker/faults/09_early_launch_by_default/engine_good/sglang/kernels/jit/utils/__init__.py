import os


def is_arch_support_pdl() -> bool:
    if os.environ.get("SGLANG_DET_PRESET"):
        return False
    return get_jit_cuda_arch().major >= 9
