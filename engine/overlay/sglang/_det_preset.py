"""SamePath GPU presets. Resolve and lock numerical settings before importing kernels."""
import logging
import os
import subprocess

_COMMON = {
    "SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM": "0",
    "SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_FALLBACK_VARIANT": "0",
    "SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_COMPARISON_TEST": "0",
    "SGLANG_DET_BIM_SMALLM": "3",
    "SGLANG_DET_BIM_TABLE": "det_bim_tiles_v18.json",
    "SGLANG_DET_CANON_ATTN": "1",
    "SGLANG_DET_CANON_SPLIT_LAUNCH": "v16",
    "SGLANG_DET_CANON_SPLIT_STAGES_WIDE": "auto",
    "SGLANG_DET_FUSED_ADD_RMSNORM": "1",
    "SGLANG_DET_GDN_COMPACT_OUT": "1",
    "SGLANG_DET_GDN_FUSED": "1",
    "SGLANG_DET_GDN_FUSED_ACACHE": "1",
    "SGLANG_DET_GDN_FUSED_SPLITK": "1",
    "SGLANG_DET_GDN_GRID": "1",
    "SGLANG_DET_GDN_INCR": "1",
    "SGLANG_DET_GDN_PACK5": "1",
    "SGLANG_DET_MOE_SMALLM": "3",
    "SGLANG_DET_PIN_AUTOTUNE": "1",
    "SGLANG_DET_PORTABLE": "1",
    "SGLANG_DET_UNIFIED_DECODE": "1",
}
# The row-parallel sums run over a fixed grid of 4 cells, so 1, 2 and 4 GPUs add the same numbers in the same order.
_GRID = {
    "SGLANG_DET_TP_KGRID": "4",
    "SGLANG_DET_TP_KGRID_TREE": "1",
    "SGLANG_DET_TP_KGRID_SKIPAR": "1",
    "SGLANG_DET_CANON_AR": "1",
    "SGLANG_DET_CANON_AR_CA": "1",
}
_XA = {**_COMMON, **_GRID, "SGLANG_DET_XA21": "1", "SGLANG_DET_XA_DOT": "1"}
_XV = {**_XA, "SGLANG_DET_XV": "1"}

PRESETS = {
    "family": {"nvidia": {**_COMMON, **_GRID, "SGLANG_DET_TP_KGRID_BIMFUSED": "1"}},
    "xv": {
        "nvidia": {**_XV, "SGLANG_DET_XA_WMODE": "planes3", "SGLANG_DET_XV_CUDA_ATTN": "1"},
        "sm90": {"SGLANG_DET_XA_WGMMA": "1"},
        "amd": {**_XV, "SGLANG_DET_XA_WMODE": "planes", "SGLANG_DET_XA_HIP": "1", "SGLANG_DET_XV_HIP_ATTN": "1"},
    },
}
# The SGLang ROCm images export SGLANG_USE_AITER=1; its GEMM does not give the xv bits.
_FORCED = {"xv": {"SGLANG_USE_AITER": "0"}}


def _arch() -> str:
    if os.path.exists("/dev/kfd") and not os.path.exists("/dev/nvidiactl"):
        return "amd"
    query = ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"]
    devices = subprocess.check_output(query, text=True, timeout=30).split()
    caps = set(devices)
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if visible and all(part.strip().isdigit() for part in visible.split(",")):
        indices = [int(index) for index in visible.split(",")]
        if all(index < len(devices) for index in indices):
            caps = {devices[index] for index in indices}
    supported = {"9.0", "10.0", "10.3", "12.0", "12.1"}
    if os.environ["SGLANG_DET_PRESET"] == "xv":
        supported.update({"8.0", "8.6", "8.9"})
    if len(caps) != 1 or not caps <= supported:
        raise ValueError(f"select a homogeneous GPU group supported by this preset, got {sorted(caps)}")
    return "sm90" if caps == {"9.0"} else "nvidia"


def settings(tier: str, arch: str) -> dict[str, str]:
    groups = PRESETS[tier]
    if arch == "amd":
        if "amd" not in groups:
            raise ValueError(f"SGLANG_DET_PRESET={tier} has no AMD configuration; use xv")
        return dict(groups["amd"])
    return {**groups["nvidia"], **(groups.get(arch, {}) if arch != "nvidia" else {})}


def apply() -> None:
    tier = os.environ["SGLANG_DET_PRESET"]
    if tier not in PRESETS:
        raise ValueError(f"SGLANG_DET_PRESET={tier}: expected one of {sorted(PRESETS)}")
    arch = _arch()
    expected = settings(tier, arch)
    paths = {"SGLANG_DET_XA_HIP_DIR", "SGLANG_DET_TREE_AR_BUILD", "SGLANG_DET_XA_WGMMA_BUILD"}
    for key, value in os.environ.items():
        if key == "SGLANG_DET_PRESET" or key in paths:
            continue
        if (key.startswith("SGLANG_DET_") or key in expected) and expected.get(key) != value:
            raise ValueError(f"{tier} conflicts with {key}. Unset it before starting the server.")
    if float(os.environ.get("SGLANG_SIMULATE_ACC_LEN", "-1")) > 0:
        raise ValueError("SamePath requires real speculative acceptance lengths")
    expected.update(_FORCED.get(tier, {}))
    os.environ.update(expected)
    logging.getLogger(__name__).info("SamePath %s on %s %s", tier, arch, sorted(expected.items()))


def validate_width(width, capacity=16):
    if type(width) is not int or not 1 <= width <= min(16, capacity):
        raise ValueError(f"GDN verify width must be in [1, {min(16, capacity)}], got {width}")
    return width


def verify_capacity(cfg):
    """Reserve the largest configured chain before allocating the GDN scratch space."""
    width = getattr(cfg, "speculative_num_draft_tokens", None)
    steps = getattr(cfg, "speculative_num_steps", None)
    block = getattr(cfg, "speculative_dflash_block_size", None)
    sizes = []
    if width is not None:
        sizes.append(validate_width(width))
    if steps is not None:
        sizes.append(validate_width(steps + 1))
    if block is not None:
        sizes.append(validate_width(block))
    if getattr(cfg, "speculative_adaptive", False):
        from sglang.srt.speculative.adaptive_spec_params import resolve_candidate_steps_from_config

        candidates = resolve_candidate_steps_from_config(cfg.speculative_adaptive_config)
        sizes.extend(validate_width(n + 1) for n in candidates)
    return max(sizes, default=0)


def validate_server(cfg, amd=False):
    """Validate the execution contract after SGLang resolves server options."""
    if cfg.tp_size not in (1, 2, 4) or (amd and cfg.tp_size != 1):
        raise ValueError("SamePath supports NVIDIA TP 1/2/4 and AMD TP 1")
    for name in ("pp_size", "dp_size", "attn_cp_size", "moe_ep_size"):
        if getattr(cfg, name, 1) not in (None, 1):
            raise ValueError(f"SamePath requires {name}=1")
    if cfg.dtype not in ("bfloat16", "bf16") or getattr(cfg, "kv_cache_dtype", "auto") not in ("auto", "bf16", "bfloat16"):
        raise ValueError("SamePath requires --dtype bfloat16 and BF16 KV storage")
    for name in ("quantization", "enable_lora", "lora_paths", "rl_on_policy_target", "enable_dp_attention",
                 "enable_fp32_lm_head", "enable_custom_logit_processor", "is_embedding"):
        if getattr(cfg, name, None):
            raise ValueError(f"SamePath does not support {name}")
    if getattr(cfg, "disaggregation_mode", "null") not in ("null", None):
        raise ValueError("SamePath requires colocated prefill and decode")
    if getattr(cfg, "speculative_algorithm", None):
        if cfg.speculative_algorithm.upper() not in ("EAGLE3", "EAGLE", "NEXTN", "DFLASH"):
            raise ValueError("use EAGLE3, NEXTN, or DFLASH for SamePath speculation")
        if cfg.speculative_eagle_topk not in (None, 1):
            raise ValueError("SamePath requires --speculative-eagle-topk 1")
        verify_capacity(cfg)
