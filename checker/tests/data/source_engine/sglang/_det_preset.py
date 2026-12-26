"""Settings of each tier. A small stand-in for the engine: same shape, a few switches."""
_XV = {"SGLANG_DET_LINEAR": "1", "SGLANG_DET_XV": "1", "SGLANG_DET_CUDA_GEMM": "0"}
PRESETS = {
    "xv": {
        "nvidia": {**_XV},
        "sm90": {"SGLANG_DET_CUDA_GEMM": "1"},
        "amd": {**_XV},
    },
    "family": {
        "nvidia": {"SGLANG_DET_LINEAR": "1", "SGLANG_DET_XV": "0"},
    },
}
_FORCED = {"xv": {"SGLANG_DET_PDL": "0"}, "family": {"SGLANG_DET_PDL": "0"}}
