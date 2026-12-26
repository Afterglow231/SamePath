"""The settings of a tier, as in the engine: a switch in the code is on only if the preset sets it."""
_XV = {"SGLANG_DET_XV": "1", "SGLANG_DET_CANON_AR": "1", "SGLANG_DET_EXAMPLE_EARLY": "0"}
PRESETS = {
    "xv": {"nvidia": {**_XV}, "amd": {**_XV}},
    "family": {"nvidia": {"SGLANG_DET_EXAMPLE_PDL": "0"}},
}
