"""Faults like those of faults/, put into the real engine and checked with the stored registry. The samples in faults/ are excerpts with a small registry of
their own; they do not show that the real registry covers the places where the faults were. Set SAMEPATH_ENGINE to the engine's checkout; it is only read.
Each test takes about a minute."""
import collections
import os
import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from samepath_spec.check import source, source_scan  # noqa: E402

ENGINE = os.environ.get("SAMEPATH_ENGINE")
pytestmark = pytest.mark.skipif(not ENGINE, reason="SAMEPATH_ENGINE is not set")

LOGPROBS, SAMPLER, ARCH, PRESET = ("srt/layers/logprob_processor.py", "srt/layers/sampler.py", "kernels/jit/utils/arch.py", "_det_preset.py")
FAULTS = {
    "04_spec_logprob_softmax": ("xv", LOGPROBS, "gathered_logprobs = det_log_softmax(gathered_logits)\n", "gathered_logprobs = torch.log_softmax(gathered_logits, -1)\n"),
    "05_greedy_logprob_softmax": ("xv", SAMPLER, "original_logprobs = logprobs = det_log_softmax(logits)", "original_logprobs = logprobs = torch.log_softmax(logits, dim=-1)"),
    "08_early_launch": ("family", PRESET, '"SGLANG_DET_PORTABLE": "1"', '"SGLANG_DET_PORTABLE": "0"'),
    "09_early_launch_by_default": ("xv", ARCH, 'if os.environ.get("SGLANG_DET_PORTABLE", "0") == "1":\n        return False', 'if False:\n        return False'),
}


def errors(root, tier):
    report = source.check(str(root), tier=tier)
    return collections.Counter((f["rule"], f["where"], f["what"]) for f in report["findings"] if f["severity"] == "error")


@pytest.fixture(scope="module")
def before():
    """the errors of the unchanged engine, once per tier"""
    seen = {}
    return lambda tier: seen.setdefault(tier, errors(ENGINE, tier)) if tier not in seen else seen[tier]


@pytest.mark.parametrize("name", FAULTS)
def test_the_real_registry_finds_the_fault(name, before, tmp_path):
    tier, file, old, new = FAULTS[name]
    package = Path(source_scan.find_package(ENGINE))
    shutil.copytree(package, tmp_path / "sglang", copy_function=os.symlink, ignore=shutil.ignore_patterns("__pycache__"))
    text = (package / file).read_text()
    assert text.count(old) == 1, f"{old!r} stands {text.count(old)} times in {file}"
    (tmp_path / "sglang" / file).unlink()                      # the link, not the engine's file
    (tmp_path / "sglang" / file).write_text(text.replace(old, new))
    found = errors(tmp_path, tier) - before(tier)
    wanted = {"pdl"} if "early_launch" in name else {"unregistered", "bypass_broken", "disposition"}
    print(name, sum(found.values()), "new errors:", *(f"[{r}] {w}: {t[:150]}" for r, w, t in list(found)[:6]), sep="\n  ")
    assert found and {r for r, _, _ in found} & wanted, found
