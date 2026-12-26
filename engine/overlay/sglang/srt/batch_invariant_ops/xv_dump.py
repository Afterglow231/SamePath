"""xv_dump.py: debugging aid for the cross-vendor variant. SGLANG_DET_XV_DUMP=<file.pt>: during the first
SGLANG_DET_XV_DUMP_N (default 4) forwards of the model (the first one must be an extend), record the output of every
submodule (forward hooks; eager mode only, run with CUDA graphs off) and save {"f<forward>/<module>#<call>": record} to the
file after each recorded forward. A record is the fp32 CPU tensor when it has at most 65536 elements, else
("sha", sha256 of its bytes, shape). Load both files with torch.load to compare two dumps."""
import hashlib
import os

import torch

_PATH = os.environ.get("SGLANG_DET_XV_DUMP", "")
_N = int(os.environ.get("SGLANG_DET_XV_DUMP_N", "4"))
_state = {"installed": False, "active": False, "fwd": -1, "started": False, "rec": {}, "order": [], "counts": {}}


def _first_tensor(o):
    if isinstance(o, torch.Tensor):
        return o
    if isinstance(o, (tuple, list)):
        for x in o:
            t = _first_tensor(x)
            if t is not None:
                return t
    return None


def _record(key, t, full=False):
    t = t.detach()
    if full or t.numel() <= 65536:
        _state["rec"][key] = t.float().cpu().clone()
    else:
        b = t.contiguous().cpu()
        _state["rec"][key] = ("sha", hashlib.sha256(b.view(torch.uint8).numpy().tobytes()).hexdigest(), tuple(b.shape))
    _state["order"].append(key)


def install(model):
    if not _PATH or _state["installed"]:
        return
    _state["installed"] = True

    def mk(name):
        def hook(mod, inp, out):
            if not _state["active"]:
                return
            t = _first_tensor(out)
            if t is None or not t.is_floating_point():
                return
            c = _state["counts"]; i = c.get(name, 0); c[name] = i + 1
            _record("f%d/%s#%d" % (_state["fwd"], name, i), t)
        return hook

    for name, mod in model.named_modules():
        if name:
            mod.register_forward_hook(mk(name))


def begin(forward_batch):
    if not _PATH or _state["active"] or _state["fwd"] + 1 >= _N:
        return False
    try:
        ext = forward_batch.forward_mode.is_extend()
        if torch.cuda.is_current_stream_capturing():
            return False
    except Exception:
        return False
    if not _state["started"] and not ext:
        return False
    _state["started"] = True
    _state["fwd"] += 1
    _state["counts"] = {}
    _state["active"] = True
    return True


def end(hidden_states=None):
    if not _state["active"]:
        return
    _state["active"] = False
    if isinstance(hidden_states, torch.Tensor):
        _record("f%d/__final__" % _state["fwd"], hidden_states)
    torch.save({"order": _state["order"], "rec": _state["rec"]}, _PATH)


def active():
    return _state["active"]


def record(name, t):
    """Record an extra tensor (e.g. a cache) under the current forward, if recording."""
    if _state["active"] and isinstance(t, torch.Tensor):
        c = _state["counts"]; i = c.get(name, 0); c[name] = i + 1
        _record("f%d/%s#%d" % (_state["fwd"], name, i), t, full=True)


_CALL = os.environ.get("SGLANG_DET_XV_DUMP_CALL", "")   # "<forward>:<call index>": snapshot that call's arguments
_calls = {}


def call_snapshot(name, args):
    """Save every argument of the matching call (tensors cloned to CPU) to <dump file>.<name>.pt."""
    if not _CALL or not _state["active"]:
        return
    key = (_state["fwd"], name)
    i = _calls.get(key, 0); _calls[key] = i + 1
    f, c = (int(v) for v in _CALL.split(":"))
    if (f, c) != (_state["fwd"], i):
        return
    out = {k: (v.detach().cpu().clone() if isinstance(v, torch.Tensor) else v) for k, v in args.items()}
    torch.save(out, "%s.%s.pt" % (_PATH, name))
