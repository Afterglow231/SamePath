"""Private, versioned native builds shared by workers of the same user."""
import contextlib
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tempfile


def compiler(hip):
    exe, roots = ("hipcc", ("ROCM_HOME", "ROCM_PATH")) if hip else ("nvcc", ("CUDA_HOME", "CUDA_PATH"))
    explicit = os.getenv("HIPCC" if hip else "NVCC")
    choices = [explicit] if explicit else [str(Path(os.environ[k]) / "bin" / exe) for k in roots if os.getenv(k)] + [exe]
    for candidate in choices:
        if found := shutil.which(candidate):
            return os.path.abspath(found)
    raise RuntimeError(f"Set {roots[0]} or add {exe} to PATH")


def private_dir(path):
    path = Path(path).expanduser().absolute()
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    for parent in (path, *path.parents):
        s = parent.lstat()
        if not stat.S_ISDIR(s.st_mode) or s.st_uid not in (0, os.getuid()):
            raise PermissionError(f"untrusted build directory: {parent}")
        if s.st_mode & 0o022 and not s.st_mode & stat.S_ISVTX:
            raise PermissionError(f"shared writable build directory: {parent}")
    mode = path.stat()
    if mode.st_uid != os.getuid() or mode.st_mode & 0o077:
        raise PermissionError(f"build directory must be owned by this user with mode 0700: {path}")
    return path


def build_dir(option, source, cc, flags):
    import torch

    base = os.getenv(option) or Path(os.getenv("XDG_CACHE_HOME") or Path.home() / ".cache") / "samepath"
    root = private_dir(base)
    tools = [cc, os.environ.get("CXX", "c++")]
    versions = [subprocess.check_output([tool, "--version"], timeout=30) for tool in tools]
    abi = (sys.implementation.cache_tag, torch.__version__, torch.version.cuda, torch.version.hip,
           torch._C._GLIBCXX_USE_CXX11_ABI, os.getenv("TORCH_CUDA_ARCH_LIST"), tools, flags)
    key = hashlib.sha256(source + b"\0".join(versions) + json.dumps(abi).encode()).hexdigest()
    return private_dir(root / key)


@contextlib.contextmanager
def _guard(folder):
    with (folder / ".build").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def extension(loader, option, **kwargs):
    cc = compiler(False)
    inputs = (kwargs["cpp_sources"] + "\n" + kwargs["cuda_sources"]).encode()
    folder = build_dir(option, inputs, cc, [kwargs["name"], kwargs.get("extra_cflags"), kwargs["extra_cuda_cflags"]])
    with _guard(folder):
        # All builders in this namespace take the OS lock. A leftover torch lock
        # therefore belongs to an interrupted build.
        (folder / "lock").unlink(missing_ok=True)
        return loader(build_directory=str(folder), **kwargs)


def library(path, name, hip, flags):
    cc = compiler(hip)
    folder = build_dir("SGLANG_DET_XA_HIP_DIR", Path(path).read_bytes(), cc, flags)
    result = folder / name
    with _guard(folder):
        if not result.exists():
            with tempfile.TemporaryDirectory(dir=folder) as tmp:
                target = Path(tmp) / name
                subprocess.run([cc, *flags, "-o", str(target), path], check=True)
                os.replace(target, result)
        if result.is_symlink() or not result.is_file() or result.stat().st_uid != os.getuid():
            raise PermissionError(f"untrusted build output: {result}")
    return str(result)
