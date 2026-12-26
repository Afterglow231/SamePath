"""Compile the C++ references on first use and load them with ctypes.

The .so goes to a cache folder outside the source tree: $SAMEPATH_REF_CACHE, else $XDG_CACHE_HOME/samepath_spec, else
~/.cache/samepath_spec. Its name holds a hash of the sources, the flags, the compiler version and the CPU's feature list, so a
changed source is rebuilt and a home directory shared by different machines never loads code for the wrong CPU.

-march only decides how fast the code runs. The bits are the same for every value (tests/test_ref_build.py);
SAMEPATH_REF_MARCH=x86-64 selects the plain instruction set. $CXX selects the compiler (default g++).

The arithmetic mode of a CPU thread (flush-to-zero, rounding) can be changed by any library in the process, at any time. check()
therefore runs before every call of an operator, on every thread that the operator uses. It costs a few microseconds."""
import ctypes
import functools
import hashlib
import os
import platform
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
# -ffp-contract=off: a separate multiply and add must stay two operations with two roundings. Never add -ffast-math.
FLAGS = ["-O3", "-std=c++17", "-ffp-contract=off", "-fno-math-errno", "-fopenmp", "-shared", "-fPIC"]


def cache_dir():
    d = os.environ.get("SAMEPATH_REF_CACHE")
    if d:
        return Path(d)
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "samepath_spec"


def _cpu_features():
    try:
        with open("/proc/cpuinfo") as f:
            return next((line for line in f if line.startswith(("flags", "Features"))), "")
    except OSError:
        return platform.processor()


def build(name="core", march=None):
    """Compile ref/<name>.cpp unless the cache already holds it; return the path of the .so."""
    march = march or os.environ.get("SAMEPATH_REF_MARCH", "native")
    cxx = os.environ.get("CXX", "g++")
    flags = FLAGS + [f"-march={march}"]
    if march == "native" and platform.machine() == "x86_64":
        flags.append("-mprefer-vector-width=512")
    version = subprocess.run([cxx, "--version"], capture_output=True, text=True, check=True).stdout
    h = hashlib.sha256("\n".join([cxx, version, _cpu_features(), platform.machine(), *flags]).encode())
    for f in [HERE / f"{name}.cpp", *sorted(HERE.glob("*.h"))]:
        h.update(f.read_bytes())
    so = cache_dir() / f"{name}-{h.hexdigest()[:16]}.so"
    if not so.exists():
        so.parent.mkdir(parents=True, exist_ok=True)
        tmp = so.with_name(f"{so.name}.{os.getpid()}.tmp")       # two processes may build at once; the rename is atomic
        r = subprocess.run([cxx, *flags, "-o", str(tmp), str(HERE / f"{name}.cpp")], capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError(f"{name}.cpp does not compile:\n{r.stderr}")
        os.replace(tmp, so)
    return so


def check(lib):
    """Check FP32 rounding and subnormal handling on the calling thread."""
    if not hasattr(lib, "selfcheck"):
        raise RuntimeError(f"{lib._name} exports no selfcheck. Rebuild the CPU reference.")
    lib.selfcheck.restype = ctypes.c_long
    bad = lib.selfcheck()
    if bad:
        raise RuntimeError(f"IEEE fp32 self check {bad} failed (see arithmetic_fault in xv_math.h): the compiler or another library in this "
                           "process changed the arithmetic. Check compiler flags and rounding mode.")


@functools.lru_cache(maxsize=None)
def load(name="core", march=None):
    """The compiled library as a ctypes.CDLL, checked once here and again before every operator"""
    lib = ctypes.CDLL(str(build(name, march)))
    check(lib)
    return lib


if __name__ == "__main__":
    for cpp in sorted(HERE.glob("*.cpp")):
        print(build(cpp.stem))
