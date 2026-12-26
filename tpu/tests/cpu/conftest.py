"""The kernels in the interpreter compile sooner with fewer optimizations."""

import os

os.environ["XLA_FLAGS"] += " --xla_backend_optimization_level=0 --xla_llvm_disable_expensive_passes=true"
