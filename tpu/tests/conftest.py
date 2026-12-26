"""Settings for the tests on a CPU: they must be in place before jax is imported. The tests in tests/tpu are not
pytest files."""

import os
import sys

here = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(here), here, os.path.join(here, "reference")]
os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["XV_FENCE"] = "1"  # XLA on a CPU may contract a * b + c into one FMA; the barriers stop it
os.environ["XV_INTERPRET"] = "1"  # run the Pallas kernels of the TPU in the interpreter
os.environ["XLA_FLAGS"] = os.environ.get("XLA_FLAGS", "") + " --xla_force_host_platform_device_count=4"


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: takes minutes")
