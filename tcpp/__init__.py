"""TCPP — exact out-of-core inference for large dense LLMs (BF16, bit-exact)."""
__version__ = "0.1.0"
from .runtime import TcppRuntime, chunked_exact_attention  # noqa: F401
