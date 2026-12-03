"""Vector add on the numba CUDA simulator (run with NUMBA_ENABLE_CUDASIM=1)."""
import os
import numpy as np

assert os.environ.get("NUMBA_ENABLE_CUDASIM") == "1", "set NUMBA_ENABLE_CUDASIM=1"
from numba import cuda  # noqa: E402

N = 1_000_000
THREADS = 256


@cuda.jit
def vecadd(a, b, out):
    i = cuda.grid(1)
    if i < out.size:
        out[i] = a[i] + b[i]


a = np.arange(N, dtype=np.float32)
b = 2 * a
out = np.zeros_like(a)
blocks = (N + THREADS - 1) // THREADS
vecadd[blocks, THREADS](a, b, out)
assert np.allclose(out, 3 * a)
print(f"OK: {N:,} adds on {blocks} blocks x {THREADS} threads (simulated)")
