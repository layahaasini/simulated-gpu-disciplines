# numba CUDA simulator — receipt

- Platform: macOS arm64, Python 3.11, numba 0.61.0
- Install: `pip install numba` (clean, < 1 min)
- Run:

```
$ NUMBA_ENABLE_CUDASIM=1 python3 vecadd.py
OK: 1,000,000 adds on 3907 blocks x 256 threads (simulated)
```

**Verdict: runs anywhere, wrong shape.** The kernel model is NVIDIA CUDA
(`numba.cuda`, `cuda.grid`), not HIP or Triton — adopting it would teach a
different vendor's programming model than the curriculum's. No counters
beyond what the lab computes itself, no device properties to assert against.
Useful as an existence proof that a pure-Python kernel simulator is pleasant
to install; not a fit for these labs.
