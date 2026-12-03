# Triton interpreter — receipt

- Sample: [vecadd.py](vecadd.py) — a real `@triton.jit` kernel run under
  the official interpreter (`TRITON_INTERPRET=1`), which executes Triton
  ops via numpy on CPU, no GPU and no compilation.

**macOS arm64: no wheels.**

```
$ pip3 install triton
ERROR: No matching distribution found for triton
```

**Linux (python:3.11-slim container, arm64): installs and runs.**

```
$ pip install numpy torch triton --extra-index-url https://download.pytorch.org/whl/cpu
$ TRITON_INTERPRET=1 python vecadd.py
OK: 1,000,000 adds in 977 program instances of 1024 lanes (interpreted)
```

**Verdict: the best per-language fragment in the field.** Official,
in-tree, runs unmodified Triton kernels, and learners can drop `pdb`
breakpoints *inside a kernel* — excellent for the ~58 Triton labs and for
CI checks. Linux-only, Triton-only, and no device model: it interprets
kernels, it does not present a GPU.
