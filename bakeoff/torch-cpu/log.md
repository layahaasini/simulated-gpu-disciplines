# PyTorch CPU + op counting — receipt

- Platform: macOS arm64, Python 3.11, torch 2.8.0 (already installed)
- Run:

```
$ python3 counted_matmul.py
OK: matmul 1024x1024: 2,147,483,648 FLOPs counted == 2*1024^3; 12,582,912 bytes touched (derived)
```

**Verdict: the counting tier works, but it is not a GPU.** The profiler's
FLOP count matches the closed-form 2·N³ exactly, which is precisely the
counted-work currency the curriculum rules demand — so PyTorch-CPU can
*check* the 586 PyTorch labs cheaply (laptops, CI). What it cannot do is
present as a device: no `rocminfo`, no device properties, no wavefronts, no
kernel launches to count. A per-language fragment, not a simulated GPU.
