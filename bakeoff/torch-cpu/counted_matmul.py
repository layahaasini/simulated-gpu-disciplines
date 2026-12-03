"""Counted work on PyTorch CPU: assert FLOPs, not wall-clock (curriculum rule 10)."""
import torch
from torch.profiler import ProfilerActivity, profile

N = 1024
a = torch.randn(N, N)
b = torch.randn(N, N)

with profile(activities=[ProfilerActivity.CPU], with_flops=True) as prof:
    c = a @ b

flops = sum(e.flops for e in prof.key_averages() if e.flops)
expected = 2 * N**3  # one multiply + one add per cell per k
assert flops == expected, (flops, expected)
bytes_touched = 3 * N * N * a.element_size()  # two reads + one write, fp32
print(f"OK: matmul {N}x{N}: {flops:,} FLOPs counted == 2*{N}^3; "
      f"{bytes_touched:,} bytes touched (derived)")
