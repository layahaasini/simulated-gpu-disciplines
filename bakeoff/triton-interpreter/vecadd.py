"""Vector add as a Triton kernel on the official interpreter (TRITON_INTERPRET=1)."""
import os

assert os.environ.get("TRITON_INTERPRET") == "1", "set TRITON_INTERPRET=1"
import torch  # noqa: E402
import triton  # noqa: E402
import triton.language as tl  # noqa: E402

N = 1_000_000
BLOCK = 1024


@triton.jit
def vecadd(a_ptr, b_ptr, out_ptr, n, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n
    a = tl.load(a_ptr + offs, mask=mask)
    b = tl.load(b_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, a + b, mask=mask)


a = torch.arange(N, dtype=torch.float32)
b = 2 * a
out = torch.empty_like(a)
grid = (triton.cdiv(N, BLOCK),)
vecadd[grid](a, b, out, N, BLOCK_SIZE=BLOCK)
assert torch.allclose(out, 3 * a)
print(f"OK: {N:,} adds in {grid[0]} program instances of {BLOCK} lanes (interpreted)")
