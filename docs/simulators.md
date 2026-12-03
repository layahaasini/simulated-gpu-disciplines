# Choosing the simulator

The curriculum promises labs on a *simulated data-center GPU*
([curriculum-rules.md](curriculum-rules.md), rules 9–11). This report records
the evaluation: what the labs demand, which simulators were considered, what
happened when a small sample program was run on each finalist, the pick, and
its honest pros and cons.

## What the labs demand

The tool census across all 29 course outlines: 815 labs total — PyTorch in
425, plain Python in 698, Triton in 61, HIP/C++ in ~50, vLLM in 47,
`rocminfo`/shell in ~45, a multi-GPU communication library in 15. From the
rules:

1. **Counted work, not wall-clock** (rule 10): labs assert on kernels
   launched, instructions by class, bytes moved, blocks transferred. The
   simulator must produce counts deterministically; it need not model time.
2. **A device to interrogate** (rule 9 + the lesson content): lessons teach
   `rocminfo` output, device properties, wavefronts, LDS budgets — the
   simulator should *present as a GPU*, not just execute kernels.
3. **All three lab kinds** (rule 12): `python`, `cpp`, `terminal` — one
   device story across PyTorch, Triton, HIP C++ and the shell.
4. **Reachable**: by a learner through the platform, and ideally by CI for
   cheap per-commit checking.
5. **Multi-GPU** (rule 11): the multi-gpu-communication course needs at
   least two devices and counted transfers.

## The field

Considered on paper, not carried to the bake-off:

- **GPGPU-Sim / Accel-Sim** — cycle-level, mature, but models NVIDIA
  SASS/PTX; the curriculum's stack (HIP, rocminfo, gfx ISA) is AMD-shaped.
- **Multi2Sim** — historically important, effectively dormant.
- **Vortex** — a real RISC-V GPGPU in RTL; teaches hardware design, runs
  OpenCL via Verilator; wrong ISA and wrong altitude for these labs.

Carried to the bake-off — each got the same treatment: install and run a
small sample (vector add; a counted-work check where supported) on a
developer laptop (macOS arm64) and/or Linux via Docker, with verbatim logs
kept in [bakeoff/](../bakeoff/):

| Finalist | What it is |
|---|---|
| numba CUDA simulator | pure-Python kernel simulator (NVIDIA programming model) |
| PyTorch CPU + op counting | profiler-counted FLOPs/bytes on CPU |
| Triton interpreter | official `TRITON_INTERPRET=1` CPU interpreter |
| HIP-CPU | AMD's header-only CPU runtime for HIP C++ |
| MGPUSim | cycle-accurate multi-GPU AMD GCN3 simulator (Go, MIT) |
| gem5 (Vega model) | full-system research simulator booting real ROCm |
| rocjitsu | functional simulator of an AMD Instinct MI350X (gfx950/CDNA4): boots from a config file, serves `rocminfo` and PyTorch device properties, accepts `hipcc --offload-arch=gfx950` binaries, records instruction mixes, ships 1- and 2-GPU configs |

## Bake-off results

| Finalist | Sample ran? | Key finding |
|---|---|---|
| numba cudasim | yes (macOS) | pleasant install; NVIDIA model — wrong vendor shape; no device, no counters |
| torch-CPU counting | yes (macOS) | FLOP count == 2·N³ exactly — counted work proven; but no device presentation |
| Triton interpreter | no on macOS, yes on Linux | official and pdb-steppable; Linux-only wheels; Triton labs only |
| HIP-CPU | no on macOS, yes on Linux | needs C++17 parallel algorithms (Apple's libc++ lacks them); HIP labs only |
| MGPUSim | yes (macOS) | compiles and runs anywhere Go does; cycle-accurate and multi-GPU, but runs pre-built GCN3 kernel binaries — not a PyTorch/Triton host |
| gem5 Vega | not attempted (image inspected) | x86-only multi-GB image, source build, far-below-real-time speeds; research-grade |
| rocjitsu | yes (lab pod) | presents as a complete MI350X: `rocminfo` reports 256 CUs, PyTorch reports the device, HIP binaries load, instruction-mix records give counted work; 2-GPU config boots |

Per-candidate logs with exact commands and output: [bakeoff/](../bakeoff/).

## The pick: rocjitsu

Six of the seven finalists are *fragments*: each runs one language's labs
(or none) and none presents as a device. rocjitsu is the only candidate that
satisfies all five demands at once — one simulated MI350X that `rocminfo`,
PyTorch, Triton and hipcc-built HIP binaries all agree about, with
instruction-mix counting matching rule 10's counted-work currency, and a
two-GPU config for rule 11. The labs target it as
`amd-gpu/cdna4/gfx950/mi350x`.

**Pros**

- Complete-device presentation: device properties, `rocminfo`, the real
  ROCm user-space stack — lessons about interrogating a GPU work verbatim.
- Counted work is native: instruction-mix records, kernel launches, memory
  traffic — deterministic, assertable.
- One simulator for all three lab kinds; no per-language fragmentation.
- Multi-GPU configs exist (`*_2gpu`), opening the communication course.
- Config-file device definitions: the device a lab runs on is a committed,
  reviewable JSON, not a lab-author's assumption.

**Cons (flagged, with owners)**

- **The multi-GPU lab track is not enabled end-to-end yet.** The 2-GPU
  config boots, but the communication-library labs and the pod wiring on
  the platform aren't connected through it. This is the next block of work.
- **No timing truth.** It is functional, not cycle-accurate: it cannot rank
  two kernels by speed. The 24 performance-flavored lessons stay honest by
  asserting counted work and saying so in their readings; real-GPU
  extensions remain optional add-ons.
- **Pod-hosted, x86.** Learners reach it through the platform's lab pods,
  not a laptop `pip install`. For cheap per-commit checks, the CPU tier
  below covers the gap.
- **Single-vendor coupling** — accepted deliberately: the disciplines are
  shaped by AMD-stack job postings.

## The CPU tier stays — as the check layer

The bake-off's per-language fragments are kept for what they are good at:
cheap, laptop-and-CI verification of generated labs before anything reaches
a pod — the Triton interpreter for Triton labs, torch-CPU op counting for
PyTorch labs, HIP-CPU (on Linux) for HIP labs, recorded `rocminfo` output
for terminal labs. Same contract, two legs: CPU tier to check, rocjitsu to
run.

## Triage of the 815 labs

Classification by each lab's declared tools:
torch-CPU-checkable **586** · HIP **65** · Triton **58** · vLLM-engine
**48** · terminal/recorded **42** · comm-library **15** (9 naming the comm
library + 6 counted-transfer) · GPU-only math libraries needing stubs **7**
(rocBLAS, MIOpen, hipBLASLt, AITER — thin stubs or assert one level down).

Nothing on the four routes requires real silicon — counted-work assertions
were chosen to make that true. The honest degraded list: **24
performance-flavored lessons** (concentrated in gpu-architecture,
inference-engine-internals, kernel-tuning-and-triage) whose readings must
state that a simulator cannot rank implementations by speed, and **one
rocprof lab** that runs against recorded profiles — the strongest future
candidate for a `real-gpu` mark.

## Next

1. One lab from a live lesson running green on rocjitsu, end to end.
2. Enable the multi-GPU lab track (the flagged con above).
3. Wire the CPU tier into CI so generated labs are checked per commit.
