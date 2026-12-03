# Simulator bake-off

Hands-on evaluation behind the pick in [docs/simulators.md](../docs/simulators.md).
Every finalist gets the same treatment: try to run a small sample program —
a vector add plus, where the platform supports it, a counted-work check —
on a developer laptop (macOS arm64, Python 3.11) and/or Linux via Docker,
and keep the verbatim log. A failed install is a result, not a gap: these
labs must run on learners' machines and in CI, so "does it install in a
minute" is a first-class criterion.

| Candidate | What it is | Receipt |
|---|---|---|
| numba CUDA simulator | NVIDIA-flavored kernel simulator in Python | [numba-cudasim/](numba-cudasim/) |
| PyTorch CPU + op counting | the counted-work tier for PyTorch labs | [torch-cpu/](torch-cpu/) |
| Triton interpreter | official CPU interpreter for Triton kernels | [triton-interpreter/](triton-interpreter/) |
| HIP-CPU | AMD's header-only CPU runtime for HIP C++ | [hip-cpu/](hip-cpu/) |
| MGPUSim | cycle-accurate multi-GPU AMD GCN3 simulator (Go) | [mgpusim/](mgpusim/) |
| gem5 (Vega GPU model) | full-system research simulator running real ROCm | [gem5/](gem5/) |
| rocjitsu | functional simulator of an AMD Instinct MI350X — the incumbent the platform's lab pods already run | [rocjitsu/](rocjitsu/) |

Each folder holds the sample program (where one was written) and `log.md`
with the exact commands, output, and the verdict line.
