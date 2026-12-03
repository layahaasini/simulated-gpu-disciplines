# MGPUSim — receipt

- Platform: macOS arm64, Go 1.27 (`brew install go`)
- Source: github.com/sarchlab/mgpusim (MIT), `amd/samples/vectoradd`
- Run (first build compiles the whole simulator; afterwards it's instant):

```
$ go run . -width 1024 -verify
Monitoring simulation with http://localhost:32776
.../amd/benchmarks/amdappsdk/vectoradd/vectoradd.go:184: Passed!
```

**Verdict: real AMD GCN3 cycle simulation, portable, multi-GPU — but it
executes pre-built GPU kernel binaries, not learner code.** It compiled and
ran first try on an arm64 laptop (the only cycle-accurate candidate that
did), models multiple GPUs, and even serves a live monitoring dashboard.
The catch for these labs: workloads are Go programs driving prebuilt GCN3
kernels from its benchmark suite — there is no path from a learner's
PyTorch/Triton/HIP source to it. Strong option for a future
architecture/multi-GPU elective; not the lab floor.
