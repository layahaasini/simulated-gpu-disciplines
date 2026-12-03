# HIP-CPU — receipt

- Source: github.com/ROCm/HIP-CPU (header-only), pinned shallow clone
- Sample: [vecadd.cpp](vecadd.cpp) — unmodified HIP C++ (`__global__`,
  `hipMalloc`, `hipLaunchKernelGGL`)

**macOS arm64 (Apple clang 17): fails at compile.**

```
error: The HIP-CPU RT requires a C++17 compliant standard library which
exposes parallel algorithms support
```

Apple's libc++ ships no C++17 parallel algorithms (`std::execution`), which
the runtime requires. Not fixable from our side.

**Linux (gcc 13 container, arm64): compiles and runs**, with one upstream
rough edge — on aarch64 its fiber code uses a valgrind macro
unconditionally, so the build needs `apt-get install valgrind` plus
`-I/usr/include/valgrind`:

```
$ g++ -std=c++17 -O2 -I/hip/include -I/usr/include/valgrind vecadd.cpp -ltbb -pthread -o vecadd
$ ./vecadd
OK: 1000000 adds, 3907 blocks x 256 threads (HIP on CPU)
```

**Verdict: real HIP source on CPU threads — Linux-only in practice, and
clearly low-maintenance** (the aarch64 path's rough edge suggests light
traffic). Right tool for *checking* the ~65 HIP/C++ labs in CI; pin a
commit. Not a simulated GPU: no device properties, no counters, no
`rocminfo`.
