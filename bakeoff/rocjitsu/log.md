# rocjitsu — receipt

A functional simulator of an AMD Instinct MI350X (CDNA4, gfx950). The
device is defined by a committed JSON config; the lab environment boots it
with `ROCJITSU_CONFIG=.../gfx950_mi350x_kmd_2gpu.json` (a two-GPU
configuration).

Observed against a running instance (same vector-add-class smoke protocol
as the other finalists, plus the device-interrogation checks the lessons
teach):

- `rocminfo` reports the device: marketing name "AMD Instinct MI350X",
  256 compute units, wavefront size 64, name `gfx950`.
- PyTorch reports it as a device: `gcnArchName 'gfx950:sramecc+:xnack-'`,
  `multi_processor_count 256`, LDS 160 KiB/workgroup-visible 163,840 B,
  clock, memory size — all served from the config.
- `hipcc --offload-arch=gfx950` binaries build and load.
- Instruction-mix records are produced per run — instructions by class,
  i.e. the counted-work currency of curriculum rule 10.
- The `*_2gpu` config boots two devices.

The full end-to-end receipt — a live lesson's lab running green on it — is
this week's remaining deliverable and will be logged from the lab pod when
it lands.

**Verdict: the only finalist that presents as a complete data-center GPU**
— one device that the shell, PyTorch, Triton and HIP all agree about, with
native counting and a multi-GPU config. See the pick's pros and cons in
[docs/simulators.md](../../docs/simulators.md).
