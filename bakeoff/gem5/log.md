# gem5 (Vega GPU model) — receipt

- Checked: the project's own GPU Docker image, without pulling it:

```
$ docker manifest inspect ghcr.io/gem5/gcn-gpu:latest
platforms: ['amd64']            # x86 only — no arm64 build
```

- The documented path is: multi-gigabyte x86 image, a from-source gem5 build
  (tens of minutes to hours), ROCm inside the simulated system, and
  simulation speeds orders of magnitude below real time. Published
  validation work reports large memory-system errors against real hardware
  (e.g. ~88% bandwidth error vs a Vega 20 in the project's own accuracy
  studies).

**Verdict: research-grade depth, not a lab floor.** It boots a real ROCm
stack and reports true microarchitectural counters, which makes it a
candidate for an *advanced architecture elective* later — and disqualifies
it as the thing 815 freshman labs run on: x86-only, heavyweight, and slow.
Not carried further in this round; no sample program attempted beyond the
image inspection above.
