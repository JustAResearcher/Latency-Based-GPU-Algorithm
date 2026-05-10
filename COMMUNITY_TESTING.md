# GPUx v0.1 — Community Testing Guide

Thanks for helping test GPUx. Your numbers determine whether this algorithm
ships into Tari. Two things we need:

1. **Correctness** — the GPU produces hashes that match the reference C
   implementation, bit-exact. (This is automated; you just run a verify
   command.)
2. **Hashrate / power** — how fast is your GPU, and at what wall power.
   Especially interested in multi-vendor coverage: NVIDIA RTX 30/40/50,
   AMD RDNA2/3/4, Intel Arc.

---

## 1. Prerequisites

| OS | Required |
|---|---|
| Windows 10/11 | NVIDIA driver 545+, CUDA Toolkit 13.x, Visual Studio 2022 BuildTools |
| Linux (Ubuntu 22+ / Arch / etc.) | NVIDIA driver 545+, CUDA Toolkit 13.x, gcc 9+ |
| HiveOS | Same as Linux. CUDA toolkit must be installed (`apt install nvidia-cuda-toolkit` or follow NVIDIA docs). |

Currently NVIDIA-only (CUDA). OpenCL build for AMD/Intel is on the roadmap;
check back for v0.2 if you have an AMD card.

VRAM requirement: **3 GiB minimum** (2 GiB DAG + 256 MiB scratchpad pool +
overhead). Cards with 4+ GiB are recommended.

---

## 2. Get the code

```bash
git clone https://github.com/tari-project/gpux.git    # placeholder URL
cd gpux
```

(Until the repo is published, ask in #gpux-testing on Discord.)

---

## 3. Run the benchmark

### Windows (PowerShell)

```powershell
.\bench\run_bench.ps1 -Seconds 60
```

This will:
1. Build `gpux_miner.exe` if missing.
2. Run `verify` to confirm correctness (5 KAT nonces match reference).
3. Run `bench` for 60 seconds and write a JSON to `bench\results\`.

If `verify` fails, **stop**. Don't submit results — file an issue with
your GPU/driver instead. Likely cause: FP32 non-determinism on your arch.

### Linux

```bash
./bench/run_bench.sh -t 60
```

### Multi-GPU machines

```bash
./bench/run_bench.sh -t 60 -d 0   # GPU index 0
./bench/run_bench.sh -t 60 -d 1
```

### What gets measured

- Hashrate (H/s)
- Batch size (nonces resident in VRAM at once)
- Threads per block (kernel config)
- Duration

We compute hashrate as `nonces_completed / wall_time`. No correction for
DAG generation or warmup; bench loop only counts steady-state work.

---

## 4. Submit your result

Each run creates a JSON file at `bench/results/<GPU-NAME>-<timestamp>.json`.
For now there are two channels:

**(a) GitHub issue** *(once the repo is up)*:
[https://github.com/tari-project/gpux-testing/issues](https://github.com/tari-project/gpux-testing/issues)

Open a new issue, paste the JSON file contents, and add:
- Your wall power reading (kill-a-watt or PCIe sensor — see §5)
- Ambient temperature (rough — "21 °C garage" is fine)
- Any non-default tuning (clock offsets, power limit, etc.)

**(b) Discord** `#gpux-testing` channel on the Tari Discord:
Drop the JSON contents in a code block, with your power reading.

### Minimum submission: a runnable JSON

The harness produces all needed fields. If you can't run the harness for
some reason, please at least provide:
- GPU model
- Driver version
- Hashrate
- Verify result (pass/fail)

---

## 5. Power measurement (optional but very welcome)

We care about **H/W** (efficiency), not just raw hashrate. The headline
metric is hashes per joule.

### Wall power (best)
A kill-a-watt or smart plug at the system wall plug. Subtract idle:
```
mining_power = wall_during_mining - wall_idle
hashes_per_watt = hashrate / mining_power
```

### GPU-only power (acceptable)
NVIDIA: `nvidia-smi --query-gpu=power.draw --format=csv -l 1` while bench
is running. Take the median of the steady-state samples.
AMD: `rocm-smi --showpower`.

Add a `power_watts` field to your JSON or note in the issue.

### Why we care
The whole pitch of GPUx is "GPUs already exist; ASICs would have to look
like GPUs to mine this efficiently." If our power numbers are bad
relative to existing memory-hard PoWs (RandomX, Ethash, Cuckaroo) the
pitch weakens.

---

## 6. Troubleshooting

### `cuda error: no kernel image is available for execution on the device`
Your GPU's compute capability isn't included in the prebuilt arches. Open
`cuda/build.bat` (Win) or `cuda/Makefile` (Linux) and add your GPU's arch
to `GPU_ARCH`. NVIDIA arches in current code: sm_80, 86, 89, 90, 120.

### `cl.exe not found` on Windows
You need Visual Studio 2022 BuildTools (or full VS 2022). The default path
is `C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\...`.
If you have it elsewhere, set the `VCVARS` environment variable:
```cmd
set VCVARS=D:\VS\BuildTools\VC\Auxiliary\Build\vcvars64.bat
build.bat
```

### `verify` FAILS
This is a real bug, not user error. Either the GPU has FP32 non-determinism
on FFMA, or there's a silicon defect, or there's a kernel bug. Please file
an issue with:
- GPU model
- Driver version
- The `got` vs `want` lines from `verify` output

### Hashrate seems too low / GPU not at 100%
Likely scratchpad pool is too small to saturate the GPU. Increase batch
size manually (currently auto-tuned to ~free VRAM minus 256 MiB). Submit
the result anyway — we want to know.

### "Out of memory" on a 4 GiB card
GPUx v0.1 needs 2 GiB DAG + at least 256 MiB scratchpad pool. Free GPU
memory before running. If you only have 4 GiB and another process eats
1 GiB+, this won't fit. v0.2 may add a "small DAG" mode.

---

## 7. What we do with the data

Aggregate results feed into:
- Multi-vendor determinism check (no FP32 surprises across NVIDIA archs)
- H/W efficiency curves (do mid-range cards beat flagships per watt?)
- Cross-architecture sanity (does the algo behave linearly with SM count?)
- Anomaly detection (is one card 10x off? — bug, ASIC prototype, or both?)

Aggregated, anonymized H/s vs power data will be published. Individual
submitter handles can be omitted on request.

---

## 8. Bug reports

Anything off-spec, performance pathological, or genuinely confusing — file
an issue. The algorithm is in v0.1, the kernel is in v0.1, neither is
final. Flag it before mainnet.

Thanks again for testing.
