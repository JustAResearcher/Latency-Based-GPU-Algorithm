# GPUx — Design Rationale and ASIC-Resistance Analysis

This document explains *why* GPUx looks the way it does. It is the case
for the spec, written for reviewers who already know what PoW is and
have seen at least a few previous "ASIC-resistant" attempts fail.

## 1. The historical record

ASIC resistance is a moving target. Almost every major attempt has lost.
Here is the score, before we make the case for GPUx:

| Algorithm        | Coin              | Status                              |
|------------------|-------------------|-------------------------------------|
| SHA-256          | Bitcoin           | ASIC-dominated by ~2014.            |
| Scrypt           | Litecoin/Dogecoin | ASIC-dominated by ~2014.            |
| X11 (chained)    | Dash              | ASIC-dominated by ~2016.            |
| Equihash 200,9   | Zcash             | Innosilicon Z9, ASIC by ~2018.      |
| Cryptonight v0–v8| Monero (early)    | Multiple ASIC waves, hard-forked.   |
| Ethash           | Ethereum          | Innosilicon E9 ASIC by 2022.        |
| ProgPoW          | (Proposed for ETH)| Bitmain claimed silicon; never adopted. |
| KawPoW           | Ravencoin         | ASIC-resistant ~3 years; FPGAs in 2023. |
| Cuckoo (C29/C32) | Grin, Tari        | Innosilicon G32-1800 ASIC mid-2019. |
| Cuckatoo32       | Grin              | ASICs exist (Innosilicon).          |
| RandomX          | Monero            | **Holding** since 2019. CPU-targeted.|
| X16R/X16S/X16RT  | Ravencoin (early) | ASIC by ~2020.                       |

The pattern: anything that becomes economically interesting and is *small,
homogeneous, or predictable* gets a custom chip within 12–24 months.

The only family that has held is **RandomX** — explicitly because its
"ASIC" is itself a small CPU, and a small CPU built today is *not* faster
or cheaper than a Ryzen.

GPUx applies that argument to GPUs.

## 2. The threat model

We assume:
- Attacker has $5–50 M of capital (consistent with Bitmain, Innosilicon,
  Canaan).
- Attacker can tape out one or two custom dies at TSMC 5–7 nm.
- Attacker has ~12 months and 3–5 senior chip engineers.
- Attacker's economic threshold is ~5–10× efficiency over GPUs at parity
  hashrate — below that, owning hashrate isn't worth the NRE.

Our goal isn't *prove* an ASIC is impossible. It is to make any practical
ASIC look indistinguishable from a GPU — same memory hierarchy, same
programmable instruction decoder, same SIMD compute width — at which
point its cost-per-hash floor is the same as a GPU.

If we succeed, GPU mining is the optimum and stays GPU-mineable.

## 3. The five anti-ASIC primitives

### 3.1 Random per-epoch programs

Every 1024 blocks (~1.4 days at Tari's ~120 s blocks) the algorithm
generates a fresh 256-op program from `VRF(prev_block_hash)`. The
program contains a different mix and order of opcodes each time.

**Why this hurts ASICs**: a custom datapath is fastest when the kernel is
fixed. If the kernel changes weekly, the ASIC must implement a
*programmable* instruction decoder, register file, and operand network —
which is exactly what a GPU has. ASIC dev cycles (12+ months) cannot
catch up to a 1.4-day epoch boundary.

**Why this is cheap on GPUs**: the program is 256 ops × 4 bytes = 1 KiB.
Loaded into constant memory once per epoch. No per-nonce overhead.

**Comparison to ProgPoW**: ProgPoW also varies per-epoch, but its inner
kernel was a fixed 50-iteration mix of the same five opcodes. ASIC
designers showed a fixed datapath could still implement it efficiently.
GPUx differs by:
- 12 distinct opcodes (vs ProgPoW's 5)
- Random *order* (ProgPoW used fixed unrolled iteration patterns)
- Different *register selection* per program (ProgPoW had stable register
  pressure)

### 3.2 Heterogeneous opcode mix

GPUx uses 12 opcodes spread across:
- INT ALU (ADD/SUB/MUL/XOR/ROL): 51% — bulk of compute
- 64×64→128 high-multiply (UMULHI): 4% — needs a real multiplier
- BSWAP/POPCNT: 6% — bit manipulation without arithmetic
- DAG load (DAGLOAD): 20% — random GDDR/HBM read
- Scratchpad R-M-W (SCRATCH): 12% — L1-equivalent cache RMW
- AES single round (AES): 5% — S-box + MixColumns
- IEEE-754 binary32 FMA (FFMA): 3% — FP datapath

**Why this hurts ASICs**: a fixed-function ASIC is most efficient when
all ops share datapath width and structure. A real 64-bit multiplier is
~30× the gate count of a 64-bit XOR. AES SubBytes is a 256-byte LUT (or
8-bit S-box circuit). FP32 FMA is a third silicon block. Including all
three forces silicon area that is mostly idle for any single op. A GPU's
SM already pays this cost — it's amortized across thousands of threads.

**Why this is cheap on GPUs**: NVIDIA SMs and AMD CUs already have all
six datapaths (INT64, FP32, AES is via LUT, etc.). No new hardware needed.

**Comparison to RandomX**: RandomX uses a similar idea — "include enough
heterogeneous ops that the silicon must be a CPU." We use the same
philosophy, restricted to ops that map cleanly to GPU SIMT execution.

### 3.3 2 GiB DAG with random dependent loads (Argon2id-generated)

DAG access is `DAGLOAD r_dst, r_src` where the load address is
`reg[r_src] mod DAG_QWORDS`. The address is data-dependent, so
prefetching needs the previous result.

**Each DAG entry is the output of an independent Argon2id call**
(RFC 9106, m_kib=8, t=1, p=1) seeded by the epoch seed and the index.
This costs ~5 µs per entry on CPU.

**Why Argon2id and not a fast PRG**: A naïve fast generator (e.g.,
ChaCha20-DAG) would let an ASIC drop the 2 GiB DRAM and recompute
entries on demand at ~6 ns each — roughly equal to a DRAM read,
defeating the "must have HBM/GDDR" argument. With Argon2id at ~50–500 ns
per entry on a dedicated silicon implementation, recompute becomes
**100–1000× more expensive** than reading from DRAM:

| Strategy | Per nonce (3 277 DAGLOADs) |
|---|---|
| Read DAG from HBM/GDDR | ~20 µs |
| Recompute via Argon2id (ASIC, optimal) | ~3.3 ms (165× slower) |

The Argon2id internal memory access pattern (8 KiB per call, data-dep
chained reads) also resists pure ALU shortcuts — the silicon needs to
include 8 KiB of fast SRAM per concurrent recompute, which doesn't
parallelize cheaply at the 16 K+ thread counts a competitive miner runs.

**Why this hurts ASICs end-to-end**: 2 GiB of HBM/GDDR is the dominant
BOM line on any flagship accelerator (an H100 HBM3 stack alone is
~$50–100). An ASIC competitive in throughput must include HBM-class
memory; the gate count is dominated by Argon2id silicon and the AES /
FP / multiplier datapaths required for the *mining* kernel (§3.5).
Per-card cost lands within 2–3× of a flagship GPU — not enough to
displace miners with already-paid-for cards.

**Why this is cheap on GPUs at mining time**: GDDR6X / HBM is what GPUs
already are. RTX 5090 has 1.7 TB/s memory bandwidth. With 20% DAGLOAD
ops × 64 iters × 256 ops/program × 8 bytes = ~26 KiB of DAG traffic
per nonce. At 1.25 MH/s that's ~32 GB/s — well under the GPU's
bandwidth ceiling. Argon2id is run *only at epoch-transition time*
(once per ~1.4 days) and parallelizes across all DAG indices.

**Generation cost** (one-time, per epoch):
- Single CPU core: ~22 minutes for 2 GiB
- Multi-core CPU (16 threads): ~1.5–9 minutes (varies by OpenMP runtime)
- GPU (RTX 5090 measured): **32.5 seconds** (256 K threads × 1024 batches; each thread 8 KiB working memory in global)

**Comparison to Ethash**: Ethash is also DAG-based but with a *fixed*
access pattern (4 reads per iter, 64 iters, deterministic mix) AND a
fast (Keccak-based) DAG generator. Both properties make the recompute
shortcut viable, which is why E9 ASICs work. GPUx breaks both with
Argon2id-DAG generation and random + dependent access at mining time.

### 3.4 Per-thread scratchpad with R-M-W

Each nonce gets its own 16 KiB scratchpad. The SCRATCH op reads, XORs
with another register, and writes back atomically (to *its own*
scratchpad, no cross-thread contention).

**Why this hurts ASICs**: 16 KiB × N threads = 16 N KiB of SRAM. To
match a 5090's 16 384 concurrent threads, that's 256 MiB of on-die SRAM
— more than the L3 of a flagship CPU. Or off-die in DRAM, but then
RMW latency tanks throughput. A GPU's L1 cache absorbs this naturally:
the scratchpad fits in L1 and stays there for the duration of the
nonce.

**Why this is cheap on GPUs**: L1 hit rate ≈ 100% for the scratchpad
(it's smaller than L1), so RMW cost ≈ a few cycles per op.

### 3.5 IEEE-754 binary32 FMA for FP determinism

The `FFMA` op interprets register lanes as float32 and does
`fma(a, b, c)` per IEEE-754 binary32, round-to-nearest-even. NaN
payloads are canonicalized to `0x7FC00000`.

**Why this hurts ASICs**: An IEEE-compliant FMA unit is ~10k gates of
fp32 logic that can't be omitted or polynomial-approximated. It's a
distinct silicon block from the integer ALU. ASIC designers have to
include it whether or not most ops use it.

**Why this is cheap on GPUs**: Every modern GPU (NVIDIA, AMD, Intel)
ships with FP32 FMA already. CUDA's `__fmaf_rn` is bit-exact across SM
architectures.

**Why we don't use sin/cos/exp/log/rsqrt**: those are *not* bit-exact
across vendors, sometimes not even across NVIDIA architectures. They'd
break consensus. FMA is the strongest deterministic FP primitive.

## 4. Cost model: how many transistors does an ASIC cost?

Rough silicon-area accounting for one nonce-worker (one "thread"):

| Component                    | ASIC area (approximate)          |
|------------------------------|----------------------------------|
| 32 × u64 register file       | ~2k bits × 8 ports = ~30k gates  |
| 64-bit ALU (ADD/SUB/XOR/...) | ~50k gates                       |
| 64-bit multiplier (MUL+HI)   | ~150k gates                      |
| 64-bit rotate (variable)     | ~5k gates                        |
| AES round (LUT + MC)         | ~30k gates                       |
| FP32 FMA                     | ~80k gates                       |
| Programmable opcode decoder  | ~20k gates                       |
| L1 cache controller (16 KiB) | ~100k gates + 128 kbit SRAM      |
| HBM/GDDR controller          | shared, big                      |
| **Per-worker subtotal**      | **~450k gates + 128 kbit SRAM**  |

For comparison, a single Bitcoin SHA-256 ASIC core is ~30k gates and no
SRAM. GPUx per-worker is ~15× the area.

To match an RTX 5090's ~16 k concurrent workers, the ASIC needs:
- 16 k × 450 k gates = 7.2 G gates of compute logic
- 16 k × 16 KiB = 256 MiB of on-die SRAM
- 1.7 TB/s of off-die memory bandwidth (HBM3-class)

A 5 nm chip can fit ~70 G gates (H100 die size), so the gate count is
feasible *if you build a chip the size of a GPU*. The SRAM is the
expensive part — 256 MiB of SRAM is roughly the size of an H100's L2
cache. And HBM3 stacks are the highest-margin component on any
accelerator.

**Conclusion**: a competitive GPUx ASIC has the same silicon BOM as a
GPU. Per-card cost lands within 2–3× of a flagship GPU. At parity cost,
the ASIC's only advantage is removing things a GPU has but doesn't need
(graphics output, raster units), which is maybe 10–15% area. That is
not enough to displace miners with already-paid-for GPUs.

## 5. What we are NOT trying to do

- **Make the algorithm formally provable as ASIC-resistant.** Nobody can
  do this. Anything reduces to silicon eventually. The claim is "the
  ASIC has to look like a GPU," which is much weaker than "no ASIC
  exists."
- **Beat RandomX on CPU-resistance.** RandomX is x86-shaped on purpose
  to keep CPUs competitive. GPUx is GPU-shaped on purpose to keep
  GPUs competitive. They are different markets.
- **Match Bitcoin's verifier cheapness.** GPUx verify is ~0.5–1 ms per
  share with a warm DAG. SHA-256 verify is ~100 ns. We pay this cost
  to get ASIC resistance. For block-rate verification (one verify per
  block) the cost is invisible.

## 6. Open questions / hostile review checklist

These are the failure modes a hostile reviewer should be looking for:

1. **FP32 cross-vendor determinism.** We assume `__fmaf_rn` /
   `fmaf(a,b,c)` is bit-exact across NVIDIA Ampere/Ada/Hopper/Blackwell,
   AMD RDNA2/3/4, and Intel Arc. Needs explicit per-arch validation
   before mainnet. The KAT verify command catches this on launch.
2. **Compiler reordering of FMA.** `-ffp-contract=fast` or NVCC
   `--use_fast_math` can replace separate multiply+add with FMA, or
   vice versa, breaking determinism. Spec mandates strict mode; build
   system enforces.
3. **DAG cache attacks.** v0.1.5 mitigates this with Argon2id-generated
   DAG entries (see §3.3). The recompute shortcut now costs ~165× a DRAM
   read instead of ~equal cost. We still want hostile review of whether
   a smarter ASIC pipeline (e.g., partial recompute with caching) could
   close the gap below the threshold. RFC 9106 Argon2id is broadly
   considered ASIC-resistant by itself, which is the second line of
   defense.
4. **Program degenerate cases.** What if a generated program happens to
   do mostly trivial ops? At 256 ops with weighted draw, the worst-case
   variance is bounded but not formally zero. Deeper statistical
   analysis pending.
5. **Tariff against CPUs.** GPUx is unminable on CPUs because of the
   2 GiB DAG random-access (CPU memory bandwidth ~50 GB/s vs GPU
   1.5 TB/s) and the SCRATCH RMW pattern (CPU L1 is per-core, not
   shared, so per-thread 16 KiB doesn't scale). Intentional — we don't
   want a CPU vs GPU race because GPUs win.

## 7. Roadmap to mainnet

| Phase | Goal | Status |
|------|------|------|
| v0.1   | Spec, reference + CUDA, RTX 5090 baseline (ChaCha20-DAG)        | ✓ done |
| v0.1.5 | Argon2id-DAG (recompute resistance), reference + KAT regenerated | ✓ done |
| v0.1.5 | GPU mining still passes KAT (DAG generated CPU-side, uploaded)   | ✓ done |
| v0.2   | GPU Argon2id port (cuts epoch transition from minutes to seconds) | ✓ done — 32.5 s on RTX 5090 |
| v0.2   | Cross-arch determinism on NVIDIA (5 archs)                       | community testing |
| v0.2   | Cross-vendor on AMD/Intel (OpenCL impl)                          | not started |
| v0.3   | Optimized CUDA mining kernel (warp-coop DAG, shmem scratchpad)   | post-testing |
| v0.3   | Light verifier (Merkle DAG witness)                              | post-testing |
| v0.3   | Tari multi-algo integration patch                                | post-testing |
| v0.4   | Tari testnet deployment, monitor for ASIC presence               | gated on v0.3 |
| v1.0   | Mainnet flag-day vote in Tari governance                          | gated on v0.4 |

## 8. Comparison summary

| | Ethash | ProgPoW | RandomX | Cuckaroo29 | GPUx v0.1 |
|---|---|---|---|---|---|
| Memory | 4 GB (growing) | 4 GB (growing) | 2 GB scratchpad | minimal | 2 GB DAG + 16 KiB/thread |
| Random program | ✗ | per-epoch | per-program | ✗ | per-epoch (1024 blocks) |
| Heterogeneous ops | ✗ | 5 ops | ~30 ops | graph trim | 12 ops |
| FP datapath | ✗ | partial | ✗ | ✗ | IEEE-754 FMA |
| ASIC status | E9 (2022) | never deployed | none | G32 (2019) | (untested) |
| Target hardware | GPU | GPU | CPU | GPU | GPU |
| Verify cost | ~1 ms | ~1 ms | ~10 ms | ~100 ms | ~0.5 ms |

We sit closest to RandomX-but-for-GPUs. The bet is the same:
GPU-shape forever, because making a non-GPU mine this is paying GPU
prices for silicon that does less.
