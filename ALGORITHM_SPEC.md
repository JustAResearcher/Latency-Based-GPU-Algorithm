# GPUx v0.1 — Algorithm Specification

**Status**: Draft for community review
**Target**: Replacement for Cuckaroo29 (C29) in Tari (XTM)
**Goal**: ASIC-resistant proof-of-work, GPU-native, low power

---

## 1. Constants

| Symbol | Value | Description |
|---|---|---|
| `STATE_LANES` | 32 | u64 lanes in working state (= 256 bytes) |
| `DAG_BYTES` | 2 GiB | DAG size for v0.1 (`2 * 1024^3`) |
| `DAG_QWORDS` | 268 435 456 | DAG entries (`DAG_BYTES / 8`) |
| `DAG_INDEX_MASK` | `DAG_QWORDS - 1` | Index mask (DAG_QWORDS is power of 2) |
| `SCRATCH_BYTES` | 16 KiB | Per-worker scratchpad |
| `SCRATCH_QWORDS` | 2048 | Scratchpad entries (`SCRATCH_BYTES / 8`) |
| `SCRATCH_MASK` | 2047 | Index mask |
| `EPOCH_BLOCKS` | 1024 | Blocks per epoch (~1.4 days at 120 s blocks) |
| `PROGRAM_OPS` | 256 | Operations per program |
| `ITERATIONS` | 64 | Times the program is run per nonce |

## 2. Cryptographic primitives

| Name | Used for |
|---|---|
| `BLAKE2b-256` | Final block hash (32-byte output) and program-seed derivation |
| `ChaCha20` | Pseudorandom stream for program generation and initial state |
| `Argon2id` (RFC 9106, v=0x13) | DAG generation per entry — see §4 |
| `AES-128 round` (single `AESENC`) | The `AES` opcode |

All primitives are standard:
- BLAKE2b is RFC 7693 (matches Tari's existing block-header hashing).
- ChaCha20 uses 256-bit key, 96-bit nonce, 32-bit counter (RFC 8439).
- Argon2id is RFC 9106 with version 0x13.
- AES round is the single round transformation `SubBytes → ShiftRows → MixColumns → AddRoundKey` (NIST FIPS-197).

## 3. State

The working state is `S[0..32]`, an array of 32 `u64` words, totaling 256 bytes.

The scratchpad is `M[0..2048]`, an array of 2048 `u64` words, totaling 16 KiB.

## 4. DAG generation (per epoch)

Given an `epoch_seed` (32-byte hash of the first block in the epoch), each
DAG entry is the first 8 bytes of an independent Argon2id call:

```
DAG[i] = argon2id(
    password = epoch_seed,
    salt     = LE64(i),                     # 8-byte little-endian index
    secret   = empty,
    ad       = empty,
    parallelism = 1,
    memory_kib  = 8,                        # 8 KiB working memory per call
    iterations  = 1,
    output_length = 8,                      # 8 bytes
    type     = Argon2id,
    version  = 0x13                         # RFC 9106
)
```

DAG entries are mutually independent — generation parallelizes across `i`.

**Generation cost** (epoch transition, one-time):
- Single CPU core: ~5 µs / qword × 268 M = ~22 minutes.
- Multi-core CPU (16 threads): ~1.5 minutes.
- GPU: ~10 seconds (33 M concurrent Argon2id calls).

**Recompute resistance**: A miner that drops the 2 GiB DRAM and tries to
recompute DAG entries on demand pays Argon2id-cost per access. With 3 277
DAG accesses per nonce, recompute cost is ~16 ms / nonce — three orders
of magnitude slower than reading from DRAM (~20 µs / nonce). This is the
mechanism that forces an ASIC into HBM/GDDR rather than on-die SRAM. See
`docs/DESIGN_RATIONALE.md` §3.3.

**Why these parameters**:
- `m_kib = 8`: minimum allowed by RFC 9106 (8 × parallelism). Per-call
  working memory of 8 KiB; multiplied by N parallel cores = N × 8 KiB
  total SRAM, still expensive in silicon at thousands of cores.
- `t_cost = 1`: one pass keeps verification fast (~5 µs / call).
- `output_length = 8`: one u64 per DAG entry; shorter outputs would still
  work but offer no benefit.

## 5. Program generation (per epoch)

Given the same `epoch_seed`:

```
program_seed = BLAKE2b(epoch_seed || "GPUX_PROGRAM_v0_1")
chacha = ChaCha20(key=program_seed, nonce=1, counter=0)
opcode_table = [12 entries by weight, expanded to 256 entries — see §6]

program = []
for i in 0..256:
    u32     = chacha.next_u32()                  # consume one 32-bit word
    op_idx  = u32 & 0xFF                          # 8 bits
    dst     = (u32 >> 8)  & 0x1F                  # 5 bits
    srcA    = (u32 >> 13) & 0x1F                  # 5 bits
    srcB    = (u32 >> 18) & 0x1F                  # 5 bits
    # bits 23..31 reserved, ignored in v0.1
    program.append(Op(opcode = opcode_table[op_idx], dst, srcA, srcB))
```

## 6. Opcode table

The opcode table maps 8-bit op index to opcode by weight. Each opcode appears `weight` times in the 256-entry table, in fixed lexicographic order (`ADD` first, then `SUB`, ...).

| ID | Name      | Weight | Semantics |
|----|-----------|--------|-----------|
| 0  | `ADD`     | 30     | `S[dst] = S[srcA] + S[srcB]` (mod 2⁶⁴) |
| 1  | `SUB`     | 20     | `S[dst] = S[srcA] - S[srcB]` (mod 2⁶⁴) |
| 2  | `MUL`     | 25     | `S[dst] = S[srcA] * S[srcB]` (mod 2⁶⁴) |
| 3  | `UMULHI`  | 10     | `S[dst] = ((u128)S[srcA] * (u128)S[srcB]) >> 64` |
| 4  | `XOR`     | 30     | `S[dst] = S[srcA] ^ S[srcB]` |
| 5  | `ROL`     | 25     | `S[dst] = rotate_left(S[srcA], S[srcB] & 63)` |
| 6  | `BSWAP`   | 8      | `S[dst] = byteswap64(S[srcA])` (srcB ignored) |
| 7  | `POPCNT`  | 8      | `S[dst] = popcount64(S[srcA])` (srcB ignored) |
| 8  | `DAGLOAD` | 50     | `S[dst] = DAG[S[srcA] & DAG_INDEX_MASK]` (srcB ignored) |
| 9  | `SCRATCH` | 30     | atomic swap-xor: `addr = mix(S[srcA]) & SCRATCH_MASK; tmp = M[addr]; M[addr] = tmp ^ S[srcB]; S[dst] = tmp` |
| 10 | `AES`     | 12     | `S[dst] = aes_round_pair(S[srcA], S[srcB])` — see §7 |
| 11 | `FFMA`    | 8      | `S[dst] = ffma_op(S[srcA], S[srcB])` — see §8 |

Total weight = 256. The opcode table is constant across all epochs.

### Weight rationale (one-liner each)
- `DAGLOAD` 20% — forces GDDR/HBM bandwidth, the GPU's home turf
- `SCRATCH` 12% — forces L1-equivalent cache; ~1 R-M-W per 8 ops
- INT ALU (ADD/SUB/MUL/XOR/ROL) 51% — bulk compute
- `UMULHI` 4% — 64×64→128 multiplier (silicon area in ASIC)
- `BSWAP/POPCNT` 6% — bit ops without arithmetic
- `AES` 5% — forces SubBytes S-box presence
- `FFMA` 3% — forces FP32 datapath (deterministic per IEEE-754)

## 7. AES round semantics (`AES`)

Two parallel AES single-round transforms over 8-byte halves of two 16-byte vectors:

```
let v_in   = bytes(S[srcA]) ++ bytes(S[srcB])           # 16 bytes, little-endian
let key    = bytes(S[srcB]) ++ bytes(S[srcA])           # 16 bytes (swap halves)
let v_out  = AES_round(v_in, key)                       # SubBytes ShiftRows MixColumns AddRoundKey
S[dst]     = u64_from_bytes(v_out[0..8])
```

`AES_round(state, key)` is the forward AES round per FIPS-197 §5.1, with `state` and `key` both being 16-byte arrays.

## 8. FFMA semantics (`FFMA`)

Single-precision fused multiply-add, deterministic (IEEE-754 binary32 FMA, round-to-nearest-even):

```
a_bits = (uint32_t)(S[srcA] & 0xFFFFFFFF)
b_bits = (uint32_t)(S[srcB] & 0xFFFFFFFF)
c_bits = (uint32_t)(S[srcB] >> 32)

a = bitcast<float>(a_bits)
b = bitcast<float>(b_bits)
c = bitcast<float>(c_bits)

# IEEE-754 binary32 FMA, round-to-nearest-even
# NaN inputs → quiet NaN with payload 0x7FC00000
result = ieee_fma_f32(a, b, c)

S[dst] = ((u64)bitcast<uint32_t>(result)) | ((u64)(S[srcA] >> 32) << 32)
```

**Determinism notes**:
- Compilers MUST NOT contract `a*b + c` to a non-fused multiply-add.
- NaN payloads are normalized to canonical quiet NaN (`0x7FC00000`).
- Subnormals are NOT flushed to zero. (`-ftz=false` on NVIDIA, default on AMD.)

CUDA: use `__fmaf_rn(a, b, c)` and clear NaN payloads via canonicalization.
CPU: use `fmaf(a, b, c)` (C99, requires hardware FMA — x86 with FMA3, ARM v8).

## 9. Per-nonce hashing function

Inputs: `header` (32 bytes), `nonce` (8 bytes, little-endian).

```
# 1. Initial state derivation
state_seed = BLAKE2b(header || nonce)                      # 32 bytes
chacha_init = ChaCha20(key=state_seed, nonce=2, counter=0)
for i in 0..32:
    S[i] = u64_from_bytes(chacha_init.next_8_bytes())     # 256 bytes total

# 2. Scratchpad initialization
for i in 0..2048:
    M[i] = u64_from_bytes(chacha_init.next_8_bytes())     # 16384 bytes

# 3. Run program 64 times
for iter in 0..64:
    for op in program:
        execute(op, S, M, DAG)

# 4. Scratchpad fold
fold[0..32] = [0u64; 32]
for i in 0..2048:
    fold[i & 31] ^= M[i]

# 5. Final hash
final_input = bytes(S[0..32]) || bytes(fold[0..32])       # 512 bytes
return BLAKE2b(final_input)                                 # 32 bytes
```

**Block hash** = the 32-byte BLAKE2b output. A nonce is valid if `block_hash <= target`.

## 10. Verification

Verification is identical to mining for a single nonce: O(PROGRAM_OPS × ITERATIONS) = ~16 384 ops, plus a few cryptographic primitives. On a CPU with cached DAG, this completes in ~1 ms. Without DAG cache, the cold path is ~30 ms (most of that loading 16k random bytes from the 2 GiB DAG).

For thin verifiers (no DAG cache): a "DAG witness" of the ~3000 DAG values touched can be supplied alongside the share, with a Merkle path to the per-epoch DAG root. (Merkle tree construction not specified in v0.1; out of scope until network adoption.)

## 11. Tari integration

Tari's existing block header is hashed with BLAKE2b-256. To use GPUx as a PoW algorithm:

```
header_digest = BLAKE2b-256(serialized_block_header_excluding_nonce)
block_hash    = GPUx(header_digest, nonce)
```

The `header_digest` becomes the 32-byte `header` input to GPUx §9.

Difficulty target and algorithm selection (Tari supports multi-algo) integrate at the consensus layer; out of scope for the algorithm spec.

## 12. Test vectors

See [`spec/test_vectors.h`](spec/test_vectors.h) for canonical KAT (known-answer tests). v0.1 ships:
- 1 fixed `(epoch_seed, header, nonce)` triple → expected `block_hash`
- DAG[0..16] expected values for a fixed epoch_seed
- Program[0..16] expected ops for a fixed epoch_seed

Reference implementation in [`spec/reference.c`](spec/reference.c) is the authority for any disputed semantics.

## 13. Open questions for v0.2

- **DAG growth**: should DAG_BYTES grow each epoch (Ethash-style)?
- **Per-program length variation**: fixed 256 ops vs randomly 192–320?
- **Algorithm rotation hooks**: governance mechanism to update opcode weights without hard fork?
- **Light verifier**: Merkle witness format and DAG root commitment?

These are deferred. v0.1 is intentionally minimal so testers can validate the core idea.

---

## Appendix A — Reference pseudocode for `execute(op, S, M, DAG)`

```c
void execute(Op op, uint64_t* S, uint64_t* M, const uint64_t* DAG) {
    uint64_t a = S[op.srcA];
    uint64_t b = S[op.srcB];
    uint64_t r = 0;

    switch (op.opcode) {
        case ADD:     r = a + b; break;
        case SUB:     r = a - b; break;
        case MUL:     r = a * b; break;
        case UMULHI:  r = mulhi64(a, b); break;
        case XOR:     r = a ^ b; break;
        case ROL:     r = rotl64(a, b & 63); break;
        case BSWAP:   r = bswap64(a); break;
        case POPCNT:  r = (uint64_t)popcount64(a); break;
        case DAGLOAD: r = DAG[a & DAG_INDEX_MASK]; break;
        case SCRATCH: {
            uint64_t addr = (a ^ (a >> 17) ^ (a >> 31)) & SCRATCH_MASK;
            r = M[addr];
            M[addr] = r ^ b;
            break;
        }
        case AES:     r = aes_round_pair(a, b); break;
        case FFMA:    r = ffma_op(a, b); break;
    }
    S[op.dst] = r;
}
```

The mix function for SCRATCH `a ^ (a>>17) ^ (a>>31)` is a cheap bit-distribution to prevent trivially predictable scratchpad addressing.
