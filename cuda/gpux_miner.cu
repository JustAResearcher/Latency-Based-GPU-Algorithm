/* GPUx v0.1 — host driver for the CUDA kernel.
 *
 * Usage:
 *   gpux_miner verify          # GPU == reference, fails on mismatch
 *   gpux_miner bench [seconds] # measure hashrate (default 30 s)
 *   gpux_miner info            # print device info and exit
 *
 * Build:
 *   nvcc -O2 -arch=sm_80 -o gpux_miner gpux_miner.cu \
 *        gpux_kernel.cu \
 *        ../spec/gpux.c ../spec/blake2b.c ../spec/chacha20.c ../spec/aes_round.c
 */

#include <cuda_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

extern "C" {
    #include "../spec/gpux.h"
    #include "../spec/test_vectors.h"
}

/* Match the kernel-side struct layout. */
struct DeviceOp {
    uint8_t opcode;
    uint8_t dst;
    uint8_t srcA;
    uint8_t srcB;
};

/* Forward decls for kernels in gpux_kernel.cu */
extern "C" {
__global__ void gpux_hash_kernel(
    const uint8_t* header, uint64_t base_nonce, uint32_t num_nonces,
    const DeviceOp* program, const uint64_t* dag,
    uint64_t* scratchpad_pool, uint8_t* result_hashes);

__global__ void gpux_dag_kernel(
    const uint8_t* epoch_seed, uint64_t* dag_out,
    uint64_t start_block, uint32_t num_blocks);
}

#define CUDA_CHECK(x) do { \
    cudaError_t _e = (x); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        exit(2); \
    } \
} while(0)

static double now_sec() {
    using namespace std::chrono;
    return duration<double>(high_resolution_clock::now().time_since_epoch()).count();
}

static void print_hex(const char* prefix, const uint8_t* p, size_t n) {
    printf("%s", prefix);
    for (size_t i = 0; i < n; i++) printf("%02x", p[i]);
    printf("\n");
}

/* ---- Build DeviceOp[] from gpux_program ---- */
static void program_to_device(const gpux_program* src, DeviceOp* dst) {
    for (int i = 0; i < GPUX_PROGRAM_OPS; i++) {
        dst[i].opcode = src->op[i].opcode;
        dst[i].dst    = src->op[i].dst;
        dst[i].srcA   = src->op[i].srcA;
        dst[i].srcB   = src->op[i].srcB;
    }
}

/* ---- DAG: generate on GPU using Argon2id ----
 * Each thread computes one DAG entry via Argon2id(epoch_seed, salt=LE64(idx)).
 * Working memory: 8 KiB per thread in global, batched. */

#include "argon2_device.cuh"

static void generate_dag_gpu(uint64_t* d_dag, const uint8_t epoch_seed[32]) {
    /* Decide batch size based on free VRAM (DAG already allocated by caller). */
    size_t free_b = 0, total_b = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    /* Reserve ~256 MiB for safety/scratchpad/etc. */
    size_t budget = (free_b > (size_t)256 * 1024 * 1024) ? free_b - (size_t)256 * 1024 * 1024 : free_b / 2;
    /* Each thread needs 8 KiB working memory. */
    const size_t per_thread = (size_t)A2_M_BLOCKS * A2_BLOCK_BYTES;
    uint32_t batch = (uint32_t)(budget / per_thread);
    /* Cap and round to power-friendly size. */
    if (batch > (uint32_t)262144) batch = 262144;     /* up to 256K threads/launch */
    if (batch < (uint32_t)8192)   batch = 8192;
    batch = (batch / 256) * 256;

    uint8_t* d_seed = nullptr;
    uint8_t* d_workmem = nullptr;
    CUDA_CHECK(cudaMalloc(&d_seed, 32));
    CUDA_CHECK(cudaMemcpy(d_seed, epoch_seed, 32, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&d_workmem, (size_t)batch * per_thread));

    fprintf(stderr, "[dag] generating 2 GiB DAG on GPU (Argon2id, batch=%u, workmem=%.1f MiB)...\n",
            batch, batch * (per_thread / (1024.0 * 1024.0)));
    double t0 = now_sec();

    const int tpb = 64;
    for (uint64_t base = 0; base < GPUX_DAG_QWORDS; base += batch) {
        uint64_t end = base + batch;
        if (end > GPUX_DAG_QWORDS) end = GPUX_DAG_QWORDS;
        uint32_t n = (uint32_t)(end - base);
        int blocks = (n + tpb - 1) / tpb;
        gpux_dag_argon2_kernel<<<blocks, tpb>>>(d_seed, d_dag, d_workmem, base, n);
        CUDA_CHECK(cudaGetLastError());
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    double t1 = now_sec();
    fprintf(stderr, "[dag] generated in %.2f s (%.0f MB/s effective)\n",
            t1 - t0, (GPUX_DAG_BYTES / (1024.0 * 1024.0)) / (t1 - t0));

    cudaFree(d_seed);
    cudaFree(d_workmem);
}

/* ============================================================
 *  COMMAND: verify — GPU produces same hash as reference
 * ============================================================ */
static int cmd_verify() {
    /* Use the canonical KAT inputs */
    const uint8_t* epoch_seed = KAT_EPOCH_SEED;
    const uint8_t* header     = KAT_HEADER;
    const uint64_t nonce_base = KAT_NONCE;

    /* Generate program (host) */
    gpux_program prog;
    gpux_generate_program(&prog, epoch_seed);
    DeviceOp ops[GPUX_PROGRAM_OPS];
    program_to_device(&prog, ops);

    /* Allocate device buffers */
    DeviceOp* d_program = nullptr;
    CUDA_CHECK(cudaMalloc(&d_program, sizeof(ops)));
    CUDA_CHECK(cudaMemcpy(d_program, ops, sizeof(ops), cudaMemcpyHostToDevice));

    uint8_t* d_header = nullptr;
    CUDA_CHECK(cudaMalloc(&d_header, 32));
    CUDA_CHECK(cudaMemcpy(d_header, header, 32, cudaMemcpyHostToDevice));

    fprintf(stderr, "[verify] allocating 2 GiB DAG on GPU...\n");
    uint64_t* d_dag = nullptr;
    CUDA_CHECK(cudaMalloc(&d_dag, GPUX_DAG_BYTES));
    generate_dag_gpu(d_dag, epoch_seed);

    /* Run 5 nonces (matching KAT) */
    const uint32_t N = 5;
    uint64_t* d_scratchpad = nullptr;
    CUDA_CHECK(cudaMalloc(&d_scratchpad, (size_t)N * GPUX_SCRATCH_BYTES));
    uint8_t* d_hashes = nullptr;
    CUDA_CHECK(cudaMalloc(&d_hashes, (size_t)N * 32));

    int tpb = 64;
    int blocks = (N + tpb - 1) / tpb;
    fprintf(stderr, "[verify] running %u nonces on GPU...\n", N);
    gpux_hash_kernel<<<blocks, tpb>>>(d_header, nonce_base, N, d_program, d_dag,
                                       d_scratchpad, d_hashes);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    uint8_t hashes[N][32];
    CUDA_CHECK(cudaMemcpy(hashes, d_hashes, sizeof(hashes), cudaMemcpyDeviceToHost));

    int fails = 0;
    for (uint32_t i = 0; i < N; i++) {
        if (memcmp(hashes[i], KAT_BLOCK_HASHES[i], 32) != 0) {
            fails++;
            fprintf(stderr, "[verify] FAIL nonce+%u\n", i);
            print_hex("  got:  ", hashes[i], 32);
            print_hex("  want: ", KAT_BLOCK_HASHES[i], 32);
        } else {
            fprintf(stderr, "[verify] PASS nonce+%u\n", i);
        }
    }

    cudaFree(d_program); cudaFree(d_header); cudaFree(d_dag);
    cudaFree(d_scratchpad); cudaFree(d_hashes);

    fprintf(stderr, "\n%s -- %d failure(s)\n", fails ? "FAIL" : "PASS", fails);
    return fails ? 1 : 0;
}

/* ============================================================
 *  COMMAND: bench — measure hashrate
 * ============================================================ */
struct DeviceInfo {
    int  index;
    char name[256];
    int  major, minor;
    int  sm_count;
    size_t total_mem;
};

static DeviceInfo get_device_info(int dev) {
    DeviceInfo di{};
    di.index = dev;
    cudaDeviceProp p{};
    CUDA_CHECK(cudaGetDeviceProperties(&p, dev));
    snprintf(di.name, sizeof(di.name), "%s", p.name);
    di.major = p.major;
    di.minor = p.minor;
    di.sm_count = p.multiProcessorCount;
    di.total_mem = p.totalGlobalMem;
    return di;
}

static int cmd_bench(double seconds) {
    int dev = 0;
    CUDA_CHECK(cudaSetDevice(dev));
    DeviceInfo di = get_device_info(dev);
    fprintf(stderr, "[bench] device: %s (sm_%d%d, %d SMs, %.1f GiB)\n",
            di.name, di.major, di.minor, di.sm_count,
            di.total_mem / (1024.0 * 1024.0 * 1024.0));

    /* Use canonical inputs */
    const uint8_t* epoch_seed = KAT_EPOCH_SEED;
    const uint8_t* header     = KAT_HEADER;
    uint64_t nonce_base = KAT_NONCE;

    gpux_program prog;
    gpux_generate_program(&prog, epoch_seed);
    DeviceOp ops[GPUX_PROGRAM_OPS];
    program_to_device(&prog, ops);

    DeviceOp* d_program = nullptr;
    CUDA_CHECK(cudaMalloc(&d_program, sizeof(ops)));
    CUDA_CHECK(cudaMemcpy(d_program, ops, sizeof(ops), cudaMemcpyHostToDevice));

    uint8_t* d_header = nullptr;
    CUDA_CHECK(cudaMalloc(&d_header, 32));
    CUDA_CHECK(cudaMemcpy(d_header, header, 32, cudaMemcpyHostToDevice));

    uint64_t* d_dag = nullptr;
    CUDA_CHECK(cudaMalloc(&d_dag, GPUX_DAG_BYTES));
    generate_dag_gpu(d_dag, epoch_seed);

    /* Pick batch size: scale with SM count, but cap by available VRAM minus DAG.
     * Each nonce costs 16 KiB scratchpad + 32 B output. */
    size_t free_b = 0, total_b = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    /* Reserve 256 MiB for safety */
    size_t budget = (free_b > (size_t)256 * 1024 * 1024) ? free_b - (size_t)256 * 1024 * 1024 : free_b / 2;
    size_t per_nonce = GPUX_SCRATCH_BYTES + 32;
    uint32_t batch = (uint32_t)(budget / per_nonce);
    /* Round down to a multiple of 256 (TPB-friendly) */
    batch = (batch / 256) * 256;
    /* Cap at something reasonable */
    if (batch > 65536) batch = 65536;
    if (batch < 256)   batch = 256;
    fprintf(stderr, "[bench] batch = %u nonces (~%.1f MiB scratchpad)\n",
            batch, batch * (GPUX_SCRATCH_BYTES / (1024.0 * 1024.0)));

    uint64_t* d_scratchpad = nullptr;
    CUDA_CHECK(cudaMalloc(&d_scratchpad, (size_t)batch * GPUX_SCRATCH_BYTES));
    uint8_t* d_hashes = nullptr;
    CUDA_CHECK(cudaMalloc(&d_hashes, (size_t)batch * 32));

    /* Warmup */
    fprintf(stderr, "[bench] warmup...\n");
    int tpb = 64;
    int gridb = (batch + tpb - 1) / tpb;
    gpux_hash_kernel<<<gridb, tpb>>>(d_header, nonce_base, batch, d_program, d_dag,
                                      d_scratchpad, d_hashes);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    nonce_base += batch;

    /* Timed loop */
    fprintf(stderr, "[bench] running %.0f s ...\n", seconds);
    double t_start = now_sec();
    double t_end   = t_start + seconds;
    uint64_t nonces_done = 0;
    int batches_done = 0;
    while (now_sec() < t_end) {
        gpux_hash_kernel<<<gridb, tpb>>>(d_header, nonce_base, batch, d_program, d_dag,
                                          d_scratchpad, d_hashes);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        nonces_done += batch;
        batches_done++;
        nonce_base += batch;

        double elapsed = now_sec() - t_start;
        double hps     = (double)nonces_done / elapsed;
        fprintf(stderr, "\r[bench] %6.1f s  %llu nonces  %.2f H/s",
                elapsed, (unsigned long long)nonces_done, hps);
        fflush(stderr);
    }
    double total_t = now_sec() - t_start;
    double hps = (double)nonces_done / total_t;
    fprintf(stderr, "\n[bench] FINAL: %llu nonces in %.2f s = %.2f H/s\n",
            (unsigned long long)nonces_done, total_t, hps);

    /* JSON for community submission */
    printf("{\n");
    printf("  \"device\": \"%s\",\n", di.name);
    printf("  \"compute_capability\": \"sm_%d%d\",\n", di.major, di.minor);
    printf("  \"sm_count\": %d,\n", di.sm_count);
    printf("  \"vram_gib\": %.2f,\n", di.total_mem / (1024.0 * 1024.0 * 1024.0));
    printf("  \"algorithm\": \"GPUx-v0.1\",\n");
    printf("  \"batch_size\": %u,\n", batch);
    printf("  \"threads_per_block\": %d,\n", tpb);
    printf("  \"duration_s\": %.2f,\n", total_t);
    printf("  \"nonces\": %llu,\n", (unsigned long long)nonces_done);
    printf("  \"hashrate_hps\": %.2f\n", hps);
    printf("}\n");

    cudaFree(d_program); cudaFree(d_header); cudaFree(d_dag);
    cudaFree(d_scratchpad); cudaFree(d_hashes);
    return 0;
}

/* ============================================================
 *  COMMAND: info
 * ============================================================ */
static int cmd_info() {
    int n = 0;
    CUDA_CHECK(cudaGetDeviceCount(&n));
    printf("CUDA devices: %d\n", n);
    for (int i = 0; i < n; i++) {
        DeviceInfo di = get_device_info(i);
        printf("  [%d] %s  sm_%d%d  %d SMs  %.1f GiB\n",
               di.index, di.name, di.major, di.minor, di.sm_count,
               di.total_mem / (1024.0 * 1024.0 * 1024.0));
    }
    return 0;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <verify | bench [seconds] | info>\n", argv[0]);
        return 1;
    }
    std::string cmd = argv[1];
    if      (cmd == "verify") return cmd_verify();
    else if (cmd == "info")   return cmd_info();
    else if (cmd == "bench") {
        double s = (argc >= 3) ? atof(argv[2]) : 30.0;
        return cmd_bench(s);
    }
    fprintf(stderr, "Unknown command '%s'\n", cmd.c_str());
    return 1;
}
