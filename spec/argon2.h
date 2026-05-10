/* Argon2id (RFC 9106) — minimal reference for GPUx DAG generation.
 * Tested against the argon2 CLI for our parameter regime.
 * Public domain. */
#ifndef GPUX_ARGON2_H
#define GPUX_ARGON2_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Compute Argon2id (version 0x13).
 *   out, out_len:  output buffer (out_len in [4, 2^32-1])
 *   pwd, pwd_len:  password
 *   salt, salt_len: salt (>= 8 bytes)
 *   m_kib:         memory cost in KiB (>= 8 * parallelism)
 *   t_cost:        time cost / iterations (>= 1)
 *   parallelism:   degree of parallelism (>= 1; reference impl handles p=1 only)
 *
 * Returns 0 on success, nonzero on parameter error. */
int argon2id(uint8_t* out, size_t out_len,
             const void* pwd, size_t pwd_len,
             const void* salt, size_t salt_len,
             uint32_t m_kib, uint32_t t_cost, uint32_t parallelism);

#ifdef __cplusplus
}
#endif
#endif
