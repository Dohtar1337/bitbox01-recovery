/*
 * pbkdf2_gpu.h - Public C API for GPU-accelerated PBKDF2-SHA512
 * BitBox01 Password Recovery V4
 *
 * This header defines the interface between Python (ctypes) and the CUDA library.
 * All functions use C linkage for ctypes compatibility.
 */

#ifndef PBKDF2_GPU_H
#define PBKDF2_GPU_H

#include <stdint.h>
#include <stddef.h>

#ifdef _WIN32
  #define GPU_API __declspec(dllexport)
#else
  #define GPU_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* ── Error codes ─────────────────────────────────────────────────────── */
#define GPU_OK              0
#define GPU_ERR_NO_DEVICE   1
#define GPU_ERR_CUDA        2
#define GPU_ERR_MEMORY      3
#define GPU_ERR_INVALID     4

/* ── GPU info ────────────────────────────────────────────────────────── */
typedef struct {
    char name[256];
    int  compute_major;
    int  compute_minor;
    int  cuda_cores;        /* SM count * cores per SM (approximate) */
    size_t total_memory;    /* bytes */
    size_t free_memory;     /* bytes */
    int  max_threads_per_block;
    int  multiprocessor_count;
} GpuInfo;

/*
 * gpu_get_device_count - Get number of CUDA devices
 * Returns: number of devices, 0 if no CUDA support
 */
GPU_API int gpu_get_device_count(void);

/*
 * gpu_get_device_info - Get info about a specific GPU
 * device_id: GPU index (0-based)
 * info: output struct
 * Returns: GPU_OK or error code
 */
GPU_API int gpu_get_device_info(int device_id, GpuInfo* info);

/* ── BitBox01 full chain: passwords → seeds ──────────────────────────── */
/*
 * gpu_bitbox_derive_seeds
 *
 * Performs the complete BitBox01 PBKDF2 chain on GPU:
 *   1. App-level:    PBKDF2-SHA512(password, "Digital Bitbox", 20480) → 64B stretched
 *   2. Hex-encode:   stretched → 128-char hex string
 *   3. Device-level: PBKDF2-SHA512(backup_hex, "mnemonic" + stretched_hex, 2048) → 64B seed
 *
 * Parameters:
 *   passwords      - Array of null-terminated password strings
 *   num_passwords  - Number of passwords
 *   backups        - Array of null-terminated backup hex strings
 *   num_backups    - Number of backup strings
 *   seeds_out      - Output buffer: num_passwords * num_backups * 64 bytes
 *                    Layout: seeds_out[(pwd_idx * num_backups + backup_idx) * 64 .. +64]
 *   device_id      - GPU device index (0 for first GPU)
 *
 * Returns: GPU_OK or error code
 */
GPU_API int gpu_bitbox_derive_seeds(
    const char** passwords,
    int          num_passwords,
    const char** backups,
    int          num_backups,
    uint8_t*     seeds_out,
    int          device_id
);

/* ── Low-level: standalone PBKDF2 batch ──────────────────────────────── */
/*
 * gpu_pbkdf2_sha512_batch
 *
 * Generic PBKDF2-SHA512 batch computation.
 *
 * Parameters:
 *   passwords      - Array of byte buffers (password data)
 *   password_lens  - Length of each password
 *   salts          - Array of byte buffers (salt data)
 *   salt_lens      - Length of each salt
 *   num_entries    - Number of (password, salt) pairs
 *   iterations     - PBKDF2 iteration count
 *   dk_len         - Derived key length (must be <= 64 for SHA-512)
 *   output         - Output buffer: num_entries * dk_len bytes
 *   device_id      - GPU device index
 *
 * Returns: GPU_OK or error code
 */
GPU_API int gpu_pbkdf2_sha512_batch(
    const uint8_t** passwords,
    const int*      password_lens,
    const uint8_t** salts,
    const int*      salt_lens,
    int             num_entries,
    int             iterations,
    int             dk_len,
    uint8_t*        output,
    int             device_id
);

#ifdef __cplusplus
}
#endif

#endif /* PBKDF2_GPU_H */
