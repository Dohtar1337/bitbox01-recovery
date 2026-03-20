/*
 * pbkdf2_gpu.cu - GPU-accelerated PBKDF2-HMAC-SHA512 for BitBox01 recovery
 * =========================================================================
 *
 * Implements the full BitBox01 PBKDF2 chain on NVIDIA GPUs:
 *   Step 1: PBKDF2-SHA512(password, "Digital Bitbox", 20480 rounds) → 64B
 *   Step 2: hex-encode → 128-char ASCII string
 *   Step 3: PBKDF2-SHA512(backup_hex, "mnemonic" + stretched_hex, 2048 rounds) → 64B seed
 *
 * Each CUDA thread processes one (password, backup) pair independently.
 * No shared memory dependencies between threads → perfect GPU parallelism.
 *
 * Compatible with CUDA compute capability 5.0+ (Maxwell and newer).
 *
 * Build:
 *   nvcc -O3 -shared -Xcompiler -fPIC -o libpbkdf2_gpu.so pbkdf2_gpu.cu  (Linux)
 *   nvcc -O3 -shared -o pbkdf2_gpu.dll pbkdf2_gpu.cu                      (Windows)
 */

#include <stdio.h>
#include <string.h>
#include <cuda_runtime.h>
#include "pbkdf2_gpu.h"

/* ═══════════════════════════════════════════════════════════════════════
 * SHA-512 Implementation (FIPS 180-4)
 * ═══════════════════════════════════════════════════════════════════════ */

/* SHA-512 block size and digest size */
#define SHA512_BLOCK_SIZE  128
#define SHA512_DIGEST_SIZE  64

/* SHA-512 initial hash values (first 64 bits of fractional parts of
   square roots of first 8 primes) */
__device__ __constant__ uint64_t SHA512_H0[8] = {
    0x6a09e667f3bcc908ULL, 0xbb67ae8584caa73bULL,
    0x3c6ef372fe94f82bULL, 0xa54ff53a5f1d36f1ULL,
    0x510e527fade682d1ULL, 0x9b05688c2b3e6c1fULL,
    0x1f83d9abfb41bd6bULL, 0x5be0cd19137e2179ULL
};

/* SHA-512 round constants (first 64 bits of fractional parts of
   cube roots of first 80 primes) */
__device__ __constant__ uint64_t SHA512_K[80] = {
    0x428a2f98d728ae22ULL, 0x7137449123ef65cdULL, 0xb5c0fbcfec4d3b2fULL, 0xe9b5dba58189dbbcULL,
    0x3956c25bf348b538ULL, 0x59f111f1b605d019ULL, 0x923f82a4af194f9bULL, 0xab1c5ed5da6d8118ULL,
    0xd807aa98a3030242ULL, 0x12835b0145706fbeULL, 0x243185be4ee4b28cULL, 0x550c7dc3d5ffb4e2ULL,
    0x72be5d74f27b896fULL, 0x80deb1fe3b1696b1ULL, 0x9bdc06a725c71235ULL, 0xc19bf174cf692694ULL,
    0xe49b69c19ef14ad2ULL, 0xefbe4786384f25e3ULL, 0x0fc19dc68b8cd5b5ULL, 0x240ca1cc77ac9c65ULL,
    0x2de92c6f592b0275ULL, 0x4a7484aa6ea6e483ULL, 0x5cb0a9dcbd41fbd4ULL, 0x76f988da831153b5ULL,
    0x983e5152ee66dfabULL, 0xa831c66d2db43210ULL, 0xb00327c898fb213fULL, 0xbf597fc7beef0ee4ULL,
    0xc6e00bf33da88fc2ULL, 0xd5a79147930aa725ULL, 0x06ca6351e003826fULL, 0x142929670a0e6e70ULL,
    0x27b70a8546d22ffcULL, 0x2e1b21385c26c926ULL, 0x4d2c6dfc5ac42aedULL, 0x53380d139d95b3dfULL,
    0x650a73548baf63deULL, 0x766a0abb3c77b2a8ULL, 0x81c2c92e47edaee6ULL, 0x92722c851482353bULL,
    0xa2bfe8a14cf10364ULL, 0xa81a664bbc423001ULL, 0xc24b8b70d0f89791ULL, 0xc76c51a30654be30ULL,
    0xd192e819d6ef5218ULL, 0xd69906245565a910ULL, 0xf40e35855771202aULL, 0x106aa07032bbd1b8ULL,
    0x19a4c116b8d2d0c8ULL, 0x1e376c085141ab53ULL, 0x2748774cdf8eeb99ULL, 0x34b0bcb5e19b48a8ULL,
    0x391c0cb3c5c95a63ULL, 0x4ed8aa4ae3418acbULL, 0x5b9cca4f7763e373ULL, 0x682e6ff3d6b2b8a3ULL,
    0x748f82ee5defb2fcULL, 0x78a5636f43172f60ULL, 0x84c87814a1f0ab72ULL, 0x8cc702081a6439ecULL,
    0x90befffa23631e28ULL, 0xa4506cebde82bde9ULL, 0xbef9a3f7b2c67915ULL, 0xc67178f2e372532bULL,
    0xca273eceea26619cULL, 0xd186b8c721c0c207ULL, 0xeada7dd6cde0eb1eULL, 0xf57d4f7fee6ed178ULL,
    0x06f067aa72176fbaULL, 0x0a637dc5a2c898a6ULL, 0x113f9804bef90daeULL, 0x1b710b35131c471bULL,
    0x28db77f523047d84ULL, 0x32caab7b40c72493ULL, 0x3c9ebe0a15c9bebcULL, 0x431d67c49c100d4cULL,
    0x4cc5d4becb3e42b6ULL, 0x597f299cfc657e2aULL, 0x5fcb6fab3ad6faecULL, 0x6c44198c4a475817ULL
};

/* Bit manipulation macros */
#define ROTR64(x, n)  (((x) >> (n)) | ((x) << (64 - (n))))
#define SHR64(x, n)   ((x) >> (n))
#define CH(x, y, z)   (((x) & (y)) ^ (~(x) & (z)))
#define MAJ(x, y, z)  (((x) & (y)) ^ ((x) & (z)) ^ ((y) & (z)))
#define SIGMA0(x)      (ROTR64(x, 28) ^ ROTR64(x, 34) ^ ROTR64(x, 39))
#define SIGMA1(x)      (ROTR64(x, 14) ^ ROTR64(x, 18) ^ ROTR64(x, 41))
#define sigma0(x)      (ROTR64(x,  1) ^ ROTR64(x,  8) ^ SHR64(x, 7))
#define sigma1(x)      (ROTR64(x, 19) ^ ROTR64(x, 61) ^ SHR64(x, 6))

/* Big-endian byte load/store for 64-bit */
__device__ __forceinline__ uint64_t load_be64(const uint8_t* p) {
    return ((uint64_t)p[0] << 56) | ((uint64_t)p[1] << 48) |
           ((uint64_t)p[2] << 40) | ((uint64_t)p[3] << 32) |
           ((uint64_t)p[4] << 24) | ((uint64_t)p[5] << 16) |
           ((uint64_t)p[6] <<  8) | ((uint64_t)p[7]);
}

__device__ __forceinline__ void store_be64(uint8_t* p, uint64_t v) {
    p[0] = (uint8_t)(v >> 56); p[1] = (uint8_t)(v >> 48);
    p[2] = (uint8_t)(v >> 40); p[3] = (uint8_t)(v >> 32);
    p[4] = (uint8_t)(v >> 24); p[5] = (uint8_t)(v >> 16);
    p[6] = (uint8_t)(v >>  8); p[7] = (uint8_t)(v);
}

/* SHA-512 context (per-thread, in registers/local memory) */
typedef struct {
    uint64_t state[8];
    uint8_t  buffer[SHA512_BLOCK_SIZE];
    uint64_t total_len;  /* total bytes processed */
    int      buf_len;    /* bytes in buffer */
} Sha512Ctx;

/* Initialize SHA-512 context */
__device__ void sha512_init(Sha512Ctx* ctx) {
    #pragma unroll
    for (int i = 0; i < 8; i++)
        ctx->state[i] = SHA512_H0[i];
    ctx->total_len = 0;
    ctx->buf_len = 0;
}

/* Process one 128-byte block */
__device__ void sha512_transform(uint64_t state[8], const uint8_t block[128]) {
    uint64_t W[80];
    uint64_t a, b, c, d, e, f, g, h;

    /* Load message schedule W[0..15] from block */
    #pragma unroll
    for (int i = 0; i < 16; i++)
        W[i] = load_be64(block + i * 8);

    /* Expand message schedule W[16..79] */
    #pragma unroll
    for (int i = 16; i < 80; i++)
        W[i] = sigma1(W[i-2]) + W[i-7] + sigma0(W[i-15]) + W[i-16];

    /* Initialize working variables */
    a = state[0]; b = state[1]; c = state[2]; d = state[3];
    e = state[4]; f = state[5]; g = state[6]; h = state[7];

    /* 80 rounds */
    #pragma unroll
    for (int i = 0; i < 80; i++) {
        uint64_t T1 = h + SIGMA1(e) + CH(e, f, g) + SHA512_K[i] + W[i];
        uint64_t T2 = SIGMA0(a) + MAJ(a, b, c);
        h = g; g = f; f = e; e = d + T1;
        d = c; c = b; b = a; a = T1 + T2;
    }

    /* Add to hash state */
    state[0] += a; state[1] += b; state[2] += c; state[3] += d;
    state[4] += e; state[5] += f; state[6] += g; state[7] += h;
}

/* Update SHA-512 with data */
__device__ void sha512_update(Sha512Ctx* ctx, const uint8_t* data, int len) {
    ctx->total_len += len;

    /* If we have buffered data, try to fill a block */
    if (ctx->buf_len > 0) {
        int fill = SHA512_BLOCK_SIZE - ctx->buf_len;
        if (len < fill) {
            memcpy(ctx->buffer + ctx->buf_len, data, len);
            ctx->buf_len += len;
            return;
        }
        memcpy(ctx->buffer + ctx->buf_len, data, fill);
        sha512_transform(ctx->state, ctx->buffer);
        data += fill;
        len -= fill;
        ctx->buf_len = 0;
    }

    /* Process full blocks */
    while (len >= SHA512_BLOCK_SIZE) {
        sha512_transform(ctx->state, data);
        data += SHA512_BLOCK_SIZE;
        len -= SHA512_BLOCK_SIZE;
    }

    /* Buffer remaining */
    if (len > 0) {
        memcpy(ctx->buffer, data, len);
        ctx->buf_len = len;
    }
}

/* Finalize SHA-512 and produce digest */
__device__ void sha512_final(Sha512Ctx* ctx, uint8_t digest[64]) {
    /* Pad: append 0x80, then zeros, then 128-bit big-endian length */
    uint64_t total_bits = ctx->total_len * 8;

    uint8_t pad = 0x80;
    sha512_update(ctx, &pad, 1);

    uint8_t zero = 0x00;
    while (ctx->buf_len != 112)  /* 128 - 16 = 112 */
        sha512_update(ctx, &zero, 1);

    /* Length is < 2^64 for our use case, so high 8 bytes are 0 */
    uint8_t len_bytes[16];
    memset(len_bytes, 0, 8);
    store_be64(len_bytes + 8, total_bits);
    sha512_update(ctx, len_bytes, 16);

    /* Output digest */
    #pragma unroll
    for (int i = 0; i < 8; i++)
        store_be64(digest + i * 8, ctx->state[i]);
}

/* Convenience: hash data in one call */
__device__ void sha512_hash(const uint8_t* data, int len, uint8_t digest[64]) {
    Sha512Ctx ctx;
    sha512_init(&ctx);
    sha512_update(&ctx, data, len);
    sha512_final(&ctx, digest);
}


/* ═══════════════════════════════════════════════════════════════════════
 * HMAC-SHA512 Implementation (RFC 2104)
 * ═══════════════════════════════════════════════════════════════════════ */

#define HMAC_IPAD 0x36
#define HMAC_OPAD 0x5c

typedef struct {
    Sha512Ctx inner_ctx;   /* Pre-initialized with ipad XOR key */
    Sha512Ctx outer_ctx;   /* Pre-initialized with opad XOR key */
} HmacSha512Ctx;

/* Initialize HMAC context with key */
__device__ void hmac_sha512_init(HmacSha512Ctx* ctx, const uint8_t* key, int key_len) {
    uint8_t key_block[SHA512_BLOCK_SIZE];
    uint8_t ipad_block[SHA512_BLOCK_SIZE];
    uint8_t opad_block[SHA512_BLOCK_SIZE];

    /* If key > block size, hash it first */
    if (key_len > SHA512_BLOCK_SIZE) {
        sha512_hash(key, key_len, key_block);
        key_len = SHA512_DIGEST_SIZE;
    } else {
        memcpy(key_block, key, key_len);
    }

    /* Zero-pad key to block size */
    if (key_len < SHA512_BLOCK_SIZE)
        memset(key_block + key_len, 0, SHA512_BLOCK_SIZE - key_len);

    /* XOR key with ipad and opad */
    #pragma unroll
    for (int i = 0; i < SHA512_BLOCK_SIZE; i++) {
        ipad_block[i] = key_block[i] ^ HMAC_IPAD;
        opad_block[i] = key_block[i] ^ HMAC_OPAD;
    }

    /* Pre-process inner and outer contexts */
    sha512_init(&ctx->inner_ctx);
    sha512_update(&ctx->inner_ctx, ipad_block, SHA512_BLOCK_SIZE);

    sha512_init(&ctx->outer_ctx);
    sha512_update(&ctx->outer_ctx, opad_block, SHA512_BLOCK_SIZE);
}

/* Update HMAC with data */
__device__ void hmac_sha512_update(HmacSha512Ctx* ctx, const uint8_t* data, int len) {
    sha512_update(&ctx->inner_ctx, data, len);
}

/* Finalize HMAC and produce MAC */
__device__ void hmac_sha512_final(HmacSha512Ctx* ctx, uint8_t mac[64]) {
    uint8_t inner_digest[SHA512_DIGEST_SIZE];
    sha512_final(&ctx->inner_ctx, inner_digest);
    sha512_update(&ctx->outer_ctx, inner_digest, SHA512_DIGEST_SIZE);
    sha512_final(&ctx->outer_ctx, mac);
}

/* Convenience: HMAC in one call */
__device__ void hmac_sha512(const uint8_t* key, int key_len,
                            const uint8_t* data, int data_len,
                            uint8_t mac[64]) {
    HmacSha512Ctx ctx;
    hmac_sha512_init(&ctx, key, key_len);
    hmac_sha512_update(&ctx, data, data_len);
    hmac_sha512_final(&ctx, mac);
}


/* ═══════════════════════════════════════════════════════════════════════
 * PBKDF2-HMAC-SHA512 Implementation (RFC 2898)
 * ═══════════════════════════════════════════════════════════════════════ */

/*
 * PBKDF2 with dkLen <= 64 (single block, i=1).
 * This covers our use case (dklen=64 for SHA-512).
 *
 * DK = T1 where T1 = U1 ^ U2 ^ ... ^ Uc
 * U1 = HMAC(password, salt || INT32BE(1))
 * Uj = HMAC(password, U_{j-1})
 */
__device__ void pbkdf2_sha512(
    const uint8_t* password, int password_len,
    const uint8_t* salt,     int salt_len,
    int iterations,
    uint8_t output[64]
) {
    uint8_t U[SHA512_DIGEST_SIZE];    /* Current U_j */
    uint8_t T[SHA512_DIGEST_SIZE];    /* Running XOR (T = U1 ^ U2 ^ ... ^ Uc) */

    /* ── Precompute HMAC key schedule ──
     * Since the password (HMAC key) is the same for all iterations,
     * we can precompute the inner/outer key-padded states once.
     */
    uint8_t key_block[SHA512_BLOCK_SIZE];
    uint8_t ipad_key[SHA512_BLOCK_SIZE];
    uint8_t opad_key[SHA512_BLOCK_SIZE];

    if (password_len > SHA512_BLOCK_SIZE) {
        sha512_hash(password, password_len, key_block);
        password_len = SHA512_DIGEST_SIZE;
    } else {
        memcpy(key_block, password, password_len);
    }
    if (password_len < SHA512_BLOCK_SIZE)
        memset(key_block + password_len, 0, SHA512_BLOCK_SIZE - password_len);

    #pragma unroll
    for (int i = 0; i < SHA512_BLOCK_SIZE; i++) {
        ipad_key[i] = key_block[i] ^ HMAC_IPAD;
        opad_key[i] = key_block[i] ^ HMAC_OPAD;
    }

    /* Precompute the SHA-512 state after processing ipad_key and opad_key.
     * These states are reused for every HMAC call in the PBKDF2 loop. */
    Sha512Ctx ipad_base, opad_base;
    sha512_init(&ipad_base);
    sha512_update(&ipad_base, ipad_key, SHA512_BLOCK_SIZE);
    sha512_init(&opad_base);
    sha512_update(&opad_base, opad_key, SHA512_BLOCK_SIZE);

    /* ── U1 = HMAC(password, salt || INT32BE(1)) ── */
    {
        /* Inner hash: H(ipad_key || salt || 0x00000001) */
        Sha512Ctx inner = ipad_base;  /* copy precomputed state */
        sha512_update(&inner, salt, salt_len);
        uint8_t block_num[4] = {0x00, 0x00, 0x00, 0x01};
        sha512_update(&inner, block_num, 4);
        uint8_t inner_digest[SHA512_DIGEST_SIZE];
        sha512_final(&inner, inner_digest);

        /* Outer hash: H(opad_key || inner_digest) */
        Sha512Ctx outer = opad_base;  /* copy precomputed state */
        sha512_update(&outer, inner_digest, SHA512_DIGEST_SIZE);
        sha512_final(&outer, U);
    }

    /* T = U1 */
    memcpy(T, U, SHA512_DIGEST_SIZE);

    /* ── U2 through Uc ── */
    for (int j = 1; j < iterations; j++) {
        /* Uj = HMAC(password, U_{j-1}) */
        uint8_t new_U[SHA512_DIGEST_SIZE];

        /* Inner: H(ipad_key || U_{j-1}) */
        Sha512Ctx inner = ipad_base;
        sha512_update(&inner, U, SHA512_DIGEST_SIZE);
        uint8_t inner_digest[SHA512_DIGEST_SIZE];
        sha512_final(&inner, inner_digest);

        /* Outer: H(opad_key || inner_digest) */
        Sha512Ctx outer = opad_base;
        sha512_update(&outer, inner_digest, SHA512_DIGEST_SIZE);
        sha512_final(&outer, new_U);

        memcpy(U, new_U, SHA512_DIGEST_SIZE);

        /* T ^= Uj (byte-safe, no strict-aliasing violation) */
        #pragma unroll
        for (int k = 0; k < SHA512_DIGEST_SIZE; k++)
            T[k] ^= U[k];
    }

    memcpy(output, T, SHA512_DIGEST_SIZE);
}


/* ═══════════════════════════════════════════════════════════════════════
 * Hex encoding (device function)
 * ═══════════════════════════════════════════════════════════════════════ */

__device__ __constant__ char HEX_CHARS[16] = {
    '0','1','2','3','4','5','6','7','8','9','a','b','c','d','e','f'
};

__device__ void hex_encode(const uint8_t* data, int len, char* hex_out) {
    for (int i = 0; i < len; i++) {
        hex_out[i * 2]     = HEX_CHARS[(data[i] >> 4) & 0x0F];
        hex_out[i * 2 + 1] = HEX_CHARS[data[i] & 0x0F];
    }
    hex_out[len * 2] = '\0';
}


/* ═══════════════════════════════════════════════════════════════════════
 * BitBox01 Combined Kernel
 *
 * Each thread handles one (password_index, backup_index) pair.
 * Grid: num_passwords * num_backups threads total.
 * ═══════════════════════════════════════════════════════════════════════ */

/* Maximum password length we support */
#define MAX_PASSWORD_LEN  128
/* Maximum backup hex length (backup hex is always 128 chars for 64 bytes but allow extra) */
#define MAX_BACKUP_LEN    256
/* Stretched hex is always 128 chars + null */
#define STRETCHED_HEX_LEN 129
/* "mnemonic" prefix */
#define MNEMONIC_PREFIX_LEN 8
/* Max salt for device-level: "mnemonic" (8) + stretched_hex (128) = 136 */
#define MAX_DEVICE_SALT_LEN 140

/* App-level salt: "Digital Bitbox" */
__device__ __constant__ uint8_t APP_SALT[] = {
    'D','i','g','i','t','a','l',' ','B','i','t','b','o','x'
};
#define APP_SALT_LEN 14

/* Device-level salt prefix: "mnemonic" */
__device__ __constant__ uint8_t DEVICE_SALT_PREFIX[] = {
    'm','n','e','m','o','n','i','c'
};

/*
 * Kernel: Full BitBox01 PBKDF2 chain
 *
 * d_passwords: flat buffer of passwords, each MAX_PASSWORD_LEN+1 bytes (null-terminated)
 * d_pwd_lens:  actual length of each password
 * d_backups:   flat buffer of backup hex strings, each MAX_BACKUP_LEN+1 bytes
 * d_bkp_lens:  actual length of each backup
 * d_seeds_out: output buffer, (num_passwords * num_backups * 64) bytes
 * num_passwords: number of passwords
 * num_backups:   number of backups
 */
__global__ void kernel_bitbox_derive(
    const uint8_t* d_passwords,
    const int*     d_pwd_lens,
    const uint8_t* d_backups,
    const int*     d_bkp_lens,
    uint8_t*       d_seeds_out,
    int            num_passwords,
    int            num_backups
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int total_tasks = num_passwords * num_backups;
    if (tid >= total_tasks) return;

    int pwd_idx = tid / num_backups;
    int bkp_idx = tid % num_backups;

    /* ── Load password ── */
    const uint8_t* pwd = d_passwords + pwd_idx * (MAX_PASSWORD_LEN + 1);
    int pwd_len = d_pwd_lens[pwd_idx];

    /* ── Step 1: App-level PBKDF2 ──
     * PBKDF2-SHA512(password, "Digital Bitbox", 20480 rounds) → 64 bytes */
    uint8_t stretched[64];
    pbkdf2_sha512(pwd, pwd_len, APP_SALT, APP_SALT_LEN, 20480, stretched);

    /* ── Step 2: Hex-encode stretched key → 128-char string ── */
    char stretched_hex[STRETCHED_HEX_LEN];
    hex_encode(stretched, 64, stretched_hex);

    /* ── Step 3: Build device-level salt = "mnemonic" + stretched_hex ── */
    uint8_t device_salt[MAX_DEVICE_SALT_LEN];
    memcpy(device_salt, DEVICE_SALT_PREFIX, MNEMONIC_PREFIX_LEN);
    memcpy(device_salt + MNEMONIC_PREFIX_LEN, stretched_hex, 128);
    int device_salt_len = MNEMONIC_PREFIX_LEN + 128;  /* 8 + 128 = 136 */

    /* ── Load backup hex ── */
    const uint8_t* backup = d_backups + bkp_idx * (MAX_BACKUP_LEN + 1);
    int backup_len = d_bkp_lens[bkp_idx];

    /* ── Device-level PBKDF2 ──
     * PBKDF2-SHA512(backup_hex_as_utf8, "mnemonic" + stretched_hex_as_utf8, 2048) → 64 bytes */
    uint8_t seed[64];
    pbkdf2_sha512(backup, backup_len, device_salt, device_salt_len, 2048, seed);

    /* ── Store seed in output buffer ── */
    int out_offset = (pwd_idx * num_backups + bkp_idx) * 64;
    memcpy(d_seeds_out + out_offset, seed, 64);
}

/*
 * Kernel: Generic PBKDF2 batch (for standalone use)
 * Each thread processes one (password, salt) pair.
 */
__global__ void kernel_pbkdf2_batch(
    const uint8_t* d_passwords,
    const int*     d_pwd_lens,
    const uint8_t* d_salts,
    const int*     d_salt_lens,
    uint8_t*       d_output,
    int            num_entries,
    int            iterations,
    int            dk_len
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_entries) return;

    const uint8_t* pwd  = d_passwords + tid * (MAX_PASSWORD_LEN + 1);
    int pwd_len = d_pwd_lens[tid];
    const uint8_t* salt = d_salts + tid * (MAX_BACKUP_LEN + 1);
    int salt_len = d_salt_lens[tid];

    uint8_t result[64];
    pbkdf2_sha512(pwd, pwd_len, salt, salt_len, iterations, result);

    memcpy(d_output + tid * dk_len, result, dk_len);
}


/* ═══════════════════════════════════════════════════════════════════════
 * Host API (C linkage for ctypes)
 * ═══════════════════════════════════════════════════════════════════════ */

#define CUDA_CHECK(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, \
                cudaGetErrorString(err)); \
        return GPU_ERR_CUDA; \
    } \
} while(0)

extern "C" {

GPU_API int gpu_get_device_count(void) {
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess) return 0;
    return count;
}

GPU_API int gpu_get_device_info(int device_id, GpuInfo* info) {
    if (!info) return GPU_ERR_INVALID;

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device_id));

    strncpy(info->name, prop.name, 255);
    info->name[255] = '\0';
    info->compute_major = prop.major;
    info->compute_minor = prop.minor;
    info->multiprocessor_count = prop.multiProcessorCount;
    info->max_threads_per_block = prop.maxThreadsPerBlock;

    /* Approximate CUDA core count based on architecture */
    int cores_per_sm;
    if (prop.major == 5) cores_per_sm = 128;       /* Maxwell */
    else if (prop.major == 6) cores_per_sm = 64;    /* Pascal (6.1=128) */
    else if (prop.major == 7) cores_per_sm = 64;    /* Volta/Turing */
    else if (prop.major == 8) cores_per_sm = 128;   /* Ampere (8.0=64, 8.6+=128) */
    else if (prop.major == 9) cores_per_sm = 128;   /* Ada Lovelace / Hopper */
    else cores_per_sm = 128;
    info->cuda_cores = prop.multiProcessorCount * cores_per_sm;

    size_t free_mem, total_mem;
    CUDA_CHECK(cudaSetDevice(device_id));
    CUDA_CHECK(cudaMemGetInfo(&free_mem, &total_mem));
    info->total_memory = total_mem;
    info->free_memory = free_mem;

    return GPU_OK;
}

GPU_API int gpu_bitbox_derive_seeds(
    const char** passwords,
    int          num_passwords,
    const char** backups,
    int          num_backups,
    uint8_t*     seeds_out,
    int          device_id
) {
    if (!passwords || !backups || !seeds_out || num_passwords <= 0 || num_backups <= 0)
        return GPU_ERR_INVALID;

    CUDA_CHECK(cudaSetDevice(device_id));

    int total_tasks = num_passwords * num_backups;

    /* ── Allocate host staging buffers ── */
    int pwd_buf_size = num_passwords * (MAX_PASSWORD_LEN + 1);
    int bkp_buf_size = num_backups * (MAX_BACKUP_LEN + 1);

    uint8_t* h_passwords = (uint8_t*)calloc(pwd_buf_size, 1);
    int*     h_pwd_lens  = (int*)calloc(num_passwords, sizeof(int));
    uint8_t* h_backups   = (uint8_t*)calloc(bkp_buf_size, 1);
    int*     h_bkp_lens  = (int*)calloc(num_backups, sizeof(int));

    if (!h_passwords || !h_pwd_lens || !h_backups || !h_bkp_lens) {
        free(h_passwords); free(h_pwd_lens); free(h_backups); free(h_bkp_lens);
        return GPU_ERR_MEMORY;
    }

    /* Pack passwords into flat buffer */
    for (int i = 0; i < num_passwords; i++) {
        int len = (int)strlen(passwords[i]);
        if (len > MAX_PASSWORD_LEN) len = MAX_PASSWORD_LEN;
        memcpy(h_passwords + i * (MAX_PASSWORD_LEN + 1), passwords[i], len);
        h_pwd_lens[i] = len;
    }

    /* Pack backups into flat buffer */
    for (int i = 0; i < num_backups; i++) {
        int len = (int)strlen(backups[i]);
        if (len > MAX_BACKUP_LEN) len = MAX_BACKUP_LEN;
        memcpy(h_backups + i * (MAX_BACKUP_LEN + 1), backups[i], len);
        h_bkp_lens[i] = len;
    }

    /* ── Allocate device memory ── */
    uint8_t *d_passwords, *d_backups, *d_seeds;
    int *d_pwd_lens, *d_bkp_lens;

    CUDA_CHECK(cudaMalloc(&d_passwords, pwd_buf_size));
    CUDA_CHECK(cudaMalloc(&d_pwd_lens, num_passwords * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_backups, bkp_buf_size));
    CUDA_CHECK(cudaMalloc(&d_bkp_lens, num_backups * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_seeds, total_tasks * 64));

    /* ── Copy to device ── */
    CUDA_CHECK(cudaMemcpy(d_passwords, h_passwords, pwd_buf_size, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pwd_lens, h_pwd_lens, num_passwords * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_backups, h_backups, bkp_buf_size, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bkp_lens, h_bkp_lens, num_backups * sizeof(int), cudaMemcpyHostToDevice));

    /* ── Launch kernel ──
     * Each thread = one (password, backup) pair.
     * Use 128 threads per block (good occupancy for register-heavy kernels). */
    int threads_per_block = 128;
    int num_blocks = (total_tasks + threads_per_block - 1) / threads_per_block;

    kernel_bitbox_derive<<<num_blocks, threads_per_block>>>(
        d_passwords, d_pwd_lens, d_backups, d_bkp_lens,
        d_seeds, num_passwords, num_backups
    );
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    /* ── Copy results back ── */
    CUDA_CHECK(cudaMemcpy(seeds_out, d_seeds, total_tasks * 64, cudaMemcpyDeviceToHost));

    /* ── Cleanup ── */
    cudaFree(d_passwords); cudaFree(d_pwd_lens);
    cudaFree(d_backups);   cudaFree(d_bkp_lens);
    cudaFree(d_seeds);
    free(h_passwords); free(h_pwd_lens);
    free(h_backups);   free(h_bkp_lens);

    return GPU_OK;
}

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
) {
    if (!passwords || !salts || !output || num_entries <= 0 || dk_len <= 0 || dk_len > 64)
        return GPU_ERR_INVALID;

    CUDA_CHECK(cudaSetDevice(device_id));

    /* Pack into flat buffers */
    int pwd_buf_size = num_entries * (MAX_PASSWORD_LEN + 1);
    int salt_buf_size = num_entries * (MAX_BACKUP_LEN + 1);

    uint8_t* h_pwds  = (uint8_t*)calloc(pwd_buf_size, 1);
    int*     h_plens = (int*)calloc(num_entries, sizeof(int));
    uint8_t* h_salts = (uint8_t*)calloc(salt_buf_size, 1);
    int*     h_slens = (int*)calloc(num_entries, sizeof(int));

    if (!h_pwds || !h_plens || !h_salts || !h_slens) {
        free(h_pwds); free(h_plens); free(h_salts); free(h_slens);
        return GPU_ERR_MEMORY;
    }

    for (int i = 0; i < num_entries; i++) {
        int plen = password_lens[i];
        if (plen > MAX_PASSWORD_LEN) plen = MAX_PASSWORD_LEN;
        memcpy(h_pwds + i * (MAX_PASSWORD_LEN + 1), passwords[i], plen);
        h_plens[i] = plen;

        int slen = salt_lens[i];
        if (slen > MAX_BACKUP_LEN) slen = MAX_BACKUP_LEN;
        memcpy(h_salts + i * (MAX_BACKUP_LEN + 1), salts[i], slen);
        h_slens[i] = slen;
    }

    /* Device memory */
    uint8_t *d_pwds, *d_salts, *d_output;
    int *d_plens, *d_slens;

    CUDA_CHECK(cudaMalloc(&d_pwds, pwd_buf_size));
    CUDA_CHECK(cudaMalloc(&d_plens, num_entries * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_salts, salt_buf_size));
    CUDA_CHECK(cudaMalloc(&d_slens, num_entries * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_output, num_entries * dk_len));

    CUDA_CHECK(cudaMemcpy(d_pwds, h_pwds, pwd_buf_size, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_plens, h_plens, num_entries * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_salts, h_salts, salt_buf_size, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_slens, h_slens, num_entries * sizeof(int), cudaMemcpyHostToDevice));

    int threads_per_block = 128;
    int num_blocks = (num_entries + threads_per_block - 1) / threads_per_block;

    kernel_pbkdf2_batch<<<num_blocks, threads_per_block>>>(
        d_pwds, d_plens, d_salts, d_slens,
        d_output, num_entries, iterations, dk_len
    );
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(output, d_output, num_entries * dk_len, cudaMemcpyDeviceToHost));

    cudaFree(d_pwds); cudaFree(d_plens);
    cudaFree(d_salts); cudaFree(d_slens);
    cudaFree(d_output);
    free(h_pwds); free(h_plens);
    free(h_salts); free(h_slens);

    return GPU_OK;
}

} /* extern "C" */
