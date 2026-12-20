// Native HIP + rocBLAS trainer for LineTableNet (RX 9070 XT / gfx1201).
//
// Architecture:
//   Input: (player u64, opponent u64) -> GPU bitboard extraction:
//     - 34 independent lines (8 rows, 8 cols, 9 main diags, 9 anti diags, len 4..8)
//     - Optional 4 independent corners 3x3 (len 9)
//     - 5 global scalars: my_mob, opp_mob, my_discs, opp_discs, empty_count
//   Layer 1: Independent non-shared table lookups -> [B, 64, C_emb]
//   Stem:    3x3 Conv (im2col + rocBLAS GEMM: 9*C_emb -> C) + LayerNorm + SiLU
//   Global:  (7 scalars + 32 empty_emb) -> Linear(128) + SiLU -> Linear(128) + SiLU
//   Body:    N x LineConvBlock (width C, NHWC [B, 64, C]):
//              Sub-block 1: LayerNorm + FiLM -> Fused 5-branch Spatial
//                (non-shared 8-sq Row, Col, Diag, AntiDiag + per-sq 3x3 depthwise)
//                -> rocBLAS GEMM (5C -> C) + LayerScale residual
//              Sub-block 2: LayerNorm + FiLM -> rocBLAS GEMM (C -> 4C)
//                -> SwiGLU (2C) -> rocBLAS GEMM (2C -> C)
//                -> SE (mean_64 -> C/4 -> C -> sigmoid) + LayerScale residual
//   Head:    LayerNorm -> GEMM (C -> 32) + SiLU -> flatten(2048) + Avg(C) + Max(C) + g(128)
//            -> LayerNorm -> Linear(256) + SiLU -> Linear(1) -> Huber loss

#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <rocblas/rocblas.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define HIP_CHECK(call) do {                                                     \
    hipError_t _e = (call);                                                      \
    if (_e != hipSuccess) {                                                      \
        fprintf(stderr, "HIP error %s:%d: %s\n", __FILE__, __LINE__,             \
                hipGetErrorString(_e));                                          \
        abort();                                                                 \
    }                                                                            \
} while (0)

#define ROCBLAS_CHECK(call) do {                                                 \
    rocblas_status _s = (call);                                                  \
    if (_s != rocblas_status_success) {                                          \
        fprintf(stderr, "rocBLAS error %s:%d: status=%d\n", __FILE__, __LINE__,  \
                (int)_s);                                                        \
        abort();                                                                 \
    }                                                                            \
} while (0)

static constexpr int MAX_PATS = 38;
static constexpr int MAX_PAT_LEN = 9;
static constexpr int GLOBAL_DIM = 128;
static constexpr int EMPTY_EMB_DIM = 32;
static constexpr int GLOBAL_IN_DIM = 7 + EMPTY_EMB_DIM;
static constexpr int HEAD_C = 32;
static constexpr int HEAD_MLP_H = 256;

// Constant geometry tables on device
__constant__ uint8_t  c_pat_len[MAX_PATS];
__constant__ uint8_t  c_pat_sq[MAX_PATS][MAX_PAT_LEN];
__constant__ int32_t  c_pat_base[MAX_PATS]; // base slot index into table_w (rows of C_emb)
__constant__ uint8_t  c_sq_cov_cnt[64];
__constant__ uint8_t  c_sq_cov_pat[64][5];
__constant__ uint8_t  c_sq_cov_pos[64][5];
__constant__ uint8_t  c_d4_perm[8][64];

// Diagonal geometry for full 15 main diags & 15 anti diags (covers all 64 squares 1-to-1)
__constant__ uint8_t  c_diag_len[15];
__constant__ uint8_t  c_diag_sq[15][8];
__constant__ uint8_t  c_sq_diag_id[64];
__constant__ uint8_t  c_sq_diag_pos[64];

__constant__ uint8_t  c_anti_len[15];
__constant__ uint8_t  c_anti_sq[15][8];
__constant__ uint8_t  c_sq_anti_id[64];
__constant__ uint8_t  c_sq_anti_pos[64];

__constant__ int8_t   c_dr3[9] = {-1,-1,-1, 0,0,0, 1,1,1};
__constant__ int8_t   c_dc3[9] = {-1, 0, 1,-1,0,1,-1,0,1};

static int init_geometry_constants(bool use_corners) {
    uint8_t h_pat_len[MAX_PATS] = {};
    uint8_t h_pat_sq[MAX_PATS][MAX_PAT_LEN] = {};
    int32_t h_pat_base[MAX_PATS] = {};
    uint8_t h_sq_cov_cnt[64] = {};
    uint8_t h_sq_cov_pat[64][5] = {};
    uint8_t h_sq_cov_pos[64][5] = {};

    int p = 0;
    // 8 rows
    for (int r = 0; r < 8; ++r, ++p) {
        h_pat_len[p] = 8;
        for (int c = 0; c < 8; ++c) h_pat_sq[p][c] = (uint8_t)(r * 8 + c);
    }
    // 8 cols
    for (int c = 0; c < 8; ++c, ++p) {
        h_pat_len[p] = 8;
        for (int r = 0; r < 8; ++r) h_pat_sq[p][r] = (uint8_t)(r * 8 + c);
    }
    // 9 main diags (r - c = k, k in -4..4)
    for (int k = -4; k <= 4; ++k, ++p) {
        int len = 0;
        for (int r = 0; r < 8; ++r) {
            int c = r - k;
            if (c >= 0 && c < 8) h_pat_sq[p][len++] = (uint8_t)(r * 8 + c);
        }
        h_pat_len[p] = (uint8_t)len;
    }
    // 9 anti diags (r + c = s, s in 3..11)
    for (int s = 3; s <= 11; ++s, ++p) {
        int len = 0;
        for (int r = 0; r < 8; ++r) {
            int c = s - r;
            if (c >= 0 && c < 8) h_pat_sq[p][len++] = (uint8_t)(r * 8 + c);
        }
        h_pat_len[p] = (uint8_t)len;
    }
    // 4 corners 3x3
    const int cr0[4] = {0, 0, 5, 5};
    const int cc0[4] = {0, 5, 0, 5};
    for (int k = 0; k < 4; ++k, ++p) {
        h_pat_len[p] = 9;
        int idx = 0;
        for (int dr = 0; dr < 3; ++dr)
            for (int dc = 0; dc < 3; ++dc)
                h_pat_sq[p][idx++] = (uint8_t)((cr0[k] + dr) * 8 + (cc0[k] + dc));
    }

    int n_pats = use_corners ? 38 : 34;
    int32_t total_slots = 0;
    for (int i = 0; i < n_pats; ++i) {
        h_pat_base[i] = total_slots;
        int32_t states = 1;
        for (int j = 0; j < h_pat_len[i]; ++j) states *= 3;
        total_slots += states * (int32_t)h_pat_len[i];
        for (int j = 0; j < h_pat_len[i]; ++j) {
            int sq = h_pat_sq[i][j];
            int cnt = h_sq_cov_cnt[sq]++;
            h_sq_cov_pat[sq][cnt] = (uint8_t)i;
            h_sq_cov_pos[sq][cnt] = (uint8_t)j;
        }
    }

    // D4 permutations
    uint8_t h_d4[8][64];
    int sym = 0;
    for (int flip = 0; flip < 2; ++flip) {
        for (int rot = 0; rot < 4; ++rot, ++sym) {
            for (int r = 0; r < 8; ++r) {
                for (int c = 0; c < 8; ++c) {
                    int rr = r, cc = c;
                    if (flip) cc = 7 - cc;
                    for (int t = 0; t < rot; ++t) {
                        int nr = cc, nc = 7 - rr;
                        rr = nr; cc = nc;
                    }
                    h_d4[sym][r * 8 + c] = (uint8_t)(rr * 8 + cc);
                }
            }
        }
    }

    // 15 main diags & 15 anti diags
    uint8_t h_dlen[15] = {}, h_dsq[15][8] = {}, h_sdid[64] = {}, h_sdpos[64] = {};
    for (int idx = 0; idx < 15; ++idx) {
        int k = idx - 7;
        int len = 0;
        for (int r = 0; r < 8; ++r) {
            int c = r - k;
            if (c >= 0 && c < 8) {
                int sq = r * 8 + c;
                h_dsq[idx][len] = (uint8_t)sq;
                h_sdid[sq] = (uint8_t)idx;
                h_sdpos[sq] = (uint8_t)len;
                len++;
            }
        }
        h_dlen[idx] = (uint8_t)len;
    }

    uint8_t h_alen[15] = {}, h_asq[15][8] = {}, h_said[64] = {}, h_sapos[64] = {};
    for (int idx = 0; idx < 15; ++idx) {
        int s = idx;
        int len = 0;
        for (int r = 0; r < 8; ++r) {
            int c = s - r;
            if (c >= 0 && c < 8) {
                int sq = r * 8 + c;
                h_asq[idx][len] = (uint8_t)sq;
                h_said[sq] = (uint8_t)idx;
                h_sapos[sq] = (uint8_t)len;
                len++;
            }
        }
        h_alen[idx] = (uint8_t)len;
    }

    HIP_CHECK(hipMemcpyToSymbol(c_pat_len, h_pat_len, sizeof(h_pat_len)));
    HIP_CHECK(hipMemcpyToSymbol(c_pat_sq, h_pat_sq, sizeof(h_pat_sq)));
    HIP_CHECK(hipMemcpyToSymbol(c_pat_base, h_pat_base, sizeof(h_pat_base)));
    HIP_CHECK(hipMemcpyToSymbol(c_sq_cov_cnt, h_sq_cov_cnt, sizeof(h_sq_cov_cnt)));
    HIP_CHECK(hipMemcpyToSymbol(c_sq_cov_pat, h_sq_cov_pat, sizeof(h_sq_cov_pat)));
    HIP_CHECK(hipMemcpyToSymbol(c_sq_cov_pos, h_sq_cov_pos, sizeof(h_sq_cov_pos)));
    HIP_CHECK(hipMemcpyToSymbol(c_d4_perm, h_d4, sizeof(h_d4)));
    HIP_CHECK(hipMemcpyToSymbol(c_diag_len, h_dlen, sizeof(h_dlen)));
    HIP_CHECK(hipMemcpyToSymbol(c_diag_sq, h_dsq, sizeof(h_dsq)));
    HIP_CHECK(hipMemcpyToSymbol(c_sq_diag_id, h_sdid, sizeof(h_sdid)));
    HIP_CHECK(hipMemcpyToSymbol(c_sq_diag_pos, h_sdpos, sizeof(h_sdpos)));
    HIP_CHECK(hipMemcpyToSymbol(c_anti_len, h_alen, sizeof(h_alen)));
    HIP_CHECK(hipMemcpyToSymbol(c_anti_sq, h_asq, sizeof(h_asq)));
    HIP_CHECK(hipMemcpyToSymbol(c_sq_anti_id, h_said, sizeof(h_said)));
    HIP_CHECK(hipMemcpyToSymbol(c_sq_anti_pos, h_sapos, sizeof(h_sapos)));

    return total_slots;
}

// ---------------------------------------------------------------------------
// Device helpers & kernels
// ---------------------------------------------------------------------------

__device__ __forceinline__ int dev_mobility(uint64_t p, uint64_t o) {
    const uint64_t empty = ~(p | o);
    const uint64_t o_lr = o & 0x7E7E7E7E7E7E7E7EULL;
    uint64_t moves = 0, t;

    t = o_lr & (p << 1);  for (int i=0;i<5;++i) t |= o_lr & (t << 1);  moves |= empty & (t << 1) & 0xFEFEFEFEFEFEFEFEULL;
    t = o_lr & (p >> 1);  for (int i=0;i<5;++i) t |= o_lr & (t >> 1);  moves |= empty & (t >> 1) & 0x7F7F7F7F7F7F7F7FULL;
    t = o    & (p << 8);  for (int i=0;i<5;++i) t |= o    & (t << 8);  moves |= empty & (t << 8);
    t = o    & (p >> 8);  for (int i=0;i<5;++i) t |= o    & (t >> 8);  moves |= empty & (t >> 8);
    t = o_lr & (p << 9);  for (int i=0;i<5;++i) t |= o_lr & (t << 9);  moves |= empty & (t << 9) & 0xFEFEFEFEFEFEFEFEULL;
    t = o_lr & (p >> 9);  for (int i=0;i<5;++i) t |= o_lr & (t >> 9);  moves |= empty & (t >> 9) & 0x7F7F7F7F7F7F7F7FULL;
    t = o_lr & (p << 7);  for (int i=0;i<5;++i) t |= o_lr & (t << 7);  moves |= empty & (t << 7) & 0x7F7F7F7F7F7F7F7FULL;
    t = o_lr & (p >> 7);  for (int i=0;i<5;++i) t |= o_lr & (t >> 7);  moves |= empty & (t >> 7) & 0xFEFEFEFEFEFEFEFEULL;
    return __popcll(moves);
}

__device__ __forceinline__ float silu_f(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float dsilu_f(float x) {
    float s = 1.0f / (1.0f + expf(-x));
    return s * (1.0f + x * (1.0f - s));
}

static __device__ __forceinline__ short f32_to_bf16_rn(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (short)0x7fc0u; // preserve quiet NaN
    u += 0x7fffu + ((u >> 16) & 1u);
    return (short)(uint16_t)(u >> 16);
}

template <typename T> __device__ __forceinline__ float ld_val(const T* p);
template <> __device__ __forceinline__ float ld_val<float>(const float* p) { return *p; }
template <> __device__ __forceinline__ float ld_val<uint16_t>(const uint16_t* p) {
    return __uint_as_float(((uint32_t)(*p)) << 16);
}

template <typename T> __device__ __forceinline__ void st_val(T* p, float v);
template <> __device__ __forceinline__ void st_val<float>(float* p, float v) { *p = v; }
template <> __device__ __forceinline__ void st_val<uint16_t>(uint16_t* p, float v) {
    *p = (uint16_t)f32_to_bf16_rn(v);
}

// 1. Extract bitboard features (1 workgroup of 64 threads per board -> zero local-memory spill,
//    all 64 squares + all 44 patterns computed in parallel! Cuts B=16..64 latency from 215us -> ~12us!)
__global__ void k_extract_features(
    const uint64_t* __restrict__ player,
    const uint64_t* __restrict__ opponent,
    const uint8_t* __restrict__ sym_ids, // nullable (if null -> sym 0)
    int B, int n_pats,
    int32_t* __restrict__ pat_slot_base, // [B, MAX_PATS]
    float* __restrict__ g_scalars,       // [B, 7]
    int32_t* __restrict__ empties_out    // [B]
) {
    int b = blockIdx.x;
    if (b >= B) return;
    int tid = threadIdx.x; // 0..63

    __shared__ uint8_t s_sqv[64];
    uint64_t p = player[b];
    uint64_t o = opponent[b] & ~p; // sanitize overlap to prevent ternary digit 3 / OOB table access
    int sym = sym_ids ? (int)(sym_ids[b] & 7u) : 0;

    if (tid < 64) {
        int src = (int)c_d4_perm[sym][tid];
        s_sqv[tid] = (uint8_t)((((p >> src) & 1ULL) << 1) | ((o >> src) & 1ULL));
    }
    __syncthreads();

    if (tid == 0) {
        int my_mob = dev_mobility(p, o);
        int opp_mob = dev_mobility(o, p);
        int my_d = __popcll(p);
        int opp_d = __popcll(o);
        int emp = 64 - my_d - opp_d;
        if (emp < 0) emp = 0;
        if (emp > 64) emp = 64;

        float* gs = g_scalars + b * 7;
        gs[0] = (float)my_mob / 20.0f;
        gs[1] = (float)opp_mob / 20.0f;
        gs[2] = (float)(my_mob - opp_mob) / 20.0f;
        gs[3] = (float)my_d / 64.0f;
        gs[4] = (float)opp_d / 64.0f;
        gs[5] = (float)(my_d - opp_d) / 64.0f;
        gs[6] = (float)emp / 64.0f;
        empties_out[b] = emp;
    }

    if (tid < n_pats) {
        int len = c_pat_len[tid];
        int32_t state = 0;
        int32_t pw = 1;
        #pragma unroll
        for (int j = 0; j < 9; ++j) {
            if (j < len) {
                state += (int32_t)s_sqv[c_pat_sq[tid][j]] * pw;
                pw *= 3;
            }
        }
        pat_slot_base[b * MAX_PATS + tid] = c_pat_base[tid] + state * len;
    }
}

// 2. Layer 1 Table Lookup forward (zero atomics!)
__global__ void k_table_fwd(
    const int32_t* __restrict__ pat_slot_base, // [B, MAX_PATS]
    const float* __restrict__ table_w,         // [total_slots, C_emb]
    float* __restrict__ out,                   // [B, 64, C_emb]
    int B, int C_emb
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * 64 * C_emb;
    if (idx >= total) return;
    int c = idx % C_emb;
    int t = idx / C_emb;
    int sq = t & 63;
    int b = t >> 6;

    const int32_t* pb = pat_slot_base + b * MAX_PATS;
    int cnt = c_sq_cov_cnt[sq];
    float acc = 0.0f;
    for (int k = 0; k < cnt; ++k) {
        int32_t slot = pb[c_sq_cov_pat[sq][k]] + (int32_t)c_sq_cov_pos[sq][k];
        acc += table_w[(size_t)slot * C_emb + c];
    }
    out[idx] = acc;
}

// Layer 1 Table Lookup backward
__global__ void k_table_bwd(
    const int32_t* __restrict__ pat_slot_base,
    const float* __restrict__ dout,
    float* __restrict__ dtable_w,
    int B, int C_emb
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * 64 * C_emb;
    if (idx >= total) return;
    float g = dout[idx];
    if (g == 0.0f) return;
    int c = idx % C_emb;
    int t = idx / C_emb;
    int sq = t & 63;
    int b = t >> 6;

    const int32_t* pb = pat_slot_base + b * MAX_PATS;
    int cnt = c_sq_cov_cnt[sq];
    for (int k = 0; k < cnt; ++k) {
        int32_t slot = pb[c_sq_cov_pat[sq][k]] + (int32_t)c_sq_cov_pos[sq][k];
        atomicAdd(&dtable_w[(size_t)slot * C_emb + c], g);
    }
}

// 3. Stem im2col 3x3: [B, 64, C_emb] -> [B, 64, 9*C_emb]
__global__ void k_im2col_3x3_fwd(const float* __restrict__ x, float* __restrict__ cols, int B, int C_emb) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int C9 = 9 * C_emb;
    int total = B * 64 * C9;
    if (idx >= total) return;
    int j = idx % C9;
    int t = idx / C9;
    int sq = t & 63;
    int b = t >> 6;
    int k = j / C_emb;
    int c = j % C_emb;
    int r = (sq >> 3) + c_dr3[k];
    int col = (sq & 7) + c_dc3[k];
    float v = 0.0f;
    if (r >= 0 && r < 8 && col >= 0 && col < 8) {
        v = x[((b << 6) + (r << 3) + col) * C_emb + c];
    }
    cols[idx] = v;
}

// Stem im2col 3x3 backward (zero atomics!)
__global__ void k_im2col_3x3_bwd(const float* __restrict__ dcols, float* __restrict__ dx, int B, int C_emb) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * 64 * C_emb;
    if (idx >= total) return;
    int c = idx % C_emb;
    int t = idx / C_emb;
    int sq = t & 63;
    int b = t >> 6;
    int r = sq >> 3;
    int col = sq & 7;
    int C9 = 9 * C_emb;
    float acc = 0.0f;
    for (int k = 0; k < 9; ++k) {
        int nr = r - c_dr3[k];
        int nc = col - c_dc3[k];
        if (nr >= 0 && nr < 8 && nc >= 0 && nc < 8) {
            acc += dcols[((b << 6) + (nr << 3) + nc) * C9 + k * C_emb + c];
        }
    }
    dx[idx] = acc;
}

// Global input concat: [g_scalars(7), empty_emb[emp](32)] -> g_in[B, 39]
__global__ void k_global_in_fwd(
    const float* __restrict__ g_scalars,
    const int32_t* __restrict__ empties,
    const float* __restrict__ empty_emb,
    float* __restrict__ g_in,
    int B
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * GLOBAL_IN_DIM) return;
    int j = idx % GLOBAL_IN_DIM;
    int b = idx / GLOBAL_IN_DIM;
    if (j < 7) {
        g_in[idx] = g_scalars[b * 7 + j];
    } else {
        g_in[idx] = empty_emb[empties[b] * EMPTY_EMB_DIM + (j - 7)];
    }
}

__global__ void k_global_in_bwd(
    const float* __restrict__ dg_in,
    const int32_t* __restrict__ empties,
    float* __restrict__ dempty_emb,
    int B
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * EMPTY_EMB_DIM) return;
    int j = idx % EMPTY_EMB_DIM;
    int b = idx / EMPTY_EMB_DIM;
    float g = dg_in[b * GLOBAL_IN_DIM + 7 + j];
    atomicAdd(&dempty_emb[empties[b] * EMPTY_EMB_DIM + j], g);
}

// Generic bias + SiLU forward/backward
__global__ void k_bias_silu_fwd(const float* __restrict__ x, const float* __restrict__ bias,
                                float* __restrict__ y, int M, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * N) return;
    float v = x[idx] + (bias ? bias[idx % N] : 0.0f);
    y[idx] = silu_f(v);
}

__global__ void k_bias_silu_bwd_dx(const float* __restrict__ x, const float* __restrict__ bias,
                                   const float* __restrict__ dy, float* __restrict__ dx,
                                   int M, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * N) return;
    int j = idx % N;
    float v = x[idx] + (bias ? bias[j] : 0.0f);
    dx[idx] = dy[idx] * dsilu_f(v);
}

__global__ void k_add_bias_fwd(float* __restrict__ y, const float* __restrict__ bias, int M, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * N) return;
    y[idx] += bias[idx % N];
}

__global__ void k_reduce_bias_bwd(const float* __restrict__ dy, float* __restrict__ dbias, int M, int N, int m_per_split) {
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5; // 0..7
    int j = blockIdx.x * 32 + lane;
    int m_start = blockIdx.y * m_per_split;
    int m_end = min(m_start + m_per_split, M);
    float sum = 0.0f;
    if (j < N) {
        for (int i = m_start + wid; i < m_end; i += 8) {
            sum += dy[(size_t)i * N + j];
        }
    }
    __shared__ float smem[8][32];
    smem[wid][lane] = sum;
    __syncthreads();
    if (wid == 0 && j < N) {
        float tot = smem[0][lane] + smem[1][lane] + smem[2][lane] + smem[3][lane]
                  + smem[4][lane] + smem[5][lane] + smem[6][lane] + smem[7][lane];
        if (gridDim.y == 1) dbias[j] += tot;
        else atomicAdd(&dbias[j], tot);
    }
}

static inline void launch_reduce_bias_bwd(const float* dy, float* dbias, int M, int N) {
    int splits = (M >= 4096) ? 16 : 1;
    int m_per = (M + splits - 1) / splits;
    dim3 grid((N + 31) / 32, splits);
    k_reduce_bias_bwd<<<grid, 256>>>(dy, dbias, M, N, m_per);
}

// Wave32-per-token fast LayerNorm (C <= 256: 8 tokens per 256-thread block, single read of x, zero LDS!)
__global__ void k_ln_film_fwd_w32(
    const float* __restrict__ x,      // [M, C]
    const float* __restrict__ w,      // [C]
    const float* __restrict__ b,      // [C]
    const float* __restrict__ film,   // nullable: [B, 2*C]
    float* __restrict__ y,            // [M, C]
    float* __restrict__ xhat_out,     // [M, C]
    float* __restrict__ invstd_out,   // [M]
    int M, int C, int S, bool apply_silu
) {
    int lane = threadIdx.x & 31;
    int wave = threadIdx.x >> 5; // 0..7
    int m = blockIdx.x * 8 + wave;
    if (m >= M) return;
    const float* xm = x + (size_t)m * C;
    float* ym = y + (size_t)m * C;
    float* xhm = xhat_out + (size_t)m * C;

    float xv[8];
    float sum = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        int c = lane + k * 32;
        if (c < C) {
            float v = xm[c];
            xv[k] = v;
            sum += v;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor(sum, off, 32);
    float mean = sum / (float)C;

    float vsum = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        int c = lane + k * 32;
        if (c < C) {
            float d = xv[k] - mean;
            vsum += d * d;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) vsum += __shfl_xor(vsum, off, 32);
    float inv_std = rsqrtf(vsum / (float)C + 1e-5f);
    if (lane == 0) invstd_out[m] = inv_std;

    const float* fm = film ? (film + (size_t)(m / S) * (2 * C)) : nullptr;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        int c = lane + k * 32;
        if (c < C) {
            float xh = (xv[k] - mean) * inv_std;
            xhm[c] = xh;
            float pre = xh * w[c] + b[c];
            float v = fm ? (pre * (1.0f + fm[c]) + fm[C + c]) : pre;
            ym[c] = apply_silu ? silu_f(v) : v;
        }
    }
}

// Generic LayerNorm (C > 256, e.g. head_in_ln): 1 block of 256 threads per token
__global__ void k_ln_film_fwd(
    const float* __restrict__ x,      // [M, C]
    const float* __restrict__ w,      // [C]
    const float* __restrict__ b,      // [C]
    const float* __restrict__ film,   // nullable: [B, 2*C] (gamma, beta) where token_b = m / S
    float* __restrict__ y,            // [M, C]
    float* __restrict__ xhat_out,     // [M, C]
    float* __restrict__ invstd_out,   // [M]
    int M, int C, int S, bool apply_silu
) {
    int m = blockIdx.x;
    if (m >= M) return;
    const float* xm = x + (size_t)m * C;
    float* ym = y + (size_t)m * C;
    float* xhm = xhat_out + (size_t)m * C;

    __shared__ float smem[256];
    float sum = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) sum += xm[c];
    smem[threadIdx.x] = sum;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) smem[threadIdx.x] += smem[threadIdx.x + s];
        __syncthreads();
    }
    float mean = smem[0] / (float)C;
    __syncthreads();

    float vsum = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        float d = xm[c] - mean;
        vsum += d * d;
    }
    smem[threadIdx.x] = vsum;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) smem[threadIdx.x] += smem[threadIdx.x + s];
        __syncthreads();
    }
    float inv_std = rsqrtf(smem[0] / (float)C + 1e-5f);
    if (threadIdx.x == 0) invstd_out[m] = inv_std;

    const float* fm = film ? (film + (size_t)(m / S) * (2 * C)) : nullptr;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        float xh = (xm[c] - mean) * inv_std;
        xhm[c] = xh;
        float pre = xh * w[c] + b[c];
        float v = fm ? (pre * (1.0f + fm[c]) + fm[C + c]) : pre;
        ym[c] = apply_silu ? silu_f(v) : v;
    }
}

static inline void launch_ln_film_fwd(
    const float* x, const float* w, const float* b, const float* film,
    float* y, float* xhat_out, float* invstd_out,
    int M, int C, int S, bool apply_silu,
    hipStream_t stream = 0
) {
    if (C <= 256) {
        k_ln_film_fwd_w32<<<(M + 7) / 8, 256, 0, stream>>>(x, w, b, film, y, xhat_out, invstd_out, M, C, S, apply_silu);
    } else {
        k_ln_film_fwd<<<M, 256, 0, stream>>>(x, w, b, film, y, xhat_out, invstd_out, M, C, S, apply_silu);
    }
}

// Wave32-per-token LayerNorm+FiLM backward dx (C <= 256, single read, optional fused residual skip_dy!)
__global__ void k_ln_film_bwd_dx_w32(
    const float* __restrict__ dy,      // [M, C]
    const float* __restrict__ xhat,    // [M, C]
    const float* __restrict__ invstd,  // [M]
    const float* __restrict__ w,       // [C]
    const float* __restrict__ b,       // [C]
    const float* __restrict__ film,    // nullable: [B, 2*C]
    const float* __restrict__ skip_dy, // nullable: [M, C] -> writes dx = skip_dy + d (zero D2D copy!)
    float* __restrict__ dx,            // [M, C]
    int M, int C, int S, bool apply_silu
) {
    int lane = threadIdx.x & 31;
    int wave = threadIdx.x >> 5;
    int m = blockIdx.x * 8 + wave;
    if (m >= M) return;
    const float* dym = dy + (size_t)m * C;
    const float* xhm = xhat + (size_t)m * C;
    const float* skm = skip_dy ? (skip_dy + (size_t)m * C) : nullptr;
    float* dxm = dx + (size_t)m * C;
    float inv_s = invstd[m];
    const float* fm = film ? (film + (size_t)(m / S) * (2 * C)) : nullptr;

    float xhv[8], gxhv[8];
    float sum_dw = 0.0f, sum_dwx = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        int c = lane + k * 32;
        if (c < C) {
            float xh = xhm[c];
            float wc = w[c];
            float scale = fm ? (1.0f + fm[c]) : 1.0f;
            float g = dym[c];
            if (apply_silu) {
                float pre = xh * wc + b[c];
                float v = fm ? (pre * scale + fm[C + c]) : pre;
                g *= dsilu_f(v);
            }
            float g_xh = g * scale * wc;
            xhv[k] = xh;
            gxhv[k] = g_xh;
            sum_dw += g_xh;
            sum_dwx += g_xh * xh;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum_dw += __shfl_xor(sum_dw, off, 32);
        sum_dwx += __shfl_xor(sum_dwx, off, 32);
    }
    float mean_dw = sum_dw / (float)C;
    float mean_dwx = sum_dwx / (float)C;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        int c = lane + k * 32;
        if (c < C) {
            float d = inv_s * (gxhv[k] - mean_dw - xhv[k] * mean_dwx);
            dxm[c] = skm ? (skm[c] + d) : d;
        }
    }
}

// Generic LayerNorm+FiLM backward dx (C > 256)
__global__ void k_ln_film_bwd_dx(
    const float* __restrict__ dy,      // [M, C]
    const float* __restrict__ xhat,    // [M, C]
    const float* __restrict__ invstd,  // [M]
    const float* __restrict__ w,       // [C]
    const float* __restrict__ b,       // [C]
    const float* __restrict__ film,    // nullable: [B, 2*C]
    const float* __restrict__ skip_dy, // nullable: [M, C]
    float* __restrict__ dx,            // [M, C]
    int M, int C, int S, bool apply_silu
) {
    int m = blockIdx.x;
    if (m >= M) return;
    const float* dym = dy + (size_t)m * C;
    const float* xhm = xhat + (size_t)m * C;
    const float* skm = skip_dy ? (skip_dy + (size_t)m * C) : nullptr;
    float* dxm = dx + (size_t)m * C;
    float inv_s = invstd[m];
    int bi = m / S;
    const float* fm = film ? (film + (size_t)bi * (2 * C)) : nullptr;

    __shared__ float s1[256];
    __shared__ float s2[256];

    float sum_dw = 0.0f, sum_dwx = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        float xh = xhm[c];
        float pre = xh * w[c] + b[c];
        float scale = fm ? (1.0f + fm[c]) : 1.0f;
        float v = fm ? (pre * scale + fm[C + c]) : pre;
        float g = apply_silu ? (dym[c] * dsilu_f(v)) : dym[c];
        float g_xh = g * scale * w[c];
        sum_dw += g_xh;
        sum_dwx += g_xh * xh;
    }
    s1[threadIdx.x] = sum_dw;
    s2[threadIdx.x] = sum_dwx;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            s1[threadIdx.x] += s1[threadIdx.x + s];
            s2[threadIdx.x] += s2[threadIdx.x + s];
        }
        __syncthreads();
    }
    float mean_dw = s1[0] / (float)C;
    float mean_dwx = s2[0] / (float)C;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        float xh = xhm[c];
        float pre = xh * w[c] + b[c];
        float scale = fm ? (1.0f + fm[c]) : 1.0f;
        float v = fm ? (pre * scale + fm[C + c]) : pre;
        float g = apply_silu ? (dym[c] * dsilu_f(v)) : dym[c];
        float g_xh = g * scale * w[c];
        float d = inv_s * (g_xh - mean_dw - xh * mean_dwx);
        dxm[c] = skm ? (skm[c] + d) : d;
    }
}

__global__ void k_ln_film_bwd_dw(
    const float* __restrict__ dy,
    const float* __restrict__ xhat,
    const float* __restrict__ w,
    const float* __restrict__ b,
    const float* __restrict__ film,
    float* __restrict__ dw,
    float* __restrict__ db,
    int M, int C, int S, bool apply_silu, int m_per_split
) {
    // Coalesced across 32 consecutive channels c!
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5; // 0..7
    int c = blockIdx.x * 32 + lane;
    int m_start = blockIdx.y * m_per_split;
    int m_end = min(m_start + m_per_split, M);
    float sw = 0.0f, sb = 0.0f;
    if (c < C) {
        float wc = w[c], bc = b[c];
        for (int m = m_start + wid; m < m_end; m += 8) {
            size_t off = (size_t)m * C + c;
            float xh = xhat[off];
            float pre = xh * wc + bc;
            float scale = 1.0f;
            float v = pre;
            if (film) {
                int bi = m / S;
                scale = 1.0f + film[(size_t)bi * (2 * C) + c];
                v = pre * scale + film[(size_t)bi * (2 * C) + C + c];
            }
            float g = apply_silu ? (dy[off] * dsilu_f(v)) : dy[off];
            float g_pre = g * scale;
            sw += g_pre * xh;
            sb += g_pre;
        }
    }
    __shared__ float s1[8][32], s2[8][32];
    s1[wid][lane] = sw;
    s2[wid][lane] = sb;
    __syncthreads();
    if (wid == 0 && c < C) {
        float tw = s1[0][lane] + s1[1][lane] + s1[2][lane] + s1[3][lane]
                 + s1[4][lane] + s1[5][lane] + s1[6][lane] + s1[7][lane];
        float tb = s2[0][lane] + s2[1][lane] + s2[2][lane] + s2[3][lane]
                 + s2[4][lane] + s2[5][lane] + s2[6][lane] + s2[7][lane];
        if (gridDim.y == 1) {
            dw[c] += tw;
            db[c] += tb;
        } else {
            atomicAdd(&dw[c], tw);
            atomicAdd(&db[c], tb);
        }
    }
}

__global__ void k_ln_film_bwd_dfilm(
    const float* __restrict__ dy,
    const float* __restrict__ xhat,
    const float* __restrict__ w,
    const float* __restrict__ b,
    float* __restrict__ dfilm, // [B, 2*C]
    int B, int C, int S
) {
    // 1 thread per (bi, c), loops over sq=0..S-1 (no silu in FiLM blocks)
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * C) return;
    int c = idx % C;
    int bi = idx / C;
    float wc = w[c], bc = b[c];
    float sg = 0.0f, sb = 0.0f;
    size_t base = (size_t)bi * S * C + c;
    for (int sq = 0; sq < S; ++sq) {
        size_t off = base + (size_t)sq * C;
        float g = dy[off];
        float pre = xhat[off] * wc + bc;
        sg += g * pre;
        sb += g;
    }
    dfilm[(size_t)bi * (2 * C) + c] = sg;
    dfilm[(size_t)bi * (2 * C) + C + c] = sb;
}

__global__ void k_ln_film_bwd_dw_dfilm_fused(
    const float* __restrict__ dy,
    const float* __restrict__ xhat,
    const float* __restrict__ w,
    const float* __restrict__ b,
    const float* __restrict__ film,
    float* __restrict__ dw,
    float* __restrict__ db,
    float* __restrict__ dfilm, // [B, 2*C]
    int B, int C, int S, int b_per_split
) {
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int c = blockIdx.x * 32 + lane;
    int b_start = blockIdx.y * b_per_split;
    int b_end = min(b_start + b_per_split, B);
    float sw = 0.0f, sb_ln = 0.0f;
    if (c < C) {
        float wc = w[c], bc = b[c];
        for (int bi = b_start + wid; bi < b_end; bi += 8) {
            float scale = 1.0f + film[(size_t)bi * (2 * C) + c];
            float sg = 0.0f, sb_f = 0.0f;
            float loc_xh = 0.0f;
            size_t base = (size_t)bi * S * C + c;
            for (int sq = 0; sq < S; ++sq) {
                size_t off = base + (size_t)sq * C;
                float g = dy[off];
                float xh = xhat[off];
                sg += g * (xh * wc + bc);
                sb_f += g;
                loc_xh += g * xh;
            }
            dfilm[(size_t)bi * (2 * C) + c] = sg;
            dfilm[(size_t)bi * (2 * C) + C + c] = sb_f;
            sw += loc_xh * scale;
            sb_ln += sb_f * scale;
        }
    }
    __shared__ float s1[8][32], s2[8][32];
    s1[wid][lane] = sw;
    s2[wid][lane] = sb_ln;
    __syncthreads();
    if (wid == 0 && c < C) {
        float tw = s1[0][lane] + s1[1][lane] + s1[2][lane] + s1[3][lane]
                 + s1[4][lane] + s1[5][lane] + s1[6][lane] + s1[7][lane];
        float tb = s2[0][lane] + s2[1][lane] + s2[2][lane] + s2[3][lane]
                 + s2[4][lane] + s2[5][lane] + s2[6][lane] + s2[7][lane];
        if (gridDim.y == 1) {
            dw[c] += tw;
            db[c] += tb;
        } else {
            atomicAdd(&dw[c], tw);
            atomicAdd(&db[c], tb);
        }
    }
}

static inline void launch_ln_film_bwd(
    const float* dy, const float* xhat, const float* invstd,
    const float* w, const float* b, const float* film,
    const float* skip_dy,
    float* dx, float* dw, float* db, float* dfilm,
    int M, int C, int S, bool apply_silu
) {
    if (C <= 256) {
        k_ln_film_bwd_dx_w32<<<(M + 7) / 8, 256>>>(dy, xhat, invstd, w, b, film, skip_dy, dx, M, C, S, apply_silu);
    } else {
        k_ln_film_bwd_dx<<<M, 256>>>(dy, xhat, invstd, w, b, film, skip_dy, dx, M, C, S, apply_silu);
    }
    if (dfilm && film && !apply_silu) {
        int B = M / S;
        int splits = (B >= 64) ? 16 : 1;
        int b_per = (B + splits - 1) / splits;
        dim3 gdw((C + 31) / 32, splits);
        k_ln_film_bwd_dw_dfilm_fused<<<gdw, 256>>>(dy, xhat, w, b, film, dw, db, dfilm, B, C, S, b_per);
    } else {
        int splits = (M >= 4096) ? 16 : 1;
        int m_per = (M + splits - 1) / splits;
        dim3 gdw((C + 31) / 32, splits);
        k_ln_film_bwd_dw<<<gdw, 256>>>(dy, xhat, w, b, film, dw, db, M, C, S, apply_silu, m_per);
        if (dfilm) {
            int B = M / S;
            k_ln_film_bwd_dfilm<<<(B * C + 255) / 256, 256>>>(dy, xhat, w, b, dfilm, B, C, S);
        }
    }
}

static inline void launch_bias_silu_bwd(
    const float* x, const float* bias, const float* dy,
    float* dx, float* dbias, int M, int N
) {
    k_bias_silu_bwd_dx<<<(M * N + 255) / 256, 256>>>(x, bias, dy, dx, M, N);
    if (dbias) launch_reduce_bias_bwd(dx, dbias, M, N);
}

// 4. Fused 5-branch Spatial Mixing (C-innermost coalesced weights!): [B, 64, C] -> [B, 64, 5*C]
//   Branch 0: Row  W_row[8, 64, C]   (index: ((r * 64 + j * 8 + col) * C + c))
//   Branch 1: Col  W_col[8, 64, C]   (index: ((col * 64 + i * 8 + r) * C + c))
//   Branch 2: Diag W_diag[15, 64, C] (index: ((did * 64 + j * 8 + dpos) * C + c))
//   Branch 3: Anti W_anti[15, 64, C] (index: ((aid * 64 + j * 8 + apos) * C + c))
//   Branch 4: 3x3  W_3x3[64, 9, C]   (index: ((sq * 9 + k) * C + c))
// LDS-cached 5-branch Spatial Mixing forward: loads h[b, 0..63, c0..c0+31] ONCE into 8 KB LDS (37x fewer VRAM reads!)
template <typename T_OUT>
__global__ void k_spatial5_fwd_lds(
    const float* __restrict__ h,       // [B, 64, C]
    const float* __restrict__ w_row,   // [8, 64, C]
    const float* __restrict__ w_col,   // [8, 64, C]
    const float* __restrict__ w_diag,  // [15, 64, C]
    const float* __restrict__ w_anti,  // [15, 64, C]
    const float* __restrict__ w_3x3,   // [64, 9, C]
    T_OUT* __restrict__ out,           // [B, 64, 5*C]
    int B, int C
) {
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5; // 0..7
    int c = blockIdx.x * 32 + lane;
    int b = blockIdx.y;
    if (b >= B) return;

    __shared__ float sh[64][32];
    const float* hb = h + (size_t)b * 64 * C + c;
    if (c < C) {
        #pragma unroll
        for (int sq = wid; sq < 64; sq += 8) {
            sh[sq][lane] = hb[(size_t)sq * C];
        }
    }
    __syncthreads();
    if (c >= C) return;

    int C5 = 5 * C;
    T_OUT* ob_base = out + (size_t)b * 64 * C5 + c;
    for (int sq = wid; sq < 64; sq += 8) {
        int r = sq >> 3;
        int col = sq & 7;
        T_OUT* ob = ob_base + (size_t)sq * C5;

        // Branch 0: Row
        const float* wr = w_row + (r * 64 + col) * C + c;
        float acc0 = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc0 = fmaf(sh[r * 8 + j][lane], wr[(j * 8) * C], acc0);
        st_val(&ob[0 * C], acc0);

        // Branch 1: Col
        const float* wc = w_col + (col * 64 + r) * C + c;
        float acc1 = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc1 = fmaf(sh[i * 8 + col][lane], wc[(i * 8) * C], acc1);
        st_val(&ob[1 * C], acc1);

        // Branch 2: Main diag
        int did = c_sq_diag_id[sq];
        int dpos = c_sq_diag_pos[sq];
        int dlen = c_diag_len[did];
        const float* wd = w_diag + (did * 64 + dpos) * C + c;
        float acc2 = 0.0f;
        for (int j = 0; j < dlen; ++j) acc2 = fmaf(sh[(int)c_diag_sq[did][j]][lane], wd[(j * 8) * C], acc2);
        st_val(&ob[2 * C], acc2);

        // Branch 3: Anti diag
        int aid = c_sq_anti_id[sq];
        int apos = c_sq_anti_pos[sq];
        int alen = c_anti_len[aid];
        const float* wa = w_anti + (aid * 64 + apos) * C + c;
        float acc3 = 0.0f;
        for (int j = 0; j < alen; ++j) acc3 = fmaf(sh[(int)c_anti_sq[aid][j]][lane], wa[(j * 8) * C], acc3);
        st_val(&ob[3 * C], acc3);

        // Branch 4: Per-square 3x3
        const float* w3 = w_3x3 + (sq * 9) * C + c;
        float acc4 = 0.0f;
        #pragma unroll
        for (int k = 0; k < 9; ++k) {
            int nr = r + c_dr3[k];
            int nc = col + c_dc3[k];
            if (nr >= 0 && nr < 8 && nc >= 0 && nc < 8) {
                acc4 = fmaf(sh[nr * 8 + nc][lane], w3[k * C], acc4);
            }
        }
        st_val(&ob[4 * C], acc4);
    }
}

// 4-board weight-reused LDS Spatial5 forward (4x fewer weight L2 reads + BF16 LDS = 16 KB!)
__global__ void k_spatial5_fwd_lds4(
    const float* __restrict__ h,       // [B, 64, C]
    const float* __restrict__ w_row,   // [8, 64, C]
    const float* __restrict__ w_col,   // [8, 64, C]
    const float* __restrict__ w_diag,  // [15, 64, C]
    const float* __restrict__ w_anti,  // [15, 64, C]
    const float* __restrict__ w_3x3,   // [64, 9, C]
    uint16_t* __restrict__ out,        // [B, 64, 5*C]
    int B, int C
) {
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5; // 0..7
    int c = blockIdx.x * 32 + lane;
    int b0 = blockIdx.y * 4;
    if (b0 >= B) return;
    int cnt = min(4, B - b0);

    __shared__ uint16_t sh[4][64][32];
    size_t stride_h = (size_t)64 * C;
    if (c < C) {
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            if (u < cnt) {
                const float* hb = h + (size_t)(b0 + u) * stride_h + c;
                #pragma unroll
                for (int sq = wid; sq < 64; sq += 8) {
                    sh[u][sq][lane] = (uint16_t)f32_to_bf16_rn(hb[(size_t)sq * C]);
                }
            }
        }
    }
    __syncthreads();
    if (c >= C) return;

    int C5 = 5 * C;
    size_t stride_o = (size_t)64 * C5;
    for (int sq = wid; sq < 64; sq += 8) {
        int r = sq >> 3;
        int col = sq & 7;
        size_t sq_off = (size_t)sq * C5 + c;

        // Branch 0: Row
        {
            const float* wr = w_row + (r * 64 + col) * C + c;
            float a0 = 0, a1 = 0, a2 = 0, a3 = 0;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float wv = wr[(j * 8) * C];
                int s = r * 8 + j;
                a0 = fmaf(ld_val(&sh[0][s][lane]), wv, a0);
                a1 = fmaf(ld_val(&sh[1][s][lane]), wv, a1);
                a2 = fmaf(ld_val(&sh[2][s][lane]), wv, a2);
                a3 = fmaf(ld_val(&sh[3][s][lane]), wv, a3);
            }
            if (cnt > 0) st_val(&out[(size_t)(b0 + 0) * stride_o + sq_off + 0 * C], a0);
            if (cnt > 1) st_val(&out[(size_t)(b0 + 1) * stride_o + sq_off + 0 * C], a1);
            if (cnt > 2) st_val(&out[(size_t)(b0 + 2) * stride_o + sq_off + 0 * C], a2);
            if (cnt > 3) st_val(&out[(size_t)(b0 + 3) * stride_o + sq_off + 0 * C], a3);
        }
        // Branch 1: Col
        {
            const float* wc = w_col + (col * 64 + r) * C + c;
            float a0 = 0, a1 = 0, a2 = 0, a3 = 0;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float wv = wc[(i * 8) * C];
                int s = i * 8 + col;
                a0 = fmaf(ld_val(&sh[0][s][lane]), wv, a0);
                a1 = fmaf(ld_val(&sh[1][s][lane]), wv, a1);
                a2 = fmaf(ld_val(&sh[2][s][lane]), wv, a2);
                a3 = fmaf(ld_val(&sh[3][s][lane]), wv, a3);
            }
            if (cnt > 0) st_val(&out[(size_t)(b0 + 0) * stride_o + sq_off + 1 * C], a0);
            if (cnt > 1) st_val(&out[(size_t)(b0 + 1) * stride_o + sq_off + 1 * C], a1);
            if (cnt > 2) st_val(&out[(size_t)(b0 + 2) * stride_o + sq_off + 1 * C], a2);
            if (cnt > 3) st_val(&out[(size_t)(b0 + 3) * stride_o + sq_off + 1 * C], a3);
        }
        // Branch 2: Main diag
        {
            int did = c_sq_diag_id[sq], dpos = c_sq_diag_pos[sq], dlen = c_diag_len[did];
            const float* wd = w_diag + (did * 64 + dpos) * C + c;
            float a0 = 0, a1 = 0, a2 = 0, a3 = 0;
            for (int j = 0; j < dlen; ++j) {
                float wv = wd[(j * 8) * C];
                int s = (int)c_diag_sq[did][j];
                a0 = fmaf(ld_val(&sh[0][s][lane]), wv, a0);
                a1 = fmaf(ld_val(&sh[1][s][lane]), wv, a1);
                a2 = fmaf(ld_val(&sh[2][s][lane]), wv, a2);
                a3 = fmaf(ld_val(&sh[3][s][lane]), wv, a3);
            }
            if (cnt > 0) st_val(&out[(size_t)(b0 + 0) * stride_o + sq_off + 2 * C], a0);
            if (cnt > 1) st_val(&out[(size_t)(b0 + 1) * stride_o + sq_off + 2 * C], a1);
            if (cnt > 2) st_val(&out[(size_t)(b0 + 2) * stride_o + sq_off + 2 * C], a2);
            if (cnt > 3) st_val(&out[(size_t)(b0 + 3) * stride_o + sq_off + 2 * C], a3);
        }
        // Branch 3: Anti diag
        {
            int aid = c_sq_anti_id[sq], apos = c_sq_anti_pos[sq], alen = c_anti_len[aid];
            const float* wa = w_anti + (aid * 64 + apos) * C + c;
            float a0 = 0, a1 = 0, a2 = 0, a3 = 0;
            for (int j = 0; j < alen; ++j) {
                float wv = wa[(j * 8) * C];
                int s = (int)c_anti_sq[aid][j];
                a0 = fmaf(ld_val(&sh[0][s][lane]), wv, a0);
                a1 = fmaf(ld_val(&sh[1][s][lane]), wv, a1);
                a2 = fmaf(ld_val(&sh[2][s][lane]), wv, a2);
                a3 = fmaf(ld_val(&sh[3][s][lane]), wv, a3);
            }
            if (cnt > 0) st_val(&out[(size_t)(b0 + 0) * stride_o + sq_off + 3 * C], a0);
            if (cnt > 1) st_val(&out[(size_t)(b0 + 1) * stride_o + sq_off + 3 * C], a1);
            if (cnt > 2) st_val(&out[(size_t)(b0 + 2) * stride_o + sq_off + 3 * C], a2);
            if (cnt > 3) st_val(&out[(size_t)(b0 + 3) * stride_o + sq_off + 3 * C], a3);
        }
        // Branch 4: Per-square 3x3
        {
            const float* w3 = w_3x3 + (sq * 9) * C + c;
            float a0 = 0, a1 = 0, a2 = 0, a3 = 0;
            #pragma unroll
            for (int k = 0; k < 9; ++k) {
                int nr = r + c_dr3[k], nc = col + c_dc3[k];
                if (nr >= 0 && nr < 8 && nc >= 0 && nc < 8) {
                    float wv = w3[k * C];
                    int s = nr * 8 + nc;
                    a0 = fmaf(ld_val(&sh[0][s][lane]), wv, a0);
                    a1 = fmaf(ld_val(&sh[1][s][lane]), wv, a1);
                    a2 = fmaf(ld_val(&sh[2][s][lane]), wv, a2);
                    a3 = fmaf(ld_val(&sh[3][s][lane]), wv, a3);
                }
            }
            if (cnt > 0) st_val(&out[(size_t)(b0 + 0) * stride_o + sq_off + 4 * C], a0);
            if (cnt > 1) st_val(&out[(size_t)(b0 + 1) * stride_o + sq_off + 4 * C], a1);
            if (cnt > 2) st_val(&out[(size_t)(b0 + 2) * stride_o + sq_off + 4 * C], a2);
            if (cnt > 3) st_val(&out[(size_t)(b0 + 3) * stride_o + sq_off + 4 * C], a3);
        }
    }
}

static inline void launch_spatial5_fwd(
    const float* h, const float* w_row, const float* w_col,
    const float* w_diag, const float* w_anti, const float* w_3x3,
    void* out, int B, int C, bool out_bf16, hipStream_t stream = 0
) {
    if (out_bf16 && B >= 4) {
        dim3 grid((C + 31) / 32, (B + 3) / 4);
        k_spatial5_fwd_lds4<<<grid, 256, 0, stream>>>(h, w_row, w_col, w_diag, w_anti, w_3x3, (uint16_t*)out, B, C);
    } else if (out_bf16) {
        dim3 grid((C + 31) / 32, B);
        k_spatial5_fwd_lds<uint16_t><<<grid, 256, 0, stream>>>(h, w_row, w_col, w_diag, w_anti, w_3x3, (uint16_t*)out, B, C);
    } else {
        dim3 grid((C + 31) / 32, B);
        k_spatial5_fwd_lds<float><<<grid, 256, 0, stream>>>(h, w_row, w_col, w_diag, w_anti, w_3x3, (float*)out, B, C);
    }
}

// LDS-cached 5-branch Spatial backward dx: loads each branch of dout ONCE into 8 KB LDS!
template <typename T_IN>
__global__ void k_spatial5_bwd_dx_lds(
    const T_IN* __restrict__ dout,    // [B, 64, 5*C]
    const float* __restrict__ w_row,
    const float* __restrict__ w_col,
    const float* __restrict__ w_diag,
    const float* __restrict__ w_anti,
    const float* __restrict__ w_3x3,
    float* __restrict__ dh,            // [B, 64, C]
    int B, int C
) {
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5; // 0..7
    int c = blockIdx.x * 32 + lane;
    int b = blockIdx.y;
    if (b >= B) return;

    __shared__ float sd[64][32];
    int C5 = 5 * C;
    const T_IN* db = dout + (size_t)b * 64 * C5 + c;
    float acc[8] = {0,0,0,0,0,0,0,0};

    // Branch 0: Row
    if (c < C) {
        #pragma unroll
        for (int u = 0; u < 8; ++u) { int sq = wid + u * 8; sd[sq][lane] = ld_val(&db[(size_t)sq * C5 + 0 * C]); }
    }
    __syncthreads();
    if (c < C) {
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            int sq = wid + u * 8; int r = sq >> 3, col = sq & 7;
            const float* wr = w_row + (r * 64 + col * 8) * C + c;
            #pragma unroll
            for (int k = 0; k < 8; ++k) acc[u] = fmaf(sd[r * 8 + k][lane], wr[k * C], acc[u]);
        }
    }
    __syncthreads();

    // Branch 1: Col
    if (c < C) {
        #pragma unroll
        for (int u = 0; u < 8; ++u) { int sq = wid + u * 8; sd[sq][lane] = ld_val(&db[(size_t)sq * C5 + 1 * C]); }
    }
    __syncthreads();
    if (c < C) {
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            int sq = wid + u * 8; int r = sq >> 3, col = sq & 7;
            const float* wc = w_col + (col * 64 + r * 8) * C + c;
            #pragma unroll
            for (int k = 0; k < 8; ++k) acc[u] = fmaf(sd[k * 8 + col][lane], wc[k * C], acc[u]);
        }
    }
    __syncthreads();

    // Branch 2: Main diag
    if (c < C) {
        #pragma unroll
        for (int u = 0; u < 8; ++u) { int sq = wid + u * 8; sd[sq][lane] = ld_val(&db[(size_t)sq * C5 + 2 * C]); }
    }
    __syncthreads();
    if (c < C) {
        for (int u = 0; u < 8; ++u) {
            int sq = wid + u * 8;
            int did = c_sq_diag_id[sq], dpos = c_sq_diag_pos[sq], dlen = c_diag_len[did];
            const float* wd = w_diag + (did * 64 + dpos * 8) * C + c;
            for (int k = 0; k < dlen; ++k) acc[u] = fmaf(sd[(int)c_diag_sq[did][k]][lane], wd[k * C], acc[u]);
        }
    }
    __syncthreads();

    // Branch 3: Anti diag
    if (c < C) {
        #pragma unroll
        for (int u = 0; u < 8; ++u) { int sq = wid + u * 8; sd[sq][lane] = ld_val(&db[(size_t)sq * C5 + 3 * C]); }
    }
    __syncthreads();
    if (c < C) {
        for (int u = 0; u < 8; ++u) {
            int sq = wid + u * 8;
            int aid = c_sq_anti_id[sq], apos = c_sq_anti_pos[sq], alen = c_anti_len[aid];
            const float* wa = w_anti + (aid * 64 + apos * 8) * C + c;
            for (int k = 0; k < alen; ++k) acc[u] = fmaf(sd[(int)c_anti_sq[aid][k]][lane], wa[k * C], acc[u]);
        }
    }
    __syncthreads();

    // Branch 4: Per-square 3x3
    if (c < C) {
        #pragma unroll
        for (int u = 0; u < 8; ++u) { int sq = wid + u * 8; sd[sq][lane] = ld_val(&db[(size_t)sq * C5 + 4 * C]); }
    }
    __syncthreads();
    if (c < C) {
        float* dhb = dh + (size_t)b * 64 * C + c;
        for (int u = 0; u < 8; ++u) {
            int sq = wid + u * 8; int r = sq >> 3, col = sq & 7;
            float a = acc[u];
            #pragma unroll
            for (int k = 0; k < 9; ++k) {
                int nr = r - c_dr3[k];
                int nc = col - c_dc3[k];
                if (nr >= 0 && nr < 8 && nc >= 0 && nc < 8) {
                    int nsq = nr * 8 + nc;
                    a = fmaf(sd[nsq][lane], w_3x3[(nsq * 9 + k) * C + c], a);
                }
            }
            dhb[(size_t)sq * C] = a;
        }
    }
}

// 4-board weight-reused LDS Spatial5 backward dx (4x fewer weight L2 reads + raw BF16 LDS copy!)
__global__ void k_spatial5_bwd_dx_lds4(
    const uint16_t* __restrict__ dout, // [B, 64, 5*C]
    const float* __restrict__ w_row,
    const float* __restrict__ w_col,
    const float* __restrict__ w_diag,
    const float* __restrict__ w_anti,
    const float* __restrict__ w_3x3,
    float* __restrict__ dh,            // [B, 64, C]
    int B, int C
) {
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5; // 0..7
    int c = blockIdx.x * 32 + lane;
    int b0 = blockIdx.y * 4;
    if (b0 >= B) return;
    int cnt = min(4, B - b0);

    __shared__ uint16_t sd[4][64][32];
    int C5 = 5 * C;
    size_t stride_d = (size_t)64 * C5;
    float acc[4][8];
    #pragma unroll
    for (int u = 0; u < 4; ++u)
        #pragma unroll
        for (int s = 0; s < 8; ++s) acc[u][s] = 0.0f;

    auto load_branch = [&](int br) {
        if (c < C) {
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                if (u < cnt) {
                    const uint16_t* db = dout + (size_t)(b0 + u) * stride_d + (size_t)br * C + c;
                    #pragma unroll
                    for (int s = 0; s < 8; ++s) {
                        int sq = wid + s * 8;
                        sd[u][sq][lane] = db[(size_t)sq * C5];
                    }
                }
            }
        }
        __syncthreads();
    };

    // Branch 0: Row
    load_branch(0);
    if (c < C) {
        for (int s = 0; s < 8; ++s) {
            int sq = wid + s * 8; int r = sq >> 3, col = sq & 7;
            const float* wr = w_row + (r * 64 + col * 8) * C + c;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float wv = wr[k * C];
                int nsq = r * 8 + k;
                acc[0][s] = fmaf(ld_val(&sd[0][nsq][lane]), wv, acc[0][s]);
                acc[1][s] = fmaf(ld_val(&sd[1][nsq][lane]), wv, acc[1][s]);
                acc[2][s] = fmaf(ld_val(&sd[2][nsq][lane]), wv, acc[2][s]);
                acc[3][s] = fmaf(ld_val(&sd[3][nsq][lane]), wv, acc[3][s]);
            }
        }
    }
    __syncthreads();

    // Branch 1: Col
    load_branch(1);
    if (c < C) {
        for (int s = 0; s < 8; ++s) {
            int sq = wid + s * 8; int r = sq >> 3, col = sq & 7;
            const float* wc = w_col + (col * 64 + r * 8) * C + c;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float wv = wc[k * C];
                int nsq = k * 8 + col;
                acc[0][s] = fmaf(ld_val(&sd[0][nsq][lane]), wv, acc[0][s]);
                acc[1][s] = fmaf(ld_val(&sd[1][nsq][lane]), wv, acc[1][s]);
                acc[2][s] = fmaf(ld_val(&sd[2][nsq][lane]), wv, acc[2][s]);
                acc[3][s] = fmaf(ld_val(&sd[3][nsq][lane]), wv, acc[3][s]);
            }
        }
    }
    __syncthreads();

    // Branch 2: Main diag
    load_branch(2);
    if (c < C) {
        for (int s = 0; s < 8; ++s) {
            int sq = wid + s * 8;
            int did = c_sq_diag_id[sq], dpos = c_sq_diag_pos[sq], dlen = c_diag_len[did];
            const float* wd = w_diag + (did * 64 + dpos * 8) * C + c;
            for (int k = 0; k < dlen; ++k) {
                float wv = wd[k * C];
                int nsq = (int)c_diag_sq[did][k];
                acc[0][s] = fmaf(ld_val(&sd[0][nsq][lane]), wv, acc[0][s]);
                acc[1][s] = fmaf(ld_val(&sd[1][nsq][lane]), wv, acc[1][s]);
                acc[2][s] = fmaf(ld_val(&sd[2][nsq][lane]), wv, acc[2][s]);
                acc[3][s] = fmaf(ld_val(&sd[3][nsq][lane]), wv, acc[3][s]);
            }
        }
    }
    __syncthreads();

    // Branch 3: Anti diag
    load_branch(3);
    if (c < C) {
        for (int s = 0; s < 8; ++s) {
            int sq = wid + s * 8;
            int aid = c_sq_anti_id[sq], apos = c_sq_anti_pos[sq], alen = c_anti_len[aid];
            const float* wa = w_anti + (aid * 64 + apos * 8) * C + c;
            for (int k = 0; k < alen; ++k) {
                float wv = wa[k * C];
                int nsq = (int)c_anti_sq[aid][k];
                acc[0][s] = fmaf(ld_val(&sd[0][nsq][lane]), wv, acc[0][s]);
                acc[1][s] = fmaf(ld_val(&sd[1][nsq][lane]), wv, acc[1][s]);
                acc[2][s] = fmaf(ld_val(&sd[2][nsq][lane]), wv, acc[2][s]);
                acc[3][s] = fmaf(ld_val(&sd[3][nsq][lane]), wv, acc[3][s]);
            }
        }
    }
    __syncthreads();

    // Branch 4: Per-square 3x3
    load_branch(4);
    if (c < C) {
        size_t stride_h = (size_t)64 * C;
        for (int s = 0; s < 8; ++s) {
            int sq = wid + s * 8; int r = sq >> 3, col = sq & 7;
            float a0 = acc[0][s], a1 = acc[1][s], a2 = acc[2][s], a3 = acc[3][s];
            #pragma unroll
            for (int k = 0; k < 9; ++k) {
                int nr = r - c_dr3[k], nc = col - c_dc3[k];
                if (nr >= 0 && nr < 8 && nc >= 0 && nc < 8) {
                    int nsq = nr * 8 + nc;
                    float wv = w_3x3[(nsq * 9 + k) * C + c];
                    a0 = fmaf(ld_val(&sd[0][nsq][lane]), wv, a0);
                    a1 = fmaf(ld_val(&sd[1][nsq][lane]), wv, a1);
                    a2 = fmaf(ld_val(&sd[2][nsq][lane]), wv, a2);
                    a3 = fmaf(ld_val(&sd[3][nsq][lane]), wv, a3);
                }
            }
            if (cnt > 0) dh[(size_t)(b0 + 0) * stride_h + (size_t)sq * C + c] = a0;
            if (cnt > 1) dh[(size_t)(b0 + 1) * stride_h + (size_t)sq * C + c] = a1;
            if (cnt > 2) dh[(size_t)(b0 + 2) * stride_h + (size_t)sq * C + c] = a2;
            if (cnt > 3) dh[(size_t)(b0 + 3) * stride_h + (size_t)sq * C + c] = a3;
        }
    }
}

static inline void launch_spatial5_bwd_dx(
    const void* dout, const float* w_row, const float* w_col,
    const float* w_diag, const float* w_anti, const float* w_3x3,
    float* dh, int B, int C, bool in_bf16
) {
    if (in_bf16 && B >= 4) {
        dim3 grid((C + 31) / 32, (B + 3) / 4);
        k_spatial5_bwd_dx_lds4<<<grid, 256>>>((const uint16_t*)dout, w_row, w_col, w_diag, w_anti, w_3x3, dh, B, C);
    } else if (in_bf16) {
        dim3 grid((C + 31) / 32, B);
        k_spatial5_bwd_dx_lds<uint16_t><<<grid, 256>>>((const uint16_t*)dout, w_row, w_col, w_diag, w_anti, w_3x3, dh, B, C);
    } else {
        dim3 grid((C + 31) / 32, B);
        k_spatial5_bwd_dx_lds<float><<<grid, 256>>>((const float*)dout, w_row, w_col, w_diag, w_anti, w_3x3, dh, B, C);
    }
}

// 4-board-unrolled LDS-reused Spatial 5-branch backward dW for lines (4x fewer barriers + 8x fewer VRAM reads!)
template <typename T_IN>
__global__ void k_spatial5_bwd_dw_line_lds(
    const float* __restrict__ h,
    const T_IN* __restrict__ dout,
    float* __restrict__ dw_row,
    float* __restrict__ dw_col,
    float* __restrict__ dw_diag,
    float* __restrict__ dw_anti,
    int B, int C, int b_per_split
) {
    int lane = threadIdx.x & 31;
    int j = threadIdx.x >> 5; // 0..7
    int c = blockIdx.x * 32 + lane;
    int lid = blockIdx.y; // 0..45
    int b_start = blockIdx.z * b_per_split;
    int b_end = min(b_start + b_per_split, B);
    if (b_start >= b_end) return;

    int len = 8, branch = 0;
    int sq_j = 0;
    float* dst_base = nullptr;
    if (lid < 8) {
        int r = lid; sq_j = r * 8 + j; branch = 0;
        dst_base = &dw_row[(r * 64 + j * 8) * C + c];
    } else if (lid < 16) {
        int col = lid - 8; sq_j = j * 8 + col; branch = 1;
        dst_base = &dw_col[(col * 64 + j * 8) * C + c];
    } else if (lid < 31) {
        int did = lid - 16; len = c_diag_len[did]; branch = 2;
        if (j < len) sq_j = c_diag_sq[did][j];
        dst_base = &dw_diag[(did * 64 + j * 8) * C + c];
    } else {
        int aid = lid - 31; len = c_anti_len[aid]; branch = 3;
        if (j < len) sq_j = c_anti_sq[aid][j];
        dst_base = &dw_anti[(aid * 64 + j * 8) * C + c];
    }

    __shared__ float sh[4][8][32];
    __shared__ float sd[4][8][32];

    int C5 = 5 * C;
    size_t stride_h = (size_t)64 * C;
    size_t stride_d = (size_t)64 * C5;
    size_t off_h = (size_t)sq_j * C + c;
    size_t off_d = (size_t)sq_j * C5 + (size_t)branch * C + c;

    float acc[8] = {0,0,0,0,0,0,0,0};
    for (int b0 = b_start; b0 < b_end; b0 += 4) {
        int cnt = min(4, b_end - b0);
        if (j < len && c < C) {
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                if (u < cnt) {
                    size_t bb = (size_t)(b0 + u);
                    sh[u][j][lane] = h[bb * stride_h + off_h];
                    sd[u][j][lane] = ld_val(&dout[bb * stride_d + off_d]);
                }
            }
        }
        __syncthreads();
        if (j < len && c < C) {
            for (int u = 0; u < cnt; ++u) {
                float hv = sh[u][j][lane];
                for (int k = 0; k < len; ++k) {
                    acc[k] = fmaf(hv, sd[u][k][lane], acc[k]);
                }
            }
        }
        __syncthreads();
    }
    if (j < len && c < C) {
        if (gridDim.z == 1) {
            for (int k = 0; k < len; ++k) dst_base[(size_t)k * C] += acc[k];
        } else {
            for (int k = 0; k < len; ++k) atomicAdd(&dst_base[(size_t)k * C], acc[k]);
        }
    }
}

// 4-board-unrolled LDS-reused Spatial 3x3 backward dW (4x fewer barriers + 3x fewer h reads + 9x fewer dout reads!)
template <typename T_IN>
__global__ void k_spatial5_bwd_dw_3x3_lds(
    const float* __restrict__ h,
    const T_IN* __restrict__ dout,
    float* __restrict__ dw_3x3, // [64, 9, C]
    int B, int C, int b_per_split
) {
    int lane = threadIdx.x & 31;
    int col = threadIdx.x >> 5; // 0..7
    int c = blockIdx.x * 32 + lane;
    int r = blockIdx.y; // 0..7
    int b_start = blockIdx.z * b_per_split;
    int b_end = min(b_start + b_per_split, B);
    if (b_start >= b_end) return;

    __shared__ float sh[4][24][32]; // 4 boards x 3 rows (r-1, r, r+1) x 8 cols x 32 ch = 12 KB
    int C5 = 5 * C;
    int sq = r * 8 + col;
    size_t stride_h = (size_t)64 * C;
    size_t stride_d = (size_t)64 * C5;
    size_t off_d = (size_t)sq * C5 + (size_t)4 * C + c;

    float acc[9] = {0,0,0,0,0,0,0,0,0};
    for (int b0 = b_start; b0 < b_end; b0 += 4) {
        int cnt = min(4, b_end - b0);
        float dvs[4];
        if (c < C) {
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                if (u < cnt) {
                    size_t bb = (size_t)(b0 + u);
                    const float* hb = h + bb * stride_h + c;
                    dvs[u] = ld_val(&dout[bb * stride_d + off_d]);
                    #pragma unroll
                    for (int dr = -1; dr <= 1; ++dr) {
                        int rr = r + dr;
                        sh[u][(dr + 1) * 8 + col][lane] = (rr >= 0 && rr < 8) ? hb[(size_t)(rr * 8 + col) * C] : 0.0f;
                    }
                }
            }
        }
        __syncthreads();
        if (c < C) {
            for (int u = 0; u < cnt; ++u) {
                float dv = dvs[u];
                #pragma unroll
                for (int k = 0; k < 9; ++k) {
                    int nr = r + c_dr3[k];
                    int nc = col + c_dc3[k];
                    if (nr >= 0 && nr < 8 && nc >= 0 && nc < 8) {
                        acc[k] = fmaf(sh[u][(c_dr3[k] + 1) * 8 + nc][lane], dv, acc[k]);
                    }
                }
            }
        }
        __syncthreads();
    }
    if (c < C) {
        float* dst = &dw_3x3[(sq * 9) * C + c];
        #pragma unroll
        for (int k = 0; k < 9; ++k) {
            int nr = r + c_dr3[k];
            int nc = col + c_dc3[k];
            if (nr >= 0 && nr < 8 && nc >= 0 && nc < 8) {
                if (gridDim.z == 1) dst[(size_t)k * C] += acc[k];
                else atomicAdd(&dst[(size_t)k * C], acc[k]);
            }
        }
    }
}

static inline void launch_spatial5_bwd_dw(
    const float* h, const void* dout,
    float* dw_row, float* dw_col, float* dw_diag, float* dw_anti, float* dw_3x3,
    int B, int C, bool in_bf16
) {
    int splits = (B >= 128) ? 8 : 1;
    int b_per = (B + splits - 1) / splits;
    dim3 g_line((C + 31) / 32, 46, splits);
    dim3 g_3x3((C + 31) / 32, 8, splits);
    if (in_bf16) {
        k_spatial5_bwd_dw_line_lds<uint16_t><<<g_line, 256>>>(h, (const uint16_t*)dout, dw_row, dw_col, dw_diag, dw_anti, B, C, b_per);
        k_spatial5_bwd_dw_3x3_lds<uint16_t><<<g_3x3, 256>>>(h, (const uint16_t*)dout, dw_3x3, B, C, b_per);
    } else {
        k_spatial5_bwd_dw_line_lds<float><<<g_line, 256>>>(h, (const float*)dout, dw_row, dw_col, dw_diag, dw_anti, B, C, b_per);
        k_spatial5_bwd_dw_3x3_lds<float><<<g_3x3, 256>>>(h, (const float*)dout, dw_3x3, B, C, b_per);
    }
}

// Fused bias + LayerScale residual add: y = x + ls * (z + bias)
__global__ void k_layerscale_bias_add_fwd(
    const float* __restrict__ x, const float* __restrict__ z,
    const float* __restrict__ bias, const float* __restrict__ ls,
    float* __restrict__ y, int M, int C
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * C) return;
    int c = idx % C;
    float zb = z[idx] + (bias ? bias[c] : 0.0f);
    y[idx] = x[idx] + ls[c] * zb;
}

// Single-pass fused LayerScale + bias backward: computes dz, dls, and dbias in 1 pass instead of 3!
__global__ void k_layerscale_bias_bwd_fused(
    const float* __restrict__ dy, const float* __restrict__ z,
    const float* __restrict__ bias, const float* __restrict__ ls,
    float* __restrict__ dz, float* __restrict__ dls, float* __restrict__ dbias,
    int M, int C, int m_per_split
) {
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int c = blockIdx.x * 32 + lane;
    int m_start = blockIdx.y * m_per_split;
    int m_end = min(m_start + m_per_split, M);
    float s_dls = 0.0f, s_db = 0.0f;
    if (c < C) {
        float bc = bias ? bias[c] : 0.0f;
        float lsc = ls[c];
        for (int m = m_start + wid; m < m_end; m += 8) {
            size_t off = (size_t)m * C + c;
            float g = dy[off];
            float dzv = g * lsc;
            dz[off] = dzv;
            s_dls += g * (z[off] + bc);
            s_db += dzv;
        }
    }
    __shared__ float sd1[8][32], sd2[8][32];
    sd1[wid][lane] = s_dls;
    sd2[wid][lane] = s_db;
    __syncthreads();
    if (wid == 0 && c < C) {
        float t_dls = sd1[0][lane] + sd1[1][lane] + sd1[2][lane] + sd1[3][lane]
                    + sd1[4][lane] + sd1[5][lane] + sd1[6][lane] + sd1[7][lane];
        float t_db  = sd2[0][lane] + sd2[1][lane] + sd2[2][lane] + sd2[3][lane]
                    + sd2[4][lane] + sd2[5][lane] + sd2[6][lane] + sd2[7][lane];
        if (gridDim.y == 1) {
            dls[c] += t_dls;
            if (dbias) dbias[c] += t_db;
        } else {
            atomicAdd(&dls[c], t_dls);
            if (dbias) atomicAdd(&dbias[c], t_db);
        }
    }
}

static inline void launch_layerscale_bias_bwd(
    const float* dy, const float* z, const float* bias, const float* ls,
    float* dz, float* dls, float* dbias, int M, int C
) {
    int splits = (M >= 4096) ? 32 : 1;
    int m_per = (M + splits - 1) / splits;
    dim3 g((C + 31) / 32, splits);
    k_layerscale_bias_bwd_fused<<<g, 256>>>(dy, z, bias, ls, dz, dls, dbias, M, C, m_per);
}

// Fused bias + SwiGLU: input uv [M, 2*H], bias [2*H] -> out [M, H] = silu(u + bu) * (v + bv)
template <typename T>
__global__ void k_swiglu_fwd_t(const T* __restrict__ uv, const float* __restrict__ bias,
                               T* __restrict__ out, int M, int H) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * H) return;
    int h = idx % H;
    int m = idx / H;
    float u = ld_val(&uv[(size_t)m * (2 * H) + h]) + (bias ? bias[h] : 0.0f);
    float v = ld_val(&uv[(size_t)m * (2 * H) + H + h]) + (bias ? bias[H + h] : 0.0f);
    st_val(&out[idx], silu_f(u) * v);
}

static inline void launch_swiglu_fwd(
    const void* uv, const float* bias, void* out, int M, int H, bool is_bf16, hipStream_t stream = 0
) {
    if (is_bf16) {
        k_swiglu_fwd_t<uint16_t><<<(M * H + 255) / 256, 256, 0, stream>>>((const uint16_t*)uv, bias, (uint16_t*)out, M, H);
    } else {
        k_swiglu_fwd_t<float><<<(M * H + 255) / 256, 256, 0, stream>>>((const float*)uv, bias, (float*)out, M, H);
    }
}

// Single-pass fused SwiGLU + bias backward: eliminates 200 MB second read of duv!
template <typename T>
__global__ void k_swiglu_bwd_fused(
    const T* __restrict__ uv, const float* __restrict__ bias,
    const T* __restrict__ dout,
    T* __restrict__ duv, float* __restrict__ dbias,
    int M, int H, int m_per_split
) {
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int h = blockIdx.x * 32 + lane;
    int m_start = blockIdx.y * m_per_split;
    int m_end = min(m_start + m_per_split, M);
    float su = 0.0f, sv = 0.0f;
    if (h < H) {
        float bu = bias ? bias[h] : 0.0f;
        float bv = bias ? bias[H + h] : 0.0f;
        int H2 = 2 * H;
        for (int m = m_start + wid; m < m_end; m += 8) {
            size_t base = (size_t)m * H2 + h;
            float u = ld_val(&uv[base]) + bu;
            float v = ld_val(&uv[base + H]) + bv;
            float g = ld_val(&dout[(size_t)m * H + h]);
            float s = 1.0f / (1.0f + expf(-u));
            float silu_u = u * s;
            float dsilu_u = s * (1.0f + u * (1.0f - s));
            float du = g * v * dsilu_u;
            float dv = g * silu_u;
            st_val(&duv[base], du);
            st_val(&duv[base + H], dv);
            su += du;
            sv += dv;
        }
    }
    __shared__ float s1[8][32], s2[8][32];
    s1[wid][lane] = su;
    s2[wid][lane] = sv;
    __syncthreads();
    if (wid == 0 && h < H && dbias) {
        float tu = s1[0][lane] + s1[1][lane] + s1[2][lane] + s1[3][lane]
                 + s1[4][lane] + s1[5][lane] + s1[6][lane] + s1[7][lane];
        float tv = s2[0][lane] + s2[1][lane] + s2[2][lane] + s2[3][lane]
                 + s2[4][lane] + s2[5][lane] + s2[6][lane] + s2[7][lane];
        if (gridDim.y == 1) {
            dbias[h] += tu;
            dbias[H + h] += tv;
        } else {
            atomicAdd(&dbias[h], tu);
            atomicAdd(&dbias[H + h], tv);
        }
    }
}

static inline void launch_swiglu_bwd(
    const void* uv, const float* bias, const void* dout,
    void* duv, float* dbias, int M, int H, bool is_bf16
) {
    int splits = (M >= 4096) ? 32 : 1;
    int m_per = (M + splits - 1) / splits;
    dim3 g((H + 31) / 32, splits);
    if (is_bf16) {
        k_swiglu_bwd_fused<uint16_t><<<g, 256>>>((const uint16_t*)uv, bias, (const uint16_t*)dout, (uint16_t*)duv, dbias, M, H, m_per);
    } else {
        k_swiglu_bwd_fused<float><<<g, 256>>>((const float*)uv, bias, (const float*)dout, (float*)duv, dbias, M, H, m_per);
    }
}

// Fused bias + SE mean64: x [B, 64, C] + bias [C] -> mean [B, C]
__global__ void k_mean64_bias_fwd(const float* __restrict__ x, const float* __restrict__ bias,
                                  float* __restrict__ mean, int B, int C) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * C) return;
    int c = idx % C;
    int b = idx / C;
    const float* xb = x + (size_t)b * 64 * C + c;
    float s = 0.0f;
    for (int sq = 0; sq < 64; ++sq) s += xb[sq * C];
    mean[idx] = s * (1.0f / 64.0f) + (bias ? bias[c] : 0.0f);
}

// Compute SE sigmoid ONCE per (b, c): sig = sigmoid(logits + bias)
__global__ void k_bias_sigmoid_fwd(const float* __restrict__ logits, const float* __restrict__ bias,
                                   float* __restrict__ sig_out, int B, int C) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * C) return;
    float v = logits[idx] + (bias ? bias[idx % C] : 0.0f);
    sig_out[idx] = 1.0f / (1.0f + expf(-v));
}

// Fused SE gate + mlp_out_b + LayerScale residual add:
// y[b, sq, c] = x1[b, sq, c] + (ls[c] * sig[b, c]) * (mlp[b, sq, c] + mlp_b[c])
__global__ void k_se_ls_add_fwd(
    const float* __restrict__ x1, const float* __restrict__ mlp, const float* __restrict__ mlp_b,
    const float* __restrict__ sig, const float* __restrict__ ls,
    float* __restrict__ y, int B, int C
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * 64 * C) return;
    int c = idx % C;
    int b = (idx / C) >> 6;
    float scale = ls[c] * sig[(size_t)b * C + c];
    float mv = mlp[idx] + (mlp_b ? mlp_b[c] : 0.0f);
    y[idx] = x1[idx] + scale * mv;
}

// Single-pass fused SE + LayerScale + mlp_out_b backward (3 passes -> 1 pass!)
__global__ void k_se_ls_bwd_fused(
    const float* __restrict__ mlp, const float* __restrict__ mlp_b,
    const float* __restrict__ sig, const float* __restrict__ ls,
    const float* __restrict__ dy, float* __restrict__ dmlp, float* __restrict__ dgate_logits,
    float* __restrict__ dls, float* __restrict__ dmlp_b,
    int B, int C, int b_per_split
) {
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int c = blockIdx.x * 32 + lane;
    int b_start = blockIdx.y * b_per_split;
    int b_end = min(b_start + b_per_split, B);
    float s_dls = 0.0f, s_db = 0.0f;
    if (c < C) {
        float lsc = ls[c];
        float mb = mlp_b ? mlp_b[c] : 0.0f;
        for (int b = b_start + wid; b < b_end; b += 8) {
            size_t bidx = (size_t)b * C + c;
            float s = sig[bidx];
            float ls_s = lsc * s;
            const float* xb = mlp + (size_t)b * 64 * C + c;
            const float* dyb = dy + (size_t)b * 64 * C + c;
            float* dxb = dmlp + (size_t)b * 64 * C + c;
            float sum_gx = 0.0f, sum_g = 0.0f;
            for (int sq = 0; sq < 64; ++sq) {
                float g = dyb[sq * C];
                dxb[sq * C] = g * ls_s;
                sum_gx += g * (xb[sq * C] + mb);
                sum_g += g;
            }
            dgate_logits[bidx] = sum_gx * lsc * s * (1.0f - s);
            s_dls += s * sum_gx;
            s_db += ls_s * sum_g;
        }
    }
    __shared__ float sd1[8][32], sd2[8][32];
    sd1[wid][lane] = s_dls;
    sd2[wid][lane] = s_db;
    __syncthreads();
    if (wid == 0 && c < C) {
        float t_dls = sd1[0][lane] + sd1[1][lane] + sd1[2][lane] + sd1[3][lane]
                    + sd1[4][lane] + sd1[5][lane] + sd1[6][lane] + sd1[7][lane];
        float t_db  = sd2[0][lane] + sd2[1][lane] + sd2[2][lane] + sd2[3][lane]
                    + sd2[4][lane] + sd2[5][lane] + sd2[6][lane] + sd2[7][lane];
        if (gridDim.y == 1) {
            dls[c] += t_dls;
            if (dmlp_b) dmlp_b[c] += t_db;
        } else {
            atomicAdd(&dls[c], t_dls);
            if (dmlp_b) atomicAdd(&dmlp_b[c], t_db);
        }
    }
}

static inline void launch_se_ls_bwd(
    const float* mlp, const float* mlp_b, const float* sig, const float* ls,
    const float* dy, float* dmlp, float* dgate_logits, float* dls, float* dmlp_b, int B, int C
) {
    int splits = (B >= 64) ? 16 : 1;
    int b_per = (B + splits - 1) / splits;
    dim3 g((C + 31) / 32, splits);
    k_se_ls_bwd_fused<<<g, 256>>>(mlp, mlp_b, sig, ls, dy, dmlp, dgate_logits, dls, dmlp_b, B, C, b_per);
}

__global__ void k_add_mean64_bwd(const float* __restrict__ dmean, float* __restrict__ dx, int B, int C) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * 64 * C) return;
    int c = idx % C;
    int b = (idx / C) >> 6;
    dx[idx] += dmean[b * C + c] * (1.0f / 64.0f);
}

// Head concat: [pos_flat(64*HEAD_C=2048), avg(C), max(C), g_emb(128)] -> head_in[B, H_IN]
__global__ void k_head_concat_fwd(
    const float* __restrict__ h_f,      // [B, 64, C]
    const float* __restrict__ pos_feat, // [B, 64, HEAD_C]
    const float* __restrict__ g_emb,    // [B, GLOBAL_DIM]
    float* __restrict__ head_in,        // [B, H_IN]
    uint8_t* __restrict__ max_idx,      // [B, C]
    int B, int C, int H_IN
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * H_IN) return;
    int j = idx % H_IN;
    int b = idx / H_IN;
    int pos_dim = 64 * HEAD_C;
    if (j < pos_dim) {
        head_in[idx] = pos_feat[(size_t)b * pos_dim + j];
    } else if (j < pos_dim + C) {
        int c = j - pos_dim;
        const float* hb = h_f + (size_t)b * 64 * C + c;
        float s = 0.0f;
        for (int sq = 0; sq < 64; ++sq) s += hb[sq * C];
        head_in[idx] = s * (1.0f / 64.0f);
    } else if (j < pos_dim + 2 * C) {
        int c = j - pos_dim - C;
        const float* hb = h_f + (size_t)b * 64 * C + c;
        float mx = hb[0];
        uint8_t arg = 0;
        for (int sq = 1; sq < 64; ++sq) {
            float v = hb[sq * C];
            if (v > mx) { mx = v; arg = (uint8_t)sq; }
        }
        max_idx[b * C + c] = arg;
        head_in[idx] = mx;
    } else {
        head_in[idx] = g_emb[b * GLOBAL_DIM + (j - pos_dim - 2 * C)];
    }
}

__global__ void k_head_concat_bwd(
    const float* __restrict__ dhead_in, // [B, H_IN]
    const uint8_t* __restrict__ max_idx,// [B, C]
    float* __restrict__ dh_f,           // [B, 64, C] (add into!)
    float* __restrict__ dpos_feat,      // [B, 64, HEAD_C]
    float* __restrict__ dg_emb,         // [B, GLOBAL_DIM] (add into!)
    int B, int C, int H_IN
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int pos_dim = 64 * HEAD_C;
    if (idx < B * pos_dim) {
        int j = idx % pos_dim;
        int b = idx / pos_dim;
        dpos_feat[idx] = dhead_in[(size_t)b * H_IN + j];
    }
    if (idx < B * C) {
        int c = idx % C;
        int b = idx / C;
        float g_avg = dhead_in[(size_t)b * H_IN + pos_dim + c] * (1.0f / 64.0f);
        float g_max = dhead_in[(size_t)b * H_IN + pos_dim + C + c];
        int arg = (int)max_idx[idx];
        float* dhb = dh_f + (size_t)b * 64 * C + c;
        for (int sq = 0; sq < 64; ++sq) {
            dhb[sq * C] += g_avg + (sq == arg ? g_max : 0.0f);
        }
    }
    if (idx < B * GLOBAL_DIM) {
        int j = idx % GLOBAL_DIM;
        int b = idx / GLOBAL_DIM;
        dg_emb[idx] += dhead_in[(size_t)b * H_IN + pos_dim + 2 * C + j];
    }
}

// Huber loss + metrics
__global__ void k_huber_loss(
    const float* __restrict__ pred, const float* __restrict__ target,
    float* __restrict__ dpred, float* __restrict__ stats, // [loss_sum, abs_sum, sq_sum]
    int B, float delta
) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    float d = pred[b] - target[b];
    if (!isfinite(d)) {
        if (dpred) dpred[b] = 0.0f;
        atomicAdd(&stats[0], NAN);
        return;
    }
    float ad = fabsf(d);
    float loss, g;
    if (ad <= delta) {
        loss = 0.5f * d * d;
        g = d / (float)B;
    } else {
        loss = delta * (ad - 0.5f * delta);
        g = ((d > 0.0f) ? delta : -delta) / (float)B;
    }
    if (dpred) dpred[b] = g;
    atomicAdd(&stats[0], loss);
    atomicAdd(&stats[1], ad);
    atomicAdd(&stats[2], d * d);
}

// Native RDNA 4 (gfx1201) WMMA BF16 GEMM (casts FP32 -> BF16 on LDS load, FP32 accum & output)
// Avoids rocBLAS gfx1201 fallback kernels (~4x faster on RX 9070 XT!).
typedef short bf16x8 __attribute__((ext_vector_type(8)));
typedef float f32x8 __attribute__((ext_vector_type(8)));

template <typename TA, typename TB, typename TC, bool TRANS_A, bool TRANS_B, bool ATOMIC_ADD>
__global__ __launch_bounds__(256) void k_wmma_128x64x32(
    const TA* __restrict__ A,
    const TB* __restrict__ B,
    TC* __restrict__ C,
    int M, int N, int K,
    float beta,
    int k_per_split
) {
    constexpr int BM = 128, BN = 64, BK = 32, PAD = 8;
    alignas(16) __shared__ short sA[BM * (BK + PAD)];
    alignas(16) __shared__ short sB[BN * (BK + PAD)];

    int tid = threadIdx.x;
    int wave = tid >> 5;   // 0..7
    int lane = tid & 31;   // 0..31
    int wm = wave >> 1;    // 0..3 (32 rows each)
    int wn = wave & 1;     // 0..1 (32 cols each)
    int l16 = lane & 15;
    int half = lane >> 4;  // 0 or 1

    int block_m = blockIdx.y * BM;
    int block_n = blockIdx.x * BN;
    int k_start = blockIdx.z * k_per_split;
    int k_end = min(k_start + k_per_split, K);
    if (k_start >= k_end) return;

    f32x8 acc[2][2];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 2; ++j)
            acc[i][j] = {0,0,0,0,0,0,0,0};

    bool full_m = (block_m + BM <= M);
    bool full_n = (block_n + BN <= N);
    constexpr bool A_BF16 = (sizeof(TA) == 2);
    constexpr bool B_BF16 = (sizeof(TB) == 2);
    constexpr bool C_BF16 = (sizeof(TC) == 2);
    bool vec_a = full_m && (A_BF16
        ? ((!TRANS_A) ? (((((uintptr_t)A) & 15u) == 0u) && ((K & 7) == 0)) : (((((uintptr_t)A) & 7u) == 0u) && ((M & 3) == 0)))
        : (((((uintptr_t)A) & 15u) == 0u) && (TRANS_A ? ((M & 3) == 0) : ((K & 3) == 0))));
    bool vec_b = full_n && (B_BF16
        ? ((TRANS_B) ? (((((uintptr_t)B) & 15u) == 0u) && ((K & 7) == 0)) : (((((uintptr_t)B) & 7u) == 0u) && ((N & 3) == 0)))
        : (((((uintptr_t)B) & 15u) == 0u) && (TRANS_B ? ((K & 3) == 0) : ((N & 3) == 0))));

    for (int kb = k_start; kb < k_end; kb += BK) {
        bool full_k = (kb + BK <= k_end);
        // Load A [128, 32] = 4096 elems
        if constexpr (!TRANS_A) {
            if (vec_a && full_k) {
                if constexpr (A_BF16) {
                    // 2x uint4 (8 bf16 each) direct load into LDS -> zero conversion, half DRAM bytes!
                    #pragma unroll
                    for (int it = 0; it < 2; ++it) {
                        int vidx = tid + it * 256;
                        int rm = vidx >> 2;
                        int rk = (vidx & 3) << 3;
                        *reinterpret_cast<uint4*>(&sA[rm * (BK + PAD) + rk]) =
                            *reinterpret_cast<const uint4*>(&A[(size_t)(block_m + rm) * K + (kb + rk)]);
                    }
                } else {
                    #pragma unroll
                    for (int it = 0; it < 4; ++it) {
                        int vidx = tid + it * 256;
                        int rm = vidx >> 3;
                        int rk = (vidx & 7) << 2;
                        float4 v = *reinterpret_cast<const float4*>(&A[(size_t)(block_m + rm) * K + (kb + rk)]);
                        short* dst = &sA[rm * (BK + PAD) + rk];
                        dst[0] = f32_to_bf16_rn(v.x);
                        dst[1] = f32_to_bf16_rn(v.y);
                        dst[2] = f32_to_bf16_rn(v.z);
                        dst[3] = f32_to_bf16_rn(v.w);
                    }
                }
            } else {
                #pragma unroll
                for (int it = 0; it < 16; ++it) {
                    int idx = tid + it * 256;
                    int rm = idx >> 5, rk = idx & 31;
                    int gm = block_m + rm, gk = kb + rk;
                    if constexpr (A_BF16) {
                        sA[rm * (BK + PAD) + rk] = (gm < M && gk < k_end) ? (short)A[(size_t)gm * K + gk] : (short)0;
                    } else {
                        float v = (gm < M && gk < k_end) ? A[(size_t)gm * K + gk] : 0.0f;
                        sA[rm * (BK + PAD) + rk] = f32_to_bf16_rn(v);
                    }
                }
            }
        } else {
            if (vec_a && full_k) {
                if constexpr (A_BF16) {
                    #pragma unroll
                    for (int it = 0; it < 4; ++it) {
                        int vidx = tid + it * 256;
                        int rk = vidx >> 5;
                        int rm = (vidx & 31) << 2;
                        uint2 v = *reinterpret_cast<const uint2*>(&A[(size_t)(kb + rk) * M + (block_m + rm)]);
                        sA[(rm + 0) * (BK + PAD) + rk] = (short)(v.x & 0xFFFFu);
                        sA[(rm + 1) * (BK + PAD) + rk] = (short)(v.x >> 16);
                        sA[(rm + 2) * (BK + PAD) + rk] = (short)(v.y & 0xFFFFu);
                        sA[(rm + 3) * (BK + PAD) + rk] = (short)(v.y >> 16);
                    }
                } else {
                    #pragma unroll
                    for (int it = 0; it < 4; ++it) {
                        int vidx = tid + it * 256;
                        int rk = vidx >> 5;
                        int rm = (vidx & 31) << 2;
                        float4 v = *reinterpret_cast<const float4*>(&A[(size_t)(kb + rk) * M + (block_m + rm)]);
                        sA[(rm + 0) * (BK + PAD) + rk] = f32_to_bf16_rn(v.x);
                        sA[(rm + 1) * (BK + PAD) + rk] = f32_to_bf16_rn(v.y);
                        sA[(rm + 2) * (BK + PAD) + rk] = f32_to_bf16_rn(v.z);
                        sA[(rm + 3) * (BK + PAD) + rk] = f32_to_bf16_rn(v.w);
                    }
                }
            } else {
                #pragma unroll
                for (int it = 0; it < 16; ++it) {
                    int idx = tid + it * 256;
                    int rk = idx >> 7, rm = idx & 127;
                    int gm = block_m + rm, gk = kb + rk;
                    if constexpr (A_BF16) {
                        sA[rm * (BK + PAD) + rk] = (gm < M && gk < k_end) ? (short)A[(size_t)gk * M + gm] : (short)0;
                    } else {
                        float v = (gm < M && gk < k_end) ? A[(size_t)gk * M + gm] : 0.0f;
                        sA[rm * (BK + PAD) + rk] = f32_to_bf16_rn(v);
                    }
                }
            }
        }

        // Load B [64, 32] = 2048 elems
        if constexpr (!TRANS_B) {
            if (vec_b && full_k) {
                if constexpr (B_BF16) {
                    #pragma unroll
                    for (int it = 0; it < 2; ++it) {
                        int vidx = tid + it * 256;
                        int rk = vidx >> 4;
                        int rn = (vidx & 15) << 2;
                        uint2 v = *reinterpret_cast<const uint2*>(&B[(size_t)(kb + rk) * N + (block_n + rn)]);
                        sB[(rn + 0) * (BK + PAD) + rk] = (short)(v.x & 0xFFFFu);
                        sB[(rn + 1) * (BK + PAD) + rk] = (short)(v.x >> 16);
                        sB[(rn + 2) * (BK + PAD) + rk] = (short)(v.y & 0xFFFFu);
                        sB[(rn + 3) * (BK + PAD) + rk] = (short)(v.y >> 16);
                    }
                } else {
                    #pragma unroll
                    for (int it = 0; it < 2; ++it) {
                        int vidx = tid + it * 256;
                        int rk = vidx >> 4;
                        int rn = (vidx & 15) << 2;
                        float4 v = *reinterpret_cast<const float4*>(&B[(size_t)(kb + rk) * N + (block_n + rn)]);
                        sB[(rn + 0) * (BK + PAD) + rk] = f32_to_bf16_rn(v.x);
                        sB[(rn + 1) * (BK + PAD) + rk] = f32_to_bf16_rn(v.y);
                        sB[(rn + 2) * (BK + PAD) + rk] = f32_to_bf16_rn(v.z);
                        sB[(rn + 3) * (BK + PAD) + rk] = f32_to_bf16_rn(v.w);
                    }
                }
            } else {
                #pragma unroll
                for (int it = 0; it < 8; ++it) {
                    int idx = tid + it * 256;
                    int rk = idx >> 6, rn = idx & 63;
                    int gn = block_n + rn, gk = kb + rk;
                    if constexpr (B_BF16) {
                        sB[rn * (BK + PAD) + rk] = (gn < N && gk < k_end) ? (short)B[(size_t)gk * N + gn] : (short)0;
                    } else {
                        float v = (gn < N && gk < k_end) ? B[(size_t)gk * N + gn] : 0.0f;
                        sB[rn * (BK + PAD) + rk] = f32_to_bf16_rn(v);
                    }
                }
            }
        } else {
            if (vec_b && full_k) {
                if constexpr (B_BF16) {
                    int vidx = tid;
                    int rn = vidx >> 2;
                    int rk = (vidx & 3) << 3;
                    *reinterpret_cast<uint4*>(&sB[rn * (BK + PAD) + rk]) =
                        *reinterpret_cast<const uint4*>(&B[(size_t)(block_n + rn) * K + (kb + rk)]);
                } else {
                    #pragma unroll
                    for (int it = 0; it < 2; ++it) {
                        int vidx = tid + it * 256;
                        int rn = vidx >> 3;
                        int rk = (vidx & 7) << 2;
                        float4 v = *reinterpret_cast<const float4*>(&B[(size_t)(block_n + rn) * K + (kb + rk)]);
                        short* dst = &sB[rn * (BK + PAD) + rk];
                        dst[0] = f32_to_bf16_rn(v.x);
                        dst[1] = f32_to_bf16_rn(v.y);
                        dst[2] = f32_to_bf16_rn(v.z);
                        dst[3] = f32_to_bf16_rn(v.w);
                    }
                }
            } else {
                #pragma unroll
                for (int it = 0; it < 8; ++it) {
                    int idx = tid + it * 256;
                    int rn = idx >> 5, rk = idx & 31;
                    int gn = block_n + rn, gk = kb + rk;
                    if constexpr (B_BF16) {
                        sB[rn * (BK + PAD) + rk] = (gn < N && gk < k_end) ? (short)B[(size_t)gn * K + gk] : (short)0;
                    } else {
                        float v = (gn < N && gk < k_end) ? B[(size_t)gn * K + gk] : 0.0f;
                        sB[rn * (BK + PAD) + rk] = f32_to_bf16_rn(v);
                    }
                }
            }
        }
        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            bf16x8 a_frag[2];
            bf16x8 b_frag[2];
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                int row = wm * 32 + i * 16 + l16;
                a_frag[i] = *reinterpret_cast<const bf16x8*>(&sA[row * (BK + PAD) + kk + half * 8]);
            }
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                int col = wn * 32 + j * 16 + l16;
                b_frag[j] = *reinterpret_cast<const bf16x8*>(&sB[col * (BK + PAD) + kk + half * 8]);
            }
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a_frag[i], b_frag[j], acc[i][j]);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            int gn = block_n + wn * 32 + j * 16 + l16;
            if (gn < N) {
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    int gm = block_m + wm * 32 + i * 16 + half * 8 + r;
                    if (gm < M) {
                        TC* dst = &C[(size_t)gm * N + gn];
                        if constexpr (ATOMIC_ADD) {
                            atomicAdd(dst, acc[i][j][r]);
                        } else if constexpr (C_BF16) {
                            *dst = (uint16_t)f32_to_bf16_rn(acc[i][j][r]);
                        } else {
                            if (beta == 0.0f) *dst = acc[i][j][r];
                            else *dst = beta * (*dst) + acc[i][j][r];
                        }
                    }
                }
            }
        }
    }
}

// Dedicated 64x64x32 TN WMMA kernel for tall-K dW GEMMs (supports FP32 or native BF16 A/B!)
template <typename TA, typename TB, bool ATOMIC_ADD>
__global__ __launch_bounds__(128) void k_wmma_64x64x32_tn(
    const TA* __restrict__ A, // [K, M]
    const TB* __restrict__ B, // [K, N]
    float* __restrict__ C,    // [M, N]
    int M, int N, int K,
    float beta,
    int k_per_split
) {
    constexpr int BM = 64, BN = 64, BK = 32, PAD = 8;
    alignas(16) __shared__ short sA[BM * (BK + PAD)];
    alignas(16) __shared__ short sB[BN * (BK + PAD)];

    int tid = threadIdx.x; // 0..127 (4 waves)
    int wave = tid >> 5;   // 0..3
    int lane = tid & 31;
    int wm = wave >> 1;    // 0..1 (32 rows each)
    int wn = wave & 1;     // 0..1 (32 cols each)
    int l16 = lane & 15;
    int half = lane >> 4;

    int block_m = blockIdx.y * BM;
    int block_n = blockIdx.x * BN;
    int k_start = blockIdx.z * k_per_split;
    int k_end = min(k_start + k_per_split, K);
    if (k_start >= k_end) return;

    f32x8 acc[2][2];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 2; ++j)
            acc[i][j] = {0,0,0,0,0,0,0,0};

    constexpr bool A_BF16 = (sizeof(TA) == 2);
    constexpr bool B_BF16 = (sizeof(TB) == 2);
    bool full_m = (block_m + BM <= M);
    bool full_n = (block_n + BN <= N);
    bool vec_a = full_m && (A_BF16 ? (((((uintptr_t)A) & 7u) == 0u) && ((M & 3) == 0)) : (((((uintptr_t)A) & 15u) == 0u) && ((M & 3) == 0)));
    bool vec_b = full_n && (B_BF16 ? (((((uintptr_t)B) & 7u) == 0u) && ((N & 3) == 0)) : (((((uintptr_t)B) & 15u) == 0u) && ((N & 3) == 0)));

    for (int kb = k_start; kb < k_end; kb += BK) {
        bool full_k = (kb + BK <= k_end);
        // Load A [32, 64] = 512 vec4s -> 4/thread
        if (vec_a && full_k) {
            if constexpr (A_BF16) {
                #pragma unroll
                for (int it = 0; it < 4; ++it) {
                    int vidx = tid + it * 128;
                    int rk = vidx >> 4;
                    int rm = (vidx & 15) << 2;
                    uint2 v = *reinterpret_cast<const uint2*>(&A[(size_t)(kb + rk) * M + (block_m + rm)]);
                    sA[(rm + 0) * (BK + PAD) + rk] = (short)(v.x & 0xFFFFu);
                    sA[(rm + 1) * (BK + PAD) + rk] = (short)(v.x >> 16);
                    sA[(rm + 2) * (BK + PAD) + rk] = (short)(v.y & 0xFFFFu);
                    sA[(rm + 3) * (BK + PAD) + rk] = (short)(v.y >> 16);
                }
            } else {
                #pragma unroll
                for (int it = 0; it < 4; ++it) {
                    int vidx = tid + it * 128;
                    int rk = vidx >> 4;
                    int rm = (vidx & 15) << 2;
                    float4 v = *reinterpret_cast<const float4*>(&A[(size_t)(kb + rk) * M + (block_m + rm)]);
                    sA[(rm + 0) * (BK + PAD) + rk] = f32_to_bf16_rn(v.x);
                    sA[(rm + 1) * (BK + PAD) + rk] = f32_to_bf16_rn(v.y);
                    sA[(rm + 2) * (BK + PAD) + rk] = f32_to_bf16_rn(v.z);
                    sA[(rm + 3) * (BK + PAD) + rk] = f32_to_bf16_rn(v.w);
                }
            }
        } else {
            #pragma unroll
            for (int it = 0; it < 16; ++it) {
                int idx = tid + it * 128;
                int rk = idx >> 6, rm = idx & 63;
                int gm = block_m + rm, gk = kb + rk;
                if constexpr (A_BF16) {
                    sA[rm * (BK + PAD) + rk] = (gm < M && gk < k_end) ? (short)A[(size_t)gk * M + gm] : (short)0;
                } else {
                    float v = (gm < M && gk < k_end) ? A[(size_t)gk * M + gm] : 0.0f;
                    sA[rm * (BK + PAD) + rk] = f32_to_bf16_rn(v);
                }
            }
        }

        // Load B [32, 64] = 512 vec4s -> 4/thread
        if (vec_b && full_k) {
            if constexpr (B_BF16) {
                #pragma unroll
                for (int it = 0; it < 4; ++it) {
                    int vidx = tid + it * 128;
                    int rk = vidx >> 4;
                    int rn = (vidx & 15) << 2;
                    uint2 v = *reinterpret_cast<const uint2*>(&B[(size_t)(kb + rk) * N + (block_n + rn)]);
                    sB[(rn + 0) * (BK + PAD) + rk] = (short)(v.x & 0xFFFFu);
                    sB[(rn + 1) * (BK + PAD) + rk] = (short)(v.x >> 16);
                    sB[(rn + 2) * (BK + PAD) + rk] = (short)(v.y & 0xFFFFu);
                    sB[(rn + 3) * (BK + PAD) + rk] = (short)(v.y >> 16);
                }
            } else {
                #pragma unroll
                for (int it = 0; it < 4; ++it) {
                    int vidx = tid + it * 128;
                    int rk = vidx >> 4;
                    int rn = (vidx & 15) << 2;
                    float4 v = *reinterpret_cast<const float4*>(&B[(size_t)(kb + rk) * N + (block_n + rn)]);
                    sB[(rn + 0) * (BK + PAD) + rk] = f32_to_bf16_rn(v.x);
                    sB[(rn + 1) * (BK + PAD) + rk] = f32_to_bf16_rn(v.y);
                    sB[(rn + 2) * (BK + PAD) + rk] = f32_to_bf16_rn(v.z);
                    sB[(rn + 3) * (BK + PAD) + rk] = f32_to_bf16_rn(v.w);
                }
            }
        } else {
            #pragma unroll
            for (int it = 0; it < 16; ++it) {
                int idx = tid + it * 128;
                int rk = idx >> 6, rn = idx & 63;
                int gn = block_n + rn, gk = kb + rk;
                if constexpr (B_BF16) {
                    sB[rn * (BK + PAD) + rk] = (gn < N && gk < k_end) ? (short)B[(size_t)gk * N + gn] : (short)0;
                } else {
                    float v = (gn < N && gk < k_end) ? B[(size_t)gk * N + gn] : 0.0f;
                    sB[rn * (BK + PAD) + rk] = f32_to_bf16_rn(v);
                }
            }
        }
        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            bf16x8 a_frag[2];
            bf16x8 b_frag[2];
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                int row = wm * 32 + i * 16 + l16;
                a_frag[i] = *reinterpret_cast<const bf16x8*>(&sA[row * (BK + PAD) + kk + half * 8]);
            }
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                int col = wn * 32 + j * 16 + l16;
                b_frag[j] = *reinterpret_cast<const bf16x8*>(&sB[col * (BK + PAD) + kk + half * 8]);
            }
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a_frag[i], b_frag[j], acc[i][j]);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            int gn = block_n + wn * 32 + j * 16 + l16;
            if (gn < N) {
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    int gm = block_m + wm * 32 + i * 16 + half * 8 + r;
                    if (gm < M) {
                        float* dst = &C[(size_t)gm * N + gn];
                        if constexpr (ATOMIC_ADD) {
                            atomicAdd(dst, acc[i][j][r]);
                        } else {
                            if (beta == 0.0f) *dst = acc[i][j][r];
                            else *dst = beta * (*dst) + acc[i][j][r];
                        }
                    }
                }
            }
        }
    }
}

// High-reuse 128x128x32 TN WMMA kernel for tall-K dW GEMMs (2x less VRAM traffic than 64x64 + zero scalar tail!)
template <typename TA, typename TB, bool ATOMIC_ADD>
__global__ __launch_bounds__(256) void k_wmma_128x128x32_tn(
    const TA* __restrict__ A, // [K, M]
    const TB* __restrict__ B, // [K, N]
    float* __restrict__ C,    // [M, N]
    int M, int N, int K,
    float beta,
    int k_per_split
) {
    constexpr int BM = 128, BN = 128, BK = 32, PAD = 8;
    alignas(16) __shared__ short sA[BM * (BK + PAD)];
    alignas(16) __shared__ short sB[BN * (BK + PAD)];

    int tid = threadIdx.x; // 0..255 (8 waves)
    int wave = tid >> 5;   // 0..7
    int lane = tid & 31;
    int wm = wave >> 1;    // 0..3 (32 rows each -> 128)
    int wn = wave & 1;     // 0..1 (64 cols each -> 128)
    int l16 = lane & 15;
    int half = lane >> 4;

    int block_m = blockIdx.y * BM;
    int block_n = blockIdx.x * BN;
    int k_start = blockIdx.z * k_per_split;
    int k_end = min(k_start + k_per_split, K);
    if (k_start >= k_end) return;

    f32x8 acc[2][4];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            acc[i][j] = {0,0,0,0,0,0,0,0};

    constexpr bool A_BF16 = (sizeof(TA) == 2);
    constexpr bool B_BF16 = (sizeof(TB) == 2);
    bool vec_a = (A_BF16 ? (((((uintptr_t)A) & 7u) == 0u) && ((M & 3) == 0)) : (((((uintptr_t)A) & 15u) == 0u) && ((M & 3) == 0)));
    bool vec_b = (B_BF16 ? (((((uintptr_t)B) & 7u) == 0u) && ((N & 3) == 0)) : (((((uintptr_t)B) & 15u) == 0u) && ((N & 3) == 0)));

    for (int kb = k_start; kb < k_end; kb += BK) {
        bool full_k = (kb + BK <= k_end);
        // Load A [32, 128] = 1024 vec4s -> 4/thread (works vectorized even on partial M tiles when M % 4 == 0!)
        if (vec_a && full_k) {
            if constexpr (A_BF16) {
                #pragma unroll
                for (int it = 0; it < 4; ++it) {
                    int vidx = tid + it * 256;
                    int rk = vidx >> 5;
                    int rm = (vidx & 31) << 2;
                    if (block_m + rm < M) {
                        uint2 v = *reinterpret_cast<const uint2*>(&A[(size_t)(kb + rk) * M + (block_m + rm)]);
                        sA[(rm + 0) * (BK + PAD) + rk] = (short)(v.x & 0xFFFFu);
                        sA[(rm + 1) * (BK + PAD) + rk] = (short)(v.x >> 16);
                        sA[(rm + 2) * (BK + PAD) + rk] = (short)(v.y & 0xFFFFu);
                        sA[(rm + 3) * (BK + PAD) + rk] = (short)(v.y >> 16);
                    } else {
                        sA[(rm + 0) * (BK + PAD) + rk] = 0;
                        sA[(rm + 1) * (BK + PAD) + rk] = 0;
                        sA[(rm + 2) * (BK + PAD) + rk] = 0;
                        sA[(rm + 3) * (BK + PAD) + rk] = 0;
                    }
                }
            } else {
                #pragma unroll
                for (int it = 0; it < 4; ++it) {
                    int vidx = tid + it * 256;
                    int rk = vidx >> 5;
                    int rm = (vidx & 31) << 2;
                    if (block_m + rm < M) {
                        float4 v = *reinterpret_cast<const float4*>(&A[(size_t)(kb + rk) * M + (block_m + rm)]);
                        sA[(rm + 0) * (BK + PAD) + rk] = f32_to_bf16_rn(v.x);
                        sA[(rm + 1) * (BK + PAD) + rk] = f32_to_bf16_rn(v.y);
                        sA[(rm + 2) * (BK + PAD) + rk] = f32_to_bf16_rn(v.z);
                        sA[(rm + 3) * (BK + PAD) + rk] = f32_to_bf16_rn(v.w);
                    } else {
                        sA[(rm + 0) * (BK + PAD) + rk] = 0;
                        sA[(rm + 1) * (BK + PAD) + rk] = 0;
                        sA[(rm + 2) * (BK + PAD) + rk] = 0;
                        sA[(rm + 3) * (BK + PAD) + rk] = 0;
                    }
                }
            }
        } else {
            #pragma unroll
            for (int it = 0; it < 16; ++it) {
                int idx = tid + it * 256;
                int rk = idx >> 7, rm = idx & 127;
                int gm = block_m + rm, gk = kb + rk;
                if constexpr (A_BF16) {
                    sA[rm * (BK + PAD) + rk] = (gm < M && gk < k_end) ? (short)A[(size_t)gk * M + gm] : (short)0;
                } else {
                    float v = (gm < M && gk < k_end) ? A[(size_t)gk * M + gm] : 0.0f;
                    sA[rm * (BK + PAD) + rk] = f32_to_bf16_rn(v);
                }
            }
        }

        // Load B [32, 128] = 1024 vec4s -> 4/thread
        if (vec_b && full_k) {
            if constexpr (B_BF16) {
                #pragma unroll
                for (int it = 0; it < 4; ++it) {
                    int vidx = tid + it * 256;
                    int rk = vidx >> 5;
                    int rn = (vidx & 31) << 2;
                    if (block_n + rn < N) {
                        uint2 v = *reinterpret_cast<const uint2*>(&B[(size_t)(kb + rk) * N + (block_n + rn)]);
                        sB[(rn + 0) * (BK + PAD) + rk] = (short)(v.x & 0xFFFFu);
                        sB[(rn + 1) * (BK + PAD) + rk] = (short)(v.x >> 16);
                        sB[(rn + 2) * (BK + PAD) + rk] = (short)(v.y & 0xFFFFu);
                        sB[(rn + 3) * (BK + PAD) + rk] = (short)(v.y >> 16);
                    } else {
                        sB[(rn + 0) * (BK + PAD) + rk] = 0;
                        sB[(rn + 1) * (BK + PAD) + rk] = 0;
                        sB[(rn + 2) * (BK + PAD) + rk] = 0;
                        sB[(rn + 3) * (BK + PAD) + rk] = 0;
                    }
                }
            } else {
                #pragma unroll
                for (int it = 0; it < 4; ++it) {
                    int vidx = tid + it * 256;
                    int rk = vidx >> 5;
                    int rn = (vidx & 31) << 2;
                    if (block_n + rn < N) {
                        float4 v = *reinterpret_cast<const float4*>(&B[(size_t)(kb + rk) * N + (block_n + rn)]);
                        sB[(rn + 0) * (BK + PAD) + rk] = f32_to_bf16_rn(v.x);
                        sB[(rn + 1) * (BK + PAD) + rk] = f32_to_bf16_rn(v.y);
                        sB[(rn + 2) * (BK + PAD) + rk] = f32_to_bf16_rn(v.z);
                        sB[(rn + 3) * (BK + PAD) + rk] = f32_to_bf16_rn(v.w);
                    } else {
                        sB[(rn + 0) * (BK + PAD) + rk] = 0;
                        sB[(rn + 1) * (BK + PAD) + rk] = 0;
                        sB[(rn + 2) * (BK + PAD) + rk] = 0;
                        sB[(rn + 3) * (BK + PAD) + rk] = 0;
                    }
                }
            }
        } else {
            #pragma unroll
            for (int it = 0; it < 16; ++it) {
                int idx = tid + it * 256;
                int rk = idx >> 7, rn = idx & 127;
                int gn = block_n + rn, gk = kb + rk;
                if constexpr (B_BF16) {
                    sB[rn * (BK + PAD) + rk] = (gn < N && gk < k_end) ? (short)B[(size_t)gk * N + gn] : (short)0;
                } else {
                    float v = (gn < N && gk < k_end) ? B[(size_t)gk * N + gn] : 0.0f;
                    sB[rn * (BK + PAD) + rk] = f32_to_bf16_rn(v);
                }
            }
        }
        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            bf16x8 a_frag[2];
            bf16x8 b_frag[4];
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                int row = wm * 32 + i * 16 + l16;
                a_frag[i] = *reinterpret_cast<const bf16x8*>(&sA[row * (BK + PAD) + kk + half * 8]);
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int col = wn * 64 + j * 16 + l16;
                b_frag[j] = *reinterpret_cast<const bf16x8*>(&sB[col * (BK + PAD) + kk + half * 8]);
            }
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a_frag[i], b_frag[j], acc[i][j]);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int gn = block_n + wn * 64 + j * 16 + l16;
            if (gn < N) {
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    int gm = block_m + wm * 32 + i * 16 + half * 8 + r;
                    if (gm < M) {
                        float* dst = &C[(size_t)gm * N + gn];
                        if constexpr (ATOMIC_ADD) {
                            atomicAdd(dst, acc[i][j][r]);
                        } else {
                            if (beta == 0.0f) *dst = acc[i][j][r];
                            else *dst = beta * (*dst) + acc[i][j][r];
                        }
                    }
                }
            }
        }
    }
}

// Sum of squares for grad norm + non-finite detection (double accumulation prevents FP32 overflow)
__global__ void k_grad_sq_sum(
    const float* __restrict__ g,
    double* __restrict__ out_sq,
    int* __restrict__ nonfinite_flag,
    size_t n,
    bool accum_sq
) {
    __shared__ double smem[256];
    double s = 0.0;
    int bad = 0;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        float v = g[i];
        if (!isfinite(v)) bad = 1;
        else if (accum_sq) s += (double)v * (double)v;
    }
    if (bad) atomicOr(nonfinite_flag, 1);
    if (!accum_sq) return;
    smem[threadIdx.x] = s;
    __syncthreads();
    for (int k = blockDim.x >> 1; k > 0; k >>= 1) {
        if (threadIdx.x < k) smem[threadIdx.x] += smem[threadIdx.x + k];
        __syncthreads();
    }
    if (threadIdx.x == 0) atomicAdd(out_sq, smem[0]);
}

// Fused AdamW with optional per-parameter weight-decay mask (wd=0 on norms, biases, LayerScale!)
__global__ void k_adamw(
    float* __restrict__ w, const float* __restrict__ g,
    float* __restrict__ m, float* __restrict__ v,
    const uint8_t* __restrict__ wd_mask, // nullable -> applies wd uniformly if non-zero
    size_t n, float lr, float beta1, float beta2, float eps, float wd,
    float inv_bc1, float inv_bc2, float grad_scale
) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float gi = g[i] * grad_scale;
    float mi = beta1 * m[i] + (1.0f - beta1) * gi;
    float vi = beta2 * v[i] + (1.0f - beta2) * gi * gi;
    m[i] = mi;
    v[i] = vi;
    float mhat = mi * inv_bc1;
    float vhat = vi * inv_bc2;
    float wi = w[i];
    if (wd > 0.0f && (!wd_mask || wd_mask[i] != 0)) wi -= lr * wd * wi;
    wi -= lr * mhat / (sqrtf(vhat) + eps);
    w[i] = wi;
}

__global__ void k_add_vec(float* __restrict__ dst, const float* __restrict__ src, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

// Fast tiled FP32 small GEMM + fused bias + optional activation (ACT: 0=none, 1=SiLU, 2=Sigmoid)
// Eliminates ALL 28 rocblas_gemm_ex calls + 28 separate bias/act launches in inference, and makes
// the entire forward pass 100% pure HIP kernels for rock-solid HIP Graph capture!
template <int ACT>
__global__ void k_small_gemm_bias_act_fwd(
    const float* __restrict__ A,    // [M, K]
    const float* __restrict__ B,    // [K, N]
    const float* __restrict__ bias, // nullable [N]
    float* __restrict__ C,          // [M, N]
    int M, int N, int K
) {
    __shared__ float sA[16][17];
    __shared__ float sB[16][17];
    int m = blockIdx.y * 16 + threadIdx.y;
    int n = blockIdx.x * 16 + threadIdx.x;
    float acc = 0.0f;
    for (int k0 = 0; k0 < K; k0 += 16) {
        int ka = k0 + threadIdx.x;
        int kb = k0 + threadIdx.y;
        sA[threadIdx.y][threadIdx.x] = (m < M && ka < K) ? A[(size_t)m * K + ka] : 0.0f;
        sB[threadIdx.y][threadIdx.x] = (kb < K && n < N) ? B[(size_t)kb * N + n] : 0.0f;
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            acc = fmaf(sA[threadIdx.y][kk], sB[kk][threadIdx.x], acc);
        }
        __syncthreads();
    }
    if (m < M && n < N) {
        float v = bias ? (acc + bias[n]) : acc;
        if constexpr (ACT == 1) {
            v = silu_f(v);
        } else if constexpr (ACT == 2) {
            v = 1.0f / (1.0f + expf(-v));
        }
        C[(size_t)m * N + n] = v;
    }
}

template <int ACT>
static inline void launch_small_gemm_fwd(
    int M, int N, int K,
    const float* A, const float* B, const float* bias, float* C,
    hipStream_t stream
) {
    dim3 block(16, 16);
    dim3 grid((N + 15) / 16, (M + 15) / 16);
    k_small_gemm_bias_act_fwd<ACT><<<grid, block, 0, stream>>>(A, B, bias, C, M, N, K);
}

static inline void launch_infer_gemm_nn(
    int M, int N, int K,
    const float* A, const float* B, float* C,
    bool use_bf16, hipStream_t stream
) {
    if (use_bf16 && M >= 32 && N >= 32 && K >= 32) {
        dim3 grid((N + 63) / 64, (M + 127) / 128, 1);
        k_wmma_128x64x32<float, float, float, false, false, false><<<grid, 256, 0, stream>>>(A, B, C, M, N, K, 0.0f, K);
    } else {
        launch_small_gemm_fwd<0>(M, N, K, A, B, nullptr, C, stream);
    }
}

// ---------------------------------------------------------------------------
// Row-major GEMM helper: Native gfx1201 WMMA BF16 (fast) or rocBLAS exact FP32
// ---------------------------------------------------------------------------

static void gemm_rm(
    rocblas_handle handle,
    bool transA, bool transB,
    int M, int N, int K,
    const float* A, const float* B, float* C,
    float beta,
    bool use_bf16
) {
    if (use_bf16 && M >= 32 && N >= 32 && K >= 32) {
        // Fast 64x64x32 TN kernel for tall-K dW GEMMs (zero partial M/N tiles + high CU occupancy!)
        if (transA && !transB && beta == 1.0f && K >= 512) {
            int tiles_mn = ((M + 63) / 64) * ((N + 63) / 64);
            int split_k = std::min(64, std::max(1, 512 / std::max(1, tiles_mn)));
            int k_per = ((K + split_k - 1) / split_k + 31) & ~31;
            int actual_sk = (K + k_per - 1) / k_per;
            dim3 grid((N + 63) / 64, (M + 63) / 64, actual_sk);
            if (actual_sk > 1) {
                k_wmma_64x64x32_tn<float, float, true><<<grid, 128>>>(A, B, C, M, N, K, beta, k_per);
            } else {
                k_wmma_64x64x32_tn<float, float, false><<<grid, 128>>>(A, B, C, M, N, K, beta, k_per);
            }
            return;
        }
        int tiles_mn = ((M + 127) / 128) * ((N + 63) / 64);
        int split_k = 1;
        // Use Split-K on tall-K dW GEMMs (beta == 1.0f -> atomicAdd directly into zeroed grad buf)
        if (beta == 1.0f && K >= 2048 && tiles_mn < 128) {
            split_k = std::min(32, std::max(1, 256 / std::max(1, tiles_mn)));
        }
        int k_per = ((K + split_k - 1) / split_k + 31) & ~31;
        int actual_sk = (K + k_per - 1) / k_per;
        dim3 grid((N + 63) / 64, (M + 127) / 128, actual_sk);
        if (actual_sk > 1) {
            if (!transA && !transB) k_wmma_128x64x32<float, float, float, false, false, true><<<grid, 256>>>(A, B, C, M, N, K, beta, k_per);
            else if (transA && !transB) k_wmma_128x64x32<float, float, float, true, false, true><<<grid, 256>>>(A, B, C, M, N, K, beta, k_per);
            else if (!transA && transB) k_wmma_128x64x32<float, float, float, false, true, true><<<grid, 256>>>(A, B, C, M, N, K, beta, k_per);
            else k_wmma_128x64x32<float, float, float, true, true, true><<<grid, 256>>>(A, B, C, M, N, K, beta, k_per);
        } else {
            if (!transA && !transB) k_wmma_128x64x32<float, float, float, false, false, false><<<grid, 256>>>(A, B, C, M, N, K, beta, k_per);
            else if (transA && !transB) k_wmma_128x64x32<float, float, float, true, false, false><<<grid, 256>>>(A, B, C, M, N, K, beta, k_per);
            else if (!transA && transB) k_wmma_128x64x32<float, float, float, false, true, false><<<grid, 256>>>(A, B, C, M, N, K, beta, k_per);
            else k_wmma_128x64x32<float, float, float, true, true, false><<<grid, 256>>>(A, B, C, M, N, K, beta, k_per);
        }
        return;
    }

    // Row-major C[M,N] = op(A)[M,K] @ op(B)[K,N]
    // Col-major C^T[N,M] = op(B)^T[N,K] @ op(A)^T[K,M]
    rocblas_operation op_b = transB ? rocblas_operation_transpose : rocblas_operation_none;
    rocblas_operation op_a = transA ? rocblas_operation_transpose : rocblas_operation_none;
    int ldb = transB ? K : N;
    int lda = transA ? M : K;
    int ldc = N;
    float alpha = 1.0f;

    ROCBLAS_CHECK(rocblas_gemm_ex(
        handle, op_b, op_a,
        N, M, K,
        &alpha,
        B, rocblas_datatype_f32_r, ldb,
        A, rocblas_datatype_f32_r, lda,
        &beta,
        C, rocblas_datatype_f32_r, ldc,
        C, rocblas_datatype_f32_r, ldc,
        rocblas_datatype_f32_r,
        rocblas_gemm_algo_standard, 0, 0
    ));
}

// Mixed BF16-activation GEMM helpers (zero f32->bf16 conversion + half DRAM bandwidth on the 6 giant tensors!)
static inline void gemm_actA_nn(
    rocblas_handle blas, int M, int N, int K,
    const void* A, const float* B, float* C, bool act_bf16, hipStream_t stream = 0
) {
    if (act_bf16) {
        dim3 grid((N + 63) / 64, (M + 127) / 128, 1);
        k_wmma_128x64x32<uint16_t, float, float, false, false, false><<<grid, 256, 0, stream>>>(
            (const uint16_t*)A, B, C, M, N, K, 0.0f, K);
    } else if (stream != 0) {
        launch_infer_gemm_nn(M, N, K, (const float*)A, B, C, false, stream);
    } else {
        gemm_rm(blas, false, false, M, N, K, (const float*)A, B, C, 0.0f, false);
    }
}

static inline void gemm_actC_nn(
    rocblas_handle blas, int M, int N, int K,
    const float* A, const float* B, void* C, bool act_bf16, hipStream_t stream = 0
) {
    if (act_bf16) {
        dim3 grid((N + 63) / 64, (M + 127) / 128, 1);
        k_wmma_128x64x32<float, float, uint16_t, false, false, false><<<grid, 256, 0, stream>>>(
            A, B, (uint16_t*)C, M, N, K, 0.0f, K);
    } else if (stream != 0) {
        launch_infer_gemm_nn(M, N, K, A, B, (float*)C, false, stream);
    } else {
        gemm_rm(blas, false, false, M, N, K, A, B, (float*)C, 0.0f, false);
    }
}

static inline void gemm_actC_nt(
    rocblas_handle blas, int M, int N, int K,
    const float* A, const float* B, void* C, bool act_bf16
) {
    if (act_bf16) {
        dim3 grid((N + 63) / 64, (M + 127) / 128, 1);
        k_wmma_128x64x32<float, float, uint16_t, false, true, false><<<grid, 256>>>(
            A, B, (uint16_t*)C, M, N, K, 0.0f, K);
    } else {
        gemm_rm(blas, false, true, M, N, K, A, B, (float*)C, 0.0f, false);
    }
}

static inline void gemm_actA_nt(
    rocblas_handle blas, int M, int N, int K,
    const void* A, const float* B, float* C, bool act_bf16
) {
    if (act_bf16) {
        dim3 grid((N + 63) / 64, (M + 127) / 128, 1);
        k_wmma_128x64x32<uint16_t, float, float, false, true, false><<<grid, 256>>>(
            (const uint16_t*)A, B, C, M, N, K, 0.0f, K);
    } else {
        gemm_rm(blas, false, true, M, N, K, (const float*)A, B, C, 0.0f, false);
    }
}

static inline void gemm_actA_tn_dw(
    rocblas_handle blas, int M, int N, int K,
    const void* A, const float* B, float* C, bool act_bf16
) {
    if (act_bf16) {
        int tiles_mn = ((M + 63) / 64) * ((N + 63) / 64);
        int split_k = std::min(24, std::max(1, 512 / std::max(1, tiles_mn)));
        int k_per = ((K + split_k - 1) / split_k + 31) & ~31;
        int actual_sk = (K + k_per - 1) / k_per;
        dim3 grid((N + 63) / 64, (M + 63) / 64, actual_sk);
        if (actual_sk > 1) {
            k_wmma_64x64x32_tn<uint16_t, float, true><<<grid, 128>>>((const uint16_t*)A, B, C, M, N, K, 1.0f, k_per);
        } else {
            k_wmma_64x64x32_tn<uint16_t, float, false><<<grid, 128>>>((const uint16_t*)A, B, C, M, N, K, 1.0f, k_per);
        }
    } else {
        gemm_rm(blas, true, false, M, N, K, (const float*)A, B, C, 1.0f, false);
    }
}

static inline void gemm_actB_tn_dw(
    rocblas_handle blas, int M, int N, int K,
    const float* A, const void* B, float* C, bool act_bf16
) {
    if (act_bf16) {
        int tiles_mn = ((M + 63) / 64) * ((N + 63) / 64);
        int split_k = std::min(24, std::max(1, 512 / std::max(1, tiles_mn)));
        int k_per = ((K + split_k - 1) / split_k + 31) & ~31;
        int actual_sk = (K + k_per - 1) / k_per;
        dim3 grid((N + 63) / 64, (M + 63) / 64, actual_sk);
        if (actual_sk > 1) {
            k_wmma_64x64x32_tn<float, uint16_t, true><<<grid, 128>>>(A, (const uint16_t*)B, C, M, N, K, 1.0f, k_per);
        } else {
            k_wmma_64x64x32_tn<float, uint16_t, false><<<grid, 128>>>(A, (const uint16_t*)B, C, M, N, K, 1.0f, k_per);
        }
    } else {
        gemm_rm(blas, true, false, M, N, K, A, (const float*)B, C, 1.0f, false);
    }
}

// ---------------------------------------------------------------------------
// Parameter buffer management (single contiguous dense buffer + sparse table buffer)
// ---------------------------------------------------------------------------

struct ParamSlice {
    size_t offset;
    size_t len;
};

struct BlockParams {
    ParamSlice ln1_w, ln1_b, film1_w, film1_b;
    ParamSlice w_row, w_col, w_diag, w_anti, w_3x3;
    ParamSlice sp_merge_w, sp_merge_b, ls1;
    ParamSlice ln2_w, ln2_b, film2_w, film2_b;
    ParamSlice mlp_in_w, mlp_in_b, mlp_out_w, mlp_out_b;
    ParamSlice se1_w, se1_b, se2_w, se2_b, ls2;
};

struct BlockActs {
    float *x_in, *xhat1, *invstd1, *film1, *h1, *sp_cat, *sp_out, *x1;
    float *xhat2, *invstd2, *film2, *h2, *uv, *act, *mlp, *se_mean, *se_h1, *se_logits, *se_sig;
};

struct LineTableCtx {
    int max_B;
    int C_emb;
    int C;
    int N_blocks;
    int n_pats;
    int total_slots;
    int head_in_dim;
    int se_dim;
    bool use_corners;
    bool use_bf16;
    int64_t step_count;

    rocblas_handle blas;

    // Sparse embedding parameters (table_w + empty_emb)
    size_t n_emb_params;
    float *d_emb_w, *d_emb_g, *d_emb_m, *d_emb_v;
    ParamSlice table_w, empty_emb;

    // Dense parameters (everything else in 1 contiguous buffer -> 1 AdamW + 1 clip!)
    size_t n_dense_params;
    float *d_dense_w, *d_dense_g, *d_dense_m, *d_dense_v;
    uint8_t *d_dense_wd_mask; // 1 = apply weight decay (2D/spatial/conv weights), 0 = no decay (LN/bias/LayerScale)

    ParamSlice stem_w, stem_ln_w, stem_ln_b;
    ParamSlice g1_w, g1_b, g2_w, g2_b;
    std::vector<BlockParams> blk_p;
    ParamSlice head_ln_w, head_ln_b, head_c_w, head_c_b;
    ParamSlice head_in_ln_w, head_in_ln_b, head_m1_w, head_m1_b, head_m2_w, head_m2_b;

    // Batch input & activation buffers
    uint64_t *d_player, *d_opponent;
    uint8_t *d_sym;
    float *d_target;
    int32_t *d_pat_slot_base, *d_empties;
    float *d_g_scalars, *d_g_in, *d_g1_pre, *d_g1, *d_g2_pre, *d_g_emb;
    float *d_x0, *d_stem_cols, *d_stem_gemm, *d_stem_xhat, *d_stem_invstd;
    std::vector<BlockActs> blk_a;
    float *d_x_final;
    float *d_hf_xhat, *d_hf_invstd, *d_hf;
    float *d_pos_pre, *d_pos_feat;
    uint8_t *d_head_max_idx;
    float *d_head_in, *d_head_in_xhat, *d_head_in_invstd, *d_head_in_ln;
    float *d_head_h1_pre, *d_head_h1, *d_pred;
    float *d_stats;       // [3] loss, abs, sq
    double *d_gnorm_sq;   // [1] overflow-safe double sum of squares
    int *d_nonfinite;     // [1] non-finite flag across dense + emb grads

    // Gradient activation scratch buffers
    float *d_dx_cur, *d_dx_next, *d_dg_emb, *d_dg2_pre, *d_dg1, *d_dg1_pre, *d_dg_in;
    float *d_dh, *d_dsp_cat, *d_dsp_out, *d_dfilm, *d_duv, *d_dact, *d_dmlp;
    float *d_dse_logits, *d_dse_h1, *d_se_h1_act, *d_dse_mean;
    float *d_dhead_in_ln, *d_dhead_in, *d_dpos_feat, *d_dpos_pre, *d_dhead_h1, *d_dhead_h1_pre, *d_dpred;
    float *d_dstem_gemm, *d_dstem_cols, *d_dx0;

    // All device allocations owned by this context (freed in lt_destroy)
    std::vector<void*> allocs;

    // Fast HIP Graph inference runtime (dedicated stream + pinned staging + per-bucket graphs)
    static constexpr int N_INFER_BUCKETS = 6;
    static constexpr int INFER_BUCKETS[N_INFER_BUCKETS] = {16, 32, 64, 128, 256, 512};
    hipStream_t infer_stream;
    hipGraphExec_t infer_graphs[2][N_INFER_BUCKETS];
    bool infer_graphs_bf16;
    uint64_t *h_player, *h_opponent;
    uint8_t *h_sym;
    float *h_pred;
};

constexpr int LineTableCtx::INFER_BUCKETS[LineTableCtx::N_INFER_BUCKETS];

static void clear_infer_graphs(LineTableCtx* ctx) {
    for (int s = 0; s < 2; ++s) {
        for (int i = 0; i < LineTableCtx::N_INFER_BUCKETS; ++i) {
            if (ctx->infer_graphs[s][i]) {
                (void)hipGraphExecDestroy(ctx->infer_graphs[s][i]);
                ctx->infer_graphs[s][i] = nullptr;
            }
        }
    }
}

static inline float* ptr_w(LineTableCtx* ctx, ParamSlice s) { return ctx->d_dense_w + s.offset; }
static inline float* ptr_g(LineTableCtx* ctx, ParamSlice s) { return ctx->d_dense_g + s.offset; }

template <typename T>
static T* alloc_dev(LineTableCtx* ctx, size_t n, bool zero = false) {
    T* p = nullptr;
    HIP_CHECK(hipMalloc(&p, n * sizeof(T)));
    if (zero) HIP_CHECK(hipMemset(p, 0, n * sizeof(T)));
    ctx->allocs.push_back(p);
    return p;
}

static float* alloc_f32(LineTableCtx* ctx, size_t n) {
    return alloc_dev<float>(ctx, n, true);
}

// Simple deterministic PRNG for weight init (guards seed=0!)
struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
    uint64_t next() {
        s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
        return s * 2685821657736338717ULL;
    }
    float normal(float std) {
        double u1 = ((next() >> 11) + 0.5) * (1.0 / (double)(1ULL << 53));
        double u2 = ((next() >> 11) + 0.5) * (1.0 / (double)(1ULL << 53));
        return (float)(std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2) * std);
    }
};

static void forward_pass(LineTableCtx* ctx, int B, bool has_sym) {
    int C = ctx->C;
    int C_emb = ctx->C_emb;
    int M = B * 64;
    bool bf16 = ctx->use_bf16;

    // 1. Extract bitboard features (1 block of 64 threads per board)
    k_extract_features<<<B, 64>>>(
        ctx->d_player, ctx->d_opponent, has_sym ? ctx->d_sym : nullptr,
        B, ctx->n_pats, ctx->d_pat_slot_base, ctx->d_g_scalars, ctx->d_empties);

    // 2. Global MLP
    k_global_in_fwd<<<(B * GLOBAL_IN_DIM + 255) / 256, 256>>>(
        ctx->d_g_scalars, ctx->d_empties, ctx->d_emb_w + ctx->empty_emb.offset, ctx->d_g_in, B);
    gemm_rm(ctx->blas, false, false, B, GLOBAL_DIM, GLOBAL_IN_DIM,
            ctx->d_g_in, ptr_w(ctx, ctx->g1_w), ctx->d_g1_pre, 0.0f, bf16);
    k_bias_silu_fwd<<<(B * GLOBAL_DIM + 255) / 256, 256>>>(ctx->d_g1_pre, ptr_w(ctx, ctx->g1_b), ctx->d_g1, B, GLOBAL_DIM);
    gemm_rm(ctx->blas, false, false, B, GLOBAL_DIM, GLOBAL_DIM,
            ctx->d_g1, ptr_w(ctx, ctx->g2_w), ctx->d_g2_pre, 0.0f, bf16);
    k_bias_silu_fwd<<<(B * GLOBAL_DIM + 255) / 256, 256>>>(ctx->d_g2_pre, ptr_w(ctx, ctx->g2_b), ctx->d_g_emb, B, GLOBAL_DIM);

    // 3. Layer 1 Table Lookup -> [B, 64, C_emb]
    k_table_fwd<<<(M * C_emb + 255) / 256, 256>>>(
        ctx->d_pat_slot_base, ctx->d_emb_w + ctx->table_w.offset, ctx->d_x0, B, C_emb);

    // 4. Stem: im2col 3x3 -> GEMM(9*C_emb -> C) -> LN + SiLU
    k_im2col_3x3_fwd<<<(M * 9 * C_emb + 255) / 256, 256>>>(ctx->d_x0, ctx->d_stem_cols, B, C_emb);
    gemm_rm(ctx->blas, false, false, M, C, 9 * C_emb,
            ctx->d_stem_cols, ptr_w(ctx, ctx->stem_w), ctx->d_stem_gemm, 0.0f, bf16);
    float* cur_x = (ctx->N_blocks > 0) ? ctx->blk_a[0].x_in : ctx->d_x_final;
    launch_ln_film_fwd(
        ctx->d_stem_gemm, ptr_w(ctx, ctx->stem_ln_w), ptr_w(ctx, ctx->stem_ln_b), nullptr,
        cur_x, ctx->d_stem_xhat, ctx->d_stem_invstd, M, C, 64, true);

    // 5. Backbone blocks
    for (int bi = 0; bi < ctx->N_blocks; ++bi) {
        const auto& bp = ctx->blk_p[bi];
        const auto& ba = ctx->blk_a[bi];
        float* next_x = (bi + 1 < ctx->N_blocks) ? ctx->blk_a[bi + 1].x_in : ctx->d_x_final;

        // Sub-block 1: FiLM1 -> LN+FiLM -> 5-branch Spatial -> GEMM(5C -> C) -> Fused bias + LayerScale add
        gemm_rm(ctx->blas, false, false, B, 2 * C, GLOBAL_DIM,
                ctx->d_g_emb, ptr_w(ctx, bp.film1_w), ba.film1, 0.0f, bf16);
        k_add_bias_fwd<<<(B * 2 * C + 255) / 256, 256>>>(ba.film1, ptr_w(ctx, bp.film1_b), B, 2 * C);
        launch_ln_film_fwd(
            ba.x_in, ptr_w(ctx, bp.ln1_w), ptr_w(ctx, bp.ln1_b), ba.film1,
            ba.h1, ba.xhat1, ba.invstd1, M, C, 64, false);

        bool act_bf16 = bf16 && (C >= 32);
        launch_spatial5_fwd(
            ba.h1, ptr_w(ctx, bp.w_row), ptr_w(ctx, bp.w_col), ptr_w(ctx, bp.w_diag),
            ptr_w(ctx, bp.w_anti), ptr_w(ctx, bp.w_3x3), ba.sp_cat, B, C, act_bf16);

        gemm_actA_nn(ctx->blas, M, C, 5 * C, ba.sp_cat, ptr_w(ctx, bp.sp_merge_w), ba.sp_out, act_bf16);
        k_layerscale_bias_add_fwd<<<(M * C + 255) / 256, 256>>>(
            ba.x_in, ba.sp_out, ptr_w(ctx, bp.sp_merge_b), ptr_w(ctx, bp.ls1), ba.x1, M, C);

        // Sub-block 2: FiLM2 -> LN+FiLM -> GEMM(C -> 4C) -> Fused bias+SwiGLU -> GEMM(2C -> C) -> Fused SE + LayerScale add
        gemm_rm(ctx->blas, false, false, B, 2 * C, GLOBAL_DIM,
                ctx->d_g_emb, ptr_w(ctx, bp.film2_w), ba.film2, 0.0f, bf16);
        k_add_bias_fwd<<<(B * 2 * C + 255) / 256, 256>>>(ba.film2, ptr_w(ctx, bp.film2_b), B, 2 * C);
        launch_ln_film_fwd(
            ba.x1, ptr_w(ctx, bp.ln2_w), ptr_w(ctx, bp.ln2_b), ba.film2,
            ba.h2, ba.xhat2, ba.invstd2, M, C, 64, false);

        int H = 2 * C;
        gemm_actC_nn(ctx->blas, M, 2 * H, C, ba.h2, ptr_w(ctx, bp.mlp_in_w), ba.uv, act_bf16);
        launch_swiglu_fwd(ba.uv, ptr_w(ctx, bp.mlp_in_b), ba.act, M, H, act_bf16);
        gemm_actA_nn(ctx->blas, M, C, H, ba.act, ptr_w(ctx, bp.mlp_out_w), ba.mlp, act_bf16);

        // Fused SE + mlp_out_b + LayerScale residual add (no se_out buffer, sigmoid computed once per (b,c)!)
        k_mean64_bias_fwd<<<(B * C + 255) / 256, 256>>>(ba.mlp, ptr_w(ctx, bp.mlp_out_b), ba.se_mean, B, C);
        gemm_rm(ctx->blas, false, false, B, ctx->se_dim, C,
                ba.se_mean, ptr_w(ctx, bp.se1_w), ba.se_h1, 0.0f, bf16);
        k_add_bias_fwd<<<(B * ctx->se_dim + 255) / 256, 256>>>(ba.se_h1, ptr_w(ctx, bp.se1_b), B, ctx->se_dim);
        k_bias_silu_fwd<<<(B * ctx->se_dim + 255) / 256, 256>>>(ba.se_h1, nullptr, ctx->d_se_h1_act, B, ctx->se_dim);
        gemm_rm(ctx->blas, false, false, B, C, ctx->se_dim,
                ctx->d_se_h1_act, ptr_w(ctx, bp.se2_w), ba.se_logits, 0.0f, bf16);
        k_bias_sigmoid_fwd<<<(B * C + 255) / 256, 256>>>(ba.se_logits, ptr_w(ctx, bp.se2_b), ba.se_sig, B, C);
        k_se_ls_add_fwd<<<(M * C + 255) / 256, 256>>>(
            ba.x1, ba.mlp, ptr_w(ctx, bp.mlp_out_b), ba.se_sig, ptr_w(ctx, bp.ls2), next_x, B, C);
    }

    // 6. Head
    launch_ln_film_fwd(
        ctx->d_x_final, ptr_w(ctx, ctx->head_ln_w), ptr_w(ctx, ctx->head_ln_b), nullptr,
        ctx->d_hf, ctx->d_hf_xhat, ctx->d_hf_invstd, M, C, 64, false);
    gemm_rm(ctx->blas, false, false, M, HEAD_C, C,
            ctx->d_hf, ptr_w(ctx, ctx->head_c_w), ctx->d_pos_pre, 0.0f, bf16);
    k_bias_silu_fwd<<<(M * HEAD_C + 255) / 256, 256>>>(
        ctx->d_pos_pre, ptr_w(ctx, ctx->head_c_b), ctx->d_pos_feat, M, HEAD_C);

    k_head_concat_fwd<<<(B * ctx->head_in_dim + 255) / 256, 256>>>(
        ctx->d_hf, ctx->d_pos_feat, ctx->d_g_emb, ctx->d_head_in, ctx->d_head_max_idx,
        B, C, ctx->head_in_dim);

    launch_ln_film_fwd(
        ctx->d_head_in, ptr_w(ctx, ctx->head_in_ln_w), ptr_w(ctx, ctx->head_in_ln_b), nullptr,
        ctx->d_head_in_ln, ctx->d_head_in_xhat, ctx->d_head_in_invstd, B, ctx->head_in_dim, 1, false);

    gemm_rm(ctx->blas, false, false, B, HEAD_MLP_H, ctx->head_in_dim,
            ctx->d_head_in_ln, ptr_w(ctx, ctx->head_m1_w), ctx->d_head_h1_pre, 0.0f, bf16);
    k_bias_silu_fwd<<<(B * HEAD_MLP_H + 255) / 256, 256>>>(
        ctx->d_head_h1_pre, ptr_w(ctx, ctx->head_m1_b), ctx->d_head_h1, B, HEAD_MLP_H);

    gemm_rm(ctx->blas, false, false, B, 1, HEAD_MLP_H,
            ctx->d_head_h1, ptr_w(ctx, ctx->head_m2_w), ctx->d_pred, 0.0f, false);
    k_add_bias_fwd<<<(B + 255) / 256, 256>>>(ctx->d_pred, ptr_w(ctx, ctx->head_m2_b), B, 1);
}

// Pure-HIP, zero-rocBLAS, stream-explicit inference forward pass (capturable by HIP Graph!)
static void forward_infer(LineTableCtx* ctx, int B, bool has_sym, hipStream_t stream) {
    int C = ctx->C;
    int C_emb = ctx->C_emb;
    int M = B * 64;
    bool bf16 = ctx->use_bf16;

    // 1. Extract bitboard features (1 block of 64 threads per board)
    k_extract_features<<<B, 64, 0, stream>>>(
        ctx->d_player, ctx->d_opponent, has_sym ? ctx->d_sym : nullptr,
        B, ctx->n_pats, ctx->d_pat_slot_base, ctx->d_g_scalars, ctx->d_empties);

    // 2. Global MLP (fused GEMM + bias + SiLU, zero rocBLAS!)
    k_global_in_fwd<<<(B * GLOBAL_IN_DIM + 255) / 256, 256, 0, stream>>>(
        ctx->d_g_scalars, ctx->d_empties, ctx->d_emb_w + ctx->empty_emb.offset, ctx->d_g_in, B);
    launch_small_gemm_fwd<1>(B, GLOBAL_DIM, GLOBAL_IN_DIM,
        ctx->d_g_in, ptr_w(ctx, ctx->g1_w), ptr_w(ctx, ctx->g1_b), ctx->d_g1, stream);
    launch_small_gemm_fwd<1>(B, GLOBAL_DIM, GLOBAL_DIM,
        ctx->d_g1, ptr_w(ctx, ctx->g2_w), ptr_w(ctx, ctx->g2_b), ctx->d_g_emb, stream);

    // 3. Layer 1 Table Lookup -> [B, 64, C_emb]
    k_table_fwd<<<(M * C_emb + 255) / 256, 256, 0, stream>>>(
        ctx->d_pat_slot_base, ctx->d_emb_w + ctx->table_w.offset, ctx->d_x0, B, C_emb);

    // 4. Stem: im2col 3x3 -> GEMM(9*C_emb -> C) -> LN + SiLU
    k_im2col_3x3_fwd<<<(M * 9 * C_emb + 255) / 256, 256, 0, stream>>>(ctx->d_x0, ctx->d_stem_cols, B, C_emb);
    launch_infer_gemm_nn(M, C, 9 * C_emb, ctx->d_stem_cols, ptr_w(ctx, ctx->stem_w), ctx->d_stem_gemm, bf16, stream);
    float* cur_x = (ctx->N_blocks > 0) ? ctx->blk_a[0].x_in : ctx->d_x_final;
    launch_ln_film_fwd(
        ctx->d_stem_gemm, ptr_w(ctx, ctx->stem_ln_w), ptr_w(ctx, ctx->stem_ln_b), nullptr,
        cur_x, ctx->d_stem_xhat, ctx->d_stem_invstd, M, C, 64, true, stream);

    // 5. Backbone blocks
    for (int bi = 0; bi < ctx->N_blocks; ++bi) {
        const auto& bp = ctx->blk_p[bi];
        const auto& ba = ctx->blk_a[bi];
        float* next_x = (bi + 1 < ctx->N_blocks) ? ctx->blk_a[bi + 1].x_in : ctx->d_x_final;

        // Sub-block 1: fused FiLM1 -> LN+FiLM -> 5-branch Spatial -> WMMA GEMM -> LayerScale add
        launch_small_gemm_fwd<0>(B, 2 * C, GLOBAL_DIM,
            ctx->d_g_emb, ptr_w(ctx, bp.film1_w), ptr_w(ctx, bp.film1_b), ba.film1, stream);
        launch_ln_film_fwd(
            ba.x_in, ptr_w(ctx, bp.ln1_w), ptr_w(ctx, bp.ln1_b), ba.film1,
            ba.h1, ba.xhat1, ba.invstd1, M, C, 64, false, stream);

        bool act_bf16 = bf16 && (C >= 32);
        launch_spatial5_fwd(
            ba.h1, ptr_w(ctx, bp.w_row), ptr_w(ctx, bp.w_col), ptr_w(ctx, bp.w_diag),
            ptr_w(ctx, bp.w_anti), ptr_w(ctx, bp.w_3x3), ba.sp_cat, B, C, act_bf16, stream);

        gemm_actA_nn(ctx->blas, M, C, 5 * C, ba.sp_cat, ptr_w(ctx, bp.sp_merge_w), ba.sp_out, act_bf16, stream);
        k_layerscale_bias_add_fwd<<<(M * C + 255) / 256, 256, 0, stream>>>(
            ba.x_in, ba.sp_out, ptr_w(ctx, bp.sp_merge_b), ptr_w(ctx, bp.ls1), ba.x1, M, C);

        // Sub-block 2: fused FiLM2 -> LN+FiLM -> SwiGLU MLP -> fused SE1+SiLU -> fused SE2+Sigmoid -> SE+LS add
        launch_small_gemm_fwd<0>(B, 2 * C, GLOBAL_DIM,
            ctx->d_g_emb, ptr_w(ctx, bp.film2_w), ptr_w(ctx, bp.film2_b), ba.film2, stream);
        launch_ln_film_fwd(
            ba.x1, ptr_w(ctx, bp.ln2_w), ptr_w(ctx, bp.ln2_b), ba.film2,
            ba.h2, ba.xhat2, ba.invstd2, M, C, 64, false, stream);

        int H = 2 * C;
        gemm_actC_nn(ctx->blas, M, 2 * H, C, ba.h2, ptr_w(ctx, bp.mlp_in_w), ba.uv, act_bf16, stream);
        launch_swiglu_fwd(ba.uv, ptr_w(ctx, bp.mlp_in_b), ba.act, M, H, act_bf16, stream);
        gemm_actA_nn(ctx->blas, M, C, H, ba.act, ptr_w(ctx, bp.mlp_out_w), ba.mlp, act_bf16, stream);

        k_mean64_bias_fwd<<<(B * C + 255) / 256, 256, 0, stream>>>(ba.mlp, ptr_w(ctx, bp.mlp_out_b), ba.se_mean, B, C);
        launch_small_gemm_fwd<1>(B, ctx->se_dim, C,
            ba.se_mean, ptr_w(ctx, bp.se1_w), ptr_w(ctx, bp.se1_b), ctx->d_se_h1_act, stream);
        launch_small_gemm_fwd<2>(B, C, ctx->se_dim,
            ctx->d_se_h1_act, ptr_w(ctx, bp.se2_w), ptr_w(ctx, bp.se2_b), ba.se_sig, stream);
        k_se_ls_add_fwd<<<(M * C + 255) / 256, 256, 0, stream>>>(
            ba.x1, ba.mlp, ptr_w(ctx, bp.mlp_out_b), ba.se_sig, ptr_w(ctx, bp.ls2), next_x, B, C);
    }

    // 6. Head
    launch_ln_film_fwd(
        ctx->d_x_final, ptr_w(ctx, ctx->head_ln_w), ptr_w(ctx, ctx->head_ln_b), nullptr,
        ctx->d_hf, ctx->d_hf_xhat, ctx->d_hf_invstd, M, C, 64, false, stream);
    launch_infer_gemm_nn(M, HEAD_C, C, ctx->d_hf, ptr_w(ctx, ctx->head_c_w), ctx->d_pos_pre, bf16, stream);
    k_bias_silu_fwd<<<(M * HEAD_C + 255) / 256, 256, 0, stream>>>(
        ctx->d_pos_pre, ptr_w(ctx, ctx->head_c_b), ctx->d_pos_feat, M, HEAD_C);

    k_head_concat_fwd<<<(B * ctx->head_in_dim + 255) / 256, 256, 0, stream>>>(
        ctx->d_hf, ctx->d_pos_feat, ctx->d_g_emb, ctx->d_head_in, ctx->d_head_max_idx,
        B, C, ctx->head_in_dim);

    launch_ln_film_fwd(
        ctx->d_head_in, ptr_w(ctx, ctx->head_in_ln_w), ptr_w(ctx, ctx->head_in_ln_b), nullptr,
        ctx->d_head_in_ln, ctx->d_head_in_xhat, ctx->d_head_in_invstd, B, ctx->head_in_dim, 1, false, stream);

    if (bf16 && B >= 32) {
        launch_infer_gemm_nn(B, HEAD_MLP_H, ctx->head_in_dim,
            ctx->d_head_in_ln, ptr_w(ctx, ctx->head_m1_w), ctx->d_head_h1_pre, true, stream);
        k_bias_silu_fwd<<<(B * HEAD_MLP_H + 255) / 256, 256, 0, stream>>>(
            ctx->d_head_h1_pre, ptr_w(ctx, ctx->head_m1_b), ctx->d_head_h1, B, HEAD_MLP_H);
    } else {
        launch_small_gemm_fwd<1>(B, HEAD_MLP_H, ctx->head_in_dim,
            ctx->d_head_in_ln, ptr_w(ctx, ctx->head_m1_w), ptr_w(ctx, ctx->head_m1_b), ctx->d_head_h1, stream);
    }
    launch_small_gemm_fwd<0>(B, 1, HEAD_MLP_H,
        ctx->d_head_h1, ptr_w(ctx, ctx->head_m2_w), ptr_w(ctx, ctx->head_m2_b), ctx->d_pred, stream);
}

static void backward_pass(LineTableCtx* ctx, int B, float huber_delta) {
    int C = ctx->C;
    int C_emb = ctx->C_emb;
    int M = B * 64;
    bool bf16 = ctx->use_bf16;

    // Zero all gradients
    HIP_CHECK(hipMemset(ctx->d_emb_g, 0, ctx->n_emb_params * sizeof(float)));
    HIP_CHECK(hipMemset(ctx->d_dense_g, 0, ctx->n_dense_params * sizeof(float)));
    HIP_CHECK(hipMemset(ctx->d_dg_emb, 0, (size_t)B * GLOBAL_DIM * sizeof(float)));
    HIP_CHECK(hipMemset(ctx->d_stats, 0, 3 * sizeof(float)));

    // 1. Loss gradient
    k_huber_loss<<<(B + 255) / 256, 256>>>(ctx->d_pred, ctx->d_target, ctx->d_dpred, ctx->d_stats, B, huber_delta);

    // 2. Head backward
    launch_reduce_bias_bwd(ctx->d_dpred, ptr_g(ctx, ctx->head_m2_b), B, 1);
    gemm_rm(ctx->blas, true, false, HEAD_MLP_H, 1, B,
            ctx->d_head_h1, ctx->d_dpred, ptr_g(ctx, ctx->head_m2_w), 1.0f, false);
    gemm_rm(ctx->blas, false, true, B, HEAD_MLP_H, 1,
            ctx->d_dpred, ptr_w(ctx, ctx->head_m2_w), ctx->d_dhead_h1, 0.0f, false);

    launch_bias_silu_bwd(
        ctx->d_head_h1_pre, ptr_w(ctx, ctx->head_m1_b), ctx->d_dhead_h1,
        ctx->d_dhead_h1_pre, ptr_g(ctx, ctx->head_m1_b), B, HEAD_MLP_H);
    gemm_rm(ctx->blas, true, false, ctx->head_in_dim, HEAD_MLP_H, B,
            ctx->d_head_in_ln, ctx->d_dhead_h1_pre, ptr_g(ctx, ctx->head_m1_w), 1.0f, bf16);
    gemm_rm(ctx->blas, false, true, B, ctx->head_in_dim, HEAD_MLP_H,
            ctx->d_dhead_h1_pre, ptr_w(ctx, ctx->head_m1_w), ctx->d_dhead_in_ln, 0.0f, bf16);

    launch_ln_film_bwd(
        ctx->d_dhead_in_ln, ctx->d_head_in_xhat, ctx->d_head_in_invstd,
        ptr_w(ctx, ctx->head_in_ln_w), ptr_w(ctx, ctx->head_in_ln_b), nullptr, nullptr,
        ctx->d_dhead_in, ptr_g(ctx, ctx->head_in_ln_w), ptr_g(ctx, ctx->head_in_ln_b), nullptr,
        B, ctx->head_in_dim, 1, false);

    HIP_CHECK(hipMemset(ctx->d_dh, 0, (size_t)M * C * sizeof(float)));
    int max_concat = B * std::max(64 * HEAD_C, std::max(C, GLOBAL_DIM));
    k_head_concat_bwd<<<(max_concat + 255) / 256, 256>>>(
        ctx->d_dhead_in, ctx->d_head_max_idx, ctx->d_dh, ctx->d_dpos_feat, ctx->d_dg_emb,
        B, C, ctx->head_in_dim);

    launch_bias_silu_bwd(
        ctx->d_pos_pre, ptr_w(ctx, ctx->head_c_b), ctx->d_dpos_feat,
        ctx->d_dpos_pre, ptr_g(ctx, ctx->head_c_b), M, HEAD_C);
    gemm_rm(ctx->blas, true, false, C, HEAD_C, M,
            ctx->d_hf, ctx->d_dpos_pre, ptr_g(ctx, ctx->head_c_w), 1.0f, bf16);
    // Add into d_dh (beta=1.0)
    gemm_rm(ctx->blas, false, true, M, C, HEAD_C,
            ctx->d_dpos_pre, ptr_w(ctx, ctx->head_c_w), ctx->d_dh, 1.0f, bf16);

    launch_ln_film_bwd(
        ctx->d_dh, ctx->d_hf_xhat, ctx->d_hf_invstd,
        ptr_w(ctx, ctx->head_ln_w), ptr_w(ctx, ctx->head_ln_b), nullptr, nullptr,
        ctx->d_dx_cur, ptr_g(ctx, ctx->head_ln_w), ptr_g(ctx, ctx->head_ln_b), nullptr,
        M, C, 64, false);

    // 3. Backbone blocks in reverse (zero D2D copies: skip_dy fused directly into LN backward!)
    for (int bi = ctx->N_blocks - 1; bi >= 0; --bi) {
        const auto& bp = ctx->blk_p[bi];
        const auto& ba = ctx->blk_a[bi];
        int H = 2 * C;

        // Sub-block 2 backward: next_x = x1 + ls2 * sig * (mlp + mlp_out_b)
        launch_se_ls_bwd(
            ba.mlp, ptr_w(ctx, bp.mlp_out_b), ba.se_sig, ptr_w(ctx, bp.ls2),
            ctx->d_dx_cur, ctx->d_dmlp, ctx->d_dse_logits, ptr_g(ctx, bp.ls2), ptr_g(ctx, bp.mlp_out_b), B, C);

        // SE MLP backward (no __restrict__ aliasing: output dx written to d_se_h1_act!)
        launch_reduce_bias_bwd(ctx->d_dse_logits, ptr_g(ctx, bp.se2_b), B, C);
        k_bias_silu_fwd<<<(B * ctx->se_dim + 255) / 256, 256>>>(ba.se_h1, nullptr, ctx->d_se_h1_act, B, ctx->se_dim);
        gemm_rm(ctx->blas, true, false, ctx->se_dim, C, B,
                ctx->d_se_h1_act, ctx->d_dse_logits, ptr_g(ctx, bp.se2_w), 1.0f, bf16);
        gemm_rm(ctx->blas, false, true, B, ctx->se_dim, C,
                ctx->d_dse_logits, ptr_w(ctx, bp.se2_w), ctx->d_dse_h1, 0.0f, bf16);
        launch_bias_silu_bwd(
            ba.se_h1, nullptr, ctx->d_dse_h1, ctx->d_se_h1_act, ptr_g(ctx, bp.se1_b), B, ctx->se_dim);
        gemm_rm(ctx->blas, true, false, C, ctx->se_dim, B,
                ba.se_mean, ctx->d_se_h1_act, ptr_g(ctx, bp.se1_w), 1.0f, bf16);
        gemm_rm(ctx->blas, false, true, B, C, ctx->se_dim,
                ctx->d_se_h1_act, ptr_w(ctx, bp.se1_w), ctx->d_dse_mean, 0.0f, bf16);
        // NOTE: se_mean = mean64(mlp) + mlp_out_b, so d(mlp_out_b) also receives sum_b d_dse_mean!
        launch_reduce_bias_bwd(ctx->d_dse_mean, ptr_g(ctx, bp.mlp_out_b), B, C);
        k_add_mean64_bwd<<<(M * C + 255) / 256, 256>>>(ctx->d_dse_mean, ctx->d_dmlp, B, C);

        // SwiGLU MLP backward (mlp_out_b already accumulated from both direct & SE paths!)
        bool act_bf16 = bf16 && (C >= 32);
        gemm_actA_tn_dw(ctx->blas, H, C, M, ba.act, ctx->d_dmlp, ptr_g(ctx, bp.mlp_out_w), act_bf16);
        gemm_actC_nt(ctx->blas, M, H, C, ctx->d_dmlp, ptr_w(ctx, bp.mlp_out_w), ctx->d_dact, act_bf16);
        launch_swiglu_bwd(ba.uv, ptr_w(ctx, bp.mlp_in_b), ctx->d_dact, ctx->d_duv, ptr_g(ctx, bp.mlp_in_b), M, H, act_bf16);
        gemm_actB_tn_dw(ctx->blas, C, 2 * H, M, ba.h2, ctx->d_duv, ptr_g(ctx, bp.mlp_in_w), act_bf16);
        gemm_actA_nt(ctx->blas, M, C, 2 * H, ctx->d_duv, ptr_w(ctx, bp.mlp_in_w), ctx->d_dh, act_bf16);

        // LN2 + FiLM2 backward -> writes d_dx_next = d_dx_cur (skip) + d_ln2 directly!
        launch_ln_film_bwd(
            ctx->d_dh, ba.xhat2, ba.invstd2,
            ptr_w(ctx, bp.ln2_w), ptr_w(ctx, bp.ln2_b), ba.film2, ctx->d_dx_cur,
            ctx->d_dx_next, ptr_g(ctx, bp.ln2_w), ptr_g(ctx, bp.ln2_b), ctx->d_dfilm,
            M, C, 64, false);
        launch_reduce_bias_bwd(ctx->d_dfilm, ptr_g(ctx, bp.film2_b), B, 2 * C);
        gemm_rm(ctx->blas, true, false, GLOBAL_DIM, 2 * C, B,
                ctx->d_g_emb, ctx->d_dfilm, ptr_g(ctx, bp.film2_w), 1.0f, bf16);
        gemm_rm(ctx->blas, false, true, B, GLOBAL_DIM, 2 * C,
                ctx->d_dfilm, ptr_w(ctx, bp.film2_w), ctx->d_dg_emb, 1.0f, bf16);

        // Sub-block 1 backward: x1 = x_in + ls1 * (sp_out + sp_merge_b) (d_dx_next is now dx1!)
        launch_layerscale_bias_bwd(
            ctx->d_dx_next, ba.sp_out, ptr_w(ctx, bp.sp_merge_b), ptr_w(ctx, bp.ls1),
            ctx->d_dsp_out, ptr_g(ctx, bp.ls1), ptr_g(ctx, bp.sp_merge_b), M, C);

        gemm_actA_tn_dw(ctx->blas, 5 * C, C, M, ba.sp_cat, ctx->d_dsp_out, ptr_g(ctx, bp.sp_merge_w), act_bf16);
        gemm_actC_nt(ctx->blas, M, 5 * C, C, ctx->d_dsp_out, ptr_w(ctx, bp.sp_merge_w), ctx->d_dsp_cat, act_bf16);

        launch_spatial5_bwd_dx(
            ctx->d_dsp_cat, ptr_w(ctx, bp.w_row), ptr_w(ctx, bp.w_col), ptr_w(ctx, bp.w_diag),
            ptr_w(ctx, bp.w_anti), ptr_w(ctx, bp.w_3x3), ctx->d_dh, B, C, act_bf16);
        launch_spatial5_bwd_dw(
            ba.h1, ctx->d_dsp_cat, ptr_g(ctx, bp.w_row), ptr_g(ctx, bp.w_col),
            ptr_g(ctx, bp.w_diag), ptr_g(ctx, bp.w_anti), ptr_g(ctx, bp.w_3x3), B, C, act_bf16);

        // LN1 + FiLM1 backward -> writes d_dx_cur = d_dx_next (skip) + d_ln1 directly!
        launch_ln_film_bwd(
            ctx->d_dh, ba.xhat1, ba.invstd1,
            ptr_w(ctx, bp.ln1_w), ptr_w(ctx, bp.ln1_b), ba.film1, ctx->d_dx_next,
            ctx->d_dx_cur, ptr_g(ctx, bp.ln1_w), ptr_g(ctx, bp.ln1_b), ctx->d_dfilm,
            M, C, 64, false);
        launch_reduce_bias_bwd(ctx->d_dfilm, ptr_g(ctx, bp.film1_b), B, 2 * C);
        gemm_rm(ctx->blas, true, false, GLOBAL_DIM, 2 * C, B,
                ctx->d_g_emb, ctx->d_dfilm, ptr_g(ctx, bp.film1_w), 1.0f, bf16);
        gemm_rm(ctx->blas, false, true, B, GLOBAL_DIM, 2 * C,
                ctx->d_dfilm, ptr_w(ctx, bp.film1_w), ctx->d_dg_emb, 1.0f, bf16);
    }

    // 4. Stem backward
    launch_ln_film_bwd(
        ctx->d_dx_cur, ctx->d_stem_xhat, ctx->d_stem_invstd,
        ptr_w(ctx, ctx->stem_ln_w), ptr_w(ctx, ctx->stem_ln_b), nullptr, nullptr,
        ctx->d_dstem_gemm, ptr_g(ctx, ctx->stem_ln_w), ptr_g(ctx, ctx->stem_ln_b), nullptr,
        M, C, 64, true);
    gemm_rm(ctx->blas, true, false, 9 * C_emb, C, M,
            ctx->d_stem_cols, ctx->d_dstem_gemm, ptr_g(ctx, ctx->stem_w), 1.0f, bf16);
    gemm_rm(ctx->blas, false, true, M, 9 * C_emb, C,
            ctx->d_dstem_gemm, ptr_w(ctx, ctx->stem_w), ctx->d_dstem_cols, 0.0f, bf16);
    k_im2col_3x3_bwd<<<(M * C_emb + 255) / 256, 256>>>(ctx->d_dstem_cols, ctx->d_dx0, B, C_emb);

    // 5. Layer 1 Table backward
    k_table_bwd<<<(M * C_emb + 255) / 256, 256>>>(
        ctx->d_pat_slot_base, ctx->d_dx0, ctx->d_emb_g + ctx->table_w.offset, B, C_emb);

    // 6. Global MLP backward
    launch_bias_silu_bwd(
        ctx->d_g2_pre, ptr_w(ctx, ctx->g2_b), ctx->d_dg_emb,
        ctx->d_dg2_pre, ptr_g(ctx, ctx->g2_b), B, GLOBAL_DIM);
    gemm_rm(ctx->blas, true, false, GLOBAL_DIM, GLOBAL_DIM, B,
            ctx->d_g1, ctx->d_dg2_pre, ptr_g(ctx, ctx->g2_w), 1.0f, bf16);
    gemm_rm(ctx->blas, false, true, B, GLOBAL_DIM, GLOBAL_DIM,
            ctx->d_dg2_pre, ptr_w(ctx, ctx->g2_w), ctx->d_dg1, 0.0f, bf16);
    launch_bias_silu_bwd(
        ctx->d_g1_pre, ptr_w(ctx, ctx->g1_b), ctx->d_dg1,
        ctx->d_dg1_pre, ptr_g(ctx, ctx->g1_b), B, GLOBAL_DIM);
    gemm_rm(ctx->blas, true, false, GLOBAL_IN_DIM, GLOBAL_DIM, B,
            ctx->d_g_in, ctx->d_dg1_pre, ptr_g(ctx, ctx->g1_w), 1.0f, bf16);
    gemm_rm(ctx->blas, false, true, B, GLOBAL_IN_DIM, GLOBAL_DIM,
            ctx->d_dg1_pre, ptr_w(ctx, ctx->g1_w), ctx->d_dg_in, 0.0f, bf16);
    k_global_in_bwd<<<(B * EMPTY_EMB_DIM + 255) / 256, 256>>>(
        ctx->d_dg_in, ctx->d_empties, ctx->d_emb_g + ctx->empty_emb.offset, B);
}

// ---------------------------------------------------------------------------
// C API exported to Rust
// ---------------------------------------------------------------------------

extern "C" {

LineTableCtx* lt_create(int max_B, int C_emb, int C, int N_blocks, int use_corners, int use_bf16, uint64_t seed) {
    if (max_B <= 0 || C_emb <= 0 || C <= 0 || N_blocks < 0) {
        fprintf(stderr, "lt_create: invalid dims max_B=%d C_emb=%d C=%d N_blocks=%d\n", max_B, C_emb, C, N_blocks);
        return nullptr;
    }
    auto* ctx = new LineTableCtx();
    ctx->max_B = max_B;
    ctx->C_emb = C_emb;
    ctx->C = C;
    ctx->N_blocks = N_blocks;
    ctx->use_corners = (use_corners != 0);
    ctx->use_bf16 = (use_bf16 != 0);
    ctx->n_pats = ctx->use_corners ? 38 : 34;
    ctx->se_dim = (C / 4 > 32) ? (C / 4) : 32;
    ctx->head_in_dim = 64 * HEAD_C + 2 * C + GLOBAL_DIM;
    ctx->step_count = 0;

    ROCBLAS_CHECK(rocblas_create_handle(&ctx->blas));
    ctx->total_slots = init_geometry_constants(ctx->use_corners);

    // Layout sparse embedding params
    size_t eo = 0;
    auto alloc_e = [&](size_t len) { ParamSlice s{eo, len}; eo += len; return s; };
    ctx->table_w = alloc_e((size_t)ctx->total_slots * C_emb);
    ctx->empty_emb = alloc_e(65 * EMPTY_EMB_DIM);
    ctx->n_emb_params = eo;

    // Layout dense params
    size_t off = 0;
    auto alloc_d = [&](size_t len) { ParamSlice s{off, len}; off += len; return s; };
    ctx->stem_w = alloc_d((size_t)9 * C_emb * C);
    ctx->stem_ln_w = alloc_d(C);
    ctx->stem_ln_b = alloc_d(C);
    ctx->g1_w = alloc_d((size_t)GLOBAL_IN_DIM * GLOBAL_DIM);
    ctx->g1_b = alloc_d(GLOBAL_DIM);
    ctx->g2_w = alloc_d((size_t)GLOBAL_DIM * GLOBAL_DIM);
    ctx->g2_b = alloc_d(GLOBAL_DIM);

    ctx->blk_p.resize(N_blocks);
    for (int i = 0; i < N_blocks; ++i) {
        auto& p = ctx->blk_p[i];
        p.ln1_w = alloc_d(C); p.ln1_b = alloc_d(C);
        p.film1_w = alloc_d((size_t)GLOBAL_DIM * 2 * C); p.film1_b = alloc_d(2 * C);
        p.w_row = alloc_d((size_t)8 * C * 64);
        p.w_col = alloc_d((size_t)8 * C * 64);
        p.w_diag = alloc_d((size_t)15 * C * 64);
        p.w_anti = alloc_d((size_t)15 * C * 64);
        p.w_3x3 = alloc_d((size_t)64 * C * 9);
        p.sp_merge_w = alloc_d((size_t)5 * C * C); p.sp_merge_b = alloc_d(C);
        p.ls1 = alloc_d(C);

        p.ln2_w = alloc_d(C); p.ln2_b = alloc_d(C);
        p.film2_w = alloc_d((size_t)GLOBAL_DIM * 2 * C); p.film2_b = alloc_d(2 * C);
        int H = 2 * C;
        p.mlp_in_w = alloc_d((size_t)C * 2 * H); p.mlp_in_b = alloc_d(2 * H);
        p.mlp_out_w = alloc_d((size_t)H * C); p.mlp_out_b = alloc_d(C);
        p.se1_w = alloc_d((size_t)C * ctx->se_dim); p.se1_b = alloc_d(ctx->se_dim);
        p.se2_w = alloc_d((size_t)ctx->se_dim * C); p.se2_b = alloc_d(C);
        p.ls2 = alloc_d(C);
    }

    ctx->head_ln_w = alloc_d(C); ctx->head_ln_b = alloc_d(C);
    ctx->head_c_w = alloc_d((size_t)C * HEAD_C); ctx->head_c_b = alloc_d(HEAD_C);
    ctx->head_in_ln_w = alloc_d(ctx->head_in_dim); ctx->head_in_ln_b = alloc_d(ctx->head_in_dim);
    ctx->head_m1_w = alloc_d((size_t)ctx->head_in_dim * HEAD_MLP_H); ctx->head_m1_b = alloc_d(HEAD_MLP_H);
    ctx->head_m2_w = alloc_d((size_t)HEAD_MLP_H); ctx->head_m2_b = alloc_d(1);
    ctx->n_dense_params = off;

    // Initialize weights on host and upload
    Rng rng(seed);
    std::vector<float> h_emb(ctx->n_emb_params, 0.0f);
    for (size_t i = 0; i < ctx->table_w.len; ++i) h_emb[ctx->table_w.offset + i] = rng.normal(0.02f);
    for (size_t i = 0; i < ctx->empty_emb.len; ++i) h_emb[ctx->empty_emb.offset + i] = rng.normal(0.1f);

    std::vector<float> h_dense(ctx->n_dense_params, 0.0f);
    std::vector<uint8_t> h_wd_mask(ctx->n_dense_params, 0);
    auto init_norm = [&](ParamSlice s, float std, bool decay = true) {
        for (size_t i = 0; i < s.len; ++i) {
            h_dense[s.offset + i] = rng.normal(std);
            if (decay) h_wd_mask[s.offset + i] = 1;
        }
    };
    auto init_const = [&](ParamSlice s, float val) {
        for (size_t i = 0; i < s.len; ++i) h_dense[s.offset + i] = val;
    };
    auto mark_decay = [&](ParamSlice s) {
        for (size_t i = 0; i < s.len; ++i) h_wd_mask[s.offset + i] = 1;
    };

    init_norm(ctx->stem_w, 1.0f / std::sqrt((float)(9 * C_emb)));
    init_const(ctx->stem_ln_w, 1.0f);
    init_norm(ctx->g1_w, 1.0f / std::sqrt((float)GLOBAL_IN_DIM));
    init_norm(ctx->g2_w, 1.0f / std::sqrt((float)GLOBAL_DIM));

    for (int i = 0; i < N_blocks; ++i) {
        const auto& p = ctx->blk_p[i];
        init_const(p.ln1_w, 1.0f);
        mark_decay(p.film1_w);
        init_norm(p.w_row, 1.0f / std::sqrt(8.0f));
        init_norm(p.w_col, 1.0f / std::sqrt(8.0f));
        init_norm(p.w_diag, 1.0f / std::sqrt(8.0f));
        init_norm(p.w_anti, 1.0f / std::sqrt(8.0f));
        init_norm(p.w_3x3, 1.0f / std::sqrt(9.0f));
        init_norm(p.sp_merge_w, 1.0f / std::sqrt((float)(5 * C)));
        init_const(p.ls1, 0.1f);

        init_const(p.ln2_w, 1.0f);
        mark_decay(p.film2_w);
        init_norm(p.mlp_in_w, 1.0f / std::sqrt((float)C));
        init_norm(p.mlp_out_w, 1.0f / std::sqrt((float)(2 * C)));
        init_norm(p.se1_w, 1.0f / std::sqrt((float)C));
        init_norm(p.se2_w, 1.0f / std::sqrt((float)ctx->se_dim));
        init_const(p.ls2, 0.1f);
    }

    init_const(ctx->head_ln_w, 1.0f);
    init_norm(ctx->head_c_w, 1.0f / std::sqrt((float)C));
    init_const(ctx->head_in_ln_w, 1.0f);
    init_norm(ctx->head_m1_w, 1.0f / std::sqrt((float)ctx->head_in_dim));
    init_norm(ctx->head_m2_w, 1.0f / std::sqrt((float)HEAD_MLP_H));

    ctx->d_emb_w = alloc_f32(ctx, ctx->n_emb_params);
    ctx->d_emb_g = alloc_f32(ctx, ctx->n_emb_params);
    ctx->d_emb_m = alloc_f32(ctx, ctx->n_emb_params);
    ctx->d_emb_v = alloc_f32(ctx, ctx->n_emb_params);
    HIP_CHECK(hipMemcpy(ctx->d_emb_w, h_emb.data(), ctx->n_emb_params * sizeof(float), hipMemcpyHostToDevice));

    ctx->d_dense_w = alloc_f32(ctx, ctx->n_dense_params);
    ctx->d_dense_g = alloc_f32(ctx, ctx->n_dense_params);
    ctx->d_dense_m = alloc_f32(ctx, ctx->n_dense_params);
    ctx->d_dense_v = alloc_f32(ctx, ctx->n_dense_params);
    ctx->d_dense_wd_mask = alloc_dev<uint8_t>(ctx, ctx->n_dense_params);
    HIP_CHECK(hipMemcpy(ctx->d_dense_w, h_dense.data(), ctx->n_dense_params * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(ctx->d_dense_wd_mask, h_wd_mask.data(), ctx->n_dense_params * sizeof(uint8_t), hipMemcpyHostToDevice));

    // Allocate batch & activation buffers
    size_t M = (size_t)max_B * 64;
    ctx->d_player = alloc_dev<uint64_t>(ctx, max_B);
    ctx->d_opponent = alloc_dev<uint64_t>(ctx, max_B);
    ctx->d_sym = alloc_dev<uint8_t>(ctx, max_B);
    ctx->d_target = alloc_f32(ctx, max_B);
    ctx->d_pat_slot_base = alloc_dev<int32_t>(ctx, (size_t)max_B * MAX_PATS);
    ctx->d_empties = alloc_dev<int32_t>(ctx, max_B);

    ctx->d_g_scalars = alloc_f32(ctx, (size_t)max_B * 7);
    ctx->d_g_in = alloc_f32(ctx, (size_t)max_B * GLOBAL_IN_DIM);
    ctx->d_g1_pre = alloc_f32(ctx, (size_t)max_B * GLOBAL_DIM);
    ctx->d_g1 = alloc_f32(ctx, (size_t)max_B * GLOBAL_DIM);
    ctx->d_g2_pre = alloc_f32(ctx, (size_t)max_B * GLOBAL_DIM);
    ctx->d_g_emb = alloc_f32(ctx, (size_t)max_B * GLOBAL_DIM);

    ctx->d_x0 = alloc_f32(ctx, M * C_emb);
    ctx->d_stem_cols = alloc_f32(ctx, M * 9 * C_emb);
    ctx->d_stem_gemm = alloc_f32(ctx, M * C);
    ctx->d_stem_xhat = alloc_f32(ctx, M * C);
    ctx->d_stem_invstd = alloc_f32(ctx, M);

    // Allocate giant intermediate tensors at 2 bytes/elem (BF16) when use_bf16=true -> cuts VRAM by ~45% so B=2048 fits easily!
    auto alloc_big_act = [&](size_t elems) -> float* {
        if (ctx->use_bf16 && C >= 32) {
            return (float*)alloc_dev<uint16_t>(ctx, elems);
        } else {
            return alloc_f32(ctx, elems);
        }
    };
    ctx->blk_a.resize(N_blocks);
    for (int i = 0; i < N_blocks; ++i) {
        auto& a = ctx->blk_a[i];
        a.x_in = alloc_f32(ctx, M * C);
        a.xhat1 = alloc_f32(ctx, M * C);
        a.invstd1 = alloc_f32(ctx, M);
        a.film1 = alloc_f32(ctx, (size_t)max_B * 2 * C);
        a.h1 = alloc_f32(ctx, M * C);
        a.sp_cat = alloc_big_act(M * 5 * C);
        a.sp_out = alloc_f32(ctx, M * C);
        a.x1 = alloc_f32(ctx, M * C);

        a.xhat2 = alloc_f32(ctx, M * C);
        a.invstd2 = alloc_f32(ctx, M);
        a.film2 = alloc_f32(ctx, (size_t)max_B * 2 * C);
        a.h2 = alloc_f32(ctx, M * C);
        a.uv = alloc_big_act(M * 4 * C);
        a.act = alloc_big_act(M * 2 * C);
        a.mlp = alloc_f32(ctx, M * C);
        a.se_mean = alloc_f32(ctx, (size_t)max_B * C);
        a.se_h1 = alloc_f32(ctx, (size_t)max_B * ctx->se_dim);
        a.se_logits = alloc_f32(ctx, (size_t)max_B * C);
        a.se_sig = alloc_f32(ctx, (size_t)max_B * C);
    }

    ctx->d_x_final = alloc_f32(ctx, M * C);
    ctx->d_hf_xhat = alloc_f32(ctx, M * C);
    ctx->d_hf_invstd = alloc_f32(ctx, M);
    ctx->d_hf = alloc_f32(ctx, M * C);
    ctx->d_pos_pre = alloc_f32(ctx, M * HEAD_C);
    ctx->d_pos_feat = alloc_f32(ctx, M * HEAD_C);
    ctx->d_head_max_idx = alloc_dev<uint8_t>(ctx, (size_t)max_B * C);
    ctx->d_head_in = alloc_f32(ctx, (size_t)max_B * ctx->head_in_dim);
    ctx->d_head_in_xhat = alloc_f32(ctx, (size_t)max_B * ctx->head_in_dim);
    ctx->d_head_in_invstd = alloc_f32(ctx, max_B);
    ctx->d_head_in_ln = alloc_f32(ctx, (size_t)max_B * ctx->head_in_dim);
    ctx->d_head_h1_pre = alloc_f32(ctx, (size_t)max_B * HEAD_MLP_H);
    ctx->d_head_h1 = alloc_f32(ctx, (size_t)max_B * HEAD_MLP_H);
    ctx->d_pred = alloc_f32(ctx, max_B);
    ctx->d_stats = alloc_f32(ctx, 3);
    ctx->d_gnorm_sq = alloc_dev<double>(ctx, 1, true);
    ctx->d_nonfinite = alloc_dev<int>(ctx, 1, true);

    // Scratch grad buffers
    ctx->d_dx_cur = alloc_f32(ctx, M * C);
    ctx->d_dx_next = alloc_f32(ctx, M * C);
    ctx->d_dg_emb = alloc_f32(ctx, (size_t)max_B * GLOBAL_DIM);
    ctx->d_dg2_pre = alloc_f32(ctx, (size_t)max_B * GLOBAL_DIM);
    ctx->d_dg1 = alloc_f32(ctx, (size_t)max_B * GLOBAL_DIM);
    ctx->d_dg1_pre = alloc_f32(ctx, (size_t)max_B * GLOBAL_DIM);
    ctx->d_dg_in = alloc_f32(ctx, (size_t)max_B * GLOBAL_IN_DIM);
    ctx->d_dh = alloc_f32(ctx, M * C);
    ctx->d_dsp_cat = alloc_big_act(M * 5 * C);
    ctx->d_dsp_out = alloc_f32(ctx, M * C);
    ctx->d_dfilm = alloc_f32(ctx, (size_t)max_B * 2 * C);
    ctx->d_duv = alloc_big_act(M * 4 * C);
    ctx->d_dact = alloc_big_act(M * 2 * C);
    ctx->d_dmlp = alloc_f32(ctx, M * C);
    ctx->d_dse_logits = alloc_f32(ctx, (size_t)max_B * C);
    ctx->d_dse_h1 = alloc_f32(ctx, (size_t)max_B * ctx->se_dim);
    ctx->d_se_h1_act = alloc_f32(ctx, (size_t)max_B * ctx->se_dim);
    ctx->d_dse_mean = alloc_f32(ctx, (size_t)max_B * C);
    ctx->d_dhead_in_ln = alloc_f32(ctx, (size_t)max_B * ctx->head_in_dim);
    ctx->d_dhead_in = alloc_f32(ctx, (size_t)max_B * ctx->head_in_dim);
    ctx->d_dpos_feat = alloc_f32(ctx, M * HEAD_C);
    ctx->d_dpos_pre = alloc_f32(ctx, M * HEAD_C);
    ctx->d_dhead_h1 = alloc_f32(ctx, (size_t)max_B * HEAD_MLP_H);
    ctx->d_dhead_h1_pre = alloc_f32(ctx, (size_t)max_B * HEAD_MLP_H);
    ctx->d_dpred = alloc_f32(ctx, max_B);
    ctx->d_dstem_gemm = alloc_f32(ctx, M * C);
    ctx->d_dstem_cols = alloc_f32(ctx, M * 9 * C_emb);
    ctx->d_dx0 = alloc_f32(ctx, M * C_emb);

    // Initialize HIP Graph inference stream & pinned host staging buffers
    HIP_CHECK(hipStreamCreateWithFlags(&ctx->infer_stream, hipStreamNonBlocking));
    for (int s = 0; s < 2; ++s) {
        for (int i = 0; i < LineTableCtx::N_INFER_BUCKETS; ++i) {
            ctx->infer_graphs[s][i] = nullptr;
        }
    }
    ctx->infer_graphs_bf16 = ctx->use_bf16;
    HIP_CHECK(hipHostMalloc(&ctx->h_player, (size_t)max_B * sizeof(uint64_t)));
    HIP_CHECK(hipHostMalloc(&ctx->h_opponent, (size_t)max_B * sizeof(uint64_t)));
    HIP_CHECK(hipHostMalloc(&ctx->h_sym, (size_t)max_B * sizeof(uint8_t)));
    HIP_CHECK(hipHostMalloc(&ctx->h_pred, (size_t)max_B * sizeof(float)));

    return ctx;
}

void lt_param_counts(LineTableCtx* ctx, uint64_t* emb_out, uint64_t* dense_out) {
    *emb_out = (uint64_t)ctx->n_emb_params;
    *dense_out = (uint64_t)ctx->n_dense_params;
}

void lt_train_step(
    LineTableCtx* ctx,
    const uint64_t* player, const uint64_t* opponent, const float* target,
    const uint8_t* sym_ids, int B,
    float lr_emb, float lr_dense, float huber_delta,
    float* out_loss, float* out_mae
) {
    if (!ctx || B <= 0 || B > ctx->max_B || !std::isfinite(lr_emb) || !std::isfinite(lr_dense)
        || lr_emb < 0.0f || lr_dense < 0.0f || !std::isfinite(huber_delta) || huber_delta <= 0.0f) {
        fprintf(stderr, "lt_train_step: invalid args (B=%d, max_B=%d)\n", B, ctx ? ctx->max_B : -1);
        abort();
    }
    HIP_CHECK(hipMemcpy(ctx->d_player, player, (size_t)B * sizeof(uint64_t), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(ctx->d_opponent, opponent, (size_t)B * sizeof(uint64_t), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(ctx->d_target, target, (size_t)B * sizeof(float), hipMemcpyHostToDevice));
    bool has_sym = (sym_ids != nullptr);
    if (has_sym) HIP_CHECK(hipMemcpy(ctx->d_sym, sym_ids, (size_t)B * sizeof(uint8_t), hipMemcpyHostToDevice));

    forward_pass(ctx, B, has_sym);
    backward_pass(ctx, B, huber_delta);

    // Overflow-safe double grad norm + non-finite detection across BOTH dense and embedding gradients!
    HIP_CHECK(hipMemset(ctx->d_gnorm_sq, 0, sizeof(double)));
    HIP_CHECK(hipMemset(ctx->d_nonfinite, 0, sizeof(int)));
    int nb_d = (int)std::min<size_t>((ctx->n_dense_params + 255) / 256, 4096);
    k_grad_sq_sum<<<nb_d, 256>>>(ctx->d_dense_g, ctx->d_gnorm_sq, ctx->d_nonfinite, ctx->n_dense_params, true);
    int nb_e = (int)std::min<size_t>((ctx->n_emb_params + 255) / 256, 4096);
    k_grad_sq_sum<<<nb_e, 256>>>(ctx->d_emb_g, ctx->d_gnorm_sq, ctx->d_nonfinite, ctx->n_emb_params, false);

    double h_gnorm_sq = 0.0;
    int h_nonfinite = 0;
    float h_stats[3] = {0.0f, 0.0f, 0.0f};
    HIP_CHECK(hipMemcpy(&h_gnorm_sq, ctx->d_gnorm_sq, sizeof(double), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(&h_nonfinite, ctx->d_nonfinite, sizeof(int), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(h_stats, ctx->d_stats, 3 * sizeof(float), hipMemcpyDeviceToHost));

    *out_loss = h_stats[0] / (float)B;
    *out_mae = h_stats[1] / (float)B;

    if (h_nonfinite != 0 || !std::isfinite(h_gnorm_sq) || !std::isfinite(h_stats[0])) {
        fprintf(stderr, "WARNING: skipping optimizer step due to non-finite loss/gradients (step=%lld)\n",
                (long long)ctx->step_count);
        return;
    }

    double gnorm = std::sqrt(h_gnorm_sq);
    float dense_scale = (gnorm > 2.0) ? (float)(2.0 / gnorm) : 1.0f;

    ctx->step_count++;
    float beta1 = 0.9f, beta2 = 0.98f, eps = 1e-8f;
    float inv_bc1 = 1.0f / (1.0f - std::pow(beta1, (float)ctx->step_count));
    float inv_bc2 = 1.0f / (1.0f - std::pow(beta2, (float)ctx->step_count));

    k_adamw<<<(ctx->n_emb_params + 255) / 256, 256>>>(
        ctx->d_emb_w, ctx->d_emb_g, ctx->d_emb_m, ctx->d_emb_v, nullptr,
        ctx->n_emb_params, lr_emb, beta1, beta2, eps, 0.0f, inv_bc1, inv_bc2, 1.0f);
    k_adamw<<<(ctx->n_dense_params + 255) / 256, 256>>>(
        ctx->d_dense_w, ctx->d_dense_g, ctx->d_dense_m, ctx->d_dense_v, ctx->d_dense_wd_mask,
        ctx->n_dense_params, lr_dense, beta1, beta2, eps, 1e-4f, inv_bc1, inv_bc2, dense_scale);
}

void lt_eval_batch(
    LineTableCtx* ctx,
    const uint64_t* player, const uint64_t* opponent,
    const uint8_t* sym_ids, int B,
    float* pred_out
) {
    if (!ctx || B <= 0 || B > ctx->max_B) {
        fprintf(stderr, "lt_eval_batch: invalid B=%d (max_B=%d)\n", B, ctx ? ctx->max_B : -1);
        abort();
    }
    bool has_sym = (sym_ids != nullptr);
    int s = has_sym ? 1 : 0;

    if (ctx->infer_graphs_bf16 != ctx->use_bf16) {
        clear_infer_graphs(ctx);
        ctx->infer_graphs_bf16 = ctx->use_bf16;
    }

    int bi = -1;
    for (int i = 0; i < LineTableCtx::N_INFER_BUCKETS; ++i) {
        if (LineTableCtx::INFER_BUCKETS[i] >= B && LineTableCtx::INFER_BUCKETS[i] <= ctx->max_B) {
            bi = i;
            break;
        }
    }

    if (bi >= 0) {
        int B_pad = LineTableCtx::INFER_BUCKETS[bi];
        memcpy(ctx->h_player, player, (size_t)B * sizeof(uint64_t));
        memcpy(ctx->h_opponent, opponent, (size_t)B * sizeof(uint64_t));
        if (B < B_pad) {
            memset(ctx->h_player + B, 0, (size_t)(B_pad - B) * sizeof(uint64_t));
            memset(ctx->h_opponent + B, 0, (size_t)(B_pad - B) * sizeof(uint64_t));
        }
        if (has_sym) {
            memcpy(ctx->h_sym, sym_ids, (size_t)B * sizeof(uint8_t));
            if (B < B_pad) memset(ctx->h_sym + B, 0, (size_t)(B_pad - B) * sizeof(uint8_t));
        }

        HIP_CHECK(hipMemcpyAsync(ctx->d_player, ctx->h_player, (size_t)B_pad * sizeof(uint64_t), hipMemcpyHostToDevice, ctx->infer_stream));
        HIP_CHECK(hipMemcpyAsync(ctx->d_opponent, ctx->h_opponent, (size_t)B_pad * sizeof(uint64_t), hipMemcpyHostToDevice, ctx->infer_stream));
        if (has_sym) {
            HIP_CHECK(hipMemcpyAsync(ctx->d_sym, ctx->h_sym, (size_t)B_pad * sizeof(uint8_t), hipMemcpyHostToDevice, ctx->infer_stream));
        }

        if (!ctx->infer_graphs[s][bi]) {
            // Warmup once, then capture entire pure-HIP forward pass into a single HIP Graph!
            forward_infer(ctx, B_pad, has_sym, ctx->infer_stream);
            HIP_CHECK(hipStreamSynchronize(ctx->infer_stream));

            hipGraph_t graph = nullptr;
            HIP_CHECK(hipStreamBeginCapture(ctx->infer_stream, hipStreamCaptureModeThreadLocal));
            forward_infer(ctx, B_pad, has_sym, ctx->infer_stream);
            HIP_CHECK(hipStreamEndCapture(ctx->infer_stream, &graph));
            HIP_CHECK(hipGraphInstantiate(&ctx->infer_graphs[s][bi], graph, nullptr, nullptr, 0));
            HIP_CHECK(hipGraphDestroy(graph));
        }

        HIP_CHECK(hipGraphLaunch(ctx->infer_graphs[s][bi], ctx->infer_stream));
        HIP_CHECK(hipMemcpyAsync(ctx->h_pred, ctx->d_pred, (size_t)B * sizeof(float), hipMemcpyDeviceToHost, ctx->infer_stream));
        HIP_CHECK(hipStreamSynchronize(ctx->infer_stream));
        memcpy(pred_out, ctx->h_pred, (size_t)B * sizeof(float));
    } else {
        memcpy(ctx->h_player, player, (size_t)B * sizeof(uint64_t));
        memcpy(ctx->h_opponent, opponent, (size_t)B * sizeof(uint64_t));
        HIP_CHECK(hipMemcpyAsync(ctx->d_player, ctx->h_player, (size_t)B * sizeof(uint64_t), hipMemcpyHostToDevice, ctx->infer_stream));
        HIP_CHECK(hipMemcpyAsync(ctx->d_opponent, ctx->h_opponent, (size_t)B * sizeof(uint64_t), hipMemcpyHostToDevice, ctx->infer_stream));
        if (has_sym) {
            memcpy(ctx->h_sym, sym_ids, (size_t)B * sizeof(uint8_t));
            HIP_CHECK(hipMemcpyAsync(ctx->d_sym, ctx->h_sym, (size_t)B * sizeof(uint8_t), hipMemcpyHostToDevice, ctx->infer_stream));
        }
        forward_infer(ctx, B, has_sym, ctx->infer_stream);
        HIP_CHECK(hipMemcpyAsync(ctx->h_pred, ctx->d_pred, (size_t)B * sizeof(float), hipMemcpyDeviceToHost, ctx->infer_stream));
        HIP_CHECK(hipStreamSynchronize(ctx->infer_stream));
        memcpy(pred_out, ctx->h_pred, (size_t)B * sizeof(float));
    }
}

// Finite-difference gradient check across every parameter group (runs in exact FP32!)
int lt_grad_check(LineTableCtx* ctx, const uint64_t* player, const uint64_t* opponent, const float* target, int B) {
    bool saved_bf16 = ctx->use_bf16;
    ctx->use_bf16 = false; // exact FP32 for numerical diff

    HIP_CHECK(hipMemcpy(ctx->d_player, player, (size_t)B * sizeof(uint64_t), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(ctx->d_opponent, opponent, (size_t)B * sizeof(uint64_t), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(ctx->d_target, target, (size_t)B * sizeof(float), hipMemcpyHostToDevice));

    // Perturb FiLM weights slightly away from 0 so FiLM gamma/beta paths are exercised non-trivially!
    if (ctx->N_blocks > 0) {
        Rng frng(987654321ULL);
        for (int bi = 0; bi < ctx->N_blocks; ++bi) {
            const auto& bp = ctx->blk_p[bi];
            auto set_small = [&](ParamSlice s) {
                std::vector<float> tmp(s.len);
                for (size_t i = 0; i < s.len; ++i) tmp[i] = frng.normal(0.05f);
                HIP_CHECK(hipMemcpy(ptr_w(ctx, s), tmp.data(), s.len * sizeof(float), hipMemcpyHostToDevice));
            };
            set_small(bp.film1_w);
            set_small(bp.film1_b);
            set_small(bp.film2_w);
            set_small(bp.film2_b);
        }
    }

    forward_pass(ctx, B, false);
    backward_pass(ctx, B, 2.0f);

    std::vector<float> h_pred(B);
    auto eval_loss = [&]() -> double {
        forward_pass(ctx, B, false);
        HIP_CHECK(hipMemcpy(h_pred.data(), ctx->d_pred, B * sizeof(float), hipMemcpyDeviceToHost));
        double sum = 0.0;
        for (int i = 0; i < B; ++i) {
            double d = (double)h_pred[i] - (double)target[i];
            double ad = std::fabs(d);
            if (ad <= 2.0) sum += 0.5 * d * d;
            else sum += 2.0 * (ad - 1.0);
        }
        return sum / (double)B;
    };

    struct CheckItem { const char* name; float* wbuf; float* gbuf; size_t idx; };
    std::vector<CheckItem> checks;
    std::vector<float> h_eg(ctx->n_emb_params);
    HIP_CHECK(hipMemcpy(h_eg.data(), ctx->d_emb_g, ctx->n_emb_params * sizeof(float), hipMemcpyDeviceToHost));
    std::vector<float> h_dg(ctx->n_dense_params);
    HIP_CHECK(hipMemcpy(h_dg.data(), ctx->d_dense_g, ctx->n_dense_params * sizeof(float), hipMemcpyDeviceToHost));

    auto add_max = [&](const char* name, float* wbuf, float* gbuf, const std::vector<float>& hg, ParamSlice s) {
        size_t best = s.offset;
        float best_v = -1.0f;
        for (size_t i = s.offset; i < s.offset + s.len; ++i) {
            float v = std::fabs(hg[i]);
            if (v > best_v) { best_v = v; best = i; }
        }
        checks.push_back({name, wbuf, gbuf, best});
    };
    add_max("table_w", ctx->d_emb_w, ctx->d_emb_g, h_eg, ctx->table_w);
    add_max("empty_emb", ctx->d_emb_w, ctx->d_emb_g, h_eg, ctx->empty_emb);

    auto add_dense = [&](const char* name, ParamSlice s) {
        if (s.len > 0) add_max(name, ctx->d_dense_w, ctx->d_dense_g, h_dg, s);
    };
    add_dense("stem_w", ctx->stem_w);
    add_dense("stem_ln_w", ctx->stem_ln_w);
    add_dense("g1_w", ctx->g1_w);
    add_dense("g2_w", ctx->g2_w);
    if (ctx->N_blocks > 0) {
        const auto& p = ctx->blk_p[0];
        add_dense("b0.ln1_w", p.ln1_w);
        add_dense("b0.film1_w", p.film1_w);
        add_dense("b0.w_row", p.w_row);
        add_dense("b0.w_col", p.w_col);
        add_dense("b0.w_diag", p.w_diag);
        add_dense("b0.w_anti", p.w_anti);
        add_dense("b0.w_3x3", p.w_3x3);
        add_dense("b0.sp_merge_w", p.sp_merge_w);
        add_dense("b0.sp_merge_b", p.sp_merge_b);
        add_dense("b0.ls1", p.ls1);
        add_dense("b0.film2_w", p.film2_w);
        add_dense("b0.mlp_in_w", p.mlp_in_w);
        add_dense("b0.mlp_in_b", p.mlp_in_b);
        add_dense("b0.mlp_out_w", p.mlp_out_w);
        add_dense("b0.mlp_out_b", p.mlp_out_b);
        add_dense("b0.se1_w", p.se1_w);
        add_dense("b0.se2_w", p.se2_w);
        add_dense("b0.se2_b", p.se2_b);
        add_dense("b0.ls2", p.ls2);
    }
    add_dense("head_ln_w", ctx->head_ln_w);
    add_dense("head_c_w", ctx->head_c_w);
    add_dense("head_in_ln_w", ctx->head_in_ln_w);
    add_dense("head_m1_w", ctx->head_m1_w);
    add_dense("head_m2_w", ctx->head_m2_w);

    int failed = 0;
    const float eps = 5e-3f;
    for (const auto& it : checks) {
        float orig = 0.0f, ag = 0.0f;
        HIP_CHECK(hipMemcpy(&orig, it.wbuf + it.idx, sizeof(float), hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(&ag, it.gbuf + it.idx, sizeof(float), hipMemcpyDeviceToHost));
        float wp = orig + eps, wm = orig - eps;
        HIP_CHECK(hipMemcpy(it.wbuf + it.idx, &wp, sizeof(float), hipMemcpyHostToDevice));
        double lp = eval_loss();
        HIP_CHECK(hipMemcpy(it.wbuf + it.idx, &wm, sizeof(float), hipMemcpyHostToDevice));
        double lm = eval_loss();
        HIP_CHECK(hipMemcpy(it.wbuf + it.idx, &orig, sizeof(float), hipMemcpyHostToDevice));
        double ng = (lp - lm) / (2.0 * eps);
        double rel = std::fabs((double)ag - ng) / (std::max(std::fabs((double)ag), std::fabs(ng)) + 1e-5);
        bool ok = (rel < 2e-2) || (std::fabs((double)ag - ng) < 2e-4);
        if (!ok) failed++;
        printf("  grad-check %-14s | analytic=%+11.6f  numeric=%+11.6f  rel=%.2e  %s\n",
               it.name, ag, ng, rel, ok ? "OK" : "FAIL");
    }

    // Also verify WMMA BF16 forward & backward parity vs exact FP32!
    {
        std::vector<float> pred_fp32(B), pred_bf16(B);
        ctx->use_bf16 = false;
        forward_pass(ctx, B, false);
        backward_pass(ctx, B, 2.0f);
        HIP_CHECK(hipMemcpy(pred_fp32.data(), ctx->d_pred, B * sizeof(float), hipMemcpyDeviceToHost));
        std::vector<float> dg_fp32(ctx->n_dense_params), dg_bf16(ctx->n_dense_params);
        HIP_CHECK(hipMemcpy(dg_fp32.data(), ctx->d_dense_g, ctx->n_dense_params * sizeof(float), hipMemcpyDeviceToHost));

        ctx->use_bf16 = true;
        forward_pass(ctx, B, false);
        backward_pass(ctx, B, 2.0f);
        HIP_CHECK(hipMemcpy(pred_bf16.data(), ctx->d_pred, B * sizeof(float), hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(dg_bf16.data(), ctx->d_dense_g, ctx->n_dense_params * sizeof(float), hipMemcpyDeviceToHost));

        double max_pdiff = 0.0, max_p = 1e-6;
        for (int i = 0; i < B; ++i) {
            max_pdiff = std::max(max_pdiff, std::fabs((double)pred_fp32[i] - (double)pred_bf16[i]));
            max_p = std::max(max_p, std::fabs((double)pred_fp32[i]));
        }
        double dot = 0.0, n1 = 0.0, n2 = 0.0;
        for (size_t i = 0; i < ctx->n_dense_params; ++i) {
            double a = dg_fp32[i], b = dg_bf16[i];
            dot += a * b; n1 += a * a; n2 += b * b;
        }
        double cos_sim = dot / (std::sqrt(n1 * n2) + 1e-12);
        bool ok_wmma = (max_pdiff / max_p < 5e-2) && (cos_sim > 0.999);
        if (!ok_wmma) failed++;
        printf("  wmma-bf16 parity          | pred_rel=%.2e  grad_cos=%.6f  %s\n",
               max_pdiff / max_p, cos_sim, ok_wmma ? "OK" : "FAIL");
    }

    // Direct standalone WMMA GEMM tests: NN, NT, TN, TT, non-multiple-of-128 tails, and Split-K (K=2080, beta=1)!
    {
        struct GemmCase { const char* name; int M, N, K; bool tA, tB; float beta; };
        GemmCase cases[] = {
            {"wmma-NN tail",       130, 70,  96,  false, false, 0.0f},
            {"wmma-NT tail",       130, 70,  96,  false, true,  0.0f},
            {"wmma-TN tail",       130, 70,  96,  true,  false, 0.0f},
            {"wmma-TT tail",       130, 70,  96,  true,  true,  0.0f},
            {"wmma-SplitK beta=1", 192, 96, 2080, true,  false, 1.0f},
        };
        Rng grng(1234567ULL);
        for (const auto& tc : cases) {
            std::vector<float> hA((size_t)tc.M * tc.K), hB((size_t)tc.K * tc.N), hC0((size_t)tc.M * tc.N);
            for (auto& v : hA) v = grng.normal(0.5f);
            for (auto& v : hB) v = grng.normal(0.5f);
            for (auto& v : hC0) v = grng.normal(0.5f);
            float *dA = nullptr, *dB = nullptr, *dC_ref = nullptr, *dC_wmma = nullptr;
            HIP_CHECK(hipMalloc(&dA, hA.size() * 4));
            HIP_CHECK(hipMalloc(&dB, hB.size() * 4));
            HIP_CHECK(hipMalloc(&dC_ref, hC0.size() * 4));
            HIP_CHECK(hipMalloc(&dC_wmma, hC0.size() * 4));
            HIP_CHECK(hipMemcpy(dA, hA.data(), hA.size() * 4, hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(dB, hB.data(), hB.size() * 4, hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(dC_ref, hC0.data(), hC0.size() * 4, hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(dC_wmma, hC0.data(), hC0.size() * 4, hipMemcpyHostToDevice));

            gemm_rm(ctx->blas, tc.tA, tc.tB, tc.M, tc.N, tc.K, dA, dB, dC_ref, tc.beta, false);
            gemm_rm(ctx->blas, tc.tA, tc.tB, tc.M, tc.N, tc.K, dA, dB, dC_wmma, tc.beta, true);

            std::vector<float> r_ref(hC0.size()), r_wmma(hC0.size());
            HIP_CHECK(hipMemcpy(r_ref.data(), dC_ref, hC0.size() * 4, hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(r_wmma.data(), dC_wmma, hC0.size() * 4, hipMemcpyDeviceToHost));
            double dot = 0.0, n1 = 0.0, n2 = 0.0, max_diff = 0.0, max_v = 1e-6;
            for (size_t i = 0; i < r_ref.size(); ++i) {
                double a = r_ref[i], b = r_wmma[i];
                dot += a * b; n1 += a * a; n2 += b * b;
                max_diff = std::max(max_diff, std::fabs(a - b));
                max_v = std::max(max_v, std::fabs(a));
            }
            double cos_sim = dot / (std::sqrt(n1 * n2) + 1e-12);
            bool ok = (cos_sim > 0.9999) && (max_diff / max_v < 2e-2);
            if (!ok) failed++;
            printf("  %-25s | max_rel=%.2e  cos=%.6f  %s\n", tc.name, max_diff / max_v, cos_sim, ok ? "OK" : "FAIL");
            (void)hipFree(dA); (void)hipFree(dB); (void)hipFree(dC_ref); (void)hipFree(dC_wmma);
        }
    }

    ctx->use_bf16 = saved_bf16;
    return failed;
}

void lt_bench_infer(LineTableCtx* ctx, const uint64_t* player, const uint64_t* opponent, int B, int iters, double* out_us_per_batch) {
    HIP_CHECK(hipMemcpy(ctx->d_player, player, B * sizeof(uint64_t), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(ctx->d_opponent, opponent, B * sizeof(uint64_t), hipMemcpyHostToDevice));
    for (int i = 0; i < 10; ++i) forward_pass(ctx, B, false);
    HIP_CHECK(hipDeviceSynchronize());

    hipEvent_t ev0, ev1;
    HIP_CHECK(hipEventCreate(&ev0));
    HIP_CHECK(hipEventCreate(&ev1));
    HIP_CHECK(hipEventRecord(ev0));
    for (int i = 0; i < iters; ++i) forward_pass(ctx, B, false);
    HIP_CHECK(hipEventRecord(ev1));
    HIP_CHECK(hipEventSynchronize(ev1));
    float ms = 0.0f;
    HIP_CHECK(hipEventElapsedTime(&ms, ev0, ev1));
    HIP_CHECK(hipEventDestroy(ev0));
    HIP_CHECK(hipEventDestroy(ev1));
    *out_us_per_batch = ((double)ms * 1000.0) / (double)iters;
}


void lt_profile_breakdown(LineTableCtx* ctx, const uint64_t* player, const uint64_t* opponent, const float* target, int B) {
    if (!ctx || B <= 0 || B > ctx->max_B || ctx->N_blocks <= 0) {
        fprintf(stderr, "lt_profile_breakdown: requires 1 <= B <= max_B and N_blocks > 0\n");
        return;
    }
    HIP_CHECK(hipMemcpy(ctx->d_player, player, (size_t)B * sizeof(uint64_t), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(ctx->d_opponent, opponent, (size_t)B * sizeof(uint64_t), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(ctx->d_target, target, (size_t)B * sizeof(float), hipMemcpyHostToDevice));
    // Warmup
    forward_pass(ctx, B, false);
    backward_pass(ctx, B, 2.0f);
    HIP_CHECK(hipDeviceSynchronize());

    hipEvent_t e0, e1;
    HIP_CHECK(hipEventCreate(&e0));
    HIP_CHECK(hipEventCreate(&e1));
    auto timed = [&](const char* label, auto fn) {
        HIP_CHECK(hipEventRecord(e0));
        fn();
        HIP_CHECK(hipEventRecord(e1));
        HIP_CHECK(hipEventSynchronize(e1));
        float ms = 0.0f;
        HIP_CHECK(hipEventElapsedTime(&ms, e0, e1));
        printf("  %-28s: %7.3f ms\n", label, ms);
    };

    int C = ctx->C, C_emb = ctx->C_emb, M = B * 64;
    bool bf16 = ctx->use_bf16;
    printf("=== Breakdown (B=%d, C=%d, blocks=%d, bf16=%d) ===\n", B, C, ctx->N_blocks, (int)bf16);
    timed("1. extract_features", [&](){
        k_extract_features<<<B, 64>>>(ctx->d_player, ctx->d_opponent, nullptr, B, ctx->n_pats, ctx->d_pat_slot_base, ctx->d_g_scalars, ctx->d_empties);
    });
    timed("2. table_fwd", [&](){
        k_table_fwd<<<(M*C_emb+255)/256, 256>>>(ctx->d_pat_slot_base, ctx->d_emb_w + ctx->table_w.offset, ctx->d_x0, B, C_emb);
    });
    timed("3. stem (im2col+gemm+ln)", [&](){
        k_im2col_3x3_fwd<<<(M*9*C_emb+255)/256, 256>>>(ctx->d_x0, ctx->d_stem_cols, B, C_emb);
        gemm_rm(ctx->blas, false, false, M, C, 9*C_emb, ctx->d_stem_cols, ptr_w(ctx, ctx->stem_w), ctx->d_stem_gemm, 0.0f, bf16);
        launch_ln_film_fwd(ctx->d_stem_gemm, ptr_w(ctx, ctx->stem_ln_w), ptr_w(ctx, ctx->stem_ln_b), nullptr, ctx->blk_a[0].x_in, ctx->d_stem_xhat, ctx->d_stem_invstd, M, C, 64, true);
    });
    const auto& bp = ctx->blk_p[0];
    const auto& ba = ctx->blk_a[0];
    timed("4a. blk0 ln_film_fwd", [&](){
        launch_ln_film_fwd(ba.x_in, ptr_w(ctx, bp.ln1_w), ptr_w(ctx, bp.ln1_b), ba.film1, ba.h1, ba.xhat1, ba.invstd1, M, C, 64, false);
    });
    bool act_bf16 = bf16 && (C >= 32);
    timed("4b. blk0 spatial5_fwd", [&](){
        launch_spatial5_fwd(ba.h1, ptr_w(ctx, bp.w_row), ptr_w(ctx, bp.w_col), ptr_w(ctx, bp.w_diag), ptr_w(ctx, bp.w_anti), ptr_w(ctx, bp.w_3x3), ba.sp_cat, B, C, act_bf16);
    });
    timed("4c. blk0 gemm 5C->C", [&](){
        gemm_actA_nn(ctx->blas, M, C, 5*C, ba.sp_cat, ptr_w(ctx, bp.sp_merge_w), ba.sp_out, act_bf16);
    });
    timed("4d. blk0 gemm C->4C + SwiGLU", [&](){
        gemm_actC_nn(ctx->blas, M, 4*C, C, ba.h2, ptr_w(ctx, bp.mlp_in_w), ba.uv, act_bf16);
        launch_swiglu_fwd(ba.uv, ptr_w(ctx, bp.mlp_in_b), ba.act, M, 2*C, act_bf16);
        gemm_actA_nn(ctx->blas, M, C, 2*C, ba.act, ptr_w(ctx, bp.mlp_out_w), ba.mlp, act_bf16);
    });
    timed("5. FULL forward_pass", [&](){ forward_pass(ctx, B, false); });
    timed("6. FULL backward_pass", [&](){ backward_pass(ctx, B, 2.0f); });
    timed("7a. blk0 ln_film_bwd", [&](){
        launch_ln_film_bwd(ctx->d_dh, ba.xhat1, ba.invstd1, ptr_w(ctx, bp.ln1_w), ptr_w(ctx, bp.ln1_b), ba.film1, nullptr, ctx->d_dx_cur, ptr_g(ctx, bp.ln1_w), ptr_g(ctx, bp.ln1_b), ctx->d_dfilm, M, C, 64, false);
    });
    timed("7b. blk0 spatial5_bwd_dx", [&](){
        launch_spatial5_bwd_dx(ctx->d_dsp_cat, ptr_w(ctx, bp.w_row), ptr_w(ctx, bp.w_col), ptr_w(ctx, bp.w_diag), ptr_w(ctx, bp.w_anti), ptr_w(ctx, bp.w_3x3), ctx->d_dh, B, C, act_bf16);
    });
    timed("7c. blk0 spatial5_bwd_dw", [&](){
        launch_spatial5_bwd_dw(ba.h1, ctx->d_dsp_cat, ptr_g(ctx, bp.w_row), ptr_g(ctx, bp.w_col), ptr_g(ctx, bp.w_diag), ptr_g(ctx, bp.w_anti), ptr_g(ctx, bp.w_3x3), B, C, act_bf16);
    });
    timed("7d. table_bwd", [&](){
        k_table_bwd<<<(M*C_emb+255)/256, 256>>>(ctx->d_pat_slot_base, ctx->d_dx0, ctx->d_emb_g + ctx->table_w.offset, B, C_emb);
    });
    timed("7e. se_ls_bwd", [&](){
        launch_se_ls_bwd(ba.mlp, ptr_w(ctx, bp.mlp_out_b), ba.se_sig, ptr_w(ctx, bp.ls2), ctx->d_dx_cur, ctx->d_dmlp, ctx->d_dse_logits, ptr_g(ctx, bp.ls2), ptr_g(ctx, bp.mlp_out_b), B, C);
    });
    int H = 2 * C;
    timed("7f. memset emb_g (222MB)", [&](){
        HIP_CHECK(hipMemset(ctx->d_emb_g, 0, ctx->n_emb_params * sizeof(float)));
    });
    timed("7g. blk0 bwd dW mlp_out", [&](){
        gemm_actA_tn_dw(ctx->blas, H, C, M, ba.act, ctx->d_dmlp, ptr_g(ctx, bp.mlp_out_w), act_bf16);
    });
    timed("7h. blk0 bwd dX mlp_out", [&](){
        gemm_actC_nt(ctx->blas, M, H, C, ctx->d_dmlp, ptr_w(ctx, bp.mlp_out_w), ctx->d_dact, act_bf16);
    });
    timed("7i. blk0 bwd swiglu+bias", [&](){
        launch_swiglu_bwd(ba.uv, ptr_w(ctx, bp.mlp_in_b), ctx->d_dact, ctx->d_duv, ptr_g(ctx, bp.mlp_in_b), M, H, act_bf16);
    });
    timed("7j. blk0 bwd dW mlp_in", [&](){
        gemm_actB_tn_dw(ctx->blas, C, 2 * H, M, ba.h2, ctx->d_duv, ptr_g(ctx, bp.mlp_in_w), act_bf16);
    });
    timed("7k. blk0 bwd dX mlp_in", [&](){
        gemm_actA_nt(ctx->blas, M, C, 2 * H, ctx->d_duv, ptr_w(ctx, bp.mlp_in_w), ctx->d_dh, act_bf16);
    });
    timed("7l. blk0 bwd dW sp_merge", [&](){
        gemm_actA_tn_dw(ctx->blas, 5 * C, C, M, ba.sp_cat, ctx->d_dsp_out, ptr_g(ctx, bp.sp_merge_w), act_bf16);
    });
    timed("7m. blk0 bwd dX sp_merge", [&](){
        gemm_actC_nt(ctx->blas, M, 5 * C, C, ctx->d_dsp_out, ptr_w(ctx, bp.sp_merge_w), ctx->d_dsp_cat, act_bf16);
    });
    timed("7n. blk0 bwd SE+FiLM blas", [&](){
        gemm_rm(ctx->blas, true, false, ctx->se_dim, C, B, ctx->d_se_h1_act, ctx->d_dse_logits, ptr_g(ctx, bp.se2_w), 1.0f, bf16);
        gemm_rm(ctx->blas, false, true, B, ctx->se_dim, C, ctx->d_dse_logits, ptr_w(ctx, bp.se2_w), ctx->d_dse_h1, 0.0f, bf16);
        gemm_rm(ctx->blas, true, false, C, ctx->se_dim, B, ba.se_mean, ctx->d_se_h1_act, ptr_g(ctx, bp.se1_w), 1.0f, bf16);
        gemm_rm(ctx->blas, false, true, B, C, ctx->se_dim, ctx->d_se_h1_act, ptr_w(ctx, bp.se1_w), ctx->d_dse_mean, 0.0f, bf16);
        gemm_rm(ctx->blas, true, false, GLOBAL_DIM, 2 * C, B, ctx->d_g_emb, ctx->d_dfilm, ptr_g(ctx, bp.film2_w), 1.0f, bf16);
        gemm_rm(ctx->blas, false, true, B, GLOBAL_DIM, 2 * C, ctx->d_dfilm, ptr_w(ctx, bp.film2_w), ctx->d_dg_emb, 1.0f, bf16);
        gemm_rm(ctx->blas, true, false, GLOBAL_DIM, 2 * C, B, ctx->d_g_emb, ctx->d_dfilm, ptr_g(ctx, bp.film1_w), 1.0f, bf16);
        gemm_rm(ctx->blas, false, true, B, GLOBAL_DIM, 2 * C, ctx->d_dfilm, ptr_w(ctx, bp.film1_w), ctx->d_dg_emb, 1.0f, bf16);
    });
    timed("8. adamw emb + dense + gnorm", [&](){
        int nb_d = (int)std::min<size_t>((ctx->n_dense_params + 255) / 256, 4096);
        k_grad_sq_sum<<<nb_d, 256>>>(ctx->d_dense_g, ctx->d_gnorm_sq, ctx->d_nonfinite, ctx->n_dense_params, true);
        int nb_e = (int)std::min<size_t>((ctx->n_emb_params + 255) / 256, 4096);
        k_grad_sq_sum<<<nb_e, 256>>>(ctx->d_emb_g, ctx->d_gnorm_sq, ctx->d_nonfinite, ctx->n_emb_params, false);
        k_adamw<<<(ctx->n_emb_params + 255) / 256, 256>>>(
            ctx->d_emb_w, ctx->d_emb_g, ctx->d_emb_m, ctx->d_emb_v, nullptr,
            ctx->n_emb_params, 1e-3f, 0.9f, 0.98f, 1e-8f, 0.0f, 1.0f, 1.0f, 1.0f);
        k_adamw<<<(ctx->n_dense_params + 255) / 256, 256>>>(
            ctx->d_dense_w, ctx->d_dense_g, ctx->d_dense_m, ctx->d_dense_v, ctx->d_dense_wd_mask,
            ctx->n_dense_params, 1e-3f, 0.9f, 0.98f, 1e-8f, 1e-4f, 1.0f, 1.0f, 1.0f);
    });
    HIP_CHECK(hipEventDestroy(e0));
    HIP_CHECK(hipEventDestroy(e1));
}

int lt_save_weights(LineTableCtx* ctx, const char* path) {
    if (!ctx || !path) return -1;
    std::string tmp_path = std::string(path) + ".tmp";
    FILE* f = fopen(tmp_path.c_str(), "wb");
    if (!f) return -1;
    struct Header {
        char magic[8];
        uint32_t c_emb, c, n_blocks, use_corners, total_slots, reserved;
        uint64_t n_emb_params, n_dense_params;
    };
    Header hdr = {
        {'L','T','N','2',0,0,0,0},
        (uint32_t)ctx->C_emb,
        (uint32_t)ctx->C,
        (uint32_t)ctx->N_blocks,
        (uint32_t)(ctx->use_corners ? 1 : 0),
        (uint32_t)ctx->total_slots,
        0u,
        (uint64_t)ctx->n_emb_params,
        (uint64_t)ctx->n_dense_params
    };
    std::vector<float> h_emb(ctx->n_emb_params), h_dense(ctx->n_dense_params);
    HIP_CHECK(hipMemcpy(h_emb.data(), ctx->d_emb_w, ctx->n_emb_params * sizeof(float), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(h_dense.data(), ctx->d_dense_w, ctx->n_dense_params * sizeof(float), hipMemcpyDeviceToHost));
    bool ok = (fwrite(&hdr, sizeof(hdr), 1, f) == 1)
           && (fwrite(h_emb.data(), sizeof(float), ctx->n_emb_params, f) == ctx->n_emb_params)
           && (fwrite(h_dense.data(), sizeof(float), ctx->n_dense_params, f) == ctx->n_dense_params);
    if (fflush(f) != 0) ok = false;
    if (fclose(f) != 0) ok = false;
    if (!ok) {
        std::remove(tmp_path.c_str());
        return -1;
    }
    if (std::rename(tmp_path.c_str(), path) != 0) {
        std::remove(tmp_path.c_str());
        return -1;
    }
    return 0;
}

int lt_load_weights(LineTableCtx* ctx, const char* path) {
    if (!ctx || !path) return -1;
    FILE* f = fopen(path, "rb");
    if (!f) return -1;
    struct Header {
        char magic[8];
        uint32_t c_emb, c, n_blocks, use_corners, total_slots, reserved;
        uint64_t n_emb_params, n_dense_params;
    };
    Header hdr = {};
    bool ok = (fread(&hdr, sizeof(hdr), 1, f) == 1);
    if (!ok || memcmp(hdr.magic, "LTN2\0\0\0\0", 8) != 0) {
        fprintf(stderr, "lt_load_weights: bad magic in %s\n", path);
        fclose(f);
        return -1;
    }
    if ((int)hdr.c_emb != ctx->C_emb || (int)hdr.c != ctx->C || (int)hdr.n_blocks != ctx->N_blocks
        || (int)hdr.use_corners != (ctx->use_corners ? 1 : 0) || (int)hdr.total_slots != ctx->total_slots
        || (size_t)hdr.n_emb_params != ctx->n_emb_params || (size_t)hdr.n_dense_params != ctx->n_dense_params) {
        fprintf(stderr, "lt_load_weights: shape mismatch in %s (file: C_emb=%u C=%u blk=%u corners=%u vs ctx: %d %d %d %d)\n",
                path, hdr.c_emb, hdr.c, hdr.n_blocks, hdr.use_corners,
                ctx->C_emb, ctx->C, ctx->N_blocks, (int)ctx->use_corners);
        fclose(f);
        return -1;
    }
    std::vector<float> h_emb(ctx->n_emb_params), h_dense(ctx->n_dense_params);
    ok = (fread(h_emb.data(), sizeof(float), ctx->n_emb_params, f) == ctx->n_emb_params)
      && (fread(h_dense.data(), sizeof(float), ctx->n_dense_params, f) == ctx->n_dense_params);
    fclose(f);
    if (!ok) {
        fprintf(stderr, "lt_load_weights: truncated weight data in %s\n", path);
        return -1;
    }
    HIP_CHECK(hipMemcpy(ctx->d_emb_w, h_emb.data(), ctx->n_emb_params * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(ctx->d_dense_w, h_dense.data(), ctx->n_dense_params * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipDeviceSynchronize());
    return 0;
}

void lt_destroy(LineTableCtx* ctx) {
    if (!ctx) return;
    clear_infer_graphs(ctx);
    if (ctx->infer_stream) (void)hipStreamDestroy(ctx->infer_stream);
    if (ctx->h_player) (void)hipHostFree(ctx->h_player);
    if (ctx->h_opponent) (void)hipHostFree(ctx->h_opponent);
    if (ctx->h_sym) (void)hipHostFree(ctx->h_sym);
    if (ctx->h_pred) (void)hipHostFree(ctx->h_pred);
    for (void* p : ctx->allocs) {
        if (p) (void)hipFree(p);
    }
    ctx->allocs.clear();
    rocblas_destroy_handle(ctx->blas);
    delete ctx;
}

} // extern "C"
