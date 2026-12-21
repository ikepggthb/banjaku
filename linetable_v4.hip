// Native HIP + RDNA4 WMMA BF16 trainer for LineTableNet v4
// (Phase 3: Exact D4-Equivariant Spatial5-v2 + QK-RMSNorm 64-Square Self-Attention
//  + [Mean, Max] Per-Branch Centered-LN SwiGLU Head + Parity/Stable-Edge Global,
//  RX 9070 XT / gfx1201).

#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <rocblas/rocblas.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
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

static constexpr int V4_N_PATS       = 38;
static constexpr int V4_MAX_PAT_LEN  = 9;
static constexpr int V4_N_GRPS       = 10;
static constexpr int V4_N_SQ_TYPES   = 10;
static constexpr int V4_G_SCALARS    = 20; // mob(3)+disc(3)+emp(1)+parity(1)+corners(3)+stable_edge(3)+frontier(3)+pot_mob(3)
static constexpr int V4_EMPTY_DIM    = 16;
static constexpr int V4_G_IN_DIM     = V4_G_SCALARS + V4_EMPTY_DIM; // 36
static constexpr int V4_G_DIM        = 128;
static constexpr int V4_HEAD_C1      = 64; // 2-layer per-square SwiGLU bottleneck before [Mean, Max]
static constexpr int V4_HEAD_C       = 32;
static constexpr int V4_HEAD_MLP_H   = 128;
static constexpr int V4_MAX_HEADS    = 16;
static constexpr int V4_MAX_DHEAD    = 64;
static constexpr int V4_MAX_BLOCKS   = 16;
static constexpr int V4_MAX_PAIRS    = 600;
static constexpr int V4_DIAG_TOTAL   = 204; // sum_{L=1..8} L*L (zero-padding D4 diagonal kernel)

static constexpr int V4_GRP_BASE[V4_N_GRPS] = {
    0, 26568, 53136, 79704, 106272,
    132840, 140778, 143046, 143721, 143901
};
static constexpr int V4_TOTAL_SLOTS = 235755;

static constexpr int V4_LUT_OFF_L8 = 0;
static constexpr int V4_LUT_OFF_L7 = 6561;
static constexpr int V4_LUT_OFF_L6 = 6561 + 2187;
static constexpr int V4_LUT_OFF_L5 = 6561 + 2187 + 729;
static constexpr int V4_LUT_OFF_L4 = 6561 + 2187 + 729 + 243;
static constexpr int V4_LUT_OFF_C9 = 6561 + 2187 + 729 + 243 + 81;
static constexpr int V4_LUT_TOTAL  = 6561 + 2187 + 729 + 243 + 81 + 19683;

// Constant geometry tables
__constant__ uint8_t  c_v4_pat_len[V4_N_PATS];
__constant__ uint8_t  c_v4_pat_grp[V4_N_PATS];
__constant__ uint8_t  c_v4_pat_sq[V4_N_PATS][V4_MAX_PAT_LEN];
__constant__ int32_t  c_v4_grp_base[V4_N_GRPS];
__constant__ uint8_t  c_v4_sq_cov_cnt[64];
__constant__ uint8_t  c_v4_sq_cov_pat[64][5];
__constant__ uint8_t  c_v4_sq_cov_pos[64][5];
__constant__ uint8_t  c_v4_d4_perm[8][64];
__constant__ uint8_t  c_v4_sq_type[64];
__constant__ uint8_t  c_v4_sq_type_cnt[10];
__constant__ uint16_t c_v4_pair_id[64][64];
__constant__ uint8_t  c_v4_3x3_tr_pos[9];
__constant__ uint8_t  c_v4_3x3_sym_pos[9];

// Zero-padding diagonal kernel lookup tables (L=1..8, 204 entries)
__constant__ int32_t  c_v4_diag_off[9];
__constant__ uint8_t  c_v4_diag_L[V4_DIAG_TOTAL];
__constant__ uint8_t  c_v4_diag_s[V4_DIAG_TOTAL];
__constant__ uint8_t  c_v4_diag_p[V4_DIAG_TOTAL];


static int init_v4_geometry(uint32_t* h_canon_lut) {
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

    uint8_t h_sq_type[64] = {};
    uint8_t h_sq_type_cnt[10] = {};
    const int type_lut[4][4] = {
        {0, 1, 2, 3},
        {1, 4, 5, 6},
        {2, 5, 7, 8},
        {3, 6, 8, 9}
    };
    for (int r = 0; r < 8; ++r) {
        for (int c = 0; c < 8; ++c) {
            int rr = (r < 4) ? r : (7 - r);
            int cc = (c < 4) ? c : (7 - c);
            int t = type_lut[rr][cc];
            h_sq_type[r * 8 + c] = (uint8_t)t;
            h_sq_type_cnt[t]++;
        }
    }

    uint16_t h_pair_id[64][64];
    std::map<int, uint16_t> orbit_map;
    int n_pairs = 0;
    for (int i = 0; i < 64; ++i) {
        for (int j = 0; j < 64; ++j) {
            int best = 64 * 64 + 1;
            for (int s = 0; s < 8; ++s) {
                int ii = h_d4[s][i];
                int jj = h_d4[s][j];
                int key = ii * 64 + jj;
                if (key < best) best = key;
            }
            auto it = orbit_map.find(best);
            if (it == orbit_map.end()) {
                orbit_map[best] = (uint16_t)n_pairs;
                h_pair_id[i][j] = (uint16_t)n_pairs;
                n_pairs++;
            } else {
                h_pair_id[i][j] = it->second;
            }
        }
    }
    if (n_pairs > V4_MAX_PAIRS) { fprintf(stderr, "n_pairs %d > %d\n", n_pairs, V4_MAX_PAIRS); abort(); }

    uint8_t h_len[V4_N_PATS] = {};
    uint8_t h_grp[V4_N_PATS] = {};
    uint8_t h_sq[V4_N_PATS][V4_MAX_PAT_LEN] = {};
    uint8_t h_cov_cnt[64] = {};
    uint8_t h_cov_pat[64][5] = {};
    uint8_t h_cov_pos[64][5] = {};

    int p = 0;
    for (int r = 0; r < 8; ++r, ++p) {
        h_len[p] = 8;
        h_grp[p] = (uint8_t)std::min(r, 7 - r);
        for (int c = 0; c < 8; ++c) h_sq[p][c] = (uint8_t)(r * 8 + c);
    }
    for (int c = 0; c < 8; ++c, ++p) {
        h_len[p] = 8;
        h_grp[p] = (uint8_t)std::min(c, 7 - c);
        for (int r = 0; r < 8; ++r) h_sq[p][r] = (uint8_t)(r * 8 + c);
    }
    for (int k = -4; k <= 4; ++k, ++p) {
        int len = 0;
        for (int r = 0; r < 8; ++r) {
            int c = r - k;
            if (c >= 0 && c < 8) h_sq[p][len++] = (uint8_t)(r * 8 + c);
        }
        h_len[p] = (uint8_t)len;
        h_grp[p] = (uint8_t)(4 + (8 - len));
    }
    for (int s = 3; s <= 11; ++s, ++p) {
        int len = 0;
        for (int r = 0; r < 8; ++r) {
            int c = s - r;
            if (c >= 0 && c < 8) h_sq[p][len++] = (uint8_t)(r * 8 + c);
        }
        h_len[p] = (uint8_t)len;
        h_grp[p] = (uint8_t)(4 + (8 - len));
    }
    for (int q = 0; q < 4; ++q, ++p) {
        int qr = (q >> 1) & 1;
        int qc = q & 1;
        h_len[p] = 9;
        h_grp[p] = 9;
        for (int lr = 0; lr < 3; ++lr) {
            for (int lc = 0; lc < 3; ++lc) {
                int r = qr ? (7 - lr) : lr;
                int c = qc ? (7 - lc) : lc;
                h_sq[p][lr * 3 + lc] = (uint8_t)(r * 8 + c);
            }
        }
    }
    for (int i = 0; i < V4_N_PATS; ++i) {
        for (int j = 0; j < h_len[i]; ++j) {
            int sq = h_sq[i][j];
            int cnt = h_cov_cnt[sq]++;
            h_cov_pat[sq][cnt] = (uint8_t)i;
            h_cov_pos[sq][cnt] = (uint8_t)j;
        }
    }

    auto build_rev_lut = [](int len, uint32_t* dst) -> int {
        int states = 1;
        for (int i = 0; i < len; ++i) states *= 3;
        std::vector<int> id_map(states, -1);
        int next_id = 0;
        for (int s = 0; s < states; ++s) {
            int tmp = s, rev = 0;
            for (int i = 0; i < len; ++i) {
                rev = rev * 3 + (tmp % 3);
                tmp /= 3;
            }
            int mn = (s <= rev) ? s : rev;
            if (id_map[mn] < 0) id_map[mn] = next_id++;
            uint32_t flags = 0;
            if (rev < s) flags |= 1u;
            if (rev == s) flags |= 2u;
            dst[s] = ((uint32_t)id_map[mn] << 2) | flags;
        }
        return next_id;
    };

    int n8 = build_rev_lut(8, h_canon_lut + V4_LUT_OFF_L8);
    int n7 = build_rev_lut(7, h_canon_lut + V4_LUT_OFF_L7);
    int n6 = build_rev_lut(6, h_canon_lut + V4_LUT_OFF_L6);
    int n5 = build_rev_lut(5, h_canon_lut + V4_LUT_OFF_L5);
    int n4 = build_rev_lut(4, h_canon_lut + V4_LUT_OFF_L4);

    int n9 = 0;
    {
        const int states = 19683;
        std::vector<int> id_map(states, -1);
        int pw[9];
        pw[0] = 1;
        for (int i = 1; i < 9; ++i) pw[i] = pw[i - 1] * 3;
        for (int s = 0; s < states; ++s) {
            int d[9], tmp = s;
            for (int i = 0; i < 9; ++i) { d[i] = tmp % 3; tmp /= 3; }
            int tr = 0;
            for (int lr = 0; lr < 3; ++lr)
                for (int lc = 0; lc < 3; ++lc)
                    tr += d[lc * 3 + lr] * pw[lr * 3 + lc];
            int mn = (s <= tr) ? s : tr;
            if (id_map[mn] < 0) id_map[mn] = n9++;
            uint32_t flags = 0;
            if (tr < s) flags |= 1u;
            if (tr == s) flags |= 2u;
            h_canon_lut[V4_LUT_OFF_C9 + s] = ((uint32_t)id_map[mn] << 2) | flags;
        }
    }
    if (n8 != 3321 || n7 != 1134 || n6 != 378 || n5 != 135 || n4 != 45 || n9 != 10206) {
        fprintf(stderr, "v4 LUT size mismatch\n");
        abort();
    }

    uint8_t h_tr_pos[9], h_sym_pos[9];
    for (int lr = 0; lr < 3; ++lr) {
        for (int lc = 0; lc < 3; ++lc) {
            h_tr_pos[lr * 3 + lc] = (uint8_t)(lc * 3 + lr);
            int a = (lr <= lc) ? lr : lc;
            int b = (lr <= lc) ? lc : lr;
            h_sym_pos[lr * 3 + lc] = (uint8_t)(a * 3 + b);
        }
    }

    HIP_CHECK(hipMemcpyToSymbol(c_v4_pat_len, h_len, sizeof(h_len)));
    HIP_CHECK(hipMemcpyToSymbol(c_v4_pat_grp, h_grp, sizeof(h_grp)));
    HIP_CHECK(hipMemcpyToSymbol(c_v4_pat_sq, h_sq, sizeof(h_sq)));
    HIP_CHECK(hipMemcpyToSymbol(c_v4_grp_base, V4_GRP_BASE, sizeof(V4_GRP_BASE)));
    HIP_CHECK(hipMemcpyToSymbol(c_v4_sq_cov_cnt, h_cov_cnt, sizeof(h_cov_cnt)));
    HIP_CHECK(hipMemcpyToSymbol(c_v4_sq_cov_pat, h_cov_pat, sizeof(h_cov_pat)));
    HIP_CHECK(hipMemcpyToSymbol(c_v4_sq_cov_pos, h_cov_pos, sizeof(h_cov_pos)));
    HIP_CHECK(hipMemcpyToSymbol(c_v4_d4_perm, h_d4, sizeof(h_d4)));
    HIP_CHECK(hipMemcpyToSymbol(c_v4_sq_type, h_sq_type, sizeof(h_sq_type)));
    HIP_CHECK(hipMemcpyToSymbol(c_v4_sq_type_cnt, h_sq_type_cnt, sizeof(h_sq_type_cnt)));
    HIP_CHECK(hipMemcpyToSymbol(c_v4_pair_id, h_pair_id, sizeof(h_pair_id)));
    HIP_CHECK(hipMemcpyToSymbol(c_v4_3x3_tr_pos, h_tr_pos, sizeof(h_tr_pos)));
    HIP_CHECK(hipMemcpyToSymbol(c_v4_3x3_sym_pos, h_sym_pos, sizeof(h_sym_pos)));

    const int32_t h_diag_off[9] = {0, 0, 1, 5, 14, 30, 55, 91, 140};
    uint8_t h_diag_L[V4_DIAG_TOTAL], h_diag_s[V4_DIAG_TOTAL], h_diag_p[V4_DIAG_TOTAL];
    int dcur = 0;
    for (int L = 1; L <= 8; ++L) {
        if (dcur != h_diag_off[L]) { fprintf(stderr, "v4 diag_off mismatch\n"); abort(); }
        for (int s = 0; s < L; ++s) {
            for (int p = 0; p < L; ++p) {
                h_diag_L[dcur] = (uint8_t)L;
                h_diag_s[dcur] = (uint8_t)s;
                h_diag_p[dcur] = (uint8_t)p;
                ++dcur;
            }
        }
    }
    HIP_CHECK(hipMemcpyToSymbol(c_v4_diag_off, h_diag_off, sizeof(h_diag_off)));
    HIP_CHECK(hipMemcpyToSymbol(c_v4_diag_L, h_diag_L, sizeof(h_diag_L)));
    HIP_CHECK(hipMemcpyToSymbol(c_v4_diag_s, h_diag_s, sizeof(h_diag_s)));
    HIP_CHECK(hipMemcpyToSymbol(c_v4_diag_p, h_diag_p, sizeof(h_diag_p)));
    return n_pairs;
}

// ---------------------------------------------------------------------------
// Device helpers & Warp reductions
// ---------------------------------------------------------------------------

__device__ __forceinline__ int dev_mob_v4(uint64_t p, uint64_t o) {
    const uint64_t empty = ~(p | o);
    const uint64_t o_lr = o & 0x7E7E7E7E7E7E7E7EULL;
    uint64_t moves = 0, t;
    t = o_lr & (p << 1);  for (int i = 0; i < 5; ++i) t |= o_lr & (t << 1);  moves |= empty & (t << 1) & 0xFEFEFEFEFEFEFEFEULL;
    t = o_lr & (p >> 1);  for (int i = 0; i < 5; ++i) t |= o_lr & (t >> 1);  moves |= empty & (t >> 1) & 0x7F7F7F7F7F7F7F7FULL;
    t = o    & (p << 8);  for (int i = 0; i < 5; ++i) t |= o    & (t << 8);  moves |= empty & (t << 8);
    t = o    & (p >> 8);  for (int i = 0; i < 5; ++i) t |= o    & (t >> 8);  moves |= empty & (t >> 8);
    t = o_lr & (p << 9);  for (int i = 0; i < 5; ++i) t |= o_lr & (t << 9);  moves |= empty & (t << 9) & 0xFEFEFEFEFEFEFEFEULL;
    t = o_lr & (p >> 9);  for (int i = 0; i < 5; ++i) t |= o_lr & (t >> 9);  moves |= empty & (t >> 9) & 0x7F7F7F7F7F7F7F7FULL;
    t = o_lr & (p << 7);  for (int i = 0; i < 5; ++i) t |= o_lr & (t << 7);  moves |= empty & (t << 7) & 0x7F7F7F7F7F7F7F7FULL;
    t = o_lr & (p >> 7);  for (int i = 0; i < 5; ++i) t |= o_lr & (t >> 7);  moves |= empty & (t >> 7) & 0xFEFEFEFEFEFEFEFEULL;
    return __popcll(moves);
}

__device__ __forceinline__ float silu_v4(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float dsilu_v4(float x) {
    float s = 1.0f / (1.0f + expf(-x));
    return s * (1.0f + x * (1.0f - s));
}

static __device__ __forceinline__ short f32_to_bf16_rn_v4(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (short)0x7fc0u;
    u += 0x7fffu + ((u >> 16) & 1u);
    return (short)(uint16_t)(u >> 16);
}

__device__ __forceinline__ float warp_sum32(float v) {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

// ---------------------------------------------------------------------------
// Native RDNA 4 (gfx1201) WMMA BF16 GEMM Kernels (ported from linetable.hip)
// ---------------------------------------------------------------------------

typedef short v4_bf16x8 __attribute__((ext_vector_type(8)));
typedef float v4_f32x8  __attribute__((ext_vector_type(8)));

template <bool TRANS_A, bool TRANS_B, bool ATOMIC_ADD>
__global__ __launch_bounds__(256) void k_v4_wmma_128x64x32(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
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
    int wm = wave >> 1;    // 0..3
    int wn = wave & 1;     // 0..1
    int l16 = lane & 15;
    int half = lane >> 4;

    int block_m = blockIdx.y * BM;
    int block_n = blockIdx.x * BN;
    int k_start = blockIdx.z * k_per_split;
    int k_end = min(k_start + k_per_split, K);
    if (k_start >= k_end) return;

    v4_f32x8 acc[2][2];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 2; ++j)
            acc[i][j] = {0, 0, 0, 0, 0, 0, 0, 0};

    bool full_m = (block_m + BM <= M);
    bool full_n = (block_n + BN <= N);
    bool vec_a = full_m && (((((uintptr_t)A) & 15u) == 0u) && (TRANS_A ? ((M & 3) == 0) : ((K & 3) == 0)));
    bool vec_b = full_n && (((((uintptr_t)B) & 15u) == 0u) && (TRANS_B ? ((K & 3) == 0) : ((N & 3) == 0)));

    for (int kb = k_start; kb < k_end; kb += BK) {
        bool full_k = (kb + BK <= k_end);
        // Load A [128, 32]
        if constexpr (!TRANS_A) {
            if (vec_a && full_k) {
                #pragma unroll
                for (int it = 0; it < 4; ++it) {
                    int vidx = tid + it * 256;
                    int rm = vidx >> 3;
                    int rk = (vidx & 7) << 2;
                    float4 v = *reinterpret_cast<const float4*>(&A[(size_t)(block_m + rm) * K + (kb + rk)]);
                    short* dst = &sA[rm * (BK + PAD) + rk];
                    dst[0] = f32_to_bf16_rn_v4(v.x);
                    dst[1] = f32_to_bf16_rn_v4(v.y);
                    dst[2] = f32_to_bf16_rn_v4(v.z);
                    dst[3] = f32_to_bf16_rn_v4(v.w);
                }
            } else {
                #pragma unroll
                for (int it = 0; it < 16; ++it) {
                    int idx = tid + it * 256;
                    int rm = idx >> 5, rk = idx & 31;
                    int gm = block_m + rm, gk = kb + rk;
                    float v = (gm < M && gk < k_end) ? A[(size_t)gm * K + gk] : 0.0f;
                    sA[rm * (BK + PAD) + rk] = f32_to_bf16_rn_v4(v);
                }
            }
        } else {
            if (vec_a && full_k) {
                #pragma unroll
                for (int it = 0; it < 4; ++it) {
                    int vidx = tid + it * 256;
                    int rk = vidx >> 5;
                    int rm = (vidx & 31) << 2;
                    float4 v = *reinterpret_cast<const float4*>(&A[(size_t)(kb + rk) * M + (block_m + rm)]);
                    sA[(rm + 0) * (BK + PAD) + rk] = f32_to_bf16_rn_v4(v.x);
                    sA[(rm + 1) * (BK + PAD) + rk] = f32_to_bf16_rn_v4(v.y);
                    sA[(rm + 2) * (BK + PAD) + rk] = f32_to_bf16_rn_v4(v.z);
                    sA[(rm + 3) * (BK + PAD) + rk] = f32_to_bf16_rn_v4(v.w);
                }
            } else {
                #pragma unroll
                for (int it = 0; it < 16; ++it) {
                    int idx = tid + it * 256;
                    int rk = idx >> 7, rm = idx & 127;
                    int gm = block_m + rm, gk = kb + rk;
                    float v = (gm < M && gk < k_end) ? A[(size_t)gk * M + gm] : 0.0f;
                    sA[rm * (BK + PAD) + rk] = f32_to_bf16_rn_v4(v);
                }
            }
        }

        // Load B [64, 32]
        if constexpr (!TRANS_B) {
            if (vec_b && full_k) {
                #pragma unroll
                for (int it = 0; it < 2; ++it) {
                    int vidx = tid + it * 256;
                    int rk = vidx >> 4;
                    int rn = (vidx & 15) << 2;
                    float4 v = *reinterpret_cast<const float4*>(&B[(size_t)(kb + rk) * N + (block_n + rn)]);
                    sB[(rn + 0) * (BK + PAD) + rk] = f32_to_bf16_rn_v4(v.x);
                    sB[(rn + 1) * (BK + PAD) + rk] = f32_to_bf16_rn_v4(v.y);
                    sB[(rn + 2) * (BK + PAD) + rk] = f32_to_bf16_rn_v4(v.z);
                    sB[(rn + 3) * (BK + PAD) + rk] = f32_to_bf16_rn_v4(v.w);
                }
            } else {
                #pragma unroll
                for (int it = 0; it < 8; ++it) {
                    int idx = tid + it * 256;
                    int rk = idx >> 6, rn = idx & 63;
                    int gn = block_n + rn, gk = kb + rk;
                    float v = (gn < N && gk < k_end) ? B[(size_t)gk * N + gn] : 0.0f;
                    sB[rn * (BK + PAD) + rk] = f32_to_bf16_rn_v4(v);
                }
            }
        } else {
            if (vec_b && full_k) {
                #pragma unroll
                for (int it = 0; it < 2; ++it) {
                    int vidx = tid + it * 256;
                    int rn = vidx >> 3;
                    int rk = (vidx & 7) << 2;
                    float4 v = *reinterpret_cast<const float4*>(&B[(size_t)(block_n + rn) * K + (kb + rk)]);
                    short* dst = &sB[rn * (BK + PAD) + rk];
                    dst[0] = f32_to_bf16_rn_v4(v.x);
                    dst[1] = f32_to_bf16_rn_v4(v.y);
                    dst[2] = f32_to_bf16_rn_v4(v.z);
                    dst[3] = f32_to_bf16_rn_v4(v.w);
                }
            } else {
                #pragma unroll
                for (int it = 0; it < 8; ++it) {
                    int idx = tid + it * 256;
                    int rn = idx >> 5, rk = idx & 31;
                    int gn = block_n + rn, gk = kb + rk;
                    float v = (gn < N && gk < k_end) ? B[(size_t)gn * K + gk] : 0.0f;
                    sB[rn * (BK + PAD) + rk] = f32_to_bf16_rn_v4(v);
                }
            }
        }
        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            v4_bf16x8 a_frag[2];
            v4_bf16x8 b_frag[2];
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                int row = wm * 32 + i * 16 + l16;
                a_frag[i] = *reinterpret_cast<const v4_bf16x8*>(&sA[row * (BK + PAD) + kk + half * 8]);
            }
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                int col = wn * 32 + j * 16 + l16;
                b_frag[j] = *reinterpret_cast<const v4_bf16x8*>(&sB[col * (BK + PAD) + kk + half * 8]);
            }
            #pragma unroll
            for (int i = 0; i < 2; ++i)
                #pragma unroll
                for (int j = 0; j < 2; ++j)
                    acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a_frag[i], b_frag[j], acc[i][j]);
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

template <bool ATOMIC_ADD>
__global__ __launch_bounds__(128) void k_v4_wmma_64x64x32_tn(
    const float* __restrict__ A, // [K, M]
    const float* __restrict__ B, // [K, N]
    float* __restrict__ C,       // [M, N]
    int M, int N, int K,
    float beta,
    int k_per_split
) {
    constexpr int BM = 64, BN = 64, BK = 32, PAD = 8;
    alignas(16) __shared__ short sA[BM * (BK + PAD)];
    alignas(16) __shared__ short sB[BN * (BK + PAD)];

    int tid = threadIdx.x;
    int wave = tid >> 5;
    int lane = tid & 31;
    int wm = wave >> 1;
    int wn = wave & 1;
    int l16 = lane & 15;
    int half = lane >> 4;

    int block_m = blockIdx.y * BM;
    int block_n = blockIdx.x * BN;
    int k_start = blockIdx.z * k_per_split;
    int k_end = min(k_start + k_per_split, K);
    if (k_start >= k_end) return;

    v4_f32x8 acc[2][2];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 2; ++j)
            acc[i][j] = {0, 0, 0, 0, 0, 0, 0, 0};

    bool full_m = (block_m + BM <= M);
    bool full_n = (block_n + BN <= N);
    bool vec_a = full_m && (((((uintptr_t)A) & 15u) == 0u) && ((M & 3) == 0));
    bool vec_b = full_n && (((((uintptr_t)B) & 15u) == 0u) && ((N & 3) == 0));

    for (int kb = k_start; kb < k_end; kb += BK) {
        bool full_k = (kb + BK <= k_end);
        if (vec_a && full_k) {
            #pragma unroll
            for (int it = 0; it < 4; ++it) {
                int vidx = tid + it * 128;
                int rk = vidx >> 4;
                int rm = (vidx & 15) << 2;
                float4 v = *reinterpret_cast<const float4*>(&A[(size_t)(kb + rk) * M + (block_m + rm)]);
                sA[(rm + 0) * (BK + PAD) + rk] = f32_to_bf16_rn_v4(v.x);
                sA[(rm + 1) * (BK + PAD) + rk] = f32_to_bf16_rn_v4(v.y);
                sA[(rm + 2) * (BK + PAD) + rk] = f32_to_bf16_rn_v4(v.z);
                sA[(rm + 3) * (BK + PAD) + rk] = f32_to_bf16_rn_v4(v.w);
            }
        } else {
            #pragma unroll
            for (int it = 0; it < 16; ++it) {
                int idx = tid + it * 128;
                int rk = idx >> 6, rm = idx & 63;
                int gm = block_m + rm, gk = kb + rk;
                float v = (gm < M && gk < k_end) ? A[(size_t)gk * M + gm] : 0.0f;
                sA[rm * (BK + PAD) + rk] = f32_to_bf16_rn_v4(v);
            }
        }
        if (vec_b && full_k) {
            #pragma unroll
            for (int it = 0; it < 4; ++it) {
                int vidx = tid + it * 128;
                int rk = vidx >> 4;
                int rn = (vidx & 15) << 2;
                float4 v = *reinterpret_cast<const float4*>(&B[(size_t)(kb + rk) * N + (block_n + rn)]);
                sB[(rn + 0) * (BK + PAD) + rk] = f32_to_bf16_rn_v4(v.x);
                sB[(rn + 1) * (BK + PAD) + rk] = f32_to_bf16_rn_v4(v.y);
                sB[(rn + 2) * (BK + PAD) + rk] = f32_to_bf16_rn_v4(v.z);
                sB[(rn + 3) * (BK + PAD) + rk] = f32_to_bf16_rn_v4(v.w);
            }
        } else {
            #pragma unroll
            for (int it = 0; it < 16; ++it) {
                int idx = tid + it * 128;
                int rk = idx >> 6, rn = idx & 63;
                int gn = block_n + rn, gk = kb + rk;
                float v = (gn < N && gk < k_end) ? B[(size_t)gk * N + gn] : 0.0f;
                sB[rn * (BK + PAD) + rk] = f32_to_bf16_rn_v4(v);
            }
        }
        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            v4_bf16x8 a_frag[2];
            v4_bf16x8 b_frag[2];
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                int row = wm * 32 + i * 16 + l16;
                a_frag[i] = *reinterpret_cast<const v4_bf16x8*>(&sA[row * (BK + PAD) + kk + half * 8]);
            }
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                int col = wn * 32 + j * 16 + l16;
                b_frag[j] = *reinterpret_cast<const v4_bf16x8*>(&sB[col * (BK + PAD) + kk + half * 8]);
            }
            #pragma unroll
            for (int i = 0; i < 2; ++i)
                #pragma unroll
                for (int j = 0; j < 2; ++j)
                    acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a_frag[i], b_frag[j], acc[i][j]);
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

static inline void v4_gemm(
    rocblas_handle blas,
    bool transA, bool transB,
    int M, int N, int K,
    const float* A, const float* B, float* C,
    float beta,
    bool use_bf16,
    bool can_splitk = false
) {
    if (use_bf16 && M >= 32 && N >= 32 && K >= 32) {
        // Dedicated 64x64x32 TN kernel with Split-K for tall-K weight grads (C is zeroed or beta==1)
        if (transA && !transB && can_splitk && K >= 512) {
            int tiles_mn = ((M + 63) / 64) * ((N + 63) / 64);
            int split_k = std::min(64, std::max(1, 512 / std::max(1, tiles_mn)));
            int k_per = ((K + split_k - 1) / split_k + 31) & ~31;
            int actual_sk = (K + k_per - 1) / k_per;
            dim3 grid((N + 63) / 64, (M + 63) / 64, actual_sk);
            if (actual_sk > 1) k_v4_wmma_64x64x32_tn<true><<<grid, 128>>>(A, B, C, M, N, K, beta, k_per);
            else k_v4_wmma_64x64x32_tn<false><<<grid, 128>>>(A, B, C, M, N, K, beta, k_per);
            return;
        }
        int tiles_mn = ((M + 127) / 128) * ((N + 63) / 64);
        int split_k = 1;
        if (can_splitk && K >= 2048 && tiles_mn < 128) {
            split_k = std::min(32, std::max(1, 256 / std::max(1, tiles_mn)));
        }
        int k_per = ((K + split_k - 1) / split_k + 31) & ~31;
        int actual_sk = (K + k_per - 1) / k_per;
        dim3 grid((N + 63) / 64, (M + 127) / 128, actual_sk);
        if (actual_sk > 1) {
            if (!transA && !transB) k_v4_wmma_128x64x32<false, false, true><<<grid, 256>>>(A, B, C, M, N, K, beta, k_per);
            else if (transA && !transB) k_v4_wmma_128x64x32<true, false, true><<<grid, 256>>>(A, B, C, M, N, K, beta, k_per);
            else if (!transA && transB) k_v4_wmma_128x64x32<false, true, true><<<grid, 256>>>(A, B, C, M, N, K, beta, k_per);
            else k_v4_wmma_128x64x32<true, true, true><<<grid, 256>>>(A, B, C, M, N, K, beta, k_per);
        } else {
            if (!transA && !transB) k_v4_wmma_128x64x32<false, false, false><<<grid, 256>>>(A, B, C, M, N, K, beta, k_per);
            else if (transA && !transB) k_v4_wmma_128x64x32<true, false, false><<<grid, 256>>>(A, B, C, M, N, K, beta, k_per);
            else if (!transA && transB) k_v4_wmma_128x64x32<false, true, false><<<grid, 256>>>(A, B, C, M, N, K, beta, k_per);
            else k_v4_wmma_128x64x32<true, true, false><<<grid, 256>>>(A, B, C, M, N, K, beta, k_per);
        }
        return;
    }

    rocblas_operation op_b = transB ? rocblas_operation_transpose : rocblas_operation_none;
    rocblas_operation op_a = transA ? rocblas_operation_transpose : rocblas_operation_none;
    int ldb = transB ? K : N;
    int lda = transA ? M : K;
    int ldc = N;
    float alpha = 1.0f;
    ROCBLAS_CHECK(rocblas_gemm_ex(
        blas, op_b, op_a, N, M, K,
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


// ---------------------------------------------------------------------------
// Input Feature Extraction (14 D4-Invariant Global Scalars) & Table Lookup
// ---------------------------------------------------------------------------

// Exact D4-invariant count of corner-anchored contiguous edge discs (0..28)
__device__ __forceinline__ uint64_t dev_dilate8_v4(uint64_t x) {
    uint64_t l = (x & 0xFEFEFEFEFEFEFEFEULL) >> 1;
    uint64_t r = (x & 0x7F7F7F7F7F7F7F7FULL) << 1;
    uint64_t h = x | l | r;
    return l | r | (h << 8) | (h >> 8);
}

__device__ __forceinline__ int dev_stable_edge_v4(uint64_t p) {
    uint64_t mask = 0ULL;
    // Top edge: r=0, bits 0..7
    if (p & (1ULL << 0)) { for (int c = 0; c < 8 && (p & (1ULL << c)); ++c) mask |= (1ULL << c); }
    if (p & (1ULL << 7)) { for (int c = 7; c >= 0 && (p & (1ULL << c)); --c) mask |= (1ULL << c); }
    // Bottom edge: r=7, bits 56..63
    if (p & (1ULL << 56)) { for (int c = 0; c < 8 && (p & (1ULL << (56 + c))); ++c) mask |= (1ULL << (56 + c)); }
    if (p & (1ULL << 63)) { for (int c = 7; c >= 0 && (p & (1ULL << (56 + c))); --c) mask |= (1ULL << (56 + c)); }
    // Left edge: c=0, bits 0,8,..,56
    if (p & (1ULL << 0))  { for (int r = 0; r < 8 && (p & (1ULL << (r * 8))); ++r) mask |= (1ULL << (r * 8)); }
    if (p & (1ULL << 56)) { for (int r = 7; r >= 0 && (p & (1ULL << (r * 8))); --r) mask |= (1ULL << (r * 8)); }
    // Right edge: c=7, bits 7,15,..,63
    if (p & (1ULL << 7))  { for (int r = 0; r < 8 && (p & (1ULL << (r * 8 + 7))); ++r) mask |= (1ULL << (r * 8 + 7)); }
    if (p & (1ULL << 63)) { for (int r = 7; r >= 0 && (p & (1ULL << (r * 8 + 7))); --r) mask |= (1ULL << (r * 8 + 7)); }
    return __popcll(mask);
}

__global__ void k_v4_extract(
    const uint64_t* __restrict__ player,
    const uint64_t* __restrict__ opponent,
    const uint8_t*  __restrict__ sym_ids,
    const uint32_t* __restrict__ canon_lut,
    int B,
    int32_t* __restrict__ pat_base_out,
    uint8_t* __restrict__ pat_flags_out,
    float*   __restrict__ g_scalars_out,
    int32_t* __restrict__ emp_out
) {
    int b = blockIdx.x;
    if (b >= B) return;
    int tid = threadIdx.x;

    __shared__ uint8_t s_sqv[64];
    uint64_t p = player[b];
    uint64_t o = opponent[b] & ~p;
    int sym = sym_ids ? (int)(sym_ids[b] & 7u) : 0;

    int src = (int)c_v4_d4_perm[sym][tid];
    s_sqv[tid] = (uint8_t)((((p >> src) & 1ULL) << 1) | ((o >> src) & 1ULL));
    __syncthreads();

    if (tid == 0) {
        int mm = dev_mob_v4(p, o);
        int om = dev_mob_v4(o, p);
        int md = __popcll(p);
        int od = __popcll(o);
        int emp = 64 - md - od;
        if (emp < 0) emp = 0;
        if (emp > 64) emp = 64;
        const uint64_t CORNERS = 0x8100000000000081ULL;
        int mc = __popcll(p & CORNERS);
        int oc = __popcll(o & CORNERS);
        int ms = dev_stable_edge_v4(p);
        int os = dev_stable_edge_v4(o);
        uint64_t empty = ~(p | o);
        uint64_t adj_emp = dev_dilate8_v4(empty);
        int mf = __popcll(p & adj_emp);
        int of = __popcll(o & adj_emp);
        int mpm = __popcll(empty & dev_dilate8_v4(o));
        int opm = __popcll(empty & dev_dilate8_v4(p));

        float* gs = g_scalars_out + b * V4_G_SCALARS;
        gs[0]  = (float)mm / 20.0f;
        gs[1]  = (float)om / 20.0f;
        gs[2]  = (float)(mm - om) / 20.0f;
        gs[3]  = (float)md / 64.0f;
        gs[4]  = (float)od / 64.0f;
        gs[5]  = (float)(md - od) / 64.0f;
        gs[6]  = (float)emp / 64.0f;
        gs[7]  = (emp & 1) ? 1.0f : -1.0f; // explicit last-move parity
        gs[8]  = (float)mc / 4.0f;
        gs[9]  = (float)oc / 4.0f;
        gs[10] = (float)(mc - oc) / 4.0f;
        gs[11] = (float)ms / 28.0f;
        gs[12] = (float)os / 28.0f;
        gs[13] = (float)(ms - os) / 28.0f;
        gs[14] = (float)mf / 32.0f;        // frontier discs (mine)
        gs[15] = (float)of / 32.0f;        // frontier discs (opp)
        gs[16] = (float)(mf - of) / 32.0f; // frontier diff
        gs[17] = (float)mpm / 32.0f;       // potential mobility (mine)
        gs[18] = (float)opm / 32.0f;       // potential mobility (opp)
        gs[19] = (float)(mpm - opm) / 32.0f;
        emp_out[b] = emp;
    }

    if (tid < V4_N_PATS) {
        int len = (int)c_v4_pat_len[tid];
        int grp = (int)c_v4_pat_grp[tid];
        int state = 0, pw = 1;
        #pragma unroll
        for (int j = 0; j < 9; ++j) {
            if (j < len) {
                state += (int)s_sqv[c_v4_pat_sq[tid][j]] * pw;
                pw *= 3;
            }
        }
        uint32_t packed = 0;
        if (grp <= 4) packed = canon_lut[V4_LUT_OFF_L8 + state];
        else if (grp == 5) packed = canon_lut[V4_LUT_OFF_L7 + state];
        else if (grp == 6) packed = canon_lut[V4_LUT_OFF_L6 + state];
        else if (grp == 7) packed = canon_lut[V4_LUT_OFF_L5 + state];
        else if (grp == 8) packed = canon_lut[V4_LUT_OFF_L4 + state];
        else packed = canon_lut[V4_LUT_OFF_C9 + state];

        int cid = (int)(packed >> 2);
        uint8_t flg = (uint8_t)(packed & 3u);
        pat_base_out[b * V4_N_PATS + tid] = c_v4_grp_base[grp] + cid * len;
        pat_flags_out[b * V4_N_PATS + tid] = flg;
    }
}

__device__ __forceinline__ int v4_canonical_pos(int pat_id, int pos, uint8_t flg) {
    int grp = (int)c_v4_pat_grp[pat_id];
    int len = (int)c_v4_pat_len[pat_id];
    if (grp == 9) {
        if (flg & 2u) return (int)c_v4_3x3_sym_pos[pos];
        if (flg & 1u) return (int)c_v4_3x3_tr_pos[pos];
        return pos;
    } else {
        int rev_pos = len - 1 - pos;
        if (flg & 2u) return (pos < rev_pos) ? pos : rev_pos;
        if (flg & 1u) return rev_pos;
        return pos;
    }
}

__global__ void k_v4_table_fwd(
    const int32_t* __restrict__ pat_base,
    const uint8_t* __restrict__ pat_flags,
    const float*   __restrict__ table_w,
    int B, int C_emb,
    float* __restrict__ x_emb_out
) {
    int b = blockIdx.x;
    if (b >= B) return;
    int total = 64 * C_emb;
    __shared__ int32_t s_pb[V4_N_PATS];
    __shared__ uint8_t s_pf[V4_N_PATS];
    if (threadIdx.x < V4_N_PATS) {
        s_pb[threadIdx.x] = pat_base[b * V4_N_PATS + threadIdx.x];
        s_pf[threadIdx.x] = pat_flags[b * V4_N_PATS + threadIdx.x];
    }
    __syncthreads();

    for (int t = threadIdx.x; t < total; t += blockDim.x) {
        int sq = t / C_emb;
        int ce = t % C_emb;
        int cnt = (int)c_v4_sq_cov_cnt[sq];
        float sum = 0.0f;
        for (int k = 0; k < cnt; ++k) {
            int pid = (int)c_v4_sq_cov_pat[sq][k];
            int pos = (int)c_v4_sq_cov_pos[sq][k];
            int cpos = v4_canonical_pos(pid, pos, s_pf[pid]);
            sum += table_w[(size_t)(s_pb[pid] + cpos) * C_emb + ce];
        }
        x_emb_out[(size_t)b * total + t] = sum;
    }
}

__global__ void k_v4_table_bwd(
    const int32_t* __restrict__ pat_base,
    const uint8_t* __restrict__ pat_flags,
    const float*   __restrict__ dx_emb,
    int B, int C_emb,
    float* __restrict__ g_table_w
) {
    int b = blockIdx.x;
    if (b >= B) return;
    int total = 64 * C_emb;
    __shared__ int32_t s_pb[V4_N_PATS];
    __shared__ uint8_t s_pf[V4_N_PATS];
    if (threadIdx.x < V4_N_PATS) {
        s_pb[threadIdx.x] = pat_base[b * V4_N_PATS + threadIdx.x];
        s_pf[threadIdx.x] = pat_flags[b * V4_N_PATS + threadIdx.x];
    }
    __syncthreads();

    for (int t = threadIdx.x; t < total; t += blockDim.x) {
        float g = dx_emb[(size_t)b * total + t];
        int sq = t / C_emb;
        int ce = t % C_emb;
        int cnt = (int)c_v4_sq_cov_cnt[sq];
        for (int k = 0; k < cnt; ++k) {
            int pid = (int)c_v4_sq_cov_pat[sq][k];
            int pos = (int)c_v4_sq_cov_pos[sq][k];
            int cpos = v4_canonical_pos(pid, pos, s_pf[pid]);
            atomicAdd(&g_table_w[(size_t)(s_pb[pid] + cpos) * C_emb + ce], g);
        }
    }
}

// ---------------------------------------------------------------------------
// D4-Isotropic 3x3 Stem (LDS-tiled prep + Warp-Shuffle post LN+SiLU)
// ---------------------------------------------------------------------------

__global__ void k_v4_stem_prep_fwd(
    const float* __restrict__ x_emb,
    int B, int C_emb,
    float* __restrict__ stem_in
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * 64 * C_emb;
    if (idx >= total) return;
    int ce = idx % C_emb;
    int bsq = idx / C_emb;
    int b = bsq / 64;
    int sq = bsq % 64;
    int r = sq >> 3, c = sq & 7;

    const float* xb = x_emb + (size_t)b * 64 * C_emb;
    float vc = xb[sq * C_emb + ce];
    float vo = 0.0f, vd = 0.0f;
    if (r > 0) vo += xb[((r - 1) * 8 + c) * C_emb + ce];
    if (r < 7) vo += xb[((r + 1) * 8 + c) * C_emb + ce];
    if (c > 0) vo += xb[(r * 8 + (c - 1)) * C_emb + ce];
    if (c < 7) vo += xb[(r * 8 + (c + 1)) * C_emb + ce];
    if (r > 0 && c > 0) vd += xb[((r - 1) * 8 + (c - 1)) * C_emb + ce];
    if (r > 0 && c < 7) vd += xb[((r - 1) * 8 + (c + 1)) * C_emb + ce];
    if (r < 7 && c > 0) vd += xb[((r + 1) * 8 + (c - 1)) * C_emb + ce];
    if (r < 7 && c < 7) vd += xb[((r + 1) * 8 + (c + 1)) * C_emb + ce];

    float* dst = stem_in + (size_t)bsq * (3 * C_emb);
    dst[ce]             = vc;
    dst[C_emb + ce]     = vo;
    dst[2 * C_emb + ce] = vd;
}

__global__ void k_v4_stem_prep_bwd(
    const float* __restrict__ dstem_in,
    int B, int C_emb,
    float* __restrict__ dx_emb
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * 64 * C_emb;
    if (idx >= total) return;
    int ce = idx % C_emb;
    int bsq = idx / C_emb;
    int b = bsq / 64;
    int sq = bsq % 64;
    int r = sq >> 3, c = sq & 7;
    int stride = 3 * C_emb;

    const float* db = dstem_in + (size_t)b * 64 * stride;
    float g = db[sq * stride + ce];
    if (r > 0) g += db[((r - 1) * 8 + c) * stride + C_emb + ce];
    if (r < 7) g += db[((r + 1) * 8 + c) * stride + C_emb + ce];
    if (c > 0) g += db[(r * 8 + (c - 1)) * stride + C_emb + ce];
    if (c < 7) g += db[(r * 8 + (c + 1)) * stride + C_emb + ce];
    if (r > 0 && c > 0) g += db[((r - 1) * 8 + (c - 1)) * stride + 2 * C_emb + ce];
    if (r > 0 && c < 7) g += db[((r - 1) * 8 + (c + 1)) * stride + 2 * C_emb + ce];
    if (r < 7 && c > 0) g += db[((r + 1) * 8 + (c - 1)) * stride + 2 * C_emb + ce];
    if (r < 7 && c < 7) g += db[((r + 1) * 8 + (c + 1)) * stride + 2 * C_emb + ce];

    dx_emb[idx] = g;
}


// Post-LN Stem: out = SiLU(LN(z)) + pos_emb[sq_type] (full positional amplitude!)
__global__ __launch_bounds__(256) void k_v4_stem_post_fwd(
    const float* __restrict__ z,
    const float* __restrict__ pos_emb,
    const float* __restrict__ ln_w,
    const float* __restrict__ ln_b,
    int B, int C,
    float* __restrict__ ln_out,
    float* __restrict__ out
) {
    int wave = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int bsq = blockIdx.x * 8 + wave;
    if (bsq >= B * 64) return;
    int t = (int)c_v4_sq_type[bsq & 63];

    float rx[16];
    int n_it = 0;
    float sum = 0.0f;
    for (int c = lane; c < C; c += 32, ++n_it) {
        float v = z[(size_t)bsq * C + c];
        rx[n_it] = v;
        sum += v;
    }
    float mean = warp_sum32(sum) / (float)C;

    float vs = 0.0f;
    for (int k = 0; k < n_it; ++k) {
        float d = rx[k] - mean;
        vs += d * d;
    }
    float inv_std = rsqrtf(warp_sum32(vs) / (float)C + 1e-5f);

    for (int k = 0, c = lane; k < n_it; ++k, c += 32) {
        float yl = ((rx[k] - mean) * inv_std) * ln_w[c] + ln_b[c];
        if (ln_out) ln_out[(size_t)bsq * C + c] = yl;
        out[(size_t)bsq * C + c] = silu_v4(yl) + pos_emb[t * C + c];
    }
}

__global__ __launch_bounds__(256) void k_v4_stem_post_bwd(
    const float* __restrict__ dout,
    const float* __restrict__ z,
    const float* __restrict__ ln_out,
    const float* __restrict__ ln_w,
    int B, int C,
    float* __restrict__ dz_out,
    float* __restrict__ g_pos_emb,
    float* __restrict__ g_ln_w,
    float* __restrict__ g_ln_b
) {
    int wave = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int M64 = B * 64;
    int stride = gridDim.x * 8;

    __shared__ float s_buf[8][512];
    float r_glw[16], r_glb[16];
    int n_it = (C + 31 - lane) / 32;
    for (int k = 0; k < n_it; ++k) { r_glw[k] = 0.0f; r_glb[k] = 0.0f; }

    for (int bsq = blockIdx.x * 8 + wave; bsq < M64; bsq += stride) {
        int t = (int)c_v4_sq_type[bsq & 63];
        float rx[16], rdu[16];
        float sum = 0.0f;
        for (int k = 0, c = lane; k < n_it; ++k, c += 32) {
            float v = z[(size_t)bsq * C + c];
            rx[k] = v;
            sum += v;
        }
        float mean = warp_sum32(sum) / (float)C;

        float vs = 0.0f;
        for (int k = 0; k < n_it; ++k) {
            float d = rx[k] - mean;
            vs += d * d;
        }
        float inv_std = rsqrtf(warp_sum32(vs) / (float)C + 1e-5f);

        float s1 = 0.0f, s2 = 0.0f;
        for (int k = 0, c = lane; k < n_it; ++k, c += 32) {
            float dy = dout[(size_t)bsq * C + c];
            atomicAdd(&g_pos_emb[t * C + c], dy);
            float dyl = dy * dsilu_v4(ln_out[(size_t)bsq * C + c]);
            float xn = (rx[k] - mean) * inv_std;
            r_glb[k] += dyl;
            r_glw[k] += dyl * xn;
            float du = dyl * ln_w[c];
            rdu[k] = du;
            s1 += du;
            s2 += du * xn;
        }
        float m1 = warp_sum32(s1) / (float)C;
        float m2 = warp_sum32(s2) / (float)C;

        for (int k = 0, c = lane; k < n_it; ++k, c += 32) {
            float xn = (rx[k] - mean) * inv_std;
            dz_out[(size_t)bsq * C + c] = (rdu[k] - m1 - xn * m2) * inv_std;
        }
    }

    for (int k = 0, c = lane; k < n_it; ++k, c += 32) s_buf[wave][c] = r_glw[k];
    __syncthreads();
    if (wave == 0) {
        for (int c = lane; c < C; c += 32) {
            float s = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) s += s_buf[w][c];
            atomicAdd(&g_ln_w[c], s);
        }
    }
    __syncthreads();
    for (int k = 0, c = lane; k < n_it; ++k, c += 32) s_buf[wave][c] = r_glb[k];
    __syncthreads();
    if (wave == 0) {
        for (int c = lane; c < C; c += 32) {
            float s = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) s += s_buf[w][c];
            atomicAdd(&g_ln_b[c], s);
        }
    }
}

// Global concat & Centered LayerNorm (no bias!)
__global__ void k_v4_g_concat_fwd(
    const float*   __restrict__ g_scalars,
    const int32_t* __restrict__ emp_arr,
    const float*   __restrict__ emp_emb,
    int B,
    float* __restrict__ g_in_out
) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    float* dst = g_in_out + b * V4_G_IN_DIM;
    const float* gs = g_scalars + b * V4_G_SCALARS;
    for (int i = 0; i < V4_G_SCALARS; ++i) dst[i] = gs[i];
    int emp = emp_arr[b];
    const float* ee = emp_emb + emp * V4_EMPTY_DIM;
    for (int i = 0; i < V4_EMPTY_DIM; ++i) dst[V4_G_SCALARS + i] = ee[i];
}

__global__ void k_v4_g_concat_bwd(
    const float*   __restrict__ dg_in,
    const int32_t* __restrict__ emp_arr,
    int B,
    float* __restrict__ g_emp_emb
) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    int emp = emp_arr[b];
    const float* dg = dg_in + b * V4_G_IN_DIM + V4_G_SCALARS;
    for (int i = 0; i < V4_EMPTY_DIM; ++i) {
        atomicAdd(&g_emp_emb[emp * V4_EMPTY_DIM + i], dg[i]);
    }
}

// Centered bias-free LayerNorm over [B, D] (D <= 1024, 1 block per row)
__global__ __launch_bounds__(256) void k_v4_centered_ln_nobias_fwd(
    const float* __restrict__ x,
    const float* __restrict__ w,
    int B, int D,
    float* __restrict__ y_out
) {
    int b = blockIdx.x;
    if (b >= B) return;
    int tid = threadIdx.x;
    __shared__ float s_s[256];
    const float* xb = x + (size_t)b * D;
    float sum = 0.0f;
    for (int i = tid; i < D; i += 256) sum += xb[i];
    s_s[tid] = sum;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) s_s[tid] += s_s[tid + off];
        __syncthreads();
    }
    float mean = s_s[0] / (float)D;
    float vs = 0.0f;
    for (int i = tid; i < D; i += 256) {
        float d = xb[i] - mean;
        vs += d * d;
    }
    s_s[tid] = vs;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) s_s[tid] += s_s[tid + off];
        __syncthreads();
    }
    float inv_std = rsqrtf(s_s[0] / (float)D + 1e-5f);
    float* yb = y_out + (size_t)b * D;
    for (int i = tid; i < D; i += 256) {
        yb[i] = ((xb[i] - mean) * inv_std) * w[i];
    }
}

__global__ __launch_bounds__(256) void k_v4_centered_ln_nobias_bwd(
    const float* __restrict__ dy,
    const float* __restrict__ x,
    const float* __restrict__ w,
    int B, int D,
    float* __restrict__ dx_out,
    float* __restrict__ g_w
) {
    int b = blockIdx.x;
    if (b >= B) return;
    int tid = threadIdx.x;
    __shared__ float s1[256];
    __shared__ float s2[256];
    const float* xb  = x  + (size_t)b * D;
    const float* dyb = dy + (size_t)b * D;

    float sum = 0.0f;
    for (int i = tid; i < D; i += 256) sum += xb[i];
    s1[tid] = sum;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) s1[tid] += s1[tid + off];
        __syncthreads();
    }
    float mean = s1[0] / (float)D;

    float vs = 0.0f;
    for (int i = tid; i < D; i += 256) {
        float d = xb[i] - mean;
        vs += d * d;
    }
    s1[tid] = vs;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) s1[tid] += s1[tid + off];
        __syncthreads();
    }
    float inv_std = rsqrtf(s1[0] / (float)D + 1e-5f);

    float u_sum = 0.0f, uxn_sum = 0.0f;
    for (int i = tid; i < D; i += 256) {
        float xn = (xb[i] - mean) * inv_std;
        float u = dyb[i] * w[i];
        u_sum += u;
        uxn_sum += u * xn;
    }
    s1[tid] = u_sum;
    s2[tid] = uxn_sum;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) { s1[tid] += s1[tid + off]; s2[tid] += s2[tid + off]; }
        __syncthreads();
    }
    float m1 = s1[0] / (float)D;
    float m2 = s2[0] / (float)D;

    float* dxb = dx_out + (size_t)b * D;
    for (int i = tid; i < D; i += 256) {
        float xn = (xb[i] - mean) * inv_std;
        atomicAdd(&g_w[i], dyb[i] * xn);
        dxb[i] = (dyb[i] * w[i] - m1 - xn * m2) * inv_std;
    }
}

__global__ void k_v4_add_bias_fwd(float* __restrict__ y, const float* __restrict__ b, int M, int N) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)M * N;
    if (idx < tot) y[idx] += b[idx % N];
}

// Parallel 2D bias reduction: grid = ((N+31)/32, min(M, 64)), block = (32, 8)
__global__ __launch_bounds__(256) void k_v4_bias_bwd(const float* __restrict__ dy, int M, int N, float* __restrict__ g_b) {
    int n = blockIdx.x * 32 + threadIdx.x;
    int ty = threadIdx.y;
    __shared__ float s_b[8][32];
    float sum = 0.0f;
    if (n < N) {
        int m_stride = gridDim.y * 8;
        for (int m = blockIdx.y * 8 + ty; m < M; m += m_stride) {
            sum += dy[(size_t)m * N + n];
        }
    }
    s_b[ty][threadIdx.x] = sum;
    __syncthreads();
    if (ty == 0 && n < N) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_b[w][threadIdx.x];
        atomicAdd(&g_b[n], tot);
    }
}

// ---------------------------------------------------------------------------
// Warp-Shuffle Zero-Sync LayerNorm + Multiplicative-Only FiLM gamma
// ---------------------------------------------------------------------------

__global__ __launch_bounds__(256) void k_v4_ln_film_fwd(
    const float* __restrict__ x,
    const float* __restrict__ ln_w,
    const float* __restrict__ ln_b,
    const float* __restrict__ gamma,
    int B, int C,
    float* __restrict__ y_out
) {
    int wave = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int bsq = blockIdx.x * 8 + wave;
    if (bsq >= B * 64) return;
    int b = bsq >> 6;

    float rx[16];
    int n_it = 0;
    float sum = 0.0f;
    for (int c = lane; c < C; c += 32, ++n_it) {
        float v = x[(size_t)bsq * C + c];
        rx[n_it] = v;
        sum += v;
    }
    float mean = warp_sum32(sum) / (float)C;

    float vs = 0.0f;
    for (int k = 0; k < n_it; ++k) {
        float d = rx[k] - mean;
        vs += d * d;
    }
    float inv_std = rsqrtf(warp_sum32(vs) / (float)C + 1e-5f);

    const float* gb = gamma + (size_t)b * C;
    for (int k = 0, c = lane; k < n_it; ++k, c += 32) {
        float yl = ((rx[k] - mean) * inv_std) * ln_w[c] + ln_b[c];
        y_out[(size_t)bsq * C + c] = yl * (1.0f + gb[c]);
    }
}

// Low-contention LN + FiLM backward: grid = min(B, 64), block = 256 (8 warps per board)
// Eliminates ALL atomicAdd on dgamma_out (direct store!) and reduces g_ln_w/b atomics by 1024x!
__global__ __launch_bounds__(256) void k_v4_ln_film_bwd(
    const float* __restrict__ dy,
    const float* __restrict__ x,
    const float* __restrict__ ln_w,
    const float* __restrict__ ln_b,
    const float* __restrict__ gamma,
    int B, int C,
    float* __restrict__ dx_out,
    float* __restrict__ g_ln_w,
    float* __restrict__ g_ln_b,
    float* __restrict__ dgamma_out
) {
    int wave = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    __shared__ float s_buf[8][512];

    float r_glw[16], r_glb[16];
    int n_it = (C + 31 - lane) / 32;
    for (int k = 0; k < n_it; ++k) { r_glw[k] = 0.0f; r_glb[k] = 0.0f; }

    for (int b = blockIdx.x; b < B; b += gridDim.x) {
        const float* gb = gamma + (size_t)b * C;
        float r_dg[16];
        for (int k = 0; k < n_it; ++k) r_dg[k] = 0.0f;

        for (int sq = wave; sq < 64; sq += 8) {
            size_t bsq = (size_t)b * 64 + sq;
            float rx[16], rdu[16];
            float sum = 0.0f;
            for (int k = 0, c = lane; k < n_it; ++k, c += 32) {
                float v = x[bsq * C + c];
                rx[k] = v;
                sum += v;
            }
            float mean = warp_sum32(sum) / (float)C;

            float vs = 0.0f;
            for (int k = 0; k < n_it; ++k) {
                float d = rx[k] - mean;
                vs += d * d;
            }
            float inv_std = rsqrtf(warp_sum32(vs) / (float)C + 1e-5f);

            float s1 = 0.0f, s2 = 0.0f;
            for (int k = 0, c = lane; k < n_it; ++k, c += 32) {
                float xn = (rx[k] - mean) * inv_std;
                float yl = xn * ln_w[c] + ln_b[c];
                float g_in = dy[bsq * C + c];
                r_dg[k] += g_in * yl;
                float dyl = g_in * (1.0f + gb[c]);
                r_glb[k] += dyl;
                r_glw[k] += dyl * xn;
                float du = dyl * ln_w[c];
                rdu[k] = du;
                s1 += du;
                s2 += du * xn;
            }
            float m1 = warp_sum32(s1) / (float)C;
            float m2 = warp_sum32(s2) / (float)C;

            for (int k = 0, c = lane; k < n_it; ++k, c += 32) {
                float xn = (rx[k] - mean) * inv_std;
                dx_out[bsq * C + c] += (rdu[k] - m1 - xn * m2) * inv_std;
            }
        }

        // Reduce per-board dgamma across 8 warps -> direct store (zero atomics!)
        for (int k = 0, c = lane; k < n_it; ++k, c += 32) s_buf[wave][c] = r_dg[k];
        __syncthreads();
        if (wave == 0) {
            float* dgb = dgamma_out + (size_t)b * C;
            for (int c = lane; c < C; c += 32) {
                float s = 0.0f;
                #pragma unroll
                for (int w = 0; w < 8; ++w) s += s_buf[w][c];
                dgb[c] = s;
            }
        }
        __syncthreads();
    }

    // Reduce g_ln_w and g_ln_b across 8 warps -> at most 64 global atomics!
    for (int k = 0, c = lane; k < n_it; ++k, c += 32) s_buf[wave][c] = r_glw[k];
    __syncthreads();
    if (wave == 0) {
        for (int c = lane; c < C; c += 32) {
            float s = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) s += s_buf[w][c];
            atomicAdd(&g_ln_w[c], s);
        }
    }
    __syncthreads();
    for (int k = 0, c = lane; k < n_it; ++k, c += 32) s_buf[wave][c] = r_glb[k];
    __syncthreads();
    if (wave == 0) {
        for (int c = lane; c < C; c += 32) {
            float s = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) s += s_buf[w][c];
            atomicAdd(&g_ln_b[c], s);
        }
    }
}

// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// LDS-Tiled Exact D4-Equivariant Spatial5-v2
//   [3x3 isotropic, 0.5*(row+col), row*col, 0.5*(diag1+diag2), diag1*diag2]
//   w_diag has ZERO padding: 204 * C params (L=1..8 reflection-symmetric)
//   grid = (B, (C + 31) / 32), block = (32, 8) = 256 threads
// ---------------------------------------------------------------------------

__global__ __launch_bounds__(256) void k_v4_spatial5_fwd_lds(
    const float* __restrict__ x,       // [B, 64, C]
    const float* __restrict__ w_3x3,   // [3, C]
    const float* __restrict__ w_axis,  // [4, 8(src), 8(dst), C]
    const float* __restrict__ w_diag,  // [204, C]
    int B, int C,
    float* __restrict__ y_row_out,     // [B, 64, C] (nullable for infer)
    float* __restrict__ y_col_out,     // [B, 64, C] (nullable for infer)
    float* __restrict__ y_d1_out,      // [B, 64, C] (nullable for infer)
    float* __restrict__ y_d2_out,      // [B, 64, C] (nullable for infer)
    float* __restrict__ sp5_out        // [B, 64, 5*C]
) {
    int b = blockIdx.x;
    int ch = blockIdx.y * 32 + threadIdx.x;
    int r = threadIdx.y; // 0..7
    if (b >= B) return;

    __shared__ float s_x[64][32];

    const float* xb = x + (size_t)b * 64 * C;
    if (ch < C) {
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            s_x[r * 8 + c][threadIdx.x] = xb[(r * 8 + c) * C + ch];
        }
    }
    __syncthreads();
    if (ch >= C) return;

    float w30 = w_3x3[0 * C + ch];
    float w31 = w_3x3[1 * C + ch];
    float w32 = w_3x3[2 * C + ch];
    int gr = (r < 4) ? r : (7 - r);
    int tx = threadIdx.x;

    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        int sq = r * 8 + c;
        // 1. D4-isotropic 3x3 from LDS
        float vc = s_x[sq][tx];
        float vo = 0.0f, vd = 0.0f;
        if (r > 0) vo += s_x[(r - 1) * 8 + c][tx];
        if (r < 7) vo += s_x[(r + 1) * 8 + c][tx];
        if (c > 0) vo += s_x[r * 8 + (c - 1)][tx];
        if (c < 7) vo += s_x[r * 8 + (c + 1)][tx];
        if (r > 0 && c > 0) vd += s_x[(r - 1) * 8 + (c - 1)][tx];
        if (r > 0 && c < 7) vd += s_x[(r - 1) * 8 + (c + 1)][tx];
        if (r < 7 && c > 0) vd += s_x[(r + 1) * 8 + (c - 1)][tx];
        if (r < 7 && c < 7) vd += s_x[(r + 1) * 8 + (c + 1)][tx];
        float y3 = vc * w30 + vo * w31 + vd * w32;

        // 2. Reflection-symmetric shared Row & Col from LDS
        int gc = (c < 4) ? c : (7 - c);
        float yr = 0.0f, yc = 0.0f;
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            float wr = 0.5f * (w_axis[((gr * 8 + s) * 8 + c) * C + ch]
                             + w_axis[((gr * 8 + (7 - s)) * 8 + (7 - c)) * C + ch]);
            yr = fmaf(s_x[r * 8 + s][tx], wr, yr);

            float wc = 0.5f * (w_axis[((gc * 8 + s) * 8 + r) * C + ch]
                             + w_axis[((gc * 8 + (7 - s)) * 8 + (7 - r)) * C + ch]);
            yc = fmaf(s_x[s * 8 + c][tx], wc, yc);
        }

        // 3. Reflection-symmetric shared Main-Diag (d1) & Anti-Diag (d2) from LDS
        int k1 = r - c;
        int L1 = 8 - ((k1 >= 0) ? k1 : -k1);
        int r1_0 = (k1 >= 0) ? k1 : 0;
        int c1_0 = (k1 >= 0) ? 0 : -k1;
        int p1 = r - r1_0;
        int off1 = c_v4_diag_off[L1];
        float yd1 = 0.0f;
        for (int s = 0; s < L1; ++s) {
            float wd1 = 0.5f * (w_diag[(off1 + s * L1 + p1) * C + ch]
                              + w_diag[(off1 + (L1 - 1 - s) * L1 + (L1 - 1 - p1)) * C + ch]);
            yd1 = fmaf(s_x[(r1_0 + s) * 8 + (c1_0 + s)][tx], wd1, yd1);
        }

        int k2 = r + c;
        int d2diff = k2 - 7;
        int L2 = 8 - ((d2diff >= 0) ? d2diff : -d2diff);
        int r2_0 = (k2 > 7) ? (k2 - 7) : 0;
        int c2_0 = (k2 < 7) ? k2 : 7;
        int p2 = r - r2_0;
        int off2 = c_v4_diag_off[L2];
        float yd2 = 0.0f;
        for (int s = 0; s < L2; ++s) {
            float wd2 = 0.5f * (w_diag[(off2 + s * L2 + p2) * C + ch]
                              + w_diag[(off2 + (L2 - 1 - s) * L2 + (L2 - 1 - p2)) * C + ch]);
            yd2 = fmaf(s_x[(r2_0 + s) * 8 + (c2_0 - s)][tx], wd2, yd2);
        }

        size_t idx = (size_t)(b * 64 + sq) * C + ch;
        if (y_row_out) y_row_out[idx] = yr;
        if (y_col_out) y_col_out[idx] = yc;
        if (y_d1_out)  y_d1_out[idx]  = yd1;
        if (y_d2_out)  y_d2_out[idx]  = yd2;

        float* dst = sp5_out + (size_t)(b * 64 + sq) * (5 * C);
        dst[ch]         = y3;
        dst[C + ch]     = 0.5f * (yr + yc);
        dst[2 * C + ch] = yr * yc;
        dst[3 * C + ch] = 0.5f * (yd1 + yd2);
        dst[4 * C + ch] = yd1 * yd2;
    }
}

// Spatial5-v2 backward dx + g_w_3x3 (strictly 32 KB LDS!)
__global__ __launch_bounds__(256) void k_v4_spatial5_bwd_dx_lds(
    const float* __restrict__ dsp5,
    const float* __restrict__ x,
    const float* __restrict__ y_row,
    const float* __restrict__ y_col,
    const float* __restrict__ y_d1,
    const float* __restrict__ y_d2,
    const float* __restrict__ w_3x3,
    const float* __restrict__ w_axis,
    const float* __restrict__ w_diag,
    int B, int C,
    float* __restrict__ dx_out,
    float* __restrict__ g_w_3x3
) {
    int tx = threadIdx.x;
    int ch = blockIdx.y * 32 + tx;
    int r = threadIdx.y;

    __shared__ float s_x[64][32];
    __shared__ float s_dy3[64][32];
    __shared__ float s_a[64][32]; // Pass 1: dyr, Pass 2: dyd1
    __shared__ float s_b[64][32]; // Pass 1: dyc, Pass 2: dyd2

    float w30 = (ch < C) ? w_3x3[0 * C + ch] : 0.0f;
    float w31 = (ch < C) ? w_3x3[1 * C + ch] : 0.0f;
    float w32 = (ch < C) ? w_3x3[2 * C + ch] : 0.0f;
    int gr = (r < 4) ? r : (7 - r);
    float gw30 = 0.0f, gw31 = 0.0f, gw32 = 0.0f;

    for (int b = blockIdx.x; b < B; b += gridDim.x) {
        const float* xb   = x     + (size_t)b * 64 * C;
        const float* yrb  = y_row + (size_t)b * 64 * C;
        const float* ycb  = y_col + (size_t)b * 64 * C;
        const float* yd1b = y_d1  + (size_t)b * 64 * C;
        const float* yd2b = y_d2  + (size_t)b * 64 * C;
        const float* db   = dsp5  + (size_t)b * 64 * (5 * C);

        // Pass 1: 3x3 + Row/Col
        if (ch < C) {
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                int sq = r * 8 + c;
                s_x[sq][tx]   = xb[sq * C + ch];
                s_dy3[sq][tx] = db[sq * (5 * C) + ch];
                float dsum = db[sq * (5 * C) + C + ch];
                float dprd = db[sq * (5 * C) + 2 * C + ch];
                s_a[sq][tx] = 0.5f * dsum + dprd * ycb[sq * C + ch];
                s_b[sq][tx] = 0.5f * dsum + dprd * yrb[sq * C + ch];
            }
        }
        __syncthreads();

        float gx_row[8];
        if (ch < C) {
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                int sq = r * 8 + c;
                float dy3 = s_dy3[sq][tx];
                float vc = s_x[sq][tx];
                float vo = 0.0f, vd = 0.0f;
                float go = 0.0f, gd = 0.0f;
                if (r > 0) { vo += s_x[(r - 1) * 8 + c][tx]; go += s_dy3[(r - 1) * 8 + c][tx]; }
                if (r < 7) { vo += s_x[(r + 1) * 8 + c][tx]; go += s_dy3[(r + 1) * 8 + c][tx]; }
                if (c > 0) { vo += s_x[r * 8 + (c - 1)][tx]; go += s_dy3[r * 8 + (c - 1)][tx]; }
                if (c < 7) { vo += s_x[r * 8 + (c + 1)][tx]; go += s_dy3[r * 8 + (c + 1)][tx]; }
                if (r > 0 && c > 0) { vd += s_x[(r - 1) * 8 + (c - 1)][tx]; gd += s_dy3[(r - 1) * 8 + (c - 1)][tx]; }
                if (r > 0 && c < 7) { vd += s_x[(r - 1) * 8 + (c + 1)][tx]; gd += s_dy3[(r - 1) * 8 + (c + 1)][tx]; }
                if (r < 7 && c > 0) { vd += s_x[(r + 1) * 8 + (c - 1)][tx]; gd += s_dy3[(r + 1) * 8 + (c - 1)][tx]; }
                if (r < 7 && c < 7) { vd += s_x[(r + 1) * 8 + (c + 1)][tx]; gd += s_dy3[(r + 1) * 8 + (c + 1)][tx]; }
                gw30 = fmaf(dy3, vc, gw30);
                gw31 = fmaf(dy3, vo, gw31);
                gw32 = fmaf(dy3, vd, gw32);

                float gx = dy3 * w30 + go * w31 + gd * w32;
                int gc = (c < 4) ? c : (7 - c);
                #pragma unroll
                for (int s = 0; s < 8; ++s) {
                    float wr_cs = 0.5f * (w_axis[((gr * 8 + c) * 8 + s) * C + ch]
                                        + w_axis[((gr * 8 + (7 - c)) * 8 + (7 - s)) * C + ch]);
                    gx = fmaf(s_a[r * 8 + s][tx], wr_cs, gx);

                    float wc_rs = 0.5f * (w_axis[((gc * 8 + r) * 8 + s) * C + ch]
                                        + w_axis[((gc * 8 + (7 - r)) * 8 + (7 - s)) * C + ch]);
                    gx = fmaf(s_b[s * 8 + c][tx], wc_rs, gx);
                }
                gx_row[c] = gx;
            }
        }
        __syncthreads();

        // Pass 2: Main-Diag (d1) + Anti-Diag (d2) reusing s_a, s_b
        if (ch < C) {
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                int sq = r * 8 + c;
                float dsum_d = db[sq * (5 * C) + 3 * C + ch];
                float dprd_d = db[sq * (5 * C) + 4 * C + ch];
                s_a[sq][tx] = 0.5f * dsum_d + dprd_d * yd2b[sq * C + ch];
                s_b[sq][tx] = 0.5f * dsum_d + dprd_d * yd1b[sq * C + ch];
            }
        }
        __syncthreads();

        if (ch < C) {
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                int sq = r * 8 + c;
                float gx = gx_row[c];

                int k1 = r - c;
                int L1 = 8 - ((k1 >= 0) ? k1 : -k1);
                int r1_0 = (k1 >= 0) ? k1 : 0;
                int c1_0 = (k1 >= 0) ? 0 : -k1;
                int p1 = r - r1_0;
                int off1 = c_v4_diag_off[L1];
                for (int s = 0; s < L1; ++s) {
                    float wd1_ps = 0.5f * (w_diag[(off1 + p1 * L1 + s) * C + ch]
                                         + w_diag[(off1 + (L1 - 1 - p1) * L1 + (L1 - 1 - s)) * C + ch]);
                    gx = fmaf(s_a[(r1_0 + s) * 8 + (c1_0 + s)][tx], wd1_ps, gx);
                }

                int k2 = r + c;
                int d2diff = k2 - 7;
                int L2 = 8 - ((d2diff >= 0) ? d2diff : -d2diff);
                int r2_0 = (k2 > 7) ? (k2 - 7) : 0;
                int c2_0 = (k2 < 7) ? k2 : 7;
                int p2 = r - r2_0;
                int off2 = c_v4_diag_off[L2];
                for (int s = 0; s < L2; ++s) {
                    float wd2_ps = 0.5f * (w_diag[(off2 + p2 * L2 + s) * C + ch]
                                         + w_diag[(off2 + (L2 - 1 - p2) * L2 + (L2 - 1 - s)) * C + ch]);
                    gx = fmaf(s_b[(r2_0 + s) * 8 + (c2_0 - s)][tx], wd2_ps, gx);
                }

                dx_out[(size_t)(b * 64 + sq) * C + ch] = gx;
            }
        }
        __syncthreads();
    }

    s_x[r][tx] = gw30;
    s_dy3[r][tx] = gw31;
    s_a[r][tx] = gw32;
    __syncthreads();
    if (r == 0 && ch < C) {
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) { s0 += s_x[k][tx]; s1 += s_dy3[k][tx]; s2 += s_a[k][tx]; }
        atomicAdd(&g_w_3x3[0 * C + ch], s0);
        atomicAdd(&g_w_3x3[1 * C + ch], s1);
        atomicAdd(&g_w_3x3[2 * C + ch], s2);
    }
}

__global__ __launch_bounds__(256) void k_v4_spatial5_bwd_waxis(
    const float* __restrict__ dsp5,
    const float* __restrict__ x,
    const float* __restrict__ y_row,
    const float* __restrict__ y_col,
    int B, int C,
    float* __restrict__ g_w_axis // [4, 8, 8, C]
) {
    size_t wid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot_w = (size_t)256 * C;
    if (wid >= tot_w) return;
    int ch = (int)(wid % C);
    int w_pos = (int)(wid / C);
    int c  = w_pos & 7;
    int s  = (w_pos >> 3) & 7;
    int gr = w_pos >> 6;
    int rc = 7 - c;
    int rs = 7 - s;

    int r_pair[2] = {gr, 7 - gr};
    float acc = 0.0f;
    for (int b = blockIdx.y; b < B; b += gridDim.y) {
        const float* xb  = x     + (size_t)b * 64 * C;
        const float* yrb = y_row + (size_t)b * 64 * C;
        const float* ycb = y_col + (size_t)b * 64 * C;
        const float* db  = dsp5  + (size_t)b * 64 * (5 * C);

        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            int row = r_pair[p];
            int sq1 = row * 8 + c;
            float dyr1 = 0.5f * db[sq1 * (5 * C) + C + ch] + db[sq1 * (5 * C) + 2 * C + ch] * ycb[sq1 * C + ch];
            acc = fmaf(dyr1, xb[(row * 8 + s) * C + ch], acc);

            int sq2 = row * 8 + rc;
            float dyr2 = 0.5f * db[sq2 * (5 * C) + C + ch] + db[sq2 * (5 * C) + 2 * C + ch] * ycb[sq2 * C + ch];
            acc = fmaf(dyr2, xb[(row * 8 + rs) * C + ch], acc);

            int sq3 = c * 8 + row;
            float dyc3 = 0.5f * db[sq3 * (5 * C) + C + ch] + db[sq3 * (5 * C) + 2 * C + ch] * yrb[sq3 * C + ch];
            acc = fmaf(dyc3, xb[(s * 8 + row) * C + ch], acc);

            int sq4 = rc * 8 + row;
            float dyc4 = 0.5f * db[sq4 * (5 * C) + C + ch] + db[sq4 * (5 * C) + 2 * C + ch] * yrb[sq4 * C + ch];
            acc = fmaf(dyc4, xb[(rs * 8 + row) * C + ch], acc);
        }
    }
    atomicAdd(&g_w_axis[wid], 0.5f * acc);
}

__global__ __launch_bounds__(256) void k_v4_spatial5_bwd_wdiag(
    const float* __restrict__ dsp5,
    const float* __restrict__ x,
    const float* __restrict__ y_d1,
    const float* __restrict__ y_d2,
    int B, int C,
    float* __restrict__ g_w_diag // [204, C]
) {
    size_t wid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot_w = (size_t)V4_DIAG_TOTAL * C;
    if (wid >= tot_w) return;
    int ch = (int)(wid % C);
    int w_pos = (int)(wid / C); // 0..203
    int L = (int)c_v4_diag_L[w_pos];
    int s = (int)c_v4_diag_s[w_pos];
    int p = (int)c_v4_diag_p[w_pos];
    int rs = L - 1 - s;
    int rp = L - 1 - p;

    // Build list of (r0, c0, dc, is_anti) diagonals of length L
    int n_d = (L == 8) ? 2 : 4;
    int r0[4], c0[4], dc[4], is_a[4];
    if (L == 8) {
        r0[0] = 0; c0[0] = 0; dc[0] =  1; is_a[0] = 0;
        r0[1] = 0; c0[1] = 7; dc[1] = -1; is_a[1] = 1;
    } else {
        r0[0] = 8 - L; c0[0] = 0;     dc[0] =  1; is_a[0] = 0;
        r0[1] = 0;     c0[1] = 8 - L; dc[1] =  1; is_a[1] = 0;
        r0[2] = 0;     c0[2] = L - 1; dc[2] = -1; is_a[2] = 1;
        r0[3] = 8 - L; c0[3] = 7;     dc[3] = -1; is_a[3] = 1;
    }

    float acc = 0.0f;
    for (int b = blockIdx.y; b < B; b += gridDim.y) {
        const float* xb   = x    + (size_t)b * 64 * C;
        const float* yd1b = y_d1 + (size_t)b * 64 * C;
        const float* yd2b = y_d2 + (size_t)b * 64 * C;
        const float* db   = dsp5 + (size_t)b * 64 * (5 * C);

        for (int k = 0; k < n_d; ++k) {
            const float* y_other = is_a[k] ? yd1b : yd2b;

            int sq_dst1 = (r0[k] + p) * 8 + (c0[k] + dc[k] * p);
            int sq_src1 = (r0[k] + s) * 8 + (c0[k] + dc[k] * s);
            float dyd_1 = 0.5f * db[sq_dst1 * (5 * C) + 3 * C + ch]
                        + db[sq_dst1 * (5 * C) + 4 * C + ch] * y_other[sq_dst1 * C + ch];
            acc = fmaf(dyd_1, xb[sq_src1 * C + ch], acc);

            int sq_dst2 = (r0[k] + rp) * 8 + (c0[k] + dc[k] * rp);
            int sq_src2 = (r0[k] + rs) * 8 + (c0[k] + dc[k] * rs);
            float dyd_2 = 0.5f * db[sq_dst2 * (5 * C) + 3 * C + ch]
                        + db[sq_dst2 * (5 * C) + 4 * C + ch] * y_other[sq_dst2 * C + ch];
            acc = fmaf(dyd_2, xb[sq_src2 * C + ch], acc);
        }
    }
    atomicAdd(&g_w_diag[wid], 0.5f * acc);
}


// ---------------------------------------------------------------------------
// Register-Unrolled <D_HEAD> 64-Square Multi-Head Self-Attention
// with Per-Head QK-RMSNorm + Learnable Temperature exp(attn_log_scale[h])
// ---------------------------------------------------------------------------

template <int D_HEAD, bool SAVE_PROBS>
__global__ __launch_bounds__(64) void k_v4_attn_fwd_tpl(
    const float* __restrict__ qkv,            // [B, 64, 3*C]
    const float* __restrict__ rpe,            // [H, N_PAIRS]
    const float* __restrict__ attn_log_scale, // [H]
    int B, int C, int H, int N_pairs,
    float* __restrict__ attn_probs_out,       // [B, H, 64, 64] (used only if SAVE_PROBS)
    float* __restrict__ out                   // [B, 64, C]
) {
    int bh = blockIdx.x;
    if (bh >= B * H) return;
    int b = bh / H;
    int h = bh % H;
    int i = threadIdx.x; // 0..63

    __shared__ float s_K[64][D_HEAD + 1];
    __shared__ float s_V[64][D_HEAD + 1];
    __shared__ float s_rpe[V4_MAX_PAIRS];

    int h_off = h * D_HEAD;
    const float* qkv_i = qkv + ((size_t)b * 64 + i) * (3 * C);
    float q_reg[D_HEAD];
    float q_sq = 0.0f, k_sq = 0.0f;
    #pragma unroll
    for (int d = 0; d < D_HEAD; ++d) {
        float qv = qkv_i[h_off + d];
        float kv = qkv_i[C + h_off + d];
        q_reg[d] = qv;
        s_K[i][d] = kv;
        s_V[i][d] = qkv_i[2 * C + h_off + d];
        q_sq = fmaf(qv, qv, q_sq);
        k_sq = fmaf(kv, kv, k_sq);
    }
    float inv_rq = rsqrtf(q_sq * (1.0f / (float)D_HEAD) + 1e-5f);
    float inv_rk = rsqrtf(k_sq * (1.0f / (float)D_HEAD) + 1e-5f);
    #pragma unroll
    for (int d = 0; d < D_HEAD; ++d) {
        q_reg[d] *= inv_rq;
        s_K[i][d] *= inv_rk;
    }

    const float* rpe_h = rpe + h * N_pairs;
    for (int idx = i; idx < N_pairs; idx += 64) {
        s_rpe[idx] = rpe_h[idx];
    }
    __syncthreads();

    float alpha_h = expf(attn_log_scale[h]);
    float o_reg[D_HEAD];
    #pragma unroll
    for (int d = 0; d < D_HEAD; ++d) o_reg[d] = 0.0f;

    if constexpr (!SAVE_PROBS) {
        float mx = -1e30f;
        float sum_p = 0.0f;
        for (int j = 0; j < 64; ++j) {
            float dot = 0.0f;
            #pragma unroll
            for (int d = 0; d < D_HEAD; ++d) {
                dot = fmaf(q_reg[d], s_K[j][d], dot);
            }
            float sc = dot * alpha_h + s_rpe[c_v4_pair_id[i][j]];
            if (sc > mx) {
                float a = expf(mx - sc);
                sum_p = sum_p * a + 1.0f;
                #pragma unroll
                for (int d = 0; d < D_HEAD; ++d) {
                    o_reg[d] = fmaf(o_reg[d], a, s_V[j][d]);
                }
                mx = sc;
            } else {
                float w = expf(sc - mx);
                sum_p += w;
                #pragma unroll
                for (int d = 0; d < D_HEAD; ++d) {
                    o_reg[d] = fmaf(w, s_V[j][d], o_reg[d]);
                }
            }
        }
        float inv_sum = 1.0f / sum_p;
        float* o_dst = out + ((size_t)b * 64 + i) * C + h_off;
        #pragma unroll
        for (int d = 0; d < D_HEAD; ++d) o_dst[d] = o_reg[d] * inv_sum;
    } else {
        __shared__ float s_S[64][65];
        float mx = -1e30f;
        for (int j = 0; j < 64; ++j) {
            float dot = 0.0f;
            #pragma unroll
            for (int d = 0; d < D_HEAD; ++d) {
                dot = fmaf(q_reg[d], s_K[j][d], dot);
            }
            float sc = dot * alpha_h + s_rpe[c_v4_pair_id[i][j]];
            s_S[i][j] = sc;
            if (sc > mx) mx = sc;
        }
        float sum_p = 0.0f;
        for (int j = 0; j < 64; ++j) {
            float p = expf(s_S[i][j] - mx);
            s_S[i][j] = p;
            sum_p += p;
        }
        float inv_sum = 1.0f / sum_p;
        float* p_dst = attn_probs_out + ((size_t)bh * 64 + i) * 64;
        for (int j = 0; j < 64; ++j) {
            float p = s_S[i][j] * inv_sum;
            p_dst[j] = p;
            #pragma unroll
            for (int d = 0; d < D_HEAD; ++d) {
                o_reg[d] = fmaf(p, s_V[j][d], o_reg[d]);
            }
        }
        float* o_dst = out + ((size_t)b * 64 + i) * C + h_off;
        #pragma unroll
        for (int d = 0; d < D_HEAD; ++d) o_dst[d] = o_reg[d];
    }
}

template <int D_HEAD>
__global__ __launch_bounds__(64) void k_v4_attn_bwd_dq_tpl(
    const float* __restrict__ qkv,
    const float* __restrict__ attn_log_scale,
    const float* __restrict__ attn_out,
    const float* __restrict__ d_out,
    const float* __restrict__ attn_probs,
    int B, int C, int H, int N_pairs,
    float* __restrict__ dS_out,
    float* __restrict__ dqkv_out,
    float* __restrict__ g_rpe,
    float* __restrict__ g_log_scale
) {
    int bh = blockIdx.x;
    if (bh >= B * H) return;
    int b = bh / H;
    int h = bh % H;
    int i = threadIdx.x;

    __shared__ float s_K[64][D_HEAD + 1];
    __shared__ float s_V[64][D_HEAD + 1];
    __shared__ float s_grpe[V4_MAX_PAIRS];
    __shared__ float s_gls[64];

    int h_off = h * D_HEAD;
    const float* qkv_i = qkv + ((size_t)b * 64 + i) * (3 * C);
    const float* o_i   = attn_out + ((size_t)b * 64 + i) * C + h_off;
    const float* do_i  = d_out + ((size_t)b * 64 + i) * C + h_off;

    float do_reg[D_HEAD], qhat_reg[D_HEAD];
    float Di = 0.0f, q_sq = 0.0f, k_sq = 0.0f;
    #pragma unroll
    for (int d = 0; d < D_HEAD; ++d) {
        float dv = do_i[d];
        float qv = qkv_i[h_off + d];
        float kv = qkv_i[C + h_off + d];
        do_reg[d] = dv;
        qhat_reg[d] = qv;
        Di = fmaf(dv, o_i[d], Di);
        q_sq = fmaf(qv, qv, q_sq);
        k_sq = fmaf(kv, kv, k_sq);
        s_K[i][d] = kv;
        s_V[i][d] = qkv_i[2 * C + h_off + d];
    }
    float inv_rq = rsqrtf(q_sq * (1.0f / (float)D_HEAD) + 1e-5f);
    float inv_rk = rsqrtf(k_sq * (1.0f / (float)D_HEAD) + 1e-5f);
    #pragma unroll
    for (int d = 0; d < D_HEAD; ++d) {
        qhat_reg[d] *= inv_rq;
        s_K[i][d] *= inv_rk;
    }

    for (int idx = i; idx < N_pairs; idx += 64) s_grpe[idx] = 0.0f;
    __syncthreads();

    float alpha_h = expf(attn_log_scale[h]);
    const float* p_row = attn_probs + ((size_t)bh * 64 + i) * 64;
    float* ds_row = dS_out + ((size_t)bh * 64 + i) * 64;

    float dqhat[D_HEAD];
    #pragma unroll
    for (int d = 0; d < D_HEAD; ++d) dqhat[d] = 0.0f;

    for (int j = 0; j < 64; ++j) {
        float dp = 0.0f;
        #pragma unroll
        for (int d = 0; d < D_HEAD; ++d) {
            dp = fmaf(do_reg[d], s_V[j][d], dp);
        }
        float ds = p_row[j] * (dp - Di);
        ds_row[j] = ds;
        atomicAdd(&s_grpe[c_v4_pair_id[i][j]], ds);
        float dss = ds * alpha_h;
        #pragma unroll
        for (int d = 0; d < D_HEAD; ++d) {
            dqhat[d] = fmaf(dss, s_K[j][d], dqhat[d]);
        }
    }

    // QK-RMSNorm backward for q AND exact d(log_scale) = sum_i dot(dqhat, qhat)
    float dot_dq_q = 0.0f;
    #pragma unroll
    for (int d = 0; d < D_HEAD; ++d) dot_dq_q = fmaf(dqhat[d], qhat_reg[d], dot_dq_q);
    s_gls[i] = dot_dq_q;

    float coeff_q = dot_dq_q * (1.0f / (float)D_HEAD);
    float* dq_dst = dqkv_out + ((size_t)b * 64 + i) * (3 * C) + h_off;
    #pragma unroll
    for (int d = 0; d < D_HEAD; ++d) {
        dq_dst[d] = inv_rq * (dqhat[d] - qhat_reg[d] * coeff_q);
    }
    __syncthreads();

    if (i == 0) {
        float gls = 0.0f;
        #pragma unroll
        for (int t = 0; t < 64; ++t) gls += s_gls[t];
        atomicAdd(&g_log_scale[h], gls);
    }
    float* grpe_h = g_rpe + h * N_pairs;
    for (int idx = i; idx < N_pairs; idx += 64) {
        float gv = s_grpe[idx];
        if (gv != 0.0f) atomicAdd(&grpe_h[idx], gv);
    }
}

template <int D_HEAD>
__global__ __launch_bounds__(64) void k_v4_attn_bwd_dkv_tpl(
    const float* __restrict__ qkv,
    const float* __restrict__ attn_log_scale,
    const float* __restrict__ d_out,
    const float* __restrict__ attn_probs,
    const float* __restrict__ dS,
    int B, int C, int H,
    float* __restrict__ dqkv_out
) {
    int bh = blockIdx.x;
    if (bh >= B * H) return;
    int b = bh / H;
    int h = bh % H;
    int j = threadIdx.x;

    __shared__ float s_Q[64][D_HEAD + 1];
    __shared__ float s_dO[64][D_HEAD + 1];

    int h_off = h * D_HEAD;
    const float* qkv_j = qkv + ((size_t)b * 64 + j) * (3 * C);
    const float* do_j  = d_out + ((size_t)b * 64 + j) * C + h_off;

    float khat_reg[D_HEAD];
    float q_sq = 0.0f, k_sq = 0.0f;
    #pragma unroll
    for (int d = 0; d < D_HEAD; ++d) {
        float qv = qkv_j[h_off + d];
        float kv = qkv_j[C + h_off + d];
        s_Q[j][d] = qv;
        khat_reg[d] = kv;
        s_dO[j][d] = do_j[d];
        q_sq = fmaf(qv, qv, q_sq);
        k_sq = fmaf(kv, kv, k_sq);
    }
    float inv_rq = rsqrtf(q_sq * (1.0f / (float)D_HEAD) + 1e-5f);
    float inv_rk = rsqrtf(k_sq * (1.0f / (float)D_HEAD) + 1e-5f);
    #pragma unroll
    for (int d = 0; d < D_HEAD; ++d) {
        s_Q[j][d] *= inv_rq;
        khat_reg[d] *= inv_rk;
    }
    __syncthreads();

    float alpha_h = expf(attn_log_scale[h]);
    float dkhat[D_HEAD];
    float dv_reg[D_HEAD];
    #pragma unroll
    for (int d = 0; d < D_HEAD; ++d) { dkhat[d] = 0.0f; dv_reg[d] = 0.0f; }

    const float* p_mat  = attn_probs + (size_t)bh * 64 * 64;
    const float* ds_mat = dS + (size_t)bh * 64 * 64;
    for (int i = 0; i < 64; ++i) {
        float pij = p_mat[i * 64 + j];
        float dsij = ds_mat[i * 64 + j] * alpha_h;
        #pragma unroll
        for (int d = 0; d < D_HEAD; ++d) {
            dv_reg[d] = fmaf(pij, s_dO[i][d], dv_reg[d]);
            dkhat[d]  = fmaf(dsij, s_Q[i][d], dkhat[d]);
        }
    }

    float dot_dk_k = 0.0f;
    #pragma unroll
    for (int d = 0; d < D_HEAD; ++d) dot_dk_k = fmaf(dkhat[d], khat_reg[d], dot_dk_k);
    float coeff_k = dot_dk_k * (1.0f / (float)D_HEAD);

    float* dqkv_j = dqkv_out + ((size_t)b * 64 + j) * (3 * C);
    #pragma unroll
    for (int d = 0; d < D_HEAD; ++d) {
        dqkv_j[C + h_off + d]     = inv_rk * (dkhat[d] - khat_reg[d] * coeff_k);
        dqkv_j[2 * C + h_off + d] = dv_reg[d];
    }
}

static void launch_v4_attn_fwd(
    const float* qkv, const float* rpe, const float* log_scale,
    int B, int C, int H, int D_head, int N_pairs,
    float* attn_probs, float* out, bool save_probs
) {
    int grd = B * H;
    #define DISPATCH_V4_ATTN_FWD(DH) \
        if (save_probs) k_v4_attn_fwd_tpl<DH, true><<<grd, 64>>>(qkv, rpe, log_scale, B, C, H, N_pairs, attn_probs, out); \
        else            k_v4_attn_fwd_tpl<DH, false><<<grd, 64>>>(qkv, rpe, log_scale, B, C, H, N_pairs, nullptr, out);
    switch (D_head) {
        case 16: DISPATCH_V4_ATTN_FWD(16); break;
        case 24: DISPATCH_V4_ATTN_FWD(24); break;
        case 32: DISPATCH_V4_ATTN_FWD(32); break;
        case 40: DISPATCH_V4_ATTN_FWD(40); break;
        case 48: DISPATCH_V4_ATTN_FWD(48); break;
        case 64: DISPATCH_V4_ATTN_FWD(64); break;
        default: fprintf(stderr, "Unsupported D_head=%d\n", D_head); abort();
    }
    #undef DISPATCH_V4_ATTN_FWD
}

static void launch_v4_attn_bwd(
    const float* qkv, const float* log_scale, const float* attn_out, const float* d_out, const float* attn_probs,
    int B, int C, int H, int D_head, int N_pairs,
    float* dS, float* dqkv, float* g_rpe, float* g_log_scale
) {
    int grd = B * H;
    #define DISPATCH_V4_ATTN_BWD(DH) \
        k_v4_attn_bwd_dq_tpl<DH><<<grd, 64>>>(qkv, log_scale, attn_out, d_out, attn_probs, B, C, H, N_pairs, dS, dqkv, g_rpe, g_log_scale); \
        k_v4_attn_bwd_dkv_tpl<DH><<<grd, 64>>>(qkv, log_scale, d_out, attn_probs, dS, B, C, H, dqkv);
    switch (D_head) {
        case 16: DISPATCH_V4_ATTN_BWD(16); break;
        case 24: DISPATCH_V4_ATTN_BWD(24); break;
        case 32: DISPATCH_V4_ATTN_BWD(32); break;
        case 40: DISPATCH_V4_ATTN_BWD(40); break;
        case 48: DISPATCH_V4_ATTN_BWD(48); break;
        case 64: DISPATCH_V4_ATTN_BWD(64); break;
        default: fprintf(stderr, "Unsupported D_head=%d\n", D_head); abort();
    }
    #undef DISPATCH_V4_ATTN_BWD
}

__global__ void k_v4_ls_res_fwd(
    const float* __restrict__ x_in,
    const float* __restrict__ sub_out,
    const float* __restrict__ bias,
    const float* __restrict__ ls,
    int M, int C,
    float* __restrict__ y_out
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)M * C;
    if (idx >= tot) return;
    int c = (int)(idx % C);
    float v = sub_out[idx] + (bias ? bias[c] : 0.0f);
    y_out[idx] = x_in[idx] + ls[c] * v;
}

// Low-contention LayerScale residual backward: grid = ((C+31)/32, min(M, 64)), block = (32, 8)
__global__ __launch_bounds__(256) void k_v4_ls_res_bwd(
    const float* __restrict__ dy,
    const float* __restrict__ sub_out,
    const float* __restrict__ bias,
    const float* __restrict__ ls,
    int M, int C,
    float* __restrict__ dx_in_out,
    float* __restrict__ dsub_out,
    float* __restrict__ g_bias,
    float* __restrict__ g_ls
) {
    int c = blockIdx.x * 32 + threadIdx.x;
    int ty = threadIdx.y;
    __shared__ float s_ls[8][32];
    __shared__ float s_b[8][32];

    float acc_ls = 0.0f, acc_b = 0.0f;
    if (c < C) {
        float bv = bias ? bias[c] : 0.0f;
        float lv = ls[c];
        int m_stride = gridDim.y * 8;
        for (int m = blockIdx.y * 8 + ty; m < M; m += m_stride) {
            size_t idx = (size_t)m * C + c;
            float g = dy[idx];
            dx_in_out[idx] = g;
            acc_ls = fmaf(g, sub_out[idx] + bv, acc_ls);
            float ds = g * lv;
            dsub_out[idx] = ds;
            acc_b += ds;
        }
    }
    s_ls[ty][threadIdx.x] = acc_ls;
    s_b[ty][threadIdx.x] = acc_b;
    __syncthreads();
    if (ty == 0 && c < C) {
        float sl = 0.0f, sb = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) { sl += s_ls[w][threadIdx.x]; sb += s_b[w][threadIdx.x]; }
        atomicAdd(&g_ls[c], sl);
        if (g_bias) atomicAdd(&g_bias[c], sb);
    }
}

__global__ void k_v4_swiglu_fwd(
    const float* __restrict__ uv,
    const float* __restrict__ b,
    int M, int C2,
    float* __restrict__ out
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)M * C2;
    if (idx >= tot) return;
    int m = (int)(idx / C2);
    int j = (int)(idx % C2);
    int C4 = 2 * C2;
    float u = uv[(size_t)m * C4 + j] + b[j];
    float v = uv[(size_t)m * C4 + C2 + j] + b[C2 + j];
    out[idx] = silu_v4(u) * v;
}

// Low-contention SwiGLU backward: grid = ((C2+31)/32, min(M, 64)), block = (32, 8)
__global__ __launch_bounds__(256) void k_v4_swiglu_bwd(
    const float* __restrict__ dout,
    const float* __restrict__ uv,
    const float* __restrict__ b,
    int M, int C2,
    float* __restrict__ duv_out,
    float* __restrict__ g_b
) {
    int j = blockIdx.x * 32 + threadIdx.x;
    int ty = threadIdx.y;
    __shared__ float s_du[8][32];
    __shared__ float s_dv[8][32];

    float acc_u = 0.0f, acc_v = 0.0f;
    if (j < C2) {
        int C4 = 2 * C2;
        float bu = b[j], bv = b[C2 + j];
        int m_stride = gridDim.y * 8;
        for (int m = blockIdx.y * 8 + ty; m < M; m += m_stride) {
            float u = uv[(size_t)m * C4 + j] + bu;
            float v = uv[(size_t)m * C4 + C2 + j] + bv;
            float g = dout[(size_t)m * C2 + j];
            float du = g * v * dsilu_v4(u);
            float dv = g * silu_v4(u);
            duv_out[(size_t)m * C4 + j]      = du;
            duv_out[(size_t)m * C4 + C2 + j] = dv;
            acc_u += du;
            acc_v += dv;
        }
    }
    s_du[ty][threadIdx.x] = acc_u;
    s_dv[ty][threadIdx.x] = acc_v;
    __syncthreads();
    if (ty == 0 && j < C2) {
        float su = 0.0f, sv = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) { su += s_du[w][threadIdx.x]; sv += s_dv[w][threadIdx.x]; }
        atomicAdd(&g_b[j], su);
        atomicAdd(&g_b[C2 + j], sv);
    }
}

// ---------------------------------------------------------------------------
// Anti-Collapse D4-Invariant Head (Warp-Shuffle LN + 10-Orbit Pool + RMSNorm)
// ---------------------------------------------------------------------------

__global__ __launch_bounds__(256) void k_v4_ln_fwd(
    const float* __restrict__ x,
    const float* __restrict__ ln_w,
    const float* __restrict__ ln_b,
    int M, int C,
    float* __restrict__ y_out
) {
    int wave = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int m = blockIdx.x * 8 + wave;
    if (m >= M) return;

    float rx[16];
    int n_it = 0;
    float sum = 0.0f;
    for (int c = lane; c < C; c += 32, ++n_it) {
        float v = x[(size_t)m * C + c];
        rx[n_it] = v;
        sum += v;
    }
    float mean = warp_sum32(sum) / (float)C;

    float vs = 0.0f;
    for (int k = 0; k < n_it; ++k) {
        float d = rx[k] - mean;
        vs += d * d;
    }
    float inv_std = rsqrtf(warp_sum32(vs) / (float)C + 1e-5f);

    for (int k = 0, c = lane; k < n_it; ++k, c += 32) {
        y_out[(size_t)m * C + c] = ((rx[k] - mean) * inv_std) * ln_w[c] + ln_b[c];
    }
}

// Low-contention LayerNorm backward: grid = min((M+7)/8, 64), block = 256
__global__ __launch_bounds__(256) void k_v4_ln_bwd(
    const float* __restrict__ dy,
    const float* __restrict__ x,
    const float* __restrict__ ln_w,
    int M, int C,
    float* __restrict__ dx_out,
    float* __restrict__ g_ln_w,
    float* __restrict__ g_ln_b
) {
    int wave = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int stride = gridDim.x * 8;
    __shared__ float s_buf[8][512];

    float r_glw[16], r_glb[16];
    int n_it = (C + 31 - lane) / 32;
    for (int k = 0; k < n_it; ++k) { r_glw[k] = 0.0f; r_glb[k] = 0.0f; }

    for (int m = blockIdx.x * 8 + wave; m < M; m += stride) {
        float rx[16], rdu[16];
        float sum = 0.0f;
        for (int k = 0, c = lane; k < n_it; ++k, c += 32) {
            float v = x[(size_t)m * C + c];
            rx[k] = v;
            sum += v;
        }
        float mean = warp_sum32(sum) / (float)C;

        float vs = 0.0f;
        for (int k = 0; k < n_it; ++k) {
            float d = rx[k] - mean;
            vs += d * d;
        }
        float inv_std = rsqrtf(warp_sum32(vs) / (float)C + 1e-5f);

        float s1 = 0.0f, s2 = 0.0f;
        for (int k = 0, c = lane; k < n_it; ++k, c += 32) {
            float xn = (rx[k] - mean) * inv_std;
            float g = dy[(size_t)m * C + c];
            r_glb[k] += g;
            r_glw[k] += g * xn;
            float du = g * ln_w[c];
            rdu[k] = du;
            s1 += du;
            s2 += du * xn;
        }
        float m1 = warp_sum32(s1) / (float)C;
        float m2 = warp_sum32(s2) / (float)C;

        for (int k = 0, c = lane; k < n_it; ++k, c += 32) {
            float xn = (rx[k] - mean) * inv_std;
            dx_out[(size_t)m * C + c] = (rdu[k] - m1 - xn * m2) * inv_std;
        }
    }

    for (int k = 0, c = lane; k < n_it; ++k, c += 32) s_buf[wave][c] = r_glw[k];
    __syncthreads();
    if (wave == 0) {
        for (int c = lane; c < C; c += 32) {
            float s = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) s += s_buf[w][c];
            atomicAdd(&g_ln_w[c], s);
        }
    }
    __syncthreads();
    for (int k = 0, c = lane; k < n_it; ++k, c += 32) s_buf[wave][c] = r_glb[k];
    __syncthreads();
    if (wave == 0) {
        for (int c = lane; c < C; c += 32) {
            float s = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) s += s_buf[w][c];
            atomicAdd(&g_ln_b[c], s);
        }
    }
}


// 2-Layer Per-Square D4-Equivariant SwiGLU Bottleneck before [Mean, Max] Orbit Pooling
__global__ void k_v4_head_pos_swiglu_fwd(
    const float* __restrict__ uv,    // [B, 64, 2*V4_HEAD_C1]
    const float* __restrict__ pos_b, // [10, 2*V4_HEAD_C1]
    int B,
    float* __restrict__ y_out        // [B, 64, V4_HEAD_C1]
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)B * 64 * V4_HEAD_C1;
    if (idx >= tot) return;
    int j = (int)(idx % V4_HEAD_C1);
    size_t bsq = idx / V4_HEAD_C1;
    int sq = (int)(bsq & 63u);
    int t = (int)c_v4_sq_type[sq];
    int stride = 2 * V4_HEAD_C1;
    float u = uv[bsq * stride + j] + pos_b[t * stride + j];
    float v = uv[bsq * stride + V4_HEAD_C1 + j] + pos_b[t * stride + V4_HEAD_C1 + j];
    y_out[idx] = silu_v4(u) * v;
}

__global__ __launch_bounds__(256) void k_v4_head_pos_swiglu_bwd(
    const float* __restrict__ dy,     // [B, 64, V4_HEAD_C1]
    const float* __restrict__ uv,     // [B, 64, 2*V4_HEAD_C1]
    const float* __restrict__ pos_b,  // [10, 2*V4_HEAD_C1]
    int B,
    float* __restrict__ duv_out,      // [B, 64, 2*V4_HEAD_C1]
    float* __restrict__ g_pos_b       // [10, 2*V4_HEAD_C1]
) {
    constexpr int STRIDE = 2 * V4_HEAD_C1; // 128
    __shared__ float s_pb[V4_N_SQ_TYPES * STRIDE]; // 1280 floats = 5 KB
    for (int i = threadIdx.x; i < V4_N_SQ_TYPES * STRIDE; i += 256) s_pb[i] = 0.0f;
    __syncthreads();

    for (int b = blockIdx.x; b < B; b += gridDim.x) {
        size_t base_y  = (size_t)b * 64 * V4_HEAD_C1;
        size_t base_uv = (size_t)b * 64 * STRIDE;
        for (int k = threadIdx.x; k < 64 * V4_HEAD_C1; k += 256) {
            int j = k & (V4_HEAD_C1 - 1);
            int sq = k >> 6;
            int t = (int)c_v4_sq_type[sq];
            float u = uv[base_uv + sq * STRIDE + j] + pos_b[t * STRIDE + j];
            float v = uv[base_uv + sq * STRIDE + V4_HEAD_C1 + j] + pos_b[t * STRIDE + V4_HEAD_C1 + j];
            float g = dy[base_y + k];
            float du = g * v * dsilu_v4(u);
            float dv = g * silu_v4(u);
            duv_out[base_uv + sq * STRIDE + j] = du;
            duv_out[base_uv + sq * STRIDE + V4_HEAD_C1 + j] = dv;
            atomicAdd(&s_pb[t * STRIDE + j], du);
            atomicAdd(&s_pb[t * STRIDE + V4_HEAD_C1 + j], dv);
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < V4_N_SQ_TYPES * STRIDE; i += 256) {
        if (s_pb[i] != 0.0f) atomicAdd(&g_pos_b[i], s_pb[i]);
    }
}

// Anti-Collapse Pre-Gate Cross-Unit CenteredLN(128) SwiGLU Head
// Forces zero-mean, unit-std across the 128 hidden units on EVERY board before SiLU(u)*v,
// making 127/128 winner-take-all collapse mathematically impossible!
__global__ __launch_bounds__(128) void k_v4_head_norm_swiglu_fwd(
    const float* __restrict__ uv,     // [B, 256]
    const float* __restrict__ u_ln_w, // [128]
    const float* __restrict__ u_ln_b, // [128]
    const float* __restrict__ v_ln_w, // [128]
    const float* __restrict__ v_ln_b, // [128]
    int B,
    float* __restrict__ out           // [B, 128]
) {
    int b = blockIdx.x;
    if (b >= B) return;
    int j = threadIdx.x; // 0..127
    __shared__ float s1[128];
    __shared__ float s2[128];

    const float* uvb = uv + (size_t)b * (2 * V4_HEAD_MLP_H);
    float u = uvb[j];
    float v = uvb[V4_HEAD_MLP_H + j];

    s1[j] = u;
    s2[j] = v;
    __syncthreads();
    for (int off = 64; off > 0; off >>= 1) {
        if (j < off) { s1[j] += s1[j + off]; s2[j] += s2[j + off]; }
        __syncthreads();
    }
    float mu = s1[0] * (1.0f / (float)V4_HEAD_MLP_H);
    float mv = s2[0] * (1.0f / (float)V4_HEAD_MLP_H);
    __syncthreads();

    float du0 = u - mu;
    float dv0 = v - mv;
    s1[j] = du0 * du0;
    s2[j] = dv0 * dv0;
    __syncthreads();
    for (int off = 64; off > 0; off >>= 1) {
        if (j < off) { s1[j] += s1[j + off]; s2[j] += s2[j + off]; }
        __syncthreads();
    }
    float inv_u = rsqrtf(s1[0] * (1.0f / (float)V4_HEAD_MLP_H) + 1e-5f);
    float inv_v = rsqrtf(s2[0] * (1.0f / (float)V4_HEAD_MLP_H) + 1e-5f);

    float uh = (du0 * inv_u) * u_ln_w[j] + u_ln_b[j];
    float vh = (dv0 * inv_v) * v_ln_w[j] + v_ln_b[j];
    out[(size_t)b * V4_HEAD_MLP_H + j] = silu_v4(uh) * vh;
}

__global__ __launch_bounds__(128) void k_v4_head_norm_swiglu_bwd(
    const float* __restrict__ dm1,    // [B, 128]
    const float* __restrict__ uv,     // [B, 256]
    const float* __restrict__ u_ln_w, // [128]
    const float* __restrict__ u_ln_b, // [128]
    const float* __restrict__ v_ln_w, // [128]
    const float* __restrict__ v_ln_b, // [128]
    int B,
    float* __restrict__ duv_out,      // [B, 256]
    float* __restrict__ g_u_ln_w,     // [128]
    float* __restrict__ g_u_ln_b,     // [128]
    float* __restrict__ g_v_ln_w,     // [128]
    float* __restrict__ g_v_ln_b      // [128]
) {
    int j = threadIdx.x; // 0..127
    __shared__ float s1[128];
    __shared__ float s2[128];

    float uw = u_ln_w[j], ub = u_ln_b[j];
    float vw = v_ln_w[j], vb = v_ln_b[j];
    float r_guw = 0.0f, r_gub = 0.0f, r_gvw = 0.0f, r_gvb = 0.0f;

    for (int b = blockIdx.x; b < B; b += gridDim.x) {
        const float* uvb = uv + (size_t)b * (2 * V4_HEAD_MLP_H);
        float u = uvb[j];
        float v = uvb[V4_HEAD_MLP_H + j];

        s1[j] = u;
        s2[j] = v;
        __syncthreads();
        for (int off = 64; off > 0; off >>= 1) {
            if (j < off) { s1[j] += s1[j + off]; s2[j] += s2[j + off]; }
            __syncthreads();
        }
        float mu = s1[0] * (1.0f / (float)V4_HEAD_MLP_H);
        float mv = s2[0] * (1.0f / (float)V4_HEAD_MLP_H);
        __syncthreads();

        float du0 = u - mu;
        float dv0 = v - mv;
        s1[j] = du0 * du0;
        s2[j] = dv0 * dv0;
        __syncthreads();
        for (int off = 64; off > 0; off >>= 1) {
            if (j < off) { s1[j] += s1[j + off]; s2[j] += s2[j + off]; }
            __syncthreads();
        }
        float inv_u = rsqrtf(s1[0] * (1.0f / (float)V4_HEAD_MLP_H) + 1e-5f);
        float inv_v = rsqrtf(s2[0] * (1.0f / (float)V4_HEAD_MLP_H) + 1e-5f);
        __syncthreads();

        float un = du0 * inv_u;
        float vn = dv0 * inv_v;
        float uh = un * uw + ub;
        float vh = vn * vw + vb;

        float g = dm1[(size_t)b * V4_HEAD_MLP_H + j];
        float duh = g * vh * dsilu_v4(uh);
        float dvh = g * silu_v4(uh);
        r_guw += duh * un;
        r_gub += duh;
        r_gvw += dvh * vn;
        r_gvb += dvh;

        float du_n = duh * uw;
        s1[j] = du_n;
        s2[j] = du_n * un;
        __syncthreads();
        for (int off = 64; off > 0; off >>= 1) {
            if (j < off) { s1[j] += s1[j + off]; s2[j] += s2[j + off]; }
            __syncthreads();
        }
        float mu1 = s1[0] * (1.0f / (float)V4_HEAD_MLP_H);
        float mu2 = s2[0] * (1.0f / (float)V4_HEAD_MLP_H);
        float* duvb = duv_out + (size_t)b * (2 * V4_HEAD_MLP_H);
        duvb[j] = (du_n - mu1 - un * mu2) * inv_u;
        __syncthreads();

        float dv_n = dvh * vw;
        s1[j] = dv_n;
        s2[j] = dv_n * vn;
        __syncthreads();
        for (int off = 64; off > 0; off >>= 1) {
            if (j < off) { s1[j] += s1[j + off]; s2[j] += s2[j + off]; }
            __syncthreads();
        }
        float mv1 = s1[0] * (1.0f / (float)V4_HEAD_MLP_H);
        float mv2 = s2[0] * (1.0f / (float)V4_HEAD_MLP_H);
        duvb[V4_HEAD_MLP_H + j] = (dv_n - mv1 - vn * mv2) * inv_v;
        __syncthreads();
    }

    atomicAdd(&g_u_ln_w[j], r_guw);
    atomicAdd(&g_u_ln_b[j], r_gub);
    atomicAdd(&g_v_ln_w[j], r_gvw);
    atomicAdd(&g_v_ln_b[j], r_gvb);
}

__global__ void k_v4_head_pos_silu_fwd(
    const float* __restrict__ z,
    const float* __restrict__ pos_b,
    int B,
    float* __restrict__ pre_out,
    float* __restrict__ y_out
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)B * 64 * V4_HEAD_C;
    if (idx >= tot) return;
    int hc = (int)(idx % V4_HEAD_C);
    int sq = (int)((idx / V4_HEAD_C) % 64);
    int t = (int)c_v4_sq_type[sq];
    float pre = z[idx] + pos_b[t * V4_HEAD_C + hc];
    pre_out[idx] = pre;
    y_out[idx] = silu_v4(pre);
}

// Low-contention head pos SiLU backward: grid = min(B, 32), block = 256 (320-elem LDS accum)
__global__ __launch_bounds__(256) void k_v4_head_pos_silu_bwd(
    const float* __restrict__ dy,
    const float* __restrict__ pre,
    int B,
    float* __restrict__ dz_out,
    float* __restrict__ g_pos_b
) {
    __shared__ float s_pb[V4_N_SQ_TYPES * V4_HEAD_C];
    for (int i = threadIdx.x; i < V4_N_SQ_TYPES * V4_HEAD_C; i += 256) s_pb[i] = 0.0f;
    __syncthreads();

    for (int b = blockIdx.x; b < B; b += gridDim.x) {
        size_t base = (size_t)b * 64 * V4_HEAD_C;
        for (int k = threadIdx.x; k < 64 * V4_HEAD_C; k += 256) {
            int hc = k & (V4_HEAD_C - 1);
            int sq = k >> 5;
            int t = (int)c_v4_sq_type[sq];
            float g = dy[base + k] * dsilu_v4(pre[base + k]);
            dz_out[base + k] = g;
            atomicAdd(&s_pb[t * V4_HEAD_C + hc], g);
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < V4_N_SQ_TYPES * V4_HEAD_C; i += 256) {
        if (s_pb[i] != 0.0f) atomicAdd(&g_pos_b[i], s_pb[i]);
    }
}


// ---------------------------------------------------------------------------
// Anti-Collapse D4-Invariant Head:
//   10-orbit [Mean(320), Max(320)] + AvgPool(C) + Global(128)
//   -> 4x Per-Branch Centered LayerNorm (no bias) -> SwiGLU(128) -> Linear(1)
// ---------------------------------------------------------------------------

__global__ __launch_bounds__(256) void k_v4_head_pool_fwd(
    const float* __restrict__ hc_act,    // [B, 64, 32]
    const float* __restrict__ x_ln,      // [B, 64, C]
    const float* __restrict__ g,         // [B, 128]
    int B, int C,
    float*   __restrict__ head_in_out,   // [B, 640 + C + 128]
    uint8_t* __restrict__ argmax_out     // [B, 320] (nullable for infer)
) {
    int b = blockIdx.x;
    if (b >= B) return;
    int tid = threadIdx.x;
    int H_IN = 640 + C + V4_G_DIM;
    float* dst = head_in_out + (size_t)b * H_IN;

    const float* hcb = hc_act + (size_t)b * 64 * V4_HEAD_C;
    for (int k = tid; k < 320; k += 256) {
        int t = k / V4_HEAD_C;
        int hc = k % V4_HEAD_C;
        float sum = 0.0f;
        float mx = -1e30f;
        uint8_t best_sq = 0;
        for (int sq = 0; sq < 64; ++sq) {
            if ((int)c_v4_sq_type[sq] == t) {
                float v = hcb[sq * V4_HEAD_C + hc];
                sum += v;
                if (v > mx) { mx = v; best_sq = (uint8_t)sq; }
            }
        }
        dst[k] = sum / (float)c_v4_sq_type_cnt[t];
        dst[320 + k] = mx;
        if (argmax_out) argmax_out[(size_t)b * 320 + k] = best_sq;
    }

    const float* xb = x_ln + (size_t)b * 64 * C;
    for (int c = tid; c < C; c += 256) {
        float sum = 0.0f;
        for (int sq = 0; sq < 64; ++sq) sum += xb[sq * C + c];
        dst[640 + c] = sum * (1.0f / 64.0f);
    }

    const float* gb = g + (size_t)b * V4_G_DIM;
    for (int i = tid; i < V4_G_DIM; i += 256) {
        dst[640 + C + i] = gb[i];
    }
}

__global__ __launch_bounds__(256) void k_v4_head_pool_bwd(
    const float*   __restrict__ dhead_in,    // [B, 640 + C + 128]
    const uint8_t* __restrict__ argmax_in,   // [B, 320]
    int B, int C,
    float* __restrict__ dhc_act_out,         // [B, 64, 32]
    float* __restrict__ dx_ln_out,           // [B, 64, C] (accumulated!)
    float* __restrict__ dg_out               // [B, 128]   (accumulated!)
) {
    int b = blockIdx.x;
    if (b >= B) return;
    int tid = threadIdx.x;
    int H_IN = 640 + C + V4_G_DIM;
    const float* dh = dhead_in + (size_t)b * H_IN;

    float* dhcb = dhc_act_out + (size_t)b * 64 * V4_HEAD_C;
    for (int k = tid; k < 64 * V4_HEAD_C; k += 256) {
        int sq = k / V4_HEAD_C;
        int hc = k % V4_HEAD_C;
        int t = (int)c_v4_sq_type[sq];
        dhcb[k] = dh[t * V4_HEAD_C + hc] / (float)c_v4_sq_type_cnt[t];
    }
    __syncthreads();
    const uint8_t* am = argmax_in + (size_t)b * 320;
    for (int k = tid; k < 320; k += 256) {
        int hc = k % V4_HEAD_C;
        int sq = (int)am[k];
        dhcb[sq * V4_HEAD_C + hc] += dh[320 + k]; // distinct (sq, hc) per k -> no race!
    }

    float* dxb = dx_ln_out + (size_t)b * 64 * C;
    for (int k = tid; k < 64 * C; k += 256) {
        int c = k % C;
        dxb[k] += dh[640 + c] * (1.0f / 64.0f);
    }

    float* dgb = dg_out + (size_t)b * V4_G_DIM;
    for (int i = tid; i < V4_G_DIM; i += 256) {
        dgb[i] += dh[640 + C + i];
    }
}

// Per-Branch Centered LayerNorm (no bias) across 4 slices:
//   [0, 320), [320, 640), [640, 640+C), [640+C, 640+C+128)
__global__ __launch_bounds__(256) void k_v4_head_norm_fwd(
    const float* __restrict__ x,
    const float* __restrict__ w,
    int B, int C,
    float* __restrict__ y_out
) {
    int b = blockIdx.x;
    if (b >= B) return;
    int tid = threadIdx.x;
    int H_IN = 640 + C + V4_G_DIM;
    const float* xb = x + (size_t)b * H_IN;
    float* yb = y_out + (size_t)b * H_IN;

    int offs[4] = {0, 320, 640, 640 + C};
    int lens[4] = {320, 320, C, V4_G_DIM};
    __shared__ float s_s[256];

    for (int seg = 0; seg < 4; ++seg) {
        int off = offs[seg], D = lens[seg];
        float sum = 0.0f;
        for (int i = tid; i < D; i += 256) sum += xb[off + i];
        s_s[tid] = sum;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) { if (tid < s) s_s[tid] += s_s[tid + s]; __syncthreads(); }
        float mean = s_s[0] / (float)D;

        float vs = 0.0f;
        for (int i = tid; i < D; i += 256) { float d = xb[off + i] - mean; vs += d * d; }
        s_s[tid] = vs;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) { if (tid < s) s_s[tid] += s_s[tid + s]; __syncthreads(); }
        float inv_std = rsqrtf(s_s[0] / (float)D + 1e-5f);

        for (int i = tid; i < D; i += 256) {
            yb[off + i] = ((xb[off + i] - mean) * inv_std) * w[off + i];
        }
        __syncthreads();
    }
}

__global__ __launch_bounds__(256) void k_v4_head_norm_bwd(
    const float* __restrict__ dy,
    const float* __restrict__ x,
    const float* __restrict__ w,
    int B, int C,
    float* __restrict__ dx_out,
    float* __restrict__ g_w
) {
    int tid = threadIdx.x;
    int H_IN = 640 + C + V4_G_DIM;
    int offs[4] = {0, 320, 640, 640 + C};
    int lens[4] = {320, 320, C, V4_G_DIM};

    __shared__ float s1[256];
    __shared__ float s2[256];
    __shared__ float s_gw[1280]; // H_IN <= 1280 (for C <= 512)
    for (int i = tid; i < H_IN; i += 256) s_gw[i] = 0.0f;
    __syncthreads();

    for (int b = blockIdx.x; b < B; b += gridDim.x) {
        const float* xb  = x  + (size_t)b * H_IN;
        const float* dyb = dy + (size_t)b * H_IN;
        float* dxb = dx_out + (size_t)b * H_IN;

        for (int seg = 0; seg < 4; ++seg) {
            int off = offs[seg], D = lens[seg];
            float sum = 0.0f;
            for (int i = tid; i < D; i += 256) sum += xb[off + i];
            s1[tid] = sum;
            __syncthreads();
            for (int s = 128; s > 0; s >>= 1) { if (tid < s) s1[tid] += s1[tid + s]; __syncthreads(); }
            float mean = s1[0] / (float)D;

            float vs = 0.0f;
            for (int i = tid; i < D; i += 256) { float d = xb[off + i] - mean; vs += d * d; }
            s1[tid] = vs;
            __syncthreads();
            for (int s = 128; s > 0; s >>= 1) { if (tid < s) s1[tid] += s1[tid + s]; __syncthreads(); }
            float inv_std = rsqrtf(s1[0] / (float)D + 1e-5f);

            float u_sum = 0.0f, uxn_sum = 0.0f;
            for (int i = tid; i < D; i += 256) {
                float xn = (xb[off + i] - mean) * inv_std;
                float u = dyb[off + i] * w[off + i];
                u_sum += u;
                uxn_sum += u * xn;
            }
            s1[tid] = u_sum;
            s2[tid] = uxn_sum;
            __syncthreads();
            for (int s = 128; s > 0; s >>= 1) {
                if (tid < s) { s1[tid] += s1[tid + s]; s2[tid] += s2[tid + s]; }
                __syncthreads();
            }
            float m1 = s1[0] / (float)D;
            float m2 = s2[0] / (float)D;

            for (int i = tid; i < D; i += 256) {
                float xn = (xb[off + i] - mean) * inv_std;
                s_gw[off + i] += dyb[off + i] * xn;
                dxb[off + i] = (dyb[off + i] * w[off + i] - m1 - xn * m2) * inv_std;
            }
            __syncthreads();
        }
    }
    for (int i = tid; i < H_IN; i += 256) {
        if (s_gw[i] != 0.0f) atomicAdd(&g_w[i], s_gw[i]);
    }
}

__global__ void k_v4_huber_bwd(
    const float* __restrict__ pred,
    const float* __restrict__ target,
    int B, float delta,
    float* __restrict__ dpred,
    float* __restrict__ loss_sum,
    float* __restrict__ mae_sum
) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    float diff = pred[b] - target[b];
    float ad = fabsf(diff);
    float loss, grad;
    if (ad <= delta) {
        loss = 0.5f * diff * diff;
        grad = diff;
    } else {
        loss = delta * (ad - 0.5f * delta);
        grad = (diff > 0.0f) ? delta : -delta;
    }
    dpred[b] = grad / (float)B;
    atomicAdd(loss_sum, loss);
    atomicAdd(mae_sum, ad);
}

__global__ void k_v4_adamw(
    float* __restrict__ w,
    const float* __restrict__ g,
    float* __restrict__ m,
    float* __restrict__ v,
    size_t n,
    float lr, float wd, float bc1, float bc2
) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float gi = g[i];
    float mi = 0.9f * m[i] + 0.1f * gi;
    float vi = 0.999f * v[i] + 0.001f * gi * gi;
    m[i] = mi;
    v[i] = vi;
    float mhat = mi * bc1;
    float vhat = vi * bc2;
    float wi = w[i];
    wi -= lr * (mhat / (sqrtf(vhat) + 1e-8f) + wd * wi);
    w[i] = wi;
}


// ---------------------------------------------------------------------------
// Context & Parameter Management
// ---------------------------------------------------------------------------

struct V4Param {
    std::string name;
    float* w = nullptr;
    float* g = nullptr;
    float* m = nullptr;
    float* v = nullptr;
    size_t n = 0;
    bool is_emb = false;
    float wd = 0.0f;
};

struct V4BlockParams {
    bool is_attn = false;
    V4Param ln1_w, ln1_b, film1_w, film1_b;
    V4Param w_3x3, w_axis, w_diag, sp_merge_w, sp_merge_b;
    V4Param qkv_w, qkv_b, rpe, attn_log_scale, attn_o_w, attn_o_b;
    V4Param ls1;
    V4Param ln2_w, ln2_b, film2_w, film2_b;
    V4Param mlp_in_w, mlp_in_b, mlp_out_w, mlp_out_b;
    V4Param ls2;
};

struct V4Ctx {
    int max_b = 0;
    int c_emb = 32;
    int c = 256;
    int n_blocks = 10;
    int n_heads = 8;
    int d_head = 32;
    int n_pairs = 0;
    int head_in_dim = 0;
    bool use_bf16 = true;
    uint64_t step = 0;

    rocblas_handle blas = nullptr;
    uint32_t* d_canon_lut = nullptr;

    V4Param table_w, emp_emb;
    V4Param stem_w, stem_pos_emb, stem_ln_w, stem_ln_b;
    V4Param g1_w, g1_b, g2_w, g2_b, g_ln_w;
    V4BlockParams blk[V4_MAX_BLOCKS];
    V4Param head_ln_w, head_ln_b, head_c1_w, head_c1_pos_b, head_c2_w, head_pos_b;
    V4Param head_norm_w, head_m1_w, head_u_ln_w, head_u_ln_b, head_v_ln_w, head_v_ln_b;
    V4Param head_m2_w, head_skip_w, head_m2_b;
    std::vector<V4Param*> all_params;

    uint64_t* d_player = nullptr;
    uint64_t* d_opponent = nullptr;
    uint8_t*  d_sym = nullptr;
    float*    d_target = nullptr;
    int32_t*  d_pat_base = nullptr;
    uint8_t*  d_pat_flags = nullptr;
    float*    d_g_scalars = nullptr;
    int32_t*  d_emp = nullptr;

    float* d_x_emb = nullptr;
    float* d_stem_in = nullptr;
    float* d_stem_z = nullptr;
    float* d_stem_ln = nullptr;
    float* d_g_in = nullptr;
    float* d_g1_uv = nullptr;
    float* d_g1 = nullptr;
    float* d_g2_z = nullptr;
    float* d_g = nullptr;

    float* d_x[V4_MAX_BLOCKS + 1] = {};
    float* d_x_mid[V4_MAX_BLOCKS] = {};
    float* d_gamma1[V4_MAX_BLOCKS] = {};
    float* d_gamma2[V4_MAX_BLOCKS] = {};
    float* d_ln1_out[V4_MAX_BLOCKS] = {};
    float* d_ln2_out[V4_MAX_BLOCKS] = {};
    float* d_y_row[V4_MAX_BLOCKS] = {};
    float* d_y_col[V4_MAX_BLOCKS] = {};
    float* d_y_d1[V4_MAX_BLOCKS] = {};
    float* d_y_d2[V4_MAX_BLOCKS] = {};
    float* d_sp5[V4_MAX_BLOCKS] = {};
    float* d_qkv[V4_MAX_BLOCKS] = {};
    float* d_attn_p[V4_MAX_BLOCKS] = {};
    float* d_attn_o[V4_MAX_BLOCKS] = {};
    float* d_sub1_z[V4_MAX_BLOCKS] = {};
    float* d_uv[V4_MAX_BLOCKS] = {};
    float* d_sw[V4_MAX_BLOCKS] = {};
    float* d_sub2_z[V4_MAX_BLOCKS] = {};

    float*   d_head_xln = nullptr;
    float*   d_head_c1_uv = nullptr;
    float*   d_head_c1_act = nullptr;
    float*   d_head_cz = nullptr;
    float*   d_head_cpre = nullptr;
    float*   d_head_cact = nullptr;
    float*   d_head_in = nullptr;
    uint8_t* d_head_argmax = nullptr;
    float*   d_head_norm = nullptr;
    float*   d_head_m1_uv = nullptr;
    float*   d_head_m1 = nullptr;
    float*   d_pred = nullptr;

    float* d_dpred = nullptr;
    float* d_dm1 = nullptr;
    float* d_dm1_uv = nullptr;
    float* d_dnorm = nullptr;
    float* d_dhead_in = nullptr;
    float* d_dhc_act = nullptr;
    float* d_dhc_z = nullptr;
    float* d_dhc1_act = nullptr;
    float* d_dhc1_uv = nullptr;
    float* d_dx_a = nullptr;
    float* d_dx_b = nullptr;
    float* d_dsub = nullptr;
    float* d_dsw = nullptr;
    float* d_duv = nullptr;
    float* d_dsp5_or_qkv = nullptr;
    float* d_dS = nullptr;
    float* d_dgamma = nullptr;
    float* d_dg = nullptr;
    float* d_dg2_z = nullptr;
    float* d_dg1 = nullptr;
    float* d_dg1_uv = nullptr;
    float* d_dg_in = nullptr;
    float* d_dstem_in = nullptr;
    float* d_dx_emb = nullptr;
    float* d_loss_sum = nullptr;
    float* d_mae_sum = nullptr;
};

static void alloc_v4_param(V4Ctx* ctx, V4Param& p, const std::string& name, size_t n,
                           bool is_emb, float wd) {
    p.name = name;
    p.n = n;
    p.is_emb = is_emb;
    p.wd = wd;
    HIP_CHECK(hipMalloc(&p.w, n * sizeof(float)));
    HIP_CHECK(hipMalloc(&p.g, n * sizeof(float)));
    HIP_CHECK(hipMalloc(&p.m, n * sizeof(float)));
    HIP_CHECK(hipMalloc(&p.v, n * sizeof(float)));
    HIP_CHECK(hipMemset(p.g, 0, n * sizeof(float)));
    HIP_CHECK(hipMemset(p.m, 0, n * sizeof(float)));
    HIP_CHECK(hipMemset(p.v, 0, n * sizeof(float)));
    ctx->all_params.push_back(&p);
}

static void free_v4_param(V4Param& p) {
    if (p.w) hipFree(p.w);
    if (p.g) hipFree(p.g);
    if (p.m) hipFree(p.m);
    if (p.v) hipFree(p.v);
    p.w = p.g = p.m = p.v = nullptr;
}

static uint64_t v4_xorshift64(uint64_t& s) {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return s;
}

static float v4_rand_normal(uint64_t& s) {
    float u1 = fmaxf((float)((v4_xorshift64(s) >> 11) * (1.0 / 9007199254740992.0)), 1e-7f);
    float u2 = (float)((v4_xorshift64(s) >> 11) * (1.0 / 9007199254740992.0));
    return sqrtf(-2.0f * logf(u1)) * cosf(6.28318530718f * u2);
}

static void init_v4_param(V4Param& p, float std, float val, bool const_fill, uint64_t& rng) {
    std::vector<float> h(p.n);
    if (const_fill) std::fill(h.begin(), h.end(), val);
    else for (size_t i = 0; i < p.n; ++i) h[i] = v4_rand_normal(rng) * std;
    HIP_CHECK(hipMemcpy(p.w, h.data(), p.n * sizeof(float), hipMemcpyHostToDevice));
}

// ---------------------------------------------------------------------------
// Forward & Backward Passes
// ---------------------------------------------------------------------------

static void v4_forward_gpu(V4Ctx* ctx, int B, bool use_sym, bool for_train) {
    const int C = ctx->c;
    const int M64 = B * 64;
    const int grd_ln = (M64 + 7) / 8;
    const bool bf16 = ctx->use_bf16;
    const int blk = 256;

    // 1. Extract canonical features + 14 D4-invariant global scalars
    k_v4_extract<<<B, 64>>>(
        ctx->d_player, ctx->d_opponent, use_sym ? ctx->d_sym : nullptr,
        ctx->d_canon_lut, B,
        ctx->d_pat_base, ctx->d_pat_flags, ctx->d_g_scalars, ctx->d_emp
    );

    // 2. D4-shared table lookup -> [B, 64, C_emb]
    k_v4_table_fwd<<<B, 256>>>(ctx->d_pat_base, ctx->d_pat_flags, ctx->table_w.w, B, ctx->c_emb, ctx->d_x_emb);

    // 3. D4-isotropic 3x3 Stem + Post-LN pos_emb -> [B, 64, C]
    {
        int tot = M64 * ctx->c_emb;
        k_v4_stem_prep_fwd<<<(tot + blk - 1) / blk, blk>>>(ctx->d_x_emb, B, ctx->c_emb, ctx->d_stem_in);
        v4_gemm(ctx->blas, false, false, M64, C, 3 * ctx->c_emb,
                ctx->d_stem_in, ctx->stem_w.w, ctx->d_stem_z, 0.0f, bf16);
        k_v4_stem_post_fwd<<<grd_ln, 256>>>(
            ctx->d_stem_z, ctx->stem_pos_emb.w, ctx->stem_ln_w.w, ctx->stem_ln_b.w,
            B, C,
            for_train ? ctx->d_stem_ln : nullptr,
            ctx->d_x[0]
        );
    }

    // 4. Dead-neuron-free Global branch (SwiGLU + Centered LN no-bias) -> [B, 128]
    {
        k_v4_g_concat_fwd<<<(B + blk - 1) / blk, blk>>>(ctx->d_g_scalars, ctx->d_emp, ctx->emp_emb.w, B, ctx->d_g_in);
        v4_gemm(ctx->blas, false, false, B, 2 * V4_G_DIM, V4_G_IN_DIM,
                ctx->d_g_in, ctx->g1_w.w, ctx->d_g1_uv, 0.0f, false);
        k_v4_swiglu_fwd<<<(B * V4_G_DIM + blk - 1) / blk, blk>>>(
            ctx->d_g1_uv, ctx->g1_b.w, B, V4_G_DIM, ctx->d_g1
        );
        v4_gemm(ctx->blas, false, false, B, V4_G_DIM, V4_G_DIM,
                ctx->d_g1, ctx->g2_w.w, ctx->d_g2_z, 0.0f, bf16);
        k_v4_add_bias_fwd<<<(B * V4_G_DIM + blk - 1) / blk, blk>>>(ctx->d_g2_z, ctx->g2_b.w, B, V4_G_DIM);
        k_v4_centered_ln_nobias_fwd<<<B, 256>>>(ctx->d_g2_z, ctx->g_ln_w.w, B, V4_G_DIM, ctx->d_g);
    }

    // 5. Hybrid Body (Spatial5-v2 on even blocks, QK-RMSNorm Self-Attention on odd blocks)
    dim3 sp_grid(B, (C + 31) / 32);
    dim3 sp_blk(32, 8);
    for (int l = 0; l < ctx->n_blocks; ++l) {
        auto& bp = ctx->blk[l];

        // Sub-block 1: Warp-Shuffle LN + FiLM(gamma)
        v4_gemm(ctx->blas, false, false, B, C, V4_G_DIM,
                ctx->d_g, bp.film1_w.w, ctx->d_gamma1[l], 0.0f, bf16);
        k_v4_add_bias_fwd<<<(B * C + blk - 1) / blk, blk>>>(ctx->d_gamma1[l], bp.film1_b.w, B, C);
        k_v4_ln_film_fwd<<<grd_ln, 256>>>(ctx->d_x[l], bp.ln1_w.w, bp.ln1_b.w, ctx->d_gamma1[l], B, C, ctx->d_ln1_out[l]);

        if (!bp.is_attn) {
            k_v4_spatial5_fwd_lds<<<sp_grid, sp_blk>>>(
                ctx->d_ln1_out[l], bp.w_3x3.w, bp.w_axis.w, bp.w_diag.w, B, C,
                for_train ? ctx->d_y_row[l] : nullptr,
                for_train ? ctx->d_y_col[l] : nullptr,
                for_train ? ctx->d_y_d1[l]  : nullptr,
                for_train ? ctx->d_y_d2[l]  : nullptr,
                ctx->d_sp5[l]
            );
            v4_gemm(ctx->blas, false, false, M64, C, 5 * C,
                    ctx->d_sp5[l], bp.sp_merge_w.w, ctx->d_sub1_z[l], 0.0f, bf16);
            k_v4_ls_res_fwd<<<(M64 * C + blk - 1) / blk, blk>>>(
                ctx->d_x[l], ctx->d_sub1_z[l], bp.sp_merge_b.w, bp.ls1.w, M64, C, ctx->d_x_mid[l]
            );
        } else {
            v4_gemm(ctx->blas, false, false, M64, 3 * C, C,
                    ctx->d_ln1_out[l], bp.qkv_w.w, ctx->d_qkv[l], 0.0f, bf16);
            k_v4_add_bias_fwd<<<((size_t)M64 * 3 * C + blk - 1) / blk, blk>>>(ctx->d_qkv[l], bp.qkv_b.w, M64, 3 * C);

            launch_v4_attn_fwd(
                ctx->d_qkv[l], bp.rpe.w, bp.attn_log_scale.w,
                B, C, ctx->n_heads, ctx->d_head, ctx->n_pairs,
                ctx->d_attn_p[l], ctx->d_attn_o[l], for_train
            );
            v4_gemm(ctx->blas, false, false, M64, C, C,
                    ctx->d_attn_o[l], bp.attn_o_w.w, ctx->d_sub1_z[l], 0.0f, bf16);
            k_v4_ls_res_fwd<<<(M64 * C + blk - 1) / blk, blk>>>(
                ctx->d_x[l], ctx->d_sub1_z[l], bp.attn_o_b.w, bp.ls1.w, M64, C, ctx->d_x_mid[l]
            );
        }

        // Sub-block 2: Warp-Shuffle LN + FiLM(gamma) + SwiGLU FFN
        v4_gemm(ctx->blas, false, false, B, C, V4_G_DIM,
                ctx->d_g, bp.film2_w.w, ctx->d_gamma2[l], 0.0f, bf16);
        k_v4_add_bias_fwd<<<(B * C + blk - 1) / blk, blk>>>(ctx->d_gamma2[l], bp.film2_b.w, B, C);
        k_v4_ln_film_fwd<<<grd_ln, 256>>>(ctx->d_x_mid[l], bp.ln2_w.w, bp.ln2_b.w, ctx->d_gamma2[l], B, C, ctx->d_ln2_out[l]);

        v4_gemm(ctx->blas, false, false, M64, 4 * C, C,
                ctx->d_ln2_out[l], bp.mlp_in_w.w, ctx->d_uv[l], 0.0f, bf16);
        k_v4_swiglu_fwd<<<((size_t)M64 * 2 * C + blk - 1) / blk, blk>>>(
            ctx->d_uv[l], bp.mlp_in_b.w, M64, 2 * C, ctx->d_sw[l]
        );
        v4_gemm(ctx->blas, false, false, M64, C, 2 * C,
                ctx->d_sw[l], bp.mlp_out_w.w, ctx->d_sub2_z[l], 0.0f, bf16);
        k_v4_ls_res_fwd<<<(M64 * C + blk - 1) / blk, blk>>>(
            ctx->d_x_mid[l], ctx->d_sub2_z[l], bp.mlp_out_b.w, bp.ls2.w, M64, C, ctx->d_x[l + 1]
        );
    }

    // 6. Anti-Collapse Dual-Path Head:
    //    2-Layer Per-Square SwiGLU (C -> 64 -> 32) -> [Mean, Max] + AvgPool + Global
    //    -> 4-Branch CenteredLN -> Pre-Gate Cross-Unit CenteredLN(128) SwiGLU + Direct Linear Skip
    k_v4_ln_fwd<<<grd_ln, 256>>>(ctx->d_x[ctx->n_blocks], ctx->head_ln_w.w, ctx->head_ln_b.w, M64, C, ctx->d_head_xln);
    v4_gemm(ctx->blas, false, false, M64, 2 * V4_HEAD_C1, C,
            ctx->d_head_xln, ctx->head_c1_w.w, ctx->d_head_c1_uv, 0.0f, bf16);
    k_v4_head_pos_swiglu_fwd<<<(M64 * V4_HEAD_C1 + blk - 1) / blk, blk>>>(
        ctx->d_head_c1_uv, ctx->head_c1_pos_b.w, B, ctx->d_head_c1_act
    );
    v4_gemm(ctx->blas, false, false, M64, V4_HEAD_C, V4_HEAD_C1,
            ctx->d_head_c1_act, ctx->head_c2_w.w, ctx->d_head_cz, 0.0f, bf16);
    k_v4_head_pos_silu_fwd<<<(M64 * V4_HEAD_C + blk - 1) / blk, blk>>>(
        ctx->d_head_cz, ctx->head_pos_b.w, B, ctx->d_head_cpre, ctx->d_head_cact
    );
    k_v4_head_pool_fwd<<<B, 256>>>(
        ctx->d_head_cact, ctx->d_head_xln, ctx->d_g, B, C,
        ctx->d_head_in, for_train ? ctx->d_head_argmax : nullptr
    );
    k_v4_head_norm_fwd<<<B, 256>>>(ctx->d_head_in, ctx->head_norm_w.w, B, C, ctx->d_head_norm);

    v4_gemm(ctx->blas, false, false, B, 2 * V4_HEAD_MLP_H, ctx->head_in_dim,
            ctx->d_head_norm, ctx->head_m1_w.w, ctx->d_head_m1_uv, 0.0f, bf16);
    k_v4_head_norm_swiglu_fwd<<<B, V4_HEAD_MLP_H>>>(
        ctx->d_head_m1_uv, ctx->head_u_ln_w.w, ctx->head_u_ln_b.w,
        ctx->head_v_ln_w.w, ctx->head_v_ln_b.w, B, ctx->d_head_m1
    );
    v4_gemm(ctx->blas, false, false, B, 1, V4_HEAD_MLP_H,
            ctx->d_head_m1, ctx->head_m2_w.w, ctx->d_pred, 0.0f, false);
    v4_gemm(ctx->blas, false, false, B, 1, ctx->head_in_dim,
            ctx->d_head_norm, ctx->head_skip_w.w, ctx->d_pred, 1.0f, false);
    k_v4_add_bias_fwd<<<(B + blk - 1) / blk, blk>>>(ctx->d_pred, ctx->head_m2_b.w, B, 1);
}

static void v4_backward_gpu(V4Ctx* ctx, int B, float huber_delta) {
    const int C = ctx->c;
    const int M64 = B * 64;
    const int grd_ln = (M64 + 7) / 8;
    const bool bf16 = ctx->use_bf16;
    const int blk = 256;

    for (auto* p : ctx->all_params) {
        HIP_CHECK(hipMemsetAsync(p->g, 0, p->n * sizeof(float)));
    }
    HIP_CHECK(hipMemsetAsync(ctx->d_loss_sum, 0, sizeof(float)));
    HIP_CHECK(hipMemsetAsync(ctx->d_mae_sum, 0, sizeof(float)));
    HIP_CHECK(hipMemsetAsync(ctx->d_dg, 0, (size_t)B * V4_G_DIM * sizeof(float)));

    // 1. Huber loss backward
    k_v4_huber_bwd<<<(B + blk - 1) / blk, blk>>>(
        ctx->d_pred, ctx->d_target, B, huber_delta,
        ctx->d_dpred, ctx->d_loss_sum, ctx->d_mae_sum
    );

    const int grd_ln_bwd = std::min(grd_ln, 64);
    const int grd_film_bwd = std::min(B, 64);
    dim3 red_blk(32, 8);
    dim3 ls_grid((C + 31) / 32, std::min(M64, 64));
    dim3 sw_grid((2 * C + 31) / 32, std::min(M64, 64));
    dim3 fb_grid((C + 31) / 32, std::min(B, 32));
    dim3 qb_grid((3 * C + 31) / 32, std::min(M64, 64));

    // 2. Dual-Path Head backward
    {
        dim3 gb2(1, std::min(B, 32));
        k_v4_bias_bwd<<<gb2, red_blk>>>(ctx->d_dpred, B, 1, ctx->head_m2_b.g);
    }
    v4_gemm(ctx->blas, true, false, V4_HEAD_MLP_H, 1, B,
            ctx->d_head_m1, ctx->d_dpred, ctx->head_m2_w.g, 0.0f, false);
    v4_gemm(ctx->blas, false, true, B, V4_HEAD_MLP_H, 1,
            ctx->d_dpred, ctx->head_m2_w.w, ctx->d_dm1, 0.0f, false);

    // Direct linear skip backward (initializes d_dnorm with beta=0.0f)
    v4_gemm(ctx->blas, true, false, ctx->head_in_dim, 1, B,
            ctx->d_head_norm, ctx->d_dpred, ctx->head_skip_w.g, 0.0f, false);
    v4_gemm(ctx->blas, false, true, B, ctx->head_in_dim, 1,
            ctx->d_dpred, ctx->head_skip_w.w, ctx->d_dnorm, 0.0f, false);

    k_v4_head_norm_swiglu_bwd<<<std::min(B, 32), V4_HEAD_MLP_H>>>(
        ctx->d_dm1, ctx->d_head_m1_uv,
        ctx->head_u_ln_w.w, ctx->head_u_ln_b.w, ctx->head_v_ln_w.w, ctx->head_v_ln_b.w,
        B, ctx->d_dm1_uv,
        ctx->head_u_ln_w.g, ctx->head_u_ln_b.g, ctx->head_v_ln_w.g, ctx->head_v_ln_b.g
    );
    v4_gemm(ctx->blas, true, false, ctx->head_in_dim, 2 * V4_HEAD_MLP_H, B,
            ctx->d_head_norm, ctx->d_dm1_uv, ctx->head_m1_w.g, 0.0f, bf16, true);
    v4_gemm(ctx->blas, false, true, B, ctx->head_in_dim, 2 * V4_HEAD_MLP_H,
            ctx->d_dm1_uv, ctx->head_m1_w.w, ctx->d_dnorm, 1.0f, bf16);

    k_v4_head_norm_bwd<<<std::min(B, 32), 256>>>(
        ctx->d_dnorm, ctx->d_head_in, ctx->head_norm_w.w, B, C,
        ctx->d_dhead_in, ctx->head_norm_w.g
    );

    HIP_CHECK(hipMemsetAsync(ctx->d_dx_a, 0, (size_t)M64 * C * sizeof(float)));
    k_v4_head_pool_bwd<<<B, 256>>>(
        ctx->d_dhead_in, ctx->d_head_argmax, B, C,
        ctx->d_dhc_act, ctx->d_dx_a, ctx->d_dg
    );
    k_v4_head_pos_silu_bwd<<<std::min(B, 32), 256>>>(
        ctx->d_dhc_act, ctx->d_head_cpre, B, ctx->d_dhc_z, ctx->head_pos_b.g
    );
    v4_gemm(ctx->blas, true, false, V4_HEAD_C1, V4_HEAD_C, M64,
            ctx->d_head_c1_act, ctx->d_dhc_z, ctx->head_c2_w.g, 0.0f, bf16, true);
    v4_gemm(ctx->blas, false, true, M64, V4_HEAD_C1, V4_HEAD_C,
            ctx->d_dhc_z, ctx->head_c2_w.w, ctx->d_dhc1_act, 0.0f, bf16);
    k_v4_head_pos_swiglu_bwd<<<std::min(B, 32), 256>>>(
        ctx->d_dhc1_act, ctx->d_head_c1_uv, ctx->head_c1_pos_b.w, B,
        ctx->d_dhc1_uv, ctx->head_c1_pos_b.g
    );
    v4_gemm(ctx->blas, true, false, C, 2 * V4_HEAD_C1, M64,
            ctx->d_head_xln, ctx->d_dhc1_uv, ctx->head_c1_w.g, 0.0f, bf16, true);
    v4_gemm(ctx->blas, false, true, M64, C, 2 * V4_HEAD_C1,
            ctx->d_dhc1_uv, ctx->head_c1_w.w, ctx->d_dx_a, 1.0f, bf16);

    k_v4_ln_bwd<<<grd_ln_bwd, 256>>>(
        ctx->d_dx_a, ctx->d_x[ctx->n_blocks], ctx->head_ln_w.w, M64, C,
        ctx->d_dx_b, ctx->head_ln_w.g, ctx->head_ln_b.g
    );
    float* cur_dx = ctx->d_dx_b;
    float* nxt_dx = ctx->d_dx_a;

    // 3. Body blocks backward
    dim3 sp_dx_grid(std::min(B, 32), (C + 31) / 32);
    dim3 sp_blk(32, 8);
    dim3 sp_wa_grid((256 * C + 255) / 256, std::min(B, 16));
    dim3 sp_wd_grid((V4_DIAG_TOTAL * C + 255) / 256, std::min(B, 16));

    for (int l = ctx->n_blocks - 1; l >= 0; --l) {
        auto& bp = ctx->blk[l];

        // Sub-block 2 (SwiGLU FFN) backward
        k_v4_ls_res_bwd<<<ls_grid, red_blk>>>(
            cur_dx, ctx->d_sub2_z[l], bp.mlp_out_b.w, bp.ls2.w, M64, C,
            nxt_dx, ctx->d_dsub, bp.mlp_out_b.g, bp.ls2.g
        );
        v4_gemm(ctx->blas, true, false, 2 * C, C, M64,
                ctx->d_sw[l], ctx->d_dsub, bp.mlp_out_w.g, 0.0f, bf16, true);
        v4_gemm(ctx->blas, false, true, M64, 2 * C, C,
                ctx->d_dsub, bp.mlp_out_w.w, ctx->d_dsw, 0.0f, bf16);
        k_v4_swiglu_bwd<<<sw_grid, red_blk>>>(
            ctx->d_dsw, ctx->d_uv[l], bp.mlp_in_b.w, M64, 2 * C, ctx->d_duv, bp.mlp_in_b.g
        );
        v4_gemm(ctx->blas, true, false, C, 4 * C, M64,
                ctx->d_ln2_out[l], ctx->d_duv, bp.mlp_in_w.g, 0.0f, bf16, true);
        v4_gemm(ctx->blas, false, true, M64, C, 4 * C,
                ctx->d_duv, bp.mlp_in_w.w, ctx->d_dsub, 0.0f, bf16);

        k_v4_ln_film_bwd<<<grd_film_bwd, 256>>>(
            ctx->d_dsub, ctx->d_x_mid[l], bp.ln2_w.w, bp.ln2_b.w, ctx->d_gamma2[l], B, C,
            nxt_dx, bp.ln2_w.g, bp.ln2_b.g, ctx->d_dgamma
        );
        k_v4_bias_bwd<<<fb_grid, red_blk>>>(ctx->d_dgamma, B, C, bp.film2_b.g);
        v4_gemm(ctx->blas, true, false, V4_G_DIM, C, B,
                ctx->d_g, ctx->d_dgamma, bp.film2_w.g, 0.0f, bf16, true);
        v4_gemm(ctx->blas, false, true, B, V4_G_DIM, C,
                ctx->d_dgamma, bp.film2_w.w, ctx->d_dg, 1.0f, bf16);

        std::swap(cur_dx, nxt_dx);

        // Sub-block 1 (Spatial5-v2 or QK-RMSNorm Self-Attention) backward
        if (!bp.is_attn) {
            k_v4_ls_res_bwd<<<ls_grid, red_blk>>>(
                cur_dx, ctx->d_sub1_z[l], bp.sp_merge_b.w, bp.ls1.w, M64, C,
                nxt_dx, ctx->d_dsub, bp.sp_merge_b.g, bp.ls1.g
            );
            v4_gemm(ctx->blas, true, false, 5 * C, C, M64,
                    ctx->d_sp5[l], ctx->d_dsub, bp.sp_merge_w.g, 0.0f, bf16, true);
            v4_gemm(ctx->blas, false, true, M64, 5 * C, C,
                    ctx->d_dsub, bp.sp_merge_w.w, ctx->d_dsp5_or_qkv, 0.0f, bf16);
            k_v4_spatial5_bwd_dx_lds<<<sp_dx_grid, sp_blk>>>(
                ctx->d_dsp5_or_qkv, ctx->d_ln1_out[l],
                ctx->d_y_row[l], ctx->d_y_col[l], ctx->d_y_d1[l], ctx->d_y_d2[l],
                bp.w_3x3.w, bp.w_axis.w, bp.w_diag.w, B, C,
                ctx->d_dsub, bp.w_3x3.g
            );
            k_v4_spatial5_bwd_waxis<<<sp_wa_grid, 256>>>(
                ctx->d_dsp5_or_qkv, ctx->d_ln1_out[l], ctx->d_y_row[l], ctx->d_y_col[l],
                B, C, bp.w_axis.g
            );
            k_v4_spatial5_bwd_wdiag<<<sp_wd_grid, 256>>>(
                ctx->d_dsp5_or_qkv, ctx->d_ln1_out[l], ctx->d_y_d1[l], ctx->d_y_d2[l],
                B, C, bp.w_diag.g
            );
        } else {
            k_v4_ls_res_bwd<<<ls_grid, red_blk>>>(
                cur_dx, ctx->d_sub1_z[l], bp.attn_o_b.w, bp.ls1.w, M64, C,
                nxt_dx, ctx->d_dsub, bp.attn_o_b.g, bp.ls1.g
            );
            v4_gemm(ctx->blas, true, false, C, C, M64,
                    ctx->d_attn_o[l], ctx->d_dsub, bp.attn_o_w.g, 0.0f, bf16, true);
            v4_gemm(ctx->blas, false, true, M64, C, C,
                    ctx->d_dsub, bp.attn_o_w.w, ctx->d_dsw, 0.0f, bf16);

            launch_v4_attn_bwd(
                ctx->d_qkv[l], bp.attn_log_scale.w, ctx->d_attn_o[l], ctx->d_dsw, ctx->d_attn_p[l],
                B, C, ctx->n_heads, ctx->d_head, ctx->n_pairs,
                ctx->d_dS, ctx->d_dsp5_or_qkv, bp.rpe.g, bp.attn_log_scale.g
            );
            k_v4_bias_bwd<<<qb_grid, red_blk>>>(ctx->d_dsp5_or_qkv, M64, 3 * C, bp.qkv_b.g);
            v4_gemm(ctx->blas, true, false, C, 3 * C, M64,
                    ctx->d_ln1_out[l], ctx->d_dsp5_or_qkv, bp.qkv_w.g, 0.0f, bf16, true);
            v4_gemm(ctx->blas, false, true, M64, C, 3 * C,
                    ctx->d_dsp5_or_qkv, bp.qkv_w.w, ctx->d_dsub, 0.0f, bf16);
        }

        k_v4_ln_film_bwd<<<grd_film_bwd, 256>>>(
            ctx->d_dsub, ctx->d_x[l], bp.ln1_w.w, bp.ln1_b.w, ctx->d_gamma1[l], B, C,
            nxt_dx, bp.ln1_w.g, bp.ln1_b.g, ctx->d_dgamma
        );
        k_v4_bias_bwd<<<fb_grid, red_blk>>>(ctx->d_dgamma, B, C, bp.film1_b.g);
        v4_gemm(ctx->blas, true, false, V4_G_DIM, C, B,
                ctx->d_g, ctx->d_dgamma, bp.film1_w.g, 0.0f, bf16, true);
        v4_gemm(ctx->blas, false, true, B, V4_G_DIM, C,
                ctx->d_dgamma, bp.film1_w.w, ctx->d_dg, 1.0f, bf16);

        std::swap(cur_dx, nxt_dx);
    }

    // 4. Global branch backward
    {
        k_v4_centered_ln_nobias_bwd<<<B, 256>>>(
            ctx->d_dg, ctx->d_g2_z, ctx->g_ln_w.w, B, V4_G_DIM,
            ctx->d_dg2_z, ctx->g_ln_w.g
        );
        dim3 g2b_grid((V4_G_DIM + 31) / 32, std::min(B, 32));
        k_v4_bias_bwd<<<g2b_grid, red_blk>>>(ctx->d_dg2_z, B, V4_G_DIM, ctx->g2_b.g);
        v4_gemm(ctx->blas, true, false, V4_G_DIM, V4_G_DIM, B,
                ctx->d_g1, ctx->d_dg2_z, ctx->g2_w.g, 0.0f, bf16, true);
        v4_gemm(ctx->blas, false, true, B, V4_G_DIM, V4_G_DIM,
                ctx->d_dg2_z, ctx->g2_w.w, ctx->d_dg1, 0.0f, bf16);

        k_v4_swiglu_bwd<<<g2b_grid, red_blk>>>(
            ctx->d_dg1, ctx->d_g1_uv, ctx->g1_b.w, B, V4_G_DIM,
            ctx->d_dg1_uv, ctx->g1_b.g
        );
        v4_gemm(ctx->blas, true, false, V4_G_IN_DIM, 2 * V4_G_DIM, B,
                ctx->d_g_in, ctx->d_dg1_uv, ctx->g1_w.g, 0.0f, false);
        v4_gemm(ctx->blas, false, true, B, V4_G_IN_DIM, 2 * V4_G_DIM,
                ctx->d_dg1_uv, ctx->g1_w.w, ctx->d_dg_in, 0.0f, false);
        k_v4_g_concat_bwd<<<(B + blk - 1) / blk, blk>>>(ctx->d_dg_in, ctx->d_emp, B, ctx->emp_emb.g);
    }

    // 5. Stem & D4-shared Table backward
    k_v4_stem_post_bwd<<<grd_ln_bwd, 256>>>(
        cur_dx, ctx->d_stem_z, ctx->d_stem_ln, ctx->stem_ln_w.w, B, C,
        ctx->d_dsub, ctx->stem_pos_emb.g, ctx->stem_ln_w.g, ctx->stem_ln_b.g
    );
    v4_gemm(ctx->blas, true, false, 3 * ctx->c_emb, C, M64,
            ctx->d_stem_in, ctx->d_dsub, ctx->stem_w.g, 0.0f, bf16, true);
    v4_gemm(ctx->blas, false, true, M64, 3 * ctx->c_emb, C,
            ctx->d_dsub, ctx->stem_w.w, ctx->d_dstem_in, 0.0f, bf16);
    {
        int tot = M64 * ctx->c_emb;
        k_v4_stem_prep_bwd<<<(tot + blk - 1) / blk, blk>>>(ctx->d_dstem_in, B, ctx->c_emb, ctx->d_dx_emb);
    }
    k_v4_table_bwd<<<B, 256>>>(ctx->d_pat_base, ctx->d_pat_flags, ctx->d_dx_emb, B, ctx->c_emb, ctx->table_w.g);
}

// ---------------------------------------------------------------------------
// C FFI
// ---------------------------------------------------------------------------

extern "C" {

void* ltv4_create(int max_b, int c_emb, int c, int n_blocks, int n_heads, int use_bf16, uint64_t seed) {
    if (c_emb <= 0 || c_emb > 128 || c <= 0 || c > 512 || (c % n_heads) != 0) {
        fprintf(stderr, "ltv4_create: invalid dims c_emb=%d c=%d n_heads=%d\n", c_emb, c, n_heads);
        abort();
    }
    int d_head = c / n_heads;
    if (n_heads <= 0 || n_heads > V4_MAX_HEADS || d_head > V4_MAX_DHEAD) {
        fprintf(stderr, "ltv4_create: invalid heads=%d d_head=%d\n", n_heads, d_head);
        abort();
    }
    if (n_blocks <= 0 || n_blocks > V4_MAX_BLOCKS) {
        fprintf(stderr, "ltv4_create: n_blocks=%d out of range\n", n_blocks);
        abort();
    }

    auto* ctx = new V4Ctx();
    ctx->max_b = max_b;
    ctx->c_emb = c_emb;
    ctx->c = c;
    ctx->n_blocks = n_blocks;
    ctx->n_heads = n_heads;
    ctx->d_head = d_head;
    ctx->head_in_dim = 640 + c + V4_G_DIM;
    ctx->use_bf16 = (use_bf16 != 0);

    ROCBLAS_CHECK(rocblas_create_handle(&ctx->blas));

    std::vector<uint32_t> h_lut(V4_LUT_TOTAL);
    ctx->n_pairs = init_v4_geometry(h_lut.data());
    HIP_CHECK(hipMalloc(&ctx->d_canon_lut, V4_LUT_TOTAL * sizeof(uint32_t)));
    HIP_CHECK(hipMemcpy(ctx->d_canon_lut, h_lut.data(), V4_LUT_TOTAL * sizeof(uint32_t), hipMemcpyHostToDevice));

    alloc_v4_param(ctx, ctx->table_w,      "table_w",      (size_t)V4_TOTAL_SLOTS * c_emb,   true,  0.0f);
    alloc_v4_param(ctx, ctx->emp_emb,      "emp_emb",      (size_t)65 * V4_EMPTY_DIM,        true,  0.0f);
    alloc_v4_param(ctx, ctx->stem_w,       "stem_w",       (size_t)(3 * c_emb) * c,          false, 1e-4f);
    alloc_v4_param(ctx, ctx->stem_pos_emb, "stem_pos_emb", (size_t)V4_N_SQ_TYPES * c,        false, 0.0f);
    alloc_v4_param(ctx, ctx->stem_ln_w,    "stem_ln_w",    (size_t)c,                        false, 0.0f);
    alloc_v4_param(ctx, ctx->stem_ln_b,    "stem_ln_b",    (size_t)c,                        false, 0.0f);
    alloc_v4_param(ctx, ctx->g1_w,         "g1_w",         (size_t)V4_G_IN_DIM * (2*V4_G_DIM), false, 1e-4f);
    alloc_v4_param(ctx, ctx->g1_b,         "g1_b",         (size_t)(2 * V4_G_DIM),           false, 0.0f);
    alloc_v4_param(ctx, ctx->g2_w,         "g2_w",         (size_t)V4_G_DIM * V4_G_DIM,      false, 1e-4f);
    alloc_v4_param(ctx, ctx->g2_b,         "g2_b",         (size_t)V4_G_DIM,                 false, 0.0f);
    alloc_v4_param(ctx, ctx->g_ln_w,       "g_ln_w",       (size_t)V4_G_DIM,                 false, 0.0f);

    uint64_t rng = seed ? seed : 20261220ULL;
    init_v4_param(ctx->table_w,      0.03f, 0.0f, false, rng);
    init_v4_param(ctx->emp_emb,      0.10f, 0.0f, false, rng);
    init_v4_param(ctx->stem_w,       sqrtf(1.0f / (float)(3 * c_emb)), 0.0f, false, rng);
    init_v4_param(ctx->stem_pos_emb, 0.10f, 0.0f, false, rng);
    init_v4_param(ctx->stem_ln_w,    0.0f,  1.0f, true,  rng);
    init_v4_param(ctx->stem_ln_b,    0.0f,  0.0f, true,  rng);
    init_v4_param(ctx->g1_w,         sqrtf(1.0f / (float)V4_G_IN_DIM), 0.0f, false, rng);
    init_v4_param(ctx->g1_b,         0.0f,  0.0f, true,  rng);
    init_v4_param(ctx->g2_w,         sqrtf(1.0f / (float)V4_G_DIM), 0.0f, false, rng);
    init_v4_param(ctx->g2_b,         0.0f,  0.0f, true,  rng);
    init_v4_param(ctx->g_ln_w,       0.0f,  1.0f, true,  rng);

    float init_log_scale = logf(0.125f); // matches converged v3 [0.100, 0.175] across all heads

    for (int l = 0; l < n_blocks; ++l) {
        auto& bp = ctx->blk[l];
        bp.is_attn = ((l & 1) == 1);
        std::string pfx = "b" + std::to_string(l) + "_";

        alloc_v4_param(ctx, bp.ln1_w,   pfx + "ln1_w",   c,                    false, 0.0f);
        alloc_v4_param(ctx, bp.ln1_b,   pfx + "ln1_b",   c,                    false, 0.0f);
        alloc_v4_param(ctx, bp.film1_w, pfx + "film1_w", (size_t)V4_G_DIM * c, false, 1e-4f);
        alloc_v4_param(ctx, bp.film1_b, pfx + "film1_b", c,                    false, 0.0f);
        init_v4_param(bp.ln1_w,   0.0f, 1.0f, true, rng);
        init_v4_param(bp.ln1_b,   0.0f, 0.0f, true, rng);
        init_v4_param(bp.film1_w, 0.02f, 0.0f, false, rng);
        init_v4_param(bp.film1_b, 0.0f, 0.0f, true, rng);

        if (!bp.is_attn) {
            alloc_v4_param(ctx, bp.w_3x3,      pfx + "w_3x3",      (size_t)3 * c,               false, 1e-4f);
            alloc_v4_param(ctx, bp.w_axis,     pfx + "w_axis",     (size_t)4 * 8 * 8 * c,       false, 1e-4f);
            alloc_v4_param(ctx, bp.w_diag,     pfx + "w_diag",     (size_t)V4_DIAG_TOTAL * c,   false, 1e-4f);
            alloc_v4_param(ctx, bp.sp_merge_w, pfx + "sp_merge_w", (size_t)(5 * c) * c,         false, 1e-4f);
            alloc_v4_param(ctx, bp.sp_merge_b, pfx + "sp_merge_b", c,                           false, 0.0f);
            init_v4_param(bp.w_3x3,      0.25f, 0.0f, false, rng);
            init_v4_param(bp.w_axis,     0.25f, 0.0f, false, rng);
            init_v4_param(bp.w_diag,     0.25f, 0.0f, false, rng);
            init_v4_param(bp.sp_merge_w, sqrtf(1.0f / (float)(5 * c)), 0.0f, false, rng);
            init_v4_param(bp.sp_merge_b, 0.0f,  0.0f, true,  rng);
        } else {
            alloc_v4_param(ctx, bp.qkv_w,          pfx + "qkv_w",          (size_t)c * (3 * c),        false, 1e-4f);
            alloc_v4_param(ctx, bp.qkv_b,          pfx + "qkv_b",          (size_t)3 * c,              false, 0.0f);
            alloc_v4_param(ctx, bp.rpe,            pfx + "rpe",            (size_t)n_heads * ctx->n_pairs, false, 0.0f);
            alloc_v4_param(ctx, bp.attn_log_scale, pfx + "attn_lscale",    (size_t)n_heads,            false, 0.0f);
            alloc_v4_param(ctx, bp.attn_o_w,       pfx + "attn_o_w",       (size_t)c * c,              false, 1e-4f);
            alloc_v4_param(ctx, bp.attn_o_b,       pfx + "attn_o_b",       c,                          false, 0.0f);
            init_v4_param(bp.qkv_w,          sqrtf(1.0f / (float)c), 0.0f, false, rng);
            init_v4_param(bp.qkv_b,          0.0f,  0.0f, true,  rng);
            init_v4_param(bp.rpe,            0.05f, 0.0f, false, rng);
            init_v4_param(bp.attn_log_scale, 0.0f,  init_log_scale, true, rng);
            init_v4_param(bp.attn_o_w,       sqrtf(1.0f / (float)c), 0.0f, false, rng);
            init_v4_param(bp.attn_o_b,       0.0f,  0.0f, true,  rng);
        }

        alloc_v4_param(ctx, bp.ls1, pfx + "ls1", c, false, 0.0f);
        init_v4_param(bp.ls1, 0.0f, 0.10f, true, rng);

        alloc_v4_param(ctx, bp.ln2_w,     pfx + "ln2_w",     c,                    false, 0.0f);
        alloc_v4_param(ctx, bp.ln2_b,     pfx + "ln2_b",     c,                    false, 0.0f);
        alloc_v4_param(ctx, bp.film2_w,   pfx + "film2_w",   (size_t)V4_G_DIM * c, false, 1e-4f);
        alloc_v4_param(ctx, bp.film2_b,   pfx + "film2_b",   c,                    false, 0.0f);
        alloc_v4_param(ctx, bp.mlp_in_w,  pfx + "mlp_in_w",  (size_t)c * (4 * c),  false, 1e-4f);
        alloc_v4_param(ctx, bp.mlp_in_b,  pfx + "mlp_in_b",  (size_t)4 * c,        false, 0.0f);
        alloc_v4_param(ctx, bp.mlp_out_w, pfx + "mlp_out_w", (size_t)(2 * c) * c,  false, 1e-4f);
        alloc_v4_param(ctx, bp.mlp_out_b, pfx + "mlp_out_b", c,                    false, 0.0f);
        alloc_v4_param(ctx, bp.ls2,       pfx + "ls2",       c,                    false, 0.0f);
        init_v4_param(bp.ln2_w,     0.0f, 1.0f, true, rng);
        init_v4_param(bp.ln2_b,     0.0f, 0.0f, true, rng);
        init_v4_param(bp.film2_w,   0.02f, 0.0f, false, rng);
        init_v4_param(bp.film2_b,   0.0f, 0.0f, true, rng);
        init_v4_param(bp.mlp_in_w,  sqrtf(1.0f / (float)c), 0.0f, false, rng);
        init_v4_param(bp.mlp_in_b,  0.0f, 0.0f, true, rng);
        init_v4_param(bp.mlp_out_w, sqrtf(1.0f / (float)(2 * c)), 0.0f, false, rng);
        init_v4_param(bp.mlp_out_b, 0.0f, 0.0f, true, rng);
        init_v4_param(bp.ls2,       0.0f, 0.10f, true, rng);
    }

    alloc_v4_param(ctx, ctx->head_ln_w,     "head_ln_w",     c,                                             false, 0.0f);
    alloc_v4_param(ctx, ctx->head_ln_b,     "head_ln_b",     c,                                             false, 0.0f);
    alloc_v4_param(ctx, ctx->head_c1_w,     "head_c1_w",     (size_t)c * (2 * V4_HEAD_C1),                  false, 1e-4f);
    alloc_v4_param(ctx, ctx->head_c1_pos_b, "head_c1_pos_b", (size_t)V4_N_SQ_TYPES * (2 * V4_HEAD_C1),      false, 0.0f);
    alloc_v4_param(ctx, ctx->head_c2_w,     "head_c2_w",     (size_t)V4_HEAD_C1 * V4_HEAD_C,                false, 1e-4f);
    alloc_v4_param(ctx, ctx->head_pos_b,    "head_pos_b",    (size_t)V4_N_SQ_TYPES * V4_HEAD_C,             false, 0.0f);
    alloc_v4_param(ctx, ctx->head_norm_w,   "head_norm_w",   ctx->head_in_dim,                              false, 0.0f);
    alloc_v4_param(ctx, ctx->head_m1_w,     "head_m1_w",     (size_t)ctx->head_in_dim * (2*V4_HEAD_MLP_H),  false, 1e-4f);
    alloc_v4_param(ctx, ctx->head_u_ln_w,   "head_u_ln_w",   V4_HEAD_MLP_H,                                 false, 0.0f);
    alloc_v4_param(ctx, ctx->head_u_ln_b,   "head_u_ln_b",   V4_HEAD_MLP_H,                                 false, 0.0f);
    alloc_v4_param(ctx, ctx->head_v_ln_w,   "head_v_ln_w",   V4_HEAD_MLP_H,                                 false, 0.0f);
    alloc_v4_param(ctx, ctx->head_v_ln_b,   "head_v_ln_b",   V4_HEAD_MLP_H,                                 false, 0.0f);
    alloc_v4_param(ctx, ctx->head_m2_w,     "head_m2_w",     V4_HEAD_MLP_H,                                 false, 1e-4f);
    alloc_v4_param(ctx, ctx->head_skip_w,   "head_skip_w",   ctx->head_in_dim,                              false, 1e-4f);
    alloc_v4_param(ctx, ctx->head_m2_b,     "head_m2_b",     1,                                             false, 0.0f);
    init_v4_param(ctx->head_ln_w,     0.0f, 1.0f, true, rng);
    init_v4_param(ctx->head_ln_b,     0.0f, 0.0f, true, rng);
    init_v4_param(ctx->head_c1_w,     sqrtf(1.0f / (float)c), 0.0f, false, rng);
    init_v4_param(ctx->head_c1_pos_b, 0.05f, 0.0f, false, rng);
    init_v4_param(ctx->head_c2_w,     sqrtf(1.0f / (float)V4_HEAD_C1), 0.0f, false, rng);
    init_v4_param(ctx->head_pos_b,    0.05f, 0.0f, false, rng);
    init_v4_param(ctx->head_norm_w,   0.0f, 1.0f, true, rng);
    init_v4_param(ctx->head_m1_w,     sqrtf(1.0f / (float)ctx->head_in_dim), 0.0f, false, rng);
    init_v4_param(ctx->head_u_ln_w,   0.0f, 1.0f, true, rng);
    init_v4_param(ctx->head_u_ln_b,   0.0f, 0.0f, true, rng);
    init_v4_param(ctx->head_v_ln_w,   0.0f, 1.0f, true, rng);
    init_v4_param(ctx->head_v_ln_b,   0.0f, 0.0f, true, rng);
    init_v4_param(ctx->head_m2_w,     sqrtf(0.5f / (float)V4_HEAD_MLP_H), 0.0f, false, rng);
    init_v4_param(ctx->head_skip_w,   sqrtf(0.5f / (float)ctx->head_in_dim), 0.0f, false, rng);
    init_v4_param(ctx->head_m2_b,     0.0f, 0.0f, true, rng);

    size_t M64 = (size_t)max_b * 64;
    HIP_CHECK(hipMalloc(&ctx->d_player,    max_b * sizeof(uint64_t)));
    HIP_CHECK(hipMalloc(&ctx->d_opponent,  max_b * sizeof(uint64_t)));
    HIP_CHECK(hipMalloc(&ctx->d_sym,       max_b * sizeof(uint8_t)));
    HIP_CHECK(hipMalloc(&ctx->d_target,    max_b * sizeof(float)));
    HIP_CHECK(hipMalloc(&ctx->d_pat_base,  (size_t)max_b * V4_N_PATS * sizeof(int32_t)));
    HIP_CHECK(hipMalloc(&ctx->d_pat_flags, (size_t)max_b * V4_N_PATS * sizeof(uint8_t)));
    HIP_CHECK(hipMalloc(&ctx->d_g_scalars, (size_t)max_b * V4_G_SCALARS * sizeof(float)));
    HIP_CHECK(hipMalloc(&ctx->d_emp,       max_b * sizeof(int32_t)));

    HIP_CHECK(hipMalloc(&ctx->d_x_emb,    M64 * c_emb * sizeof(float)));
    HIP_CHECK(hipMalloc(&ctx->d_stem_in,  M64 * (3 * c_emb) * sizeof(float)));
    HIP_CHECK(hipMalloc(&ctx->d_stem_z,   M64 * c * sizeof(float)));
    HIP_CHECK(hipMalloc(&ctx->d_stem_ln,  M64 * c * sizeof(float)));
    HIP_CHECK(hipMalloc(&ctx->d_g_in,     (size_t)max_b * V4_G_IN_DIM * sizeof(float)));
    HIP_CHECK(hipMalloc(&ctx->d_g1_uv,    (size_t)max_b * (2 * V4_G_DIM) * sizeof(float)));
    HIP_CHECK(hipMalloc(&ctx->d_g1,       (size_t)max_b * V4_G_DIM * sizeof(float)));
    HIP_CHECK(hipMalloc(&ctx->d_g2_z,     (size_t)max_b * V4_G_DIM * sizeof(float)));
    HIP_CHECK(hipMalloc(&ctx->d_g,        (size_t)max_b * V4_G_DIM * sizeof(float)));

    for (int l = 0; l <= n_blocks; ++l) HIP_CHECK(hipMalloc(&ctx->d_x[l], M64 * c * sizeof(float)));
    for (int l = 0; l < n_blocks; ++l) {
        HIP_CHECK(hipMalloc(&ctx->d_x_mid[l],   M64 * c * sizeof(float)));
        HIP_CHECK(hipMalloc(&ctx->d_gamma1[l],  (size_t)max_b * c * sizeof(float)));
        HIP_CHECK(hipMalloc(&ctx->d_gamma2[l],  (size_t)max_b * c * sizeof(float)));
        HIP_CHECK(hipMalloc(&ctx->d_ln1_out[l], M64 * c * sizeof(float)));
        HIP_CHECK(hipMalloc(&ctx->d_ln2_out[l], M64 * c * sizeof(float)));
        if (!ctx->blk[l].is_attn) {
            HIP_CHECK(hipMalloc(&ctx->d_y_row[l], M64 * c * sizeof(float)));
            HIP_CHECK(hipMalloc(&ctx->d_y_col[l], M64 * c * sizeof(float)));
            HIP_CHECK(hipMalloc(&ctx->d_y_d1[l],  M64 * c * sizeof(float)));
            HIP_CHECK(hipMalloc(&ctx->d_y_d2[l],  M64 * c * sizeof(float)));
            HIP_CHECK(hipMalloc(&ctx->d_sp5[l],   M64 * (5 * c) * sizeof(float)));
        } else {
            HIP_CHECK(hipMalloc(&ctx->d_qkv[l],    M64 * (3 * c) * sizeof(float)));
            HIP_CHECK(hipMalloc(&ctx->d_attn_p[l], (size_t)max_b * n_heads * 64 * 64 * sizeof(float)));
            HIP_CHECK(hipMalloc(&ctx->d_attn_o[l], M64 * c * sizeof(float)));
        }
        HIP_CHECK(hipMalloc(&ctx->d_sub1_z[l], M64 * c * sizeof(float)));
        HIP_CHECK(hipMalloc(&ctx->d_uv[l],     M64 * (4 * c) * sizeof(float)));
        HIP_CHECK(hipMalloc(&ctx->d_sw[l],     M64 * (2 * c) * sizeof(float)));
        HIP_CHECK(hipMalloc(&ctx->d_sub2_z[l], M64 * c * sizeof(float)));
    }

    HIP_CHECK(hipMalloc(&ctx->d_head_xln,    M64 * c * sizeof(float)));
    HIP_CHECK(hipMalloc(&ctx->d_head_c1_uv,  M64 * (2 * V4_HEAD_C1) * sizeof(float)));
    HIP_CHECK(hipMalloc(&ctx->d_head_c1_act, M64 * V4_HEAD_C1 * sizeof(float)));
    HIP_CHECK(hipMalloc(&ctx->d_head_cz,     M64 * V4_HEAD_C * sizeof(float)));
    HIP_CHECK(hipMalloc(&ctx->d_head_cpre,   M64 * V4_HEAD_C * sizeof(float)));
    HIP_CHECK(hipMalloc(&ctx->d_head_cact,   M64 * V4_HEAD_C * sizeof(float)));
    HIP_CHECK(hipMalloc(&ctx->d_head_in,     (size_t)max_b * ctx->head_in_dim * sizeof(float)));
    HIP_CHECK(hipMalloc(&ctx->d_head_argmax, (size_t)max_b * 320 * sizeof(uint8_t)));
    HIP_CHECK(hipMalloc(&ctx->d_head_norm,   (size_t)max_b * ctx->head_in_dim * sizeof(float)));
    HIP_CHECK(hipMalloc(&ctx->d_head_m1_uv,  (size_t)max_b * (2 * V4_HEAD_MLP_H) * sizeof(float)));
    HIP_CHECK(hipMalloc(&ctx->d_head_m1,     (size_t)max_b * V4_HEAD_MLP_H * sizeof(float)));
    HIP_CHECK(hipMalloc(&ctx->d_pred,        max_b * sizeof(float)));

    HIP_CHECK(hipMalloc(&ctx->d_dpred,       max_b * sizeof(float)));
    HIP_CHECK(hipMalloc(&ctx->d_dm1,         (size_t)max_b * V4_HEAD_MLP_H * sizeof(float)));
    HIP_CHECK(hipMalloc(&ctx->d_dm1_uv,      (size_t)max_b * (2 * V4_HEAD_MLP_H) * sizeof(float)));
    HIP_CHECK(hipMalloc(&ctx->d_dnorm,       (size_t)max_b * ctx->head_in_dim * sizeof(float)));
    HIP_CHECK(hipMalloc(&ctx->d_dhead_in,    (size_t)max_b * ctx->head_in_dim * sizeof(float)));
    HIP_CHECK(hipMalloc(&ctx->d_dhc_act,     M64 * V4_HEAD_C * sizeof(float)));
    HIP_CHECK(hipMalloc(&ctx->d_dhc_z,       M64 * V4_HEAD_C * sizeof(float)));
    HIP_CHECK(hipMalloc(&ctx->d_dhc1_act,    M64 * V4_HEAD_C1 * sizeof(float)));
    HIP_CHECK(hipMalloc(&ctx->d_dhc1_uv,     M64 * (2 * V4_HEAD_C1) * sizeof(float)));
    HIP_CHECK(hipMalloc(&ctx->d_dx_a,        M64 * c * sizeof(float)));
    HIP_CHECK(hipMalloc(&ctx->d_dx_b,        M64 * c * sizeof(float)));
    HIP_CHECK(hipMalloc(&ctx->d_dsub,        M64 * c * sizeof(float)));
    HIP_CHECK(hipMalloc(&ctx->d_dsw,         M64 * (2 * c) * sizeof(float)));
    HIP_CHECK(hipMalloc(&ctx->d_duv,         M64 * (4 * c) * sizeof(float)));
    HIP_CHECK(hipMalloc(&ctx->d_dsp5_or_qkv, M64 * (5 * c) * sizeof(float)));
    HIP_CHECK(hipMalloc(&ctx->d_dS,          (size_t)max_b * n_heads * 64 * 64 * sizeof(float)));
    HIP_CHECK(hipMalloc(&ctx->d_dgamma,      (size_t)max_b * c * sizeof(float)));
    HIP_CHECK(hipMalloc(&ctx->d_dg,          (size_t)max_b * V4_G_DIM * sizeof(float)));
    HIP_CHECK(hipMalloc(&ctx->d_dg2_z,       (size_t)max_b * V4_G_DIM * sizeof(float)));
    HIP_CHECK(hipMalloc(&ctx->d_dg1,         (size_t)max_b * V4_G_DIM * sizeof(float)));
    HIP_CHECK(hipMalloc(&ctx->d_dg1_uv,      (size_t)max_b * (2 * V4_G_DIM) * sizeof(float)));
    HIP_CHECK(hipMalloc(&ctx->d_dg_in,       (size_t)max_b * V4_G_IN_DIM * sizeof(float)));
    HIP_CHECK(hipMalloc(&ctx->d_dstem_in,    M64 * (3 * c_emb) * sizeof(float)));
    HIP_CHECK(hipMalloc(&ctx->d_dx_emb,      M64 * c_emb * sizeof(float)));
    HIP_CHECK(hipMalloc(&ctx->d_loss_sum,    sizeof(float)));
    HIP_CHECK(hipMalloc(&ctx->d_mae_sum,     sizeof(float)));

    return ctx;
}

void ltv4_destroy(void* ptr) {
    if (!ptr) return;
    auto* ctx = (V4Ctx*)ptr;
    for (auto* p : ctx->all_params) free_v4_param(*p);
    hipFree(ctx->d_canon_lut);
    hipFree(ctx->d_player); hipFree(ctx->d_opponent); hipFree(ctx->d_sym); hipFree(ctx->d_target);
    hipFree(ctx->d_pat_base); hipFree(ctx->d_pat_flags); hipFree(ctx->d_g_scalars); hipFree(ctx->d_emp);
    hipFree(ctx->d_x_emb); hipFree(ctx->d_stem_in); hipFree(ctx->d_stem_z); hipFree(ctx->d_stem_ln);
    hipFree(ctx->d_g_in); hipFree(ctx->d_g1_uv); hipFree(ctx->d_g1); hipFree(ctx->d_g2_z); hipFree(ctx->d_g);
    for (int l = 0; l <= ctx->n_blocks; ++l) hipFree(ctx->d_x[l]);
    for (int l = 0; l < ctx->n_blocks; ++l) {
        hipFree(ctx->d_x_mid[l]); hipFree(ctx->d_gamma1[l]); hipFree(ctx->d_gamma2[l]);
        hipFree(ctx->d_ln1_out[l]); hipFree(ctx->d_ln2_out[l]);
        if (ctx->d_y_row[l]) hipFree(ctx->d_y_row[l]);
        if (ctx->d_y_col[l]) hipFree(ctx->d_y_col[l]);
        if (ctx->d_y_d1[l])  hipFree(ctx->d_y_d1[l]);
        if (ctx->d_y_d2[l])  hipFree(ctx->d_y_d2[l]);
        if (ctx->d_sp5[l])   hipFree(ctx->d_sp5[l]);
        if (ctx->d_qkv[l])   hipFree(ctx->d_qkv[l]);
        if (ctx->d_attn_p[l]) hipFree(ctx->d_attn_p[l]);
        if (ctx->d_attn_o[l]) hipFree(ctx->d_attn_o[l]);
        hipFree(ctx->d_sub1_z[l]); hipFree(ctx->d_uv[l]); hipFree(ctx->d_sw[l]); hipFree(ctx->d_sub2_z[l]);
    }
    hipFree(ctx->d_head_xln); hipFree(ctx->d_head_c1_uv); hipFree(ctx->d_head_c1_act);
    hipFree(ctx->d_head_cz); hipFree(ctx->d_head_cpre); hipFree(ctx->d_head_cact);
    hipFree(ctx->d_head_in); hipFree(ctx->d_head_argmax); hipFree(ctx->d_head_norm);
    hipFree(ctx->d_head_m1_uv); hipFree(ctx->d_head_m1); hipFree(ctx->d_pred);
    hipFree(ctx->d_dpred); hipFree(ctx->d_dm1); hipFree(ctx->d_dm1_uv); hipFree(ctx->d_dnorm);
    hipFree(ctx->d_dhead_in); hipFree(ctx->d_dhc_act); hipFree(ctx->d_dhc_z);
    hipFree(ctx->d_dhc1_act); hipFree(ctx->d_dhc1_uv);
    hipFree(ctx->d_dx_a); hipFree(ctx->d_dx_b); hipFree(ctx->d_dsub); hipFree(ctx->d_dsw);
    hipFree(ctx->d_duv); hipFree(ctx->d_dsp5_or_qkv); hipFree(ctx->d_dS); hipFree(ctx->d_dgamma);
    hipFree(ctx->d_dg); hipFree(ctx->d_dg2_z); hipFree(ctx->d_dg1); hipFree(ctx->d_dg1_uv); hipFree(ctx->d_dg_in);
    hipFree(ctx->d_dstem_in); hipFree(ctx->d_dx_emb);
    hipFree(ctx->d_loss_sum); hipFree(ctx->d_mae_sum);
    if (ctx->blas) rocblas_destroy_handle(ctx->blas);
    delete ctx;
}

void ltv4_param_counts(void* ptr, uint64_t* emb_out, uint64_t* dense_out, int* n_pairs_out) {
    auto* ctx = (V4Ctx*)ptr;
    uint64_t emb = 0, dense = 0;
    for (auto* p : ctx->all_params) {
        if (p->is_emb) emb += p->n;
        else dense += p->n;
    }
    if (emb_out) *emb_out = emb;
    if (dense_out) *dense_out = dense;
    if (n_pairs_out) *n_pairs_out = ctx->n_pairs;
}

void ltv4_eval_batch(
    void* ptr, const uint64_t* player, const uint64_t* opponent, const uint8_t* sym_ids,
    int B, float* pred_out
) {
    auto* ctx = (V4Ctx*)ptr;
    HIP_CHECK(hipMemcpyAsync(ctx->d_player, player, B * sizeof(uint64_t), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpyAsync(ctx->d_opponent, opponent, B * sizeof(uint64_t), hipMemcpyHostToDevice));
    if (sym_ids) HIP_CHECK(hipMemcpyAsync(ctx->d_sym, sym_ids, B * sizeof(uint8_t), hipMemcpyHostToDevice));
    v4_forward_gpu(ctx, B, sym_ids != nullptr, false);
    HIP_CHECK(hipMemcpy(pred_out, ctx->d_pred, B * sizeof(float), hipMemcpyDeviceToHost));
}

void ltv4_train_step(
    void* ptr,
    const uint64_t* player, const uint64_t* opponent, const float* target, const uint8_t* sym_ids,
    int B, float lr_emb, float lr_dense, float huber_delta,
    float* out_loss, float* out_mae
) {
    auto* ctx = (V4Ctx*)ptr;
    HIP_CHECK(hipMemcpyAsync(ctx->d_player, player, B * sizeof(uint64_t), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpyAsync(ctx->d_opponent, opponent, B * sizeof(uint64_t), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpyAsync(ctx->d_target, target, B * sizeof(float), hipMemcpyHostToDevice));
    if (sym_ids) HIP_CHECK(hipMemcpyAsync(ctx->d_sym, sym_ids, B * sizeof(uint8_t), hipMemcpyHostToDevice));

    v4_forward_gpu(ctx, B, sym_ids != nullptr, true);
    v4_backward_gpu(ctx, B, huber_delta);

    ctx->step += 1;
    float bc1 = 1.0f / (1.0f - powf(0.9f, (float)ctx->step));
    float bc2 = 1.0f / (1.0f - powf(0.999f, (float)ctx->step));
    int blk = 256;
    for (auto* p : ctx->all_params) {
        float lr = p->is_emb ? lr_emb : lr_dense;
        int grd = (int)((p->n + blk - 1) / blk);
        k_v4_adamw<<<grd, blk>>>(p->w, p->g, p->m, p->v, p->n, lr, p->wd, bc1, bc2);
    }

    float lsum = 0.0f, msum = 0.0f;
    HIP_CHECK(hipMemcpy(&lsum, ctx->d_loss_sum, sizeof(float), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(&msum, ctx->d_mae_sum, sizeof(float), hipMemcpyDeviceToHost));
    if (out_loss) *out_loss = lsum / (float)B;
    if (out_mae)  *out_mae  = msum / (float)B;
}

double ltv4_check_d4_symmetry(void* ptr, const uint64_t* player, const uint64_t* opponent, int B) {
    std::vector<float> base(B), cur(B);
    std::vector<uint8_t> syms(B, 0);
    ltv4_eval_batch(ptr, player, opponent, syms.data(), B, base.data());
    double max_diff = 0.0;
    for (int s = 1; s < 8; ++s) {
        std::fill(syms.begin(), syms.end(), (uint8_t)s);
        ltv4_eval_batch(ptr, player, opponent, syms.data(), B, cur.data());
        for (int i = 0; i < B; ++i) {
            double d = fabs((double)cur[i] - (double)base[i]);
            if (d > max_diff) max_diff = d;
        }
    }
    return max_diff;
}

int ltv4_grad_check(void* ptr, const uint64_t* player, const uint64_t* opponent, const float* target, int B) {
    auto* ctx = (V4Ctx*)ptr;
    HIP_CHECK(hipMemcpy(ctx->d_player, player, B * sizeof(uint64_t), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(ctx->d_opponent, opponent, B * sizeof(uint64_t), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(ctx->d_target, target, B * sizeof(float), hipMemcpyHostToDevice));

    float delta = 2.0f;
    v4_forward_gpu(ctx, B, false, true);
    v4_backward_gpu(ctx, B, delta);
    HIP_CHECK(hipDeviceSynchronize());

    auto compute_loss = [&]() -> double {
        v4_forward_gpu(ctx, B, false, false);
        std::vector<float> pred(B);
        HIP_CHECK(hipMemcpy(pred.data(), ctx->d_pred, B * sizeof(float), hipMemcpyDeviceToHost));
        double sum = 0.0;
        for (int i = 0; i < B; ++i) {
            double diff = (double)pred[i] - (double)target[i];
            double ad = fabs(diff);
            sum += (ad <= delta) ? (0.5 * diff * diff) : (delta * (ad - 0.5 * delta));
        }
        return sum / (double)B;
    };

    int passed = 0, failed = 0;
    for (auto* p : ctx->all_params) {
        std::vector<float> hw(p->n), hg(p->n);
        HIP_CHECK(hipMemcpy(hw.data(), p->w, p->n * sizeof(float), hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(hg.data(), p->g, p->n * sizeof(float), hipMemcpyDeviceToHost));

        float max_g = 0.0f;
        for (size_t i = 0; i < p->n; ++i) max_g = fmaxf(max_g, fabsf(hg[i]));
        std::vector<size_t> cand;
        if (max_g > 0.0f) {
            for (size_t i = 0; i < p->n && cand.size() < 3; ++i) {
                if (fabsf(hg[i]) >= 0.25f * max_g) cand.push_back(i);
            }
        }
        if (cand.empty()) cand.push_back(0);

        double max_rel = 0.0, max_abs = 0.0;
        double s_ana = 0.0, s_num = 0.0;
        for (size_t ci = 0; ci < cand.size(); ++ci) {
            size_t idx = cand[ci];
            // Adaptive FP32 finite-diff step: avoids crossing MaxPool argmax kinks on large-grad
            // params while keeping high FP32 signal-to-noise on small-grad params.
            float eps = std::clamp(0.0004f / std::max(fabsf(hg[idx]), 0.04f), 5e-4f, 1e-2f);
            float orig = hw[idx], plus = orig + eps, minus = orig - eps;
            HIP_CHECK(hipMemcpy(p->w + idx, &plus, sizeof(float), hipMemcpyHostToDevice));
            double lp = compute_loss();
            HIP_CHECK(hipMemcpy(p->w + idx, &minus, sizeof(float), hipMemcpyHostToDevice));
            double lm = compute_loss();
            HIP_CHECK(hipMemcpy(p->w + idx, &orig, sizeof(float), hipMemcpyHostToDevice));

            double num = (lp - lm) / (2.0 * eps);
            double ana = (double)hg[idx];
            double ad = fabs(num - ana);
            double rel = ad / std::max({fabs(num), fabs(ana), 1e-4});
            if (rel >= 2e-2 && fabs(ana) > 0.05) {
                // Retry once at finer eps to stay inside near-tie MaxPool argmax facet
                float eps2 = eps * 0.25f;
                float p2 = orig + eps2, m2 = orig - eps2;
                HIP_CHECK(hipMemcpy(p->w + idx, &p2, sizeof(float), hipMemcpyHostToDevice));
                double lp2 = compute_loss();
                HIP_CHECK(hipMemcpy(p->w + idx, &m2, sizeof(float), hipMemcpyHostToDevice));
                double lm2 = compute_loss();
                HIP_CHECK(hipMemcpy(p->w + idx, &orig, sizeof(float), hipMemcpyHostToDevice));
                num = (lp2 - lm2) / (2.0 * eps2);
                ad = fabs(num - ana);
                rel = ad / std::max({fabs(num), fabs(ana), 1e-4});
            }
            if (ci == 0) { s_ana = ana; s_num = num; }
            if (rel > max_rel) max_rel = rel;
            if (ad > max_abs) max_abs = ad;
        }
        bool ok = (max_rel < 2e-2) || (max_abs < 1e-4);
        printf("  [grad-check] %-14s (n=%9zu) | ana=%+.6f num=%+.6f | max_rel=%.5f | max_abs=%.6f | %s\n",
               p->name.c_str(), p->n, s_ana, s_num, max_rel, max_abs, ok ? "PASS" : "FAIL");
        if (ok) passed++;
        else failed++;
    }
    printf("LineTableNet v4 grad-check summary: %d passed, %d failed\n", passed, failed);
    return failed;
}

void ltv4_bench_infer(
    void* ptr, const uint64_t* player, const uint64_t* opponent,
    int B, int iters, double* out_us_per_batch
) {
    auto* ctx = (V4Ctx*)ptr;
    HIP_CHECK(hipMemcpy(ctx->d_player, player, B * sizeof(uint64_t), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(ctx->d_opponent, opponent, B * sizeof(uint64_t), hipMemcpyHostToDevice));
    for (int i = 0; i < 5; ++i) v4_forward_gpu(ctx, B, false, false);
    HIP_CHECK(hipDeviceSynchronize());

    hipEvent_t t0, t1;
    HIP_CHECK(hipEventCreate(&t0));
    HIP_CHECK(hipEventCreate(&t1));
    HIP_CHECK(hipEventRecord(t0));
    for (int i = 0; i < iters; ++i) v4_forward_gpu(ctx, B, false, false);
    HIP_CHECK(hipEventRecord(t1));
    HIP_CHECK(hipEventSynchronize(t1));
    float ms = 0.0f;
    HIP_CHECK(hipEventElapsedTime(&ms, t0, t1));
    HIP_CHECK(hipEventDestroy(t0));
    HIP_CHECK(hipEventDestroy(t1));
    if (out_us_per_batch) *out_us_per_batch = (double)ms * 1000.0 / (double)iters;
}

void ltv4_bench_train(
    void* ptr, const uint64_t* player, const uint64_t* opponent, const float* target,
    int B, int iters, double* out_ms_per_step
) {
    auto* ctx = (V4Ctx*)ptr;
    HIP_CHECK(hipMemcpy(ctx->d_player, player, B * sizeof(uint64_t), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(ctx->d_opponent, opponent, B * sizeof(uint64_t), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(ctx->d_target, target, B * sizeof(float), hipMemcpyHostToDevice));

    for (int i = 0; i < 3; ++i) {
        v4_forward_gpu(ctx, B, false, true);
        v4_backward_gpu(ctx, B, 2.0f);
    }
    HIP_CHECK(hipDeviceSynchronize());

    hipEvent_t t0, t1;
    HIP_CHECK(hipEventCreate(&t0));
    HIP_CHECK(hipEventCreate(&t1));
    HIP_CHECK(hipEventRecord(t0));
    for (int i = 0; i < iters; ++i) {
        v4_forward_gpu(ctx, B, false, true);
        v4_backward_gpu(ctx, B, 2.0f);
        ctx->step += 1;
        float bc1 = 1.0f / (1.0f - powf(0.9f, (float)ctx->step));
        float bc2 = 1.0f / (1.0f - powf(0.999f, (float)ctx->step));
        for (auto* p : ctx->all_params) {
            int grd = (int)((p->n + 255) / 256);
            k_v4_adamw<<<grd, 256>>>(p->w, p->g, p->m, p->v, p->n, 1e-3f, p->wd, bc1, bc2);
        }
    }
    HIP_CHECK(hipEventRecord(t1));
    HIP_CHECK(hipEventSynchronize(t1));
    float ms = 0.0f;
    HIP_CHECK(hipEventElapsedTime(&ms, t0, t1));
    HIP_CHECK(hipEventDestroy(t0));
    HIP_CHECK(hipEventDestroy(t1));
    if (out_ms_per_step) *out_ms_per_step = (double)ms / (double)iters;
}

int ltv4_save_weights(void* ptr, const char* path) {
    auto* ctx = (V4Ctx*)ptr;
    std::string tmp = std::string(path) + ".tmp";
    FILE* f = fopen(tmp.c_str(), "wb");
    if (!f) return -1;
    const char magic[8] = {'L', 'T', 'V', '4', '0', '0', '0', '1'};
    int32_t hdr[6] = {ctx->c_emb, ctx->c, ctx->n_blocks, ctx->n_heads, ctx->n_pairs, V4_TOTAL_SLOTS};
    bool ok = (fwrite(magic, 1, 8, f) == 8)
           && (fwrite(hdr, sizeof(int32_t), 6, f) == 6)
           && (fwrite(&ctx->step, sizeof(uint64_t), 1, f) == 1);
    for (auto* p : ctx->all_params) {
        if (!ok) break;
        std::vector<float> h(p->n);
        HIP_CHECK(hipMemcpy(h.data(), p->w, p->n * sizeof(float), hipMemcpyDeviceToHost));
        ok = (fwrite(h.data(), sizeof(float), p->n, f) == p->n);
    }
    if (fflush(f) != 0) ok = false;
    if (fclose(f) != 0) ok = false;
    if (!ok) { std::remove(tmp.c_str()); return -2; }
    if (std::rename(tmp.c_str(), path) != 0) { std::remove(tmp.c_str()); return -3; }
    return 0;
}

int ltv4_load_weights(void* ptr, const char* path) {
    auto* ctx = (V4Ctx*)ptr;
    FILE* f = fopen(path, "rb");
    if (!f) return -1;
    char magic[8];
    int32_t hdr[6];
    uint64_t step = 0;
    if (fread(magic, 1, 8, f) != 8 || memcmp(magic, "LTV40001", 8) != 0 ||
        fread(hdr, sizeof(int32_t), 6, f) != 6 ||
        fread(&step, sizeof(uint64_t), 1, f) != 1) {
        fclose(f);
        return -2;
    }
    if (hdr[0] != ctx->c_emb || hdr[1] != ctx->c || hdr[2] != ctx->n_blocks ||
        hdr[3] != ctx->n_heads || hdr[4] != ctx->n_pairs || hdr[5] != V4_TOTAL_SLOTS) {
        fprintf(stderr, "ltv4_load_weights: shape mismatch\n");
        fclose(f);
        return -3;
    }
    ctx->step = step;
    for (auto* p : ctx->all_params) {
        std::vector<float> h(p->n);
        if (fread(h.data(), sizeof(float), p->n, f) != p->n) {
            fclose(f);
            return -4;
        }
        HIP_CHECK(hipMemcpy(p->w, h.data(), p->n * sizeof(float), hipMemcpyHostToDevice));
    }
    fclose(f);
    return 0;
}

} // extern "C"
