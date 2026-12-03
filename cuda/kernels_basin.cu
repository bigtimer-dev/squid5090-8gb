// BasinKV Bounded-VRAM Sparse Bulk KV Kernels for Inkling-2-Mini (squid5090)
//
// Exploits squid5090's native global attention split:
//   - local_tail_attn_tc_kernel handles [tail_start .. pos0+B-1] (last 1024..1046 tokens, exact inline rel_bias)
//     from a tiny 1536-slot VRAM ring (k_cache/v_cache).
//   - global_attn_bulk_splitk_basin_kernel handles [0 .. tail_start-1] (pure NoPE, zero rel_bias)
//     from a bounded per-head HND hot slab (W_BLKS x 16 tokens in Q4, e.g. 2048 tokens = 17 MiB across all 8 global visits).
//   - Full global KV history lives in mapped pinned host RAM (NHD Q4, 1.06 GiB @ 128K), indexed on GPU
//     by Quest INT8 (alpha=0.25, 132 MiB @ 128K) with 1-hop successor (b+1) co-fetch for coding agents.
//   - Lookahead prefetch runs asynchronously on basin_stream inside CUDA graphs, overlapped behind the 5 SWA layers
//     between consecutive global visits.

#include "kernels.hpp"
#include "kernels_common.cuh"
#include <cmath>

namespace squid {

namespace {

constexpr int BASIN_BLK = 16;
constexpr int BASIN_SINK_BLKS = 4;
constexpr int BASIN_MAX_SPARSE = 512; // up to 8192 resident bulk tokens
constexpr int BASIN_MAX_CAP = 32;

__device__ __forceinline__ uint32_t float_to_ordered_u32(float f) {
    uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ bool is_valid_score(float f) {
    return !isnan(f) && (f > -INFINITY);
}

__device__ __forceinline__ float read_eff_score(
    const float* __restrict__ score_row, int b, int elig_start, bool cofetch) {
    float sc = score_row[b];
    if (cofetch && b > elig_start) {
        float prev = score_row[b - 1];
        if (is_valid_score(prev)) {
            float boosted = nextafterf(prev, -INFINITY);
            if (!is_valid_score(sc) || boosted > sc) sc = boosted;
        }
    }
    return sc;
}

// ============================================================================
// 1. Seal Q4 blocks [blk_start .. blk_start + n_blks) into Quest INT8 index
//    Grid = dim3(n_blks, NUM_KV_HEADS), Block = 128 (tid = 0..127 -> HEAD_DIM)
// ============================================================================
__global__ void __launch_bounds__(128)
basin_seal_quest_from_q4_kernel(
    const uint8_t* __restrict__ k_q4,      // NHD [src_cap, KV_DIM/2] (VRAM ring or mapped pinned host)
    const __half* __restrict__ k_scale,    // NHD [src_cap, 16]
    int src_cap,
    int blk_start,
    int n_blks,
    int M,
    int8_t* __restrict__ idx_kmin,         // [NUM_KV_HEADS, M, HEAD_DIM]
    int8_t* __restrict__ idx_kmax,         // [NUM_KV_HEADS, M, HEAD_DIM]
    float* __restrict__ idx_smin,          // [NUM_KV_HEADS, M]
    float* __restrict__ idx_smax) {        // [NUM_KV_HEADS, M]
    int blk = blk_start + (int)blockIdx.x;
    int h = (int)blockIdx.y;
    int tid = threadIdx.x; // 0..127
    if (blk >= M || h >= NUM_KV_HEADS) return;

    int byte_in_head = tid >> 1;
    int shift = (tid & 1) * 4;
    int grp = tid >> 6; // 0 or 1

    float kmin = 1e30f;
    float kmax = -1e30f;
    int base_tok = blk * BASIN_BLK;
    #pragma unroll
    for (int off = 0; off < BASIN_BLK; ++off) {
        int slot = (base_tok + off) % src_cap;
        uint8_t packed = __ldg(k_q4 + (size_t)slot * (KV_DIM >> 1) + h * 64 + byte_in_head);
        int q = int((packed >> shift) & 0xFu) - 7;
        float sc = __half2float(__ldg(k_scale + (size_t)slot * KV_Q4_SCALES_PER_TOK + h * 2 + grp));
        float v = float(q) * sc;
        kmin = fminf(kmin, v);
        kmax = fmaxf(kmax, v);
    }

    // Reduce max(|kmin|) and max(|kmax|) across 128 threads for outward-rounded INT8 scales
    __shared__ float sm_min[4], sm_max[4];
    int warp = tid >> 5;
    int lane = tid & 31;
    float wmin = warp_max(fabsf(kmin));
    float wmax = warp_max(fabsf(kmax));
    if (lane == 0) {
        sm_min[warp] = wmin;
        sm_max[warp] = wmax;
    }
    __syncthreads();

    __shared__ float s_min_sh, s_max_sh;
    if (tid == 0) {
        float amin = fmaxf(fmaxf(sm_min[0], sm_min[1]), fmaxf(sm_min[2], sm_min[3]));
        float amax = fmaxf(fmaxf(sm_max[0], sm_max[1]), fmaxf(sm_max[2], sm_max[3]));
        float smn = fmaxf(__fdiv_ru(amin, 127.0f), 1e-8f);
        float smx = fmaxf(__fdiv_ru(amax, 127.0f), 1e-8f);
        // 1-ULP outward guard
        smn = nextafterf(smn, INFINITY);
        smx = nextafterf(smx, INFINITY);
        s_min_sh = smn;
        s_max_sh = smx;
        size_t sidx = (size_t)h * M + blk;
        idx_smin[sidx] = smn;
        idx_smax[sidx] = smx;
    }
    __syncthreads();

    float smn = s_min_sh;
    float smx = s_max_sh;
    // IEEE directed-rounding divisions (immune to --use_fast_math div.approx.f32)
    // guarantee outward enclosure: qmin * smn <= kmin and qmax * smx >= kmax.
    int qmin = max(-127, min(127, (int)floorf(__fdiv_rd(kmin, smn))));
    int qmax = max(-127, min(127, (int)ceilf(__fdiv_ru(kmax, smx))));
    size_t oidx = ((size_t)h * M + blk) * HEAD_DIM + tid;
    idx_kmin[oidx] = static_cast<int8_t>(qmin);
    idx_kmax[oidx] = static_cast<int8_t>(qmax);
}

// ============================================================================
// 2. Snapshot Q [B, Q_DIM] from qrgs [B, QRGS_STRIDE] so basin_stream can run
//    asynchronously while stream moves on to subsequent SWA visits.
// ============================================================================
__global__ void __launch_bounds__(256)
basin_snapshot_q_kernel(
    const float* __restrict__ qrgs, // [B, QRGS_STRIDE]
    float* __restrict__ q_snap,     // [B, Q_DIM]
    int B) {
    constexpr int QRGS_STRIDE = Q_DIM + R_DIM + Q_DIM + NUM_HEADS;
    int idx = (int)blockIdx.x * 256 + threadIdx.x;
    int total = B * Q_DIM;
    if (idx >= total) return;
    int b = idx / Q_DIM;
    int d = idx - b * Q_DIM;
    q_snap[idx] = qrgs[(size_t)b * QRGS_STRIDE + d];
}

// ============================================================================
// 3. Quest INT8 Block Scorer (alpha = 0.25, max over GQA=3 and batch B=1..8)
//    Grid = dim3((M + 31) / 32, NUM_KV_HEADS), Block = 256 (8 warps x 4 blks/warp)
// ============================================================================
__global__ void __launch_bounds__(256)
basin_quest_score_kernel(
    const float* __restrict__ q_snap,      // [B, NUM_HEADS, HEAD_DIM]
    const int8_t* __restrict__ idx_kmin,   // [NUM_KV_HEADS, M, HEAD_DIM]
    const int8_t* __restrict__ idx_kmax,   // [NUM_KV_HEADS, M, HEAD_DIM]
    const float* __restrict__ idx_smin,    // [NUM_KV_HEADS, M]
    const float* __restrict__ idx_smax,    // [NUM_KV_HEADS, M]
    float* __restrict__ scores_out,        // [NUM_KV_HEADS, M]
    int B,
    int M,
    int elig_end_override,                 // >= 0 during priming; < 0 -> compute from *d_pos
    const int32_t* __restrict__ d_pos,
    float alpha) {
    constexpr int WARPS = 8;
    constexpr int BLKS_PER_WARP = 4;
    constexpr int BLKS_PER_CTA = WARPS * BLKS_PER_WARP; // 32

    int h = (int)blockIdx.y;
    int tile_start = (int)blockIdx.x * BLKS_PER_CTA;
    if (h >= NUM_KV_HEADS || tile_start >= M) return;
    int tile_end = min(M, tile_start + BLKS_PER_CTA);

    int elig_end = elig_end_override;
    if (elig_end < 0) {
        int pos0 = *d_pos;
        int next_pos = pos0 + B;
        int tail_start = (next_pos - REL_EXTENT + 1) & ~15;
        int sealed_blks = pos0 >> 4;
        elig_end = (tail_start > 0) ? (tail_start >> 4) : 0;
        if (elig_end > sealed_blks) elig_end = sealed_blks;
        if (elig_end > M) elig_end = M;
    }

    int tid = threadIdx.x;
    float* out_row = scores_out + (size_t)h * M;
    if (tile_start >= elig_end || tile_end <= BASIN_SINK_BLKS) {
        for (int b = tile_start + tid; b < tile_end; b += 256) out_row[b] = -INFINITY;
        return;
    }

    // Precompute q_hi and q_lo for all GQA_RATIO * B queries (max 3 * 8 = 24 queries * 128 = 3072 floats = 12 KB)
    __shared__ float s_qhi[GQA_RATIO * MTP_BLOCK_SIZE * HEAD_DIM];
    __shared__ float s_qlo[GQA_RATIO * MTP_BLOCK_SIZE * HEAD_DIM];
    int q_cnt = GQA_RATIO * B;
    float c_hi = 0.5f * (1.0f + alpha);
    float c_lo = 0.5f * (1.0f - alpha);
    for (int idx = tid; idx < q_cnt * HEAD_DIM; idx += 256) {
        int qi = idx >> 7;
        int d = idx & 127;
        int tok = qi / GQA_RATIO;
        int gqa = qi - tok * GQA_RATIO;
        int qh = h * GQA_RATIO + gqa;
        float qf = q_snap[(size_t)tok * Q_DIM + qh * HEAD_DIM + d];
        float qp = (qf > 0.0f) ? qf : 0.0f;
        float qn = (qf < 0.0f) ? qf : 0.0f;
        s_qhi[idx] = c_hi * qp + c_lo * qn;
        s_qlo[idx] = c_hi * qn + c_lo * qp;
    }
    __syncthreads();

    int warp = tid >> 5;
    int lane = tid & 31;
    const int8_t* kmin_h = idx_kmin + (size_t)h * M * HEAD_DIM;
    const int8_t* kmax_h = idx_kmax + (size_t)h * M * HEAD_DIM;
    const float* smin_h = idx_smin + (size_t)h * M;
    const float* smax_h = idx_smax + (size_t)h * M;

    #pragma unroll
    for (int it = 0; it < BLKS_PER_WARP; ++it) {
        int b = tile_start + it * WARPS + warp;
        if (b >= tile_end) break;
        if (b < BASIN_SINK_BLKS || b >= elig_end) {
            if (lane == 0) out_row[b] = -INFINITY;
            continue;
        }
        float smn = smin_h[b];
        float smx = smax_h[b];
        const int8_t* kmn_b = kmin_h + (size_t)b * HEAD_DIM;
        const int8_t* kmx_b = kmax_h + (size_t)b * HEAD_DIM;

        // Each lane loads 4 dims (lane, lane+32, lane+64, lane+96)
        float fn0 = float(kmn_b[lane])      * smn, fx0 = float(kmx_b[lane])      * smx;
        float fn1 = float(kmn_b[lane + 32]) * smn, fx1 = float(kmx_b[lane + 32]) * smx;
        float fn2 = float(kmn_b[lane + 64]) * smn, fx2 = float(kmx_b[lane + 64]) * smx;
        float fn3 = float(kmn_b[lane + 96]) * smn, fx3 = float(kmx_b[lane + 96]) * smx;

        float best = -INFINITY;
        for (int qi = 0; qi < q_cnt; ++qi) {
            const float* qhi = s_qhi + qi * HEAD_DIM;
            const float* qlo = s_qlo + qi * HEAD_DIM;
            float acc = fmaf(qhi[lane],      fx0, qlo[lane]      * fn0);
            acc       = fmaf(qhi[lane + 32], fx1, fmaf(qlo[lane + 32], fn1, acc));
            acc       = fmaf(qhi[lane + 64], fx2, fmaf(qlo[lane + 64], fn2, acc));
            acc       = fmaf(qhi[lane + 96], fx3, fmaf(qlo[lane + 96], fn3, acc));
            acc = warp_sum(acc);
            if (acc > best) best = acc;
        }
        if (lane == 0) out_row[b] = best;
    }
}

// ============================================================================
// 4. Single-Launch Top-K + 1-Hop Successor Co-Fetch + LRU Eviction + Rebind
//    Grid = NUM_KV_HEADS (8), Block = 256
// ============================================================================
__global__ void __launch_bounds__(256)
basin_select_evict_rebind_kernel(
    const float* __restrict__ scores,     // [NUM_KV_HEADS, M]
    int32_t* __restrict__ gpu_to_cpu,     // [NUM_KV_HEADS, W_BLKS]
    int32_t* __restrict__ cpu_to_gpu,     // [NUM_KV_HEADS, M]
    int32_t* __restrict__ slot_lrs,       // [NUM_KV_HEADS, W_BLKS]
    int32_t* __restrict__ admit_src,      // [NUM_KV_HEADS, C_max]
    int32_t* __restrict__ admit_dst,      // [NUM_KV_HEADS, C_max]
    int32_t* __restrict__ d_step_per_h,   // [NUM_KV_HEADS]
    int B,
    int M,
    int W_BLKS,
    int C_cap,
    int C_stride,
    int elig_end_override,                // >= 0 during priming; < 0 -> compute from *d_pos
    const int32_t* __restrict__ d_pos,
    int cofetch_flag) {
    int h = (int)blockIdx.x;
    int tid = threadIdx.x;
    if (h >= NUM_KV_HEADS) return;

    int32_t* my_admit_src = admit_src + (size_t)h * C_stride;
    int32_t* my_admit_dst = admit_dst + (size_t)h * C_stride;
    for (int j = tid; j < C_stride; j += 256) {
        my_admit_src[j] = -1;
        my_admit_dst[j] = -1;
    }

    int elig_end = elig_end_override;
    if (elig_end < 0) {
        int pos0 = *d_pos;
        int next_pos = pos0 + B;
        int tail_start = (next_pos - REL_EXTENT + 1) & ~15;
        int sealed_blks = pos0 >> 4;
        elig_end = (tail_start > 0) ? (tail_start >> 4) : 0;
        if (elig_end > sealed_blks) elig_end = sealed_blks;
        if (elig_end > M) elig_end = M;
    }

    int32_t* g2c = gpu_to_cpu + (size_t)h * W_BLKS;
    int32_t* c2g = cpu_to_gpu + (size_t)h * M;
    int32_t* lrs = slot_lrs + (size_t)h * W_BLKS;

    __shared__ int32_t s_step;
    if (tid == 0) {
        s_step = d_step_per_h[h] + 1;
        d_step_per_h[h] = s_step;
    }
    __syncthreads();
    int32_t step = s_step;

    int s_cnt = W_BLKS - BASIN_SINK_BLKS;
    if (s_cnt > BASIN_MAX_SPARSE) s_cnt = BASIN_MAX_SPARSE;

    // Ensure sink blocks [0 .. min(elig_end, BASIN_SINK_BLKS)) are admitted into slots [0..3]
    __shared__ int32_t s_n_admit;
    if (tid == 0) s_n_admit = 0;
    __syncthreads();

    if (tid == 0) {
        int sink_lim = min(elig_end, BASIN_SINK_BLKS);
        for (int b = 0; b < sink_lim && s_n_admit < C_cap; ++b) {
            if (g2c[b] != b) {
                int old = g2c[b];
                if (old >= 0 && old < M) c2g[old] = -1;
                g2c[b] = b;
                c2g[b] = b;
                lrs[b] = step;
                int idx = s_n_admit++;
                my_admit_src[idx] = b;
                my_admit_dst[idx] = b;
            }
        }
    }
    __syncthreads();

    int n_elig = elig_end - BASIN_SINK_BLKS;
    if (n_elig <= 0 || s_cnt <= 0) return;

    // Fast path: all eligible blocks fit directly in slots [BASIN_SINK_BLKS .. elig_end)
    if (n_elig <= s_cnt) {
        if (tid == 0) {
            for (int b = BASIN_SINK_BLKS; b < elig_end && s_n_admit < C_cap; ++b) {
                if (c2g[b] >= 0) {
                    lrs[c2g[b]] = step;
                    continue;
                }
                // Find an empty slot in [BASIN_SINK_BLKS .. BASIN_SINK_BLKS + s_cnt)
                int target_slot = -1;
                if (b < BASIN_SINK_BLKS + s_cnt && g2c[b] < 0) {
                    target_slot = b;
                } else {
                    for (int s = BASIN_SINK_BLKS; s < BASIN_SINK_BLKS + s_cnt; ++s) {
                        if (g2c[s] < 0) { target_slot = s; break; }
                    }
                }
                if (target_slot < 0) break;
                g2c[target_slot] = b;
                c2g[b] = target_slot;
                lrs[target_slot] = step;
                int idx = s_n_admit++;
                my_admit_src[idx] = b;
                my_admit_dst[idx] = target_slot;
            }
        }
        return;
    }

    // Sparse path (n_elig > s_cnt): 4-pass 8-bit radix top-K over [BASIN_SINK_BLKS .. elig_end)
    const bool cofetch = (cofetch_flag != 0);
    const float* score_row = scores + (size_t)h * M;
    int K_req = s_cnt;

    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_prefix, s_mask, s_remaining, s_n_greater;
    __shared__ int32_t s_top_blk[BASIN_MAX_SPARSE];
    __shared__ uint32_t s_top_u[BASIN_MAX_SPARSE];
    __shared__ int32_t s_gt_cnt, s_eq_cnt;
    __shared__ uint32_t s_prot[16]; // bitmask for up to 512 sparse slots

    if (tid == 0) {
        s_prefix = 0u;
        s_mask = 0u;
        s_remaining = (uint32_t)K_req;
        s_n_greater = 0u;
    }
    __syncthreads();

    // 4 radix passes (MSByte -> LSByte) to find the exact K-th largest ordered_u32 score!
    #pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        int shift = 24 - pass * 8;
        s_hist[tid] = 0u;
        __syncthreads();

        uint32_t pref = s_prefix;
        uint32_t msk = s_mask;
        for (int b = BASIN_SINK_BLKS + tid; b < elig_end; b += 256) {
            float sc = read_eff_score(score_row, b, BASIN_SINK_BLKS, cofetch);
            if (is_valid_score(sc)) {
                uint32_t u = float_to_ordered_u32(sc);
                if ((u & msk) == pref) {
                    atomicAdd(&s_hist[(u >> shift) & 0xFFu], 1u);
                }
            }
        }
        __syncthreads();

        if (tid == 0) {
            uint32_t acc = 0u;
            uint32_t rem = s_remaining;
            int chosen = 0;
            for (int bin = 255; bin >= 0; --bin) {
                uint32_t cnt = s_hist[bin];
                if (acc + cnt >= rem) {
                    s_n_greater += acc;
                    s_remaining = rem - acc;
                    chosen = bin;
                    break;
                }
                acc += cnt;
            }
            s_prefix |= ((uint32_t)chosen << shift);
            s_mask |= (0xFFu << shift);
        }
        __syncthreads();
    }

    uint32_t thresh = s_prefix;
    if (tid == 0) {
        s_gt_cnt = 0;
        s_eq_cnt = 0;
    }
    if (tid < 16) s_prot[tid] = 0u;
    __syncthreads();

    // Collect top K_req blocks: all strictly > thresh first, then up to s_remaining equal to thresh
    int eq_lim = (int)s_remaining;
    int gt_lim = K_req - eq_lim;
    for (int b = BASIN_SINK_BLKS + tid; b < elig_end; b += 256) {
        float sc = read_eff_score(score_row, b, BASIN_SINK_BLKS, cofetch);
        if (!is_valid_score(sc)) continue;
        uint32_t u = float_to_ordered_u32(sc);
        if (u > thresh) {
            int idx = atomicAdd(&s_gt_cnt, 1);
            if (idx < gt_lim) {
                s_top_blk[idx] = b;
                s_top_u[idx] = u;
            }
        } else if (u == thresh) {
            int idx = atomicAdd(&s_eq_cnt, 1);
            if (idx < eq_lim) {
                int pos = gt_lim + idx;
                if (pos < K_req) {
                    s_top_blk[pos] = b;
                    s_top_u[pos] = u;
                }
            }
        }
    }
    __syncthreads();

    int k_found = min(s_gt_cnt, gt_lim) + min(s_eq_cnt, eq_lim);
    if (k_found > K_req) k_found = K_req;

    // Mark resident hits in s_prot and refresh their lrs
    for (int i = tid; i < k_found; i += 256) {
        int b = s_top_blk[i];
        int slot = c2g[b];
        if (slot >= BASIN_SINK_BLKS && slot < BASIN_SINK_BLKS + s_cnt) {
            int rel = slot - BASIN_SINK_BLKS;
            atomicOr(&s_prot[rel >> 5], 1u << (rel & 31));
            lrs[slot] = step;
        }
    }
    __syncthreads();

    // Thread 0 picks the highest-scoring up to (C_cap - s_n_admit) misses and evicts lowest-lrs unprotected slots!
    // (s_cnt <= 512, C_cap <= 32 -> < 2 us on SM!)
    if (tid == 0) {
        int rem_cap = C_cap - s_n_admit;
        if (rem_cap > BASIN_MAX_CAP) rem_cap = BASIN_MAX_CAP;
        // Repeatedly pick best remaining miss (at most C_cap <= 32 iterations over k_found <= 124!)
        for (int m = 0; m < rem_cap; ++m) {
            int best_i = -1;
            uint32_t best_u = 0u;
            for (int i = 0; i < k_found; ++i) {
                int b = s_top_blk[i];
                if (b < 0 || c2g[b] >= 0) continue;
                uint32_t u = s_top_u[i];
                if (best_i < 0 || u > best_u) {
                    best_i = i;
                    best_u = u;
                }
            }
            if (best_i < 0) break;
            int admit_b = s_top_blk[best_i];
            s_top_blk[best_i] = -1;

            // Pick victim slot: prefer empty slot, else lowest lrs among unprotected slots
            int victim = -1;
            int32_t victim_lrs = 0x7fffffff;
            for (int rel = 0; rel < s_cnt; ++rel) {
                if ((s_prot[rel >> 5] >> (rel & 31)) & 1u) continue;
                int slot = BASIN_SINK_BLKS + rel;
                if (g2c[slot] < 0) {
                    victim = slot;
                    break;
                }
                if (lrs[slot] < victim_lrs) {
                    victim_lrs = lrs[slot];
                    victim = slot;
                }
            }
            if (victim < 0) break;

            int old_b = g2c[victim];
            if (old_b >= 0 && old_b < M) c2g[old_b] = -1;
            g2c[victim] = admit_b;
            c2g[admit_b] = victim;
            lrs[victim] = step;
            int vrel = victim - BASIN_SINK_BLKS;
            s_prot[vrel >> 5] |= (1u << (vrel & 31));

            int idx = s_n_admit++;
            my_admit_src[idx] = admit_b;
            my_admit_dst[idx] = victim;
        }
    }
}

// ============================================================================
// 5. Coalesced Zero-Copy UVA Gather from Pinned NHD Host Q4 -> VRAM HND Hot Slab
//    Grid = dim3(C_stride, NUM_KV_HEADS), Block = 128 (16 tokens x 8 threads/tok)
//    Each thread copies 8 bytes K + 8 bytes V (exact 64-byte PCIe cache-line reads!)
// ============================================================================
__global__ void __launch_bounds__(128)
basin_uva_gather_q4_kernel(
    const uint8_t* __restrict__ host_k,   // NHD [max_ctx, KV_DIM/2] mapped pinned host
    const uint8_t* __restrict__ host_v,
    const __half* __restrict__ host_ks,   // NHD [max_ctx, 16]
    const __half* __restrict__ host_vs,
    uint8_t* __restrict__ hot_k,          // HND [NUM_KV_HEADS, W_tok, 64]
    uint8_t* __restrict__ hot_v,
    __half* __restrict__ hot_ks,          // HND [NUM_KV_HEADS, W_tok, 2]
    __half* __restrict__ hot_vs,
    const int32_t* __restrict__ admit_src,// [NUM_KV_HEADS, C_stride]
    const int32_t* __restrict__ admit_dst,
    int W_tok,
    int C_stride) {
    int j = (int)blockIdx.x;
    int h = (int)blockIdx.y;
    int tid = threadIdx.x; // 0..127
    if (h >= NUM_KV_HEADS || j >= C_stride) return;

    int src_blk = admit_src[(size_t)h * C_stride + j];
    int dst_slot = admit_dst[(size_t)h * C_stride + j];
    if (src_blk < 0 || dst_slot < 0) return;

    int off = tid >> 3; // 0..15 token inside block
    int w = tid & 7;    // 0..7 uint64_t (8 bytes x 8 = 64 bytes = 128 Q4 nibbles!)

    int src_tok = src_blk * BASIN_BLK + off;
    int dst_tok = dst_slot * BASIN_BLK + off;

    const uint64_t* sk = reinterpret_cast<const uint64_t*>(host_k + (size_t)src_tok * (KV_DIM >> 1) + h * 64);
    const uint64_t* sv = reinterpret_cast<const uint64_t*>(host_v + (size_t)src_tok * (KV_DIM >> 1) + h * 64);
    uint64_t* dk = reinterpret_cast<uint64_t*>(hot_k + ((size_t)h * W_tok + dst_tok) * 64);
    uint64_t* dv = reinterpret_cast<uint64_t*>(hot_v + ((size_t)h * W_tok + dst_tok) * 64);

    dk[w] = __ldg(sk + w);
    dv[w] = __ldg(sv + w);

    if (w < 2) {
        size_t s_off = (size_t)src_tok * KV_Q4_SCALES_PER_TOK + h * 2 + w;
        size_t d_off = ((size_t)h * W_tok + dst_tok) * 2 + w;
        hot_ks[d_off] = __ldg(host_ks + s_off);
        hot_vs[d_off] = __ldg(host_vs + s_off);
    }
}

// ============================================================================
// 6. HND Q4 Tensor Core Split-K Bulk Attention over Bounded Hot Slab!
//    Reads ONLY W_tok (e.g. 2048) per-head contiguous hot tokens!
//    Skips any empty slots (gpu_to_cpu[h, blk] < 0).
// ============================================================================
__device__ __forceinline__ KvRaw8<2> load_hnd_q4_raw(
    const uint8_t* __restrict__ hot_cache, const __half* __restrict__ hot_scales,
    int h, int W_tok, int slot_tok, int sub) {
    KvRaw8<2> r;
    size_t base = ((size_t)h * W_tok + slot_tok);
    r.d = __ldg(reinterpret_cast<const uint32_t*>(hot_cache + base * 64) + sub);
    r.sc = __ldg(hot_scales + base * 2 + (sub >> 3));
    return r;
}

template <int B_CONST>
__global__ void __launch_bounds__((GQA_RATIO * B_CONST > 16) ? 128 : 64)
global_attn_bulk_splitk_basin_kernel(
    const float* __restrict__ qrgs,        // [B, 6552]
    const uint8_t* __restrict__ hot_k,     // HND [NUM_KV_HEADS, W_tok, 64]
    const uint8_t* __restrict__ hot_v,
    const __half* __restrict__ hot_ks,     // HND [NUM_KV_HEADS, W_tok, 2]
    const __half* __restrict__ hot_vs,
    const int32_t* __restrict__ gpu_to_cpu,// [NUM_KV_HEADS, W_BLKS]
    int W_BLKS,
    const int32_t* __restrict__ d_pos,
    float* __restrict__ split_buf) {
    constexpr int Q_CNT = GQA_RATIO * B_CONST;
    constexpr int NM = (Q_CNT > 16) ? 2 : 1;
    constexpr int THREADS = (NM == 2) ? 128 : 64;
    constexpr int QRGS_STRIDE = Q_DIM + R_DIM + Q_DIM + NUM_HEADS;

    int kvh = (int)blockIdx.x;
    int split_slot = (int)blockIdx.y;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int grp = lane >> 2;
    int tid4 = lane & 3;
    int slice = warp & 1;
    int m_tile = warp >> 1;

    float* s_m_out = split_buf + SPLIT_M_OFF;
    float* s_d_out = split_buf + SPLIT_D_OFF;
    float* s_o_out = split_buf + SPLIT_O_OFF;

    int pos0 = *d_pos;
    int tail_start = (pos0 - REL_EXTENT + 1) & ~15;
    if (tail_start <= 0) return;

    int elig_blks = tail_start >> 4;
    int active_blks = min(elig_blks, W_BLKS);
    int active_toks = active_blks * BASIN_BLK;
    int W_tok = W_BLKS * BASIN_BLK;

    // Split active_blks across KV_SPLIT_K splits aligned to 2-block (32-token) tiles where possible
    int blk_chunk = (active_blks + KV_SPLIT_K - 1) / KV_SPLIT_K;
    int b_start = split_slot * blk_chunk;
    int b_end = min(active_blks, b_start + blk_chunk);

    if (b_start >= b_end) {
        if (tid < Q_CNT) {
            int gqa = tid % GQA_RATIO;
            int b = tid / GQA_RATIO;
            int h = kvh * GQA_RATIO + gqa;
            int idx = (h * 8 + b) * KV_TOTAL_SPLITS + split_slot;
            s_m_out[idx] = -1e30f;
            s_d_out[idx] = 0.0f;
        }
        return;
    }

    int q0 = m_tile * 16 + grp;
    int q1 = m_tile * 16 + grp + 8;
    const float* qp0 = nullptr;
    const float* qp1 = nullptr;
    if (q0 < Q_CNT) {
        int h0 = kvh * GQA_RATIO + (q0 % GQA_RATIO);
        int b0 = q0 / GQA_RATIO;
        qp0 = qrgs + (size_t)b0 * QRGS_STRIDE + h0 * HEAD_DIM;
    }
    if (q1 < Q_CNT) {
        int h1 = kvh * GQA_RATIO + (q1 % GQA_RATIO);
        int b1 = q1 / GQA_RATIO;
        qp1 = qrgs + (size_t)b1 * QRGS_STRIDE + h1 * HEAD_DIM;
    }

    uint32_t q_reg[8][4];
    #pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
        int k_off = kt * 16;
        if (qp0) {
            __half2 h0 = __floats2half2_rn(qp0[k_off + tid4 * 2] * INV_SQRT_HEAD_DIM,
                                           qp0[k_off + tid4 * 2 + 1] * INV_SQRT_HEAD_DIM);
            __half2 h2 = __floats2half2_rn(qp0[k_off + tid4 * 2 + 8] * INV_SQRT_HEAD_DIM,
                                           qp0[k_off + tid4 * 2 + 9] * INV_SQRT_HEAD_DIM);
            q_reg[kt][0] = *reinterpret_cast<uint32_t*>(&h0);
            q_reg[kt][2] = *reinterpret_cast<uint32_t*>(&h2);
        } else {
            q_reg[kt][0] = 0u;
            q_reg[kt][2] = 0u;
        }
        if (qp1) {
            __half2 h1 = __floats2half2_rn(qp1[k_off + tid4 * 2] * INV_SQRT_HEAD_DIM,
                                           qp1[k_off + tid4 * 2 + 1] * INV_SQRT_HEAD_DIM);
            __half2 h3 = __floats2half2_rn(qp1[k_off + tid4 * 2 + 8] * INV_SQRT_HEAD_DIM,
                                           qp1[k_off + tid4 * 2 + 9] * INV_SQRT_HEAD_DIM);
            q_reg[kt][1] = *reinterpret_cast<uint32_t*>(&h1);
            q_reg[kt][3] = *reinterpret_cast<uint32_t*>(&h3);
        } else {
            q_reg[kt][1] = 0u;
            q_reg[kt][3] = 0u;
        }
    }

    float m0 = -1e30f, m1 = -1e30f;
    float d0 = 0.0f, d1 = 0.0f;
    float o[16][4];
    #pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
        o[nt][0] = o[nt][1] = o[nt][2] = o[nt][3] = 0.0f;
    }

    __shared__ union {
        struct {
            __half s_k[32][HEAD_DIM + 8];
            __half s_v[32][HEAD_DIM + 8];
        } kv;
        struct {
            float m[16][2];
            float d[16][2];
            float o[2][16][HEAD_DIM];
        } red;
    } smem;

    int c0 = tid4 * 2;
    int c1 = tid4 * 2 + 1;
    int t_base = slice * 16;
    int k_ld_row = t_base + ((lane & 16) >> 1) + (lane & 7);
    int k_ld_col = (lane & 8);
    int v_ld_row = t_base + (lane & 15);
    const int32_t* g2c = gpu_to_cpu + (size_t)kvh * W_BLKS;

    // Process 2 blocks (32 tokens) per tile; each slice (16 tokens) corresponds to exactly 1 BasinKV slot!
    for (int b0 = b_start; b0 < b_end; b0 += 2) {
        int b1 = b0 + 1;
        bool valid0 = (g2c[b0] >= 0 && g2c[b0] < elig_blks);
        bool valid1 = (b1 < b_end) && (g2c[b1] >= 0 && g2c[b1] < elig_blks);
        if (!valid0 && !valid1) continue;

        #pragma unroll
        for (int idx = tid; idx < 512; idx += THREADS) {
            int t_loc = idx >> 4;
            int sub = idx & 15;
            bool ok = (t_loc < 16) ? valid0 : valid1;
            if (ok) {
                int slot_tok = b0 * BASIN_BLK + t_loc;
                KvRaw8<2> rk = load_hnd_q4_raw(hot_k, hot_ks, kvh, W_tok, slot_tok, sub);
                KvRaw8<2> rv = load_hnd_q4_raw(hot_v, hot_vs, kvh, W_tok, slot_tok, sub);
                *reinterpret_cast<uint4*>(&smem.kv.s_k[t_loc][sub * 8]) = kv_raw_to_h2x4<2>(rk);
                *reinterpret_cast<uint4*>(&smem.kv.s_v[t_loc][sub * 8]) = kv_raw_to_h2x4<2>(rv);
            } else {
                *reinterpret_cast<uint4*>(&smem.kv.s_k[t_loc][sub * 8]) = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(&smem.kv.s_v[t_loc][sub * 8]) = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        bool my_ok = (slice == 0) ? valid0 : valid1;
        if (my_ok) {
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
            #pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
                uint32_t kb0, kb1, kb2, kb3;
                ldmatrix_x4(kb0, kb1, kb2, kb3, &smem.kv.s_k[k_ld_row][kt * 16 + k_ld_col]);
                mma_m16n8k16_f32_f16(s0, s1, s2, s3,
                                     q_reg[kt][0], q_reg[kt][1], q_reg[kt][2], q_reg[kt][3],
                                     kb0, kb1, s0, s1, s2, s3);
                mma_m16n8k16_f32_f16(s4, s5, s6, s7,
                                     q_reg[kt][0], q_reg[kt][1], q_reg[kt][2], q_reg[kt][3],
                                     kb2, kb3, s4, s5, s6, s7);
            }

            float rmax0 = fmaxf(fmaxf(s0, s1), fmaxf(s4, s5));
            rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 1));
            rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 2));
            float rmax1 = fmaxf(fmaxf(s2, s3), fmaxf(s6, s7));
            rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 1));
            rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 2));

            float m0_new = fmaxf(m0, rmax0);
            float m1_new = fmaxf(m1, rmax1);
            float alpha0 = (m0 > -1e29f) ? __expf(m0 - m0_new) : 0.0f;
            float alpha1 = (m1 > -1e29f) ? __expf(m1 - m1_new) : 0.0f;

            #pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                o[nt][0] *= alpha0;
                o[nt][1] *= alpha0;
                o[nt][2] *= alpha1;
                o[nt][3] *= alpha1;
            }

            float ps0 = __expf(s0 - m0_new), ps1 = __expf(s1 - m0_new);
            float ps4 = __expf(s4 - m0_new), ps5 = __expf(s5 - m0_new);
            float ps2 = __expf(s2 - m1_new), ps3 = __expf(s3 - m1_new);
            float ps6 = __expf(s6 - m1_new), ps7 = __expf(s7 - m1_new);

            float rsum0 = ps0 + ps1 + ps4 + ps5;
            rsum0 += __shfl_xor_sync(0xffffffffu, rsum0, 1);
            rsum0 += __shfl_xor_sync(0xffffffffu, rsum0, 2);
            float rsum1 = ps2 + ps3 + ps6 + ps7;
            rsum1 += __shfl_xor_sync(0xffffffffu, rsum1, 1);
            rsum1 += __shfl_xor_sync(0xffffffffu, rsum1, 2);
            d0 = d0 * alpha0 + rsum0; m0 = m0_new;
            d1 = d1 * alpha1 + rsum1; m1 = m1_new;

            __half2 hp0 = __floats2half2_rn(ps0, ps1);
            __half2 hp1 = __floats2half2_rn(ps2, ps3);
            __half2 hp2 = __floats2half2_rn(ps4, ps5);
            __half2 hp3 = __floats2half2_rn(ps6, ps7);
            uint32_t pa0 = *reinterpret_cast<uint32_t*>(&hp0);
            uint32_t pa1 = *reinterpret_cast<uint32_t*>(&hp1);
            uint32_t pa2 = *reinterpret_cast<uint32_t*>(&hp2);
            uint32_t pa3 = *reinterpret_cast<uint32_t*>(&hp3);

            #pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                uint32_t vb0, vb1;
                ldmatrix_x2_trans(vb0, vb1, &smem.kv.s_v[v_ld_row][nt * 8]);
                mma_m16n8k16_f32_f16(o[nt][0], o[nt][1], o[nt][2], o[nt][3],
                                     pa0, pa1, pa2, pa3,
                                     vb0, vb1,
                                     o[nt][0], o[nt][1], o[nt][2], o[nt][3]);
            }
        }
        __syncthreads();
    }

    // Reduce 2 token-slices per M-tile into split_buf[split_slot]
    for (int mt = 0; mt < NM; ++mt) {
        if (m_tile == mt) {
            if (tid4 == 0) {
                smem.red.m[grp][slice]     = m0;
                smem.red.d[grp][slice]     = d0;
                smem.red.m[grp + 8][slice] = m1;
                smem.red.d[grp + 8][slice] = d1;
            }
            #pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                smem.red.o[slice][grp][nt * 8 + c0]     = o[nt][0];
                smem.red.o[slice][grp][nt * 8 + c1]     = o[nt][1];
                smem.red.o[slice][grp + 8][nt * 8 + c0] = o[nt][2];
                smem.red.o[slice][grp + 8][nt * 8 + c1] = o[nt][3];
            }
        }
        __syncthreads();

        for (int i = tid; i < 16 * HEAD_DIM; i += THREADS) {
            int qi = i >> 7;
            int dim = i & 127;
            int q_glob = mt * 16 + qi;
            if (q_glob < Q_CNT) {
                int gqa = q_glob % GQA_RATIO;
                int b = q_glob / GQA_RATIO;
                int h = kvh * GQA_RATIO + gqa;
                int idx = (h * 8 + b) * KV_TOTAL_SPLITS + split_slot;
                float gm = fmaxf(smem.red.m[qi][0], smem.red.m[qi][1]);
                float gd = 0.0f, go = 0.0f;
                if (smem.red.d[qi][0] > 0.0f) {
                    float sc = __expf(smem.red.m[qi][0] - gm);
                    gd += smem.red.d[qi][0] * sc;
                    go += smem.red.o[0][qi][dim] * sc;
                }
                if (smem.red.d[qi][1] > 0.0f) {
                    float sc = __expf(smem.red.m[qi][1] - gm);
                    gd += smem.red.d[qi][1] * sc;
                    go += smem.red.o[1][qi][dim] * sc;
                }
                if (dim == 0) {
                    s_m_out[idx] = gm;
                    s_d_out[idx] = gd;
                }
                s_o_out[(size_t)idx * HEAD_DIM + dim] = go;
            }
        }
        __syncthreads();
    }
    (void)active_toks;
}

// ============================================================================
// 7. Tiled Exact Global Prefill FlashAttention (streams 8K Q4 KV tiles through
//    idle p_moe_act_h VRAM scratch -> zero extra VRAM, works to 256K-1M!)
// ============================================================================
__global__ void __launch_bounds__(192)
p_flash_attn_prefill_tc_q4_tiled_kernel(
    const float* __restrict__ qrgs,
    const __nv_bfloat16* __restrict__ rel_proj,
    const void* __restrict__ k_tile,       // NHD Q4 [tile_len, KV_DIM/2]
    const void* __restrict__ v_tile,
    const __half* __restrict__ ks_tile,    // NHD [tile_len, 16]
    const __half* __restrict__ vs_tile,
    int kv_base_pos,                       // logical token index of slot 0 in k_tile
    int kv_tile_len,                       // number of valid tokens in k_tile
    int is_first_tile,
    int is_last_tile,
    float* __restrict__ o_acc,             // [B, Q_DIM] FP32 online accumulator
    float* __restrict__ m_acc,             // [B, NUM_HEADS]
    float* __restrict__ d_acc,             // [B, NUM_HEADS]
    __half* __restrict__ out_gated_h,      // [B, Q_DIM] written when is_last_tile != 0
    int B,
    const int32_t* __restrict__ d_pos) {
    constexpr int Q_TOK = 32;
    constexpr int Q_MAX = GQA_RATIO * Q_TOK; // 96
    constexpr int THREADS = 192;             // 6 warps
    constexpr int QRGS_STRIDE = Q_DIM + R_DIM + Q_DIM + NUM_HEADS;

    int kvh = (int)blockIdx.x;
    int q_blk = (int)blockIdx.y;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int grp = lane >> 2;
    int tid4 = lane & 3;

    int pos0 = *d_pos;
    int q_tok0 = q_blk * Q_TOK;
    int q_tok_cnt = min(Q_TOK, B - q_tok0);
    if (q_tok_cnt <= 0) return;
    int q_cnt = GQA_RATIO * q_tok_cnt;

    int q0 = warp * 16 + grp;
    int q1 = warp * 16 + grp + 8;

    int b0 = q_tok0 + (q0 / GQA_RATIO);
    int h0 = kvh * GQA_RATIO + (q0 % GQA_RATIO);
    int b1 = q_tok0 + (q1 / GQA_RATIO);
    int h1 = kvh * GQA_RATIO + (q1 % GQA_RATIO);
    int pos_q0 = pos0 + b0;
    int pos_q1 = pos0 + b1;

    __shared__ __half s_r[Q_MAX][D_REL];
    __shared__ __half s_rp[128][D_REL];
    __shared__ __half s_k[32][HEAD_DIM + 8];
    __shared__ __half s_v[32][HEAD_DIM + 8];

    const float* qp0 = (q0 < q_cnt) ? (qrgs + (size_t)b0 * QRGS_STRIDE + h0 * HEAD_DIM) : nullptr;
    const float* qp1 = (q1 < q_cnt) ? (qrgs + (size_t)b1 * QRGS_STRIDE + h1 * HEAD_DIM) : nullptr;
    const float* gp0 = (q0 < q_cnt) ? (qrgs + (size_t)b0 * QRGS_STRIDE + Q_DIM + R_DIM + h0 * HEAD_DIM) : nullptr;
    const float* gp1 = (q1 < q_cnt) ? (qrgs + (size_t)b1 * QRGS_STRIDE + Q_DIM + R_DIM + h1 * HEAD_DIM) : nullptr;

    uint32_t q_reg[8][4];
    #pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
        int k_off = kt * 16;
        if (qp0) {
            __half2 h0a = __floats2half2_rn(qp0[k_off + tid4 * 2] * INV_SQRT_HEAD_DIM,
                                            qp0[k_off + tid4 * 2 + 1] * INV_SQRT_HEAD_DIM);
            __half2 h2a = __floats2half2_rn(qp0[k_off + tid4 * 2 + 8] * INV_SQRT_HEAD_DIM,
                                            qp0[k_off + tid4 * 2 + 9] * INV_SQRT_HEAD_DIM);
            q_reg[kt][0] = *reinterpret_cast<uint32_t*>(&h0a);
            q_reg[kt][2] = *reinterpret_cast<uint32_t*>(&h2a);
        } else {
            q_reg[kt][0] = q_reg[kt][2] = 0u;
        }
        if (qp1) {
            __half2 h1a = __floats2half2_rn(qp1[k_off + tid4 * 2] * INV_SQRT_HEAD_DIM,
                                            qp1[k_off + tid4 * 2 + 1] * INV_SQRT_HEAD_DIM);
            __half2 h3a = __floats2half2_rn(qp1[k_off + tid4 * 2 + 8] * INV_SQRT_HEAD_DIM,
                                            qp1[k_off + tid4 * 2 + 9] * INV_SQRT_HEAD_DIM);
            q_reg[kt][1] = *reinterpret_cast<uint32_t*>(&h1a);
            q_reg[kt][3] = *reinterpret_cast<uint32_t*>(&h3a);
        } else {
            q_reg[kt][1] = q_reg[kt][3] = 0u;
        }
    }

    for (int idx = tid; idx < q_cnt * D_REL; idx += THREADS) {
        int qi = idx >> 4;
        int d = idx & 15;
        int bi = q_tok0 + (qi / GQA_RATIO);
        int hi = kvh * GQA_RATIO + (qi % GQA_RATIO);
        s_r[qi][d] = __float2half(qrgs[(size_t)bi * QRGS_STRIDE + Q_DIM + hi * D_REL + d]);
    }
    __syncthreads();

    int c0 = tid4 * 2;
    int c1 = tid4 * 2 + 1;
    int c4 = tid4 * 2 + 8;
    int c5 = tid4 * 2 + 9;

    float m0, d0, m1, d1;
    float o[16][4];
    if (is_first_tile) {
        m0 = (q0 < q_cnt) ? qrgs[(size_t)b0 * QRGS_STRIDE + Q_DIM + R_DIM + Q_DIM + h0] : -1e30f;
        m1 = (q1 < q_cnt) ? qrgs[(size_t)b1 * QRGS_STRIDE + Q_DIM + R_DIM + Q_DIM + h1] : -1e30f;
        d0 = 1.0f;
        d1 = 1.0f;
        #pragma unroll
        for (int nt = 0; nt < 16; ++nt) o[nt][0] = o[nt][1] = o[nt][2] = o[nt][3] = 0.0f;
    } else {
        m0 = (q0 < q_cnt) ? m_acc[(size_t)b0 * NUM_HEADS + h0] : -1e30f;
        d0 = (q0 < q_cnt) ? d_acc[(size_t)b0 * NUM_HEADS + h0] : 1.0f;
        m1 = (q1 < q_cnt) ? m_acc[(size_t)b1 * NUM_HEADS + h1] : -1e30f;
        d1 = (q1 < q_cnt) ? d_acc[(size_t)b1 * NUM_HEADS + h1] : 1.0f;
        const float* oa0 = (q0 < q_cnt) ? (o_acc + (size_t)b0 * Q_DIM + h0 * HEAD_DIM) : nullptr;
        const float* oa1 = (q1 < q_cnt) ? (o_acc + (size_t)b1 * Q_DIM + h1 * HEAD_DIM) : nullptr;
        #pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            o[nt][0] = oa0 ? oa0[nt * 8 + c0] : 0.0f;
            o[nt][1] = oa0 ? oa0[nt * 8 + c1] : 0.0f;
            o[nt][2] = oa1 ? oa1[nt * 8 + c0] : 0.0f;
            o[nt][3] = oa1 ? oa1[nt * 8 + c1] : 0.0f;
        }
    }

    int q_min_pos = pos0 + q_tok0;
    int q_max_pos = pos0 + q_tok0 + q_tok_cnt - 1;
    int t_lim = min(kv_base_pos + kv_tile_len, q_max_pos + 1);

    for (int t0 = kv_base_pos; t0 < t_lim; t0 += 32) {
        int tile_len = min(32, t_lim - t0);
        int local_off0 = t0 - kv_base_pos;

        #pragma unroll
        for (int idx = tid; idx < 512; idx += THREADS) {
            int t_loc = idx >> 4;
            int sub = idx & 15;
            if (t_loc < tile_len) {
                int slot = local_off0 + t_loc;
                *reinterpret_cast<uint4*>(&s_k[t_loc][sub * 8]) =
                    load_kv_8elems_h2x4<2>(k_tile, ks_tile, slot, kvh, sub);
                *reinterpret_cast<uint4*>(&s_v[t_loc][sub * 8]) =
                    load_kv_8elems_h2x4<2>(v_tile, vs_tile, slot, kvh, sub);
            } else {
                *reinterpret_cast<uint4*>(&s_k[t_loc][sub * 8]) = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(&s_v[t_loc][sub * 8]) = make_uint4(0, 0, 0, 0);
            }
        }

        int d_min = max(0, q_min_pos - (t0 + tile_len - 1));
        int d_max = min(REL_EXTENT - 1, q_max_pos - t0);
        bool is_bulk = (tile_len == 32 && (t0 + 31 < q_min_pos) && (d_min >= REL_EXTENT));
        if (!is_bulk && d_min <= d_max) {
            int d_cnt = d_max - d_min + 1;
            for (int idx = tid; idx < d_cnt * D_REL; idx += THREADS) {
                int di = idx >> 4;
                int k = idx & 15;
                s_rp[di][k] = __float2half(__bfloat162float(__ldg(&rel_proj[k * REL_EXTENT + (d_min + di)])));
            }
        }
        __syncthreads();

        for (int sub_t = 0; sub_t < 2; ++sub_t) {
            int t_base = sub_t * 16;
            int w_len = min(16, max(0, tile_len - t_base));
            if (w_len <= 0) break;

            int k_ld_row = t_base + ((lane & 16) >> 1) + (lane & 7);
            int k_ld_col = (lane & 8);
            int v_ld_row = t_base + (lane & 15);

            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
            #pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
                uint32_t kb0, kb1, kb2, kb3;
                ldmatrix_x4(kb0, kb1, kb2, kb3, &s_k[k_ld_row][kt * 16 + k_ld_col]);
                mma_m16n8k16_f32_f16(s0, s1, s2, s3,
                                     q_reg[kt][0], q_reg[kt][1], q_reg[kt][2], q_reg[kt][3],
                                     kb0, kb1, s0, s1, s2, s3);
                mma_m16n8k16_f32_f16(s4, s5, s6, s7,
                                     q_reg[kt][0], q_reg[kt][1], q_reg[kt][2], q_reg[kt][3],
                                     kb2, kb3, s4, s5, s6, s7);
            }

            if (!is_bulk) {
                auto apply_rel = [&](float& s, int col, int qi, int pos_q) {
                    if (qi >= q_cnt || col >= w_len) { s = -1e30f; return; }
                    int t = t0 + t_base + col;
                    if (t > pos_q) { s = -1e30f; return; }
                    int dist = pos_q - t;
                    if (dist < REL_EXTENT) {
                        const __half2* rh = reinterpret_cast<const __half2*>(&s_r[qi][0]);
                        const __half2* ph = reinterpret_cast<const __half2*>(&s_rp[dist - d_min][0]);
                        __half2 a0 = __hmul2(rh[0], ph[0]), a1 = __hmul2(rh[1], ph[1]);
                        a0 = __hfma2(rh[2], ph[2], a0); a1 = __hfma2(rh[3], ph[3], a1);
                        a0 = __hfma2(rh[4], ph[4], a0); a1 = __hfma2(rh[5], ph[5], a1);
                        a0 = __hfma2(rh[6], ph[6], a0); a1 = __hfma2(rh[7], ph[7], a1);
                        float2 f = __half22float2(__hadd2(a0, a1));
                        s += (f.x + f.y);
                    }
                };
                apply_rel(s0, c0, q0, pos_q0);
                apply_rel(s1, c1, q0, pos_q0);
                apply_rel(s4, c4, q0, pos_q0);
                apply_rel(s5, c5, q0, pos_q0);
                apply_rel(s2, c0, q1, pos_q1);
                apply_rel(s3, c1, q1, pos_q1);
                apply_rel(s6, c4, q1, pos_q1);
                apply_rel(s7, c5, q1, pos_q1);
            }

            float rmax0 = fmaxf(fmaxf(s0, s1), fmaxf(s4, s5));
            rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 1));
            rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 2));
            float rmax1 = fmaxf(fmaxf(s2, s3), fmaxf(s6, s7));
            rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 1));
            rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 2));

            float m0_new = fmaxf(m0, rmax0);
            float m1_new = fmaxf(m1, rmax1);
            float alpha0 = __expf(m0 - m0_new);
            float alpha1 = __expf(m1 - m1_new);

            #pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                o[nt][0] *= alpha0; o[nt][1] *= alpha0;
                o[nt][2] *= alpha1; o[nt][3] *= alpha1;
            }

            float ps0 = (is_bulk || s0 > -1e29f) ? __expf(s0 - m0_new) : 0.0f;
            float ps1 = (is_bulk || s1 > -1e29f) ? __expf(s1 - m0_new) : 0.0f;
            float ps4 = (is_bulk || s4 > -1e29f) ? __expf(s4 - m0_new) : 0.0f;
            float ps5 = (is_bulk || s5 > -1e29f) ? __expf(s5 - m0_new) : 0.0f;
            float ps2 = (is_bulk || s2 > -1e29f) ? __expf(s2 - m1_new) : 0.0f;
            float ps3 = (is_bulk || s3 > -1e29f) ? __expf(s3 - m1_new) : 0.0f;
            float ps6 = (is_bulk || s6 > -1e29f) ? __expf(s6 - m1_new) : 0.0f;
            float ps7 = (is_bulk || s7 > -1e29f) ? __expf(s7 - m1_new) : 0.0f;

            float rsum0 = ps0 + ps1 + ps4 + ps5;
            rsum0 += __shfl_xor_sync(0xffffffffu, rsum0, 1);
            rsum0 += __shfl_xor_sync(0xffffffffu, rsum0, 2);
            float rsum1 = ps2 + ps3 + ps6 + ps7;
            rsum1 += __shfl_xor_sync(0xffffffffu, rsum1, 1);
            rsum1 += __shfl_xor_sync(0xffffffffu, rsum1, 2);
            d0 = d0 * alpha0 + rsum0; m0 = m0_new;
            d1 = d1 * alpha1 + rsum1; m1 = m1_new;

            __half2 hp0 = __floats2half2_rn(ps0, ps1);
            __half2 hp1 = __floats2half2_rn(ps2, ps3);
            __half2 hp2 = __floats2half2_rn(ps4, ps5);
            __half2 hp3 = __floats2half2_rn(ps6, ps7);
            uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&hp0);
            uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&hp1);
            uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&hp2);
            uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&hp3);

            #pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                uint32_t vb0, vb1;
                ldmatrix_x2_trans(vb0, vb1, &s_v[v_ld_row][nt * 8]);
                mma_m16n8k16_f32_f16(o[nt][0], o[nt][1], o[nt][2], o[nt][3],
                                     pa0, pa1, pa2, pa3,
                                     vb0, vb1,
                                     o[nt][0], o[nt][1], o[nt][2], o[nt][3]);
            }
        }
        __syncthreads();
    }

    if (is_last_tile) {
        if (q0 < q_cnt) {
            float inv_d0 = 1.0f / d0;
            __half* dst0 = out_gated_h + (size_t)b0 * Q_DIM + h0 * HEAD_DIM;
            #pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                int col0 = nt * 8 + c0, col1 = nt * 8 + c1;
                dst0[col0] = __float2half((o[nt][0] * inv_d0) * fast_sigmoid(gp0[col0]));
                dst0[col1] = __float2half((o[nt][1] * inv_d0) * fast_sigmoid(gp0[col1]));
            }
        }
        if (q1 < q_cnt) {
            float inv_d1 = 1.0f / d1;
            __half* dst1 = out_gated_h + (size_t)b1 * Q_DIM + h1 * HEAD_DIM;
            #pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                int col0 = nt * 8 + c0, col1 = nt * 8 + c1;
                dst1[col0] = __float2half((o[nt][2] * inv_d1) * fast_sigmoid(gp1[col0]));
                dst1[col1] = __float2half((o[nt][3] * inv_d1) * fast_sigmoid(gp1[col1]));
            }
        }
    } else {
        if (q0 < q_cnt) {
            if (tid4 == 0) {
                m_acc[(size_t)b0 * NUM_HEADS + h0] = m0;
                d_acc[(size_t)b0 * NUM_HEADS + h0] = d0;
            }
            float* oa0 = o_acc + (size_t)b0 * Q_DIM + h0 * HEAD_DIM;
            #pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                oa0[nt * 8 + c0] = o[nt][0];
                oa0[nt * 8 + c1] = o[nt][1];
            }
        }
        if (q1 < q_cnt) {
            if (tid4 == 0) {
                m_acc[(size_t)b1 * NUM_HEADS + h1] = m1;
                d_acc[(size_t)b1 * NUM_HEADS + h1] = d1;
            }
            float* oa1 = o_acc + (size_t)b1 * Q_DIM + h1 * HEAD_DIM;
            #pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                oa1[nt * 8 + c0] = o[nt][2];
                oa1[nt * 8 + c1] = o[nt][3];
            }
        }
    }
}

// ============================================================================
// 8. Copy linear Q4 chunk [0..B-1] into wrapped tail_ring[pos0..pos0+B-1]
// ============================================================================
__global__ void __launch_bounds__(256)
basin_copy_q4_to_ring_kernel(
    const uint8_t* __restrict__ src_k,
    const uint8_t* __restrict__ src_v,
    const __half* __restrict__ src_ks,
    const __half* __restrict__ src_vs,
    uint8_t* __restrict__ dst_k,
    uint8_t* __restrict__ dst_v,
    __half* __restrict__ dst_ks,
    __half* __restrict__ dst_vs,
    int pos0,
    int count,
    int ring_cap) {
    int tok = (int)blockIdx.x;
    int tid = threadIdx.x; // 0..255 (256 * 2 bytes = 512 bytes = KV_DIM/2)
    if (tok >= count) return;
    int dst_slot = (pos0 + tok) % ring_cap;
    const uint16_t* sk = reinterpret_cast<const uint16_t*>(src_k + (size_t)tok * (KV_DIM >> 1));
    const uint16_t* sv = reinterpret_cast<const uint16_t*>(src_v + (size_t)tok * (KV_DIM >> 1));
    uint16_t* dk = reinterpret_cast<uint16_t*>(dst_k + (size_t)dst_slot * (KV_DIM >> 1));
    uint16_t* dv = reinterpret_cast<uint16_t*>(dst_v + (size_t)dst_slot * (KV_DIM >> 1));
    dk[tid] = sk[tid];
    dv[tid] = sv[tid];
    if (tid < KV_Q4_SCALES_PER_TOK) {
        dst_ks[(size_t)dst_slot * KV_Q4_SCALES_PER_TOK + tid] = src_ks[(size_t)tok * KV_Q4_SCALES_PER_TOK + tid];
        dst_vs[(size_t)dst_slot * KV_Q4_SCALES_PER_TOK + tid] = src_vs[(size_t)tok * KV_Q4_SCALES_PER_TOK + tid];
    }
}

} // namespace

// ============================================================================
// Public Launchers
// ============================================================================

void launch_basin_seal_quest_from_q4(
    const void* k_q4, const __half* k_scale, int src_cap,
    int blk_start, int n_blks, int M,
    int8_t* idx_kmin, int8_t* idx_kmax, float* idx_smin, float* idx_smax,
    cudaStream_t stream) {
    if (n_blks <= 0) return;
    basin_seal_quest_from_q4_kernel<<<dim3(n_blks, NUM_KV_HEADS), 128, 0, stream>>>(
        static_cast<const uint8_t*>(k_q4), k_scale, src_cap, blk_start, n_blks, M,
        idx_kmin, idx_kmax, idx_smin, idx_smax);
}

void launch_basin_snapshot_q(
    const float* qrgs, float* q_snap, int B, cudaStream_t stream) {
    int total = B * Q_DIM;
    basin_snapshot_q_kernel<<<(total + 255) / 256, 256, 0, stream>>>(qrgs, q_snap, B);
}

void launch_basin_lookahead(
    const float* q_snap,
    const int8_t* idx_kmin, const int8_t* idx_kmax,
    const float* idx_smin, const float* idx_smax,
    float* scores_scratch,
    int32_t* gpu_to_cpu, int32_t* cpu_to_gpu, int32_t* slot_lrs,
    int32_t* admit_src, int32_t* admit_dst, int32_t* d_step_per_h,
    const void* host_k, const void* host_v,
    const __half* host_ks, const __half* host_vs,
    void* hot_k, void* hot_v, __half* hot_ks, __half* hot_vs,
    int B, int M, int W_BLKS, int C_cap, int C_stride,
    int elig_end_override, const int32_t* d_pos,
    float alpha, int cofetch_flag, cudaStream_t stream) {
    dim3 sgrid((M + 31) / 32, NUM_KV_HEADS);
    basin_quest_score_kernel<<<sgrid, 256, 0, stream>>>(
        q_snap, idx_kmin, idx_kmax, idx_smin, idx_smax, scores_scratch,
        B, M, elig_end_override, d_pos, alpha);
    basin_select_evict_rebind_kernel<<<NUM_KV_HEADS, 256, 0, stream>>>(
        scores_scratch, gpu_to_cpu, cpu_to_gpu, slot_lrs, admit_src, admit_dst, d_step_per_h,
        B, M, W_BLKS, C_cap, C_stride, elig_end_override, d_pos, cofetch_flag);
    basin_uva_gather_q4_kernel<<<dim3(C_stride, NUM_KV_HEADS), 128, 0, stream>>>(
        static_cast<const uint8_t*>(host_k), static_cast<const uint8_t*>(host_v), host_ks, host_vs,
        static_cast<uint8_t*>(hot_k), static_cast<uint8_t*>(hot_v), hot_ks, hot_vs,
        admit_src, admit_dst, W_BLKS * BASIN_BLK, C_stride);
}

void launch_basin_bulk_attn(
    const float* qrgs,
    const void* hot_k, const void* hot_v,
    const __half* hot_ks, const __half* hot_vs,
    const int32_t* gpu_to_cpu, int W_BLKS,
    int B, const int32_t* d_pos, float* split_buf, cudaStream_t stream) {
    auto run = [&](auto b_tag) {
        constexpr int BC = decltype(b_tag)::value;
        constexpr int THREADS = (GQA_RATIO * BC > 16) ? 128 : 64;
        global_attn_bulk_splitk_basin_kernel<BC><<<dim3(NUM_KV_HEADS, KV_SPLIT_K), THREADS, 0, stream>>>(
            qrgs,
            static_cast<const uint8_t*>(hot_k), static_cast<const uint8_t*>(hot_v),
            hot_ks, hot_vs, gpu_to_cpu, W_BLKS, d_pos, split_buf);
    };
    switch (B) {
        case 1: run(std::integral_constant<int, 1>{}); break;
        case 2: run(std::integral_constant<int, 2>{}); break;
        case 3: run(std::integral_constant<int, 3>{}); break;
        case 4: run(std::integral_constant<int, 4>{}); break;
        case 5: run(std::integral_constant<int, 5>{}); break;
        case 6: run(std::integral_constant<int, 6>{}); break;
        case 7: run(std::integral_constant<int, 7>{}); break;
        case 8: run(std::integral_constant<int, 8>{}); break;
    }
}

void launch_basin_prefill_flash_attn_tiled(
    const float* qrgs, const __nv_bfloat16* rel_proj,
    const void* k_tile, const void* v_tile,
    const __half* ks_tile, const __half* vs_tile,
    int kv_base_pos, int kv_tile_len, int is_first_tile, int is_last_tile,
    float* o_acc, float* m_acc, float* d_acc, __half* out_gated_h,
    int B, const int32_t* d_pos, cudaStream_t stream) {
    dim3 grid(NUM_KV_HEADS, (B + 31) / 32);
    p_flash_attn_prefill_tc_q4_tiled_kernel<<<grid, 192, 0, stream>>>(
        qrgs, rel_proj, k_tile, v_tile, ks_tile, vs_tile,
        kv_base_pos, kv_tile_len, is_first_tile, is_last_tile,
        o_acc, m_acc, d_acc, out_gated_h, B, d_pos);
}

void launch_basin_copy_q4_to_ring(
    const void* src_k, const void* src_v, const __half* src_ks, const __half* src_vs,
    void* dst_k, void* dst_v, __half* dst_ks, __half* dst_vs,
    int pos0, int count, int ring_cap, cudaStream_t stream) {
    if (count <= 0) return;
    basin_copy_q4_to_ring_kernel<<<count, 256, 0, stream>>>(
        static_cast<const uint8_t*>(src_k), static_cast<const uint8_t*>(src_v), src_ks, src_vs,
        static_cast<uint8_t*>(dst_k), static_cast<uint8_t*>(dst_v), dst_ks, dst_vs,
        pos0, count, ring_cap);
}

} // namespace squid
