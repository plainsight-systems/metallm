#include <metal_stdlib>

using namespace metal;

// Configuration-time specialized geometry and capacity constants.
// Shared across models with no checkpoint names or hard-coded dimensions.
constant uint kDim0 [[function_constant(0)]];  // hidden_size or vocab_size
constant uint kBlockWidth
    [[function_constant(1)]];  // 128 or 256 for block topk
constant uint kThreadsPerGroup [[function_constant(2)]];
constant uint kTopKCap [[function_constant(3)]];  // 20 or 64 for bounded topk

// ---------------------------------------------------------------------------
// Final RMSNorm & handoff compaction kernels.

struct OutputNormRowTarget {
  uint src_row_index;
  uint reserved;
  device bfloat* dst_ptr;
};

struct OutputNormSelectedParams {
  uint row_count;
  float epsilon;
  uint hidden_stride;
  uint reserved;
};

struct HandoffGatherRowSource {
  device const bfloat* src_ptr;
};

struct LogitsCopyPair {
  device const float* src_ptr;
  device float* dst_ptr;
};

// Standalone final model RMSNorm over ONLY selected prediction rows (for
// example, the final valid row of each completed prompt chunk), writing each
// normalized BF16 row directly to its leased handoff destination.
kernel void output_rmsnorm_selected_rows_bf16(
    constant OutputNormSelectedParams& params [[buffer(0)]],
    device const OutputNormRowTarget* targets [[buffer(1)]],
    device const bfloat* norm_weight [[buffer(3)]],
    device const bfloat* residual_in [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]) {
  if (tgid >= params.row_count) {
    return;
  }
  const OutputNormRowTarget target = targets[tgid];
  const ulong row_base =
      ulong(target.src_row_index) * ulong(params.hidden_stride);

  float sum_sq = 0.0f;
  for (uint d = tid; d < kDim0; d += kThreadsPerGroup) {
    const float v = float(residual_in[row_base + ulong(d)]);
    sum_sq = fma(v, v, sum_sq);
  }
  sum_sq = simd_sum(sum_sq);

  threadgroup float simd_partials[32];
  if (simd_lane == 0u) {
    simd_partials[simd_group] = sum_sq;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (simd_group == 0u) {
    const float lane_val =
        (simd_lane < simd_groups) ? simd_partials[simd_lane] : 0.0f;
    const float total_sq = simd_sum(lane_val);
    if (simd_lane == 0u) {
      simd_partials[0] = rsqrt(total_sq / float(kDim0) + params.epsilon);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float inv_rms = simd_partials[0];
  device bfloat* dst = target.dst_ptr;
  for (uint d = tid; d < kDim0; d += kThreadsPerGroup) {
    const float v = float(residual_in[row_base + ulong(d)]);
    const float w = float(norm_weight[d]);
    dst[d] = bfloat((v * inv_rms) * w);
  }
}

// Fused final layer residual addition + final model RMSNorm over ONLY selected
// prediction rows. Preserves the exact BF16 rounding boundary at the residual
// sum before FP32 RMSNorm reduction. Eligibility (`kDim0 <= 16 *
// kThreadsPerGroup`) is enforced at configuration time by KernelRegistry.
kernel void output_fused_residual_rmsnorm_selected_rows_bf16(
    constant OutputNormSelectedParams& params [[buffer(0)]],
    device const OutputNormRowTarget* targets [[buffer(1)]],
    device const bfloat* skip_in [[buffer(2)]],
    device const bfloat* branch_in [[buffer(3)]],
    device const bfloat* norm_weight [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]) {
  if (tgid >= params.row_count) {
    return;
  }
  const OutputNormRowTarget target = targets[tgid];
  const ulong row_base =
      ulong(target.src_row_index) * ulong(params.hidden_stride);

  float cached[16];
  float sum_sq = 0.0f;
  uint count = 0u;
  for (uint d = tid; d < kDim0; d += kThreadsPerGroup) {
    const bfloat sum_bf = bfloat(float(skip_in[row_base + ulong(d)]) +
                                 float(branch_in[row_base + ulong(d)]));
    const float v = float(sum_bf);
    cached[count++] = v;
    sum_sq = fma(v, v, sum_sq);
  }
  sum_sq = simd_sum(sum_sq);

  threadgroup float simd_partials[32];
  if (simd_lane == 0u) {
    simd_partials[simd_group] = sum_sq;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (simd_group == 0u) {
    const float lane_val =
        (simd_lane < simd_groups) ? simd_partials[simd_lane] : 0.0f;
    const float total_sq = simd_sum(lane_val);
    if (simd_lane == 0u) {
      simd_partials[0] = rsqrt(total_sq / float(kDim0) + params.epsilon);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float inv_rms = simd_partials[0];
  device bfloat* dst = target.dst_ptr;
  uint idx = 0u;
  for (uint d = tid; d < kDim0; d += kThreadsPerGroup) {
    const float w = float(norm_weight[d]);
    dst[d] = bfloat((cached[idx++] * inv_rms) * w);
  }
}

// Compacts `params.row_count` fresh final normalized rows from their leased
// handoff addresses into contiguous `[row_count, hidden_stride]` BF16 scratch
// for vocabulary projection.
kernel void output_gather_handoff_rows_bf16(
    constant OutputNormSelectedParams& params [[buffer(0)]],
    device const HandoffGatherRowSource* sources [[buffer(1)]],
    device bfloat* dst_compact [[buffer(2)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  if (tgid >= params.row_count) {
    return;
  }
  device const bfloat* src = sources[tgid].src_ptr;
  const ulong dst_base = ulong(tgid) * ulong(params.hidden_stride);
  for (uint d = tid; d < kDim0; d += kThreadsPerGroup) {
    dst_compact[dst_base + ulong(d)] = src[d];
  }
}

// Copies raw FP32 logits rows (`kDim0` floats each) into persistent
// retained-logits pool slots.
kernel void output_copy_retained_logits_f32(
    constant OutputNormSelectedParams& params [[buffer(0)]],
    device const LogitsCopyPair* pairs [[buffer(1)]],
    uint2 g [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const uint row = g.y;
  if (row >= params.row_count) {
    return;
  }
  const LogitsCopyPair pair = pairs[row];
  const uint col = g.x * kThreadsPerGroup + tid;
  if (col < kDim0) {
    pair.dst_ptr[col] = pair.src_ptr[col];
  }
}

// ---------------------------------------------------------------------------
// GPU Sampling primitives (counter-based Philox-4x32-10, exact tie-breaking,
// greedy, temperature-only Gumbel-max, bounded top-k with block selection,
// nucleus cutoff, and exact general GPU sampling).

struct ScorePair {
  float v;
  uint id;
};

constant constexpr ScorePair kMissing = {-INFINITY, 0xffffffffu};

inline bool score_better(ScorePair a, ScorePair b) {
  return (a.v > b.v) || (a.v == b.v && a.id < b.id);
}

inline ScorePair score_first(ScorePair a, ScorePair b) {
  return score_better(a, b) ? a : b;
}

inline uint float_to_ord(float f) {
  if (f == 0.0f) {
    f = 0.0f;
  }
  const uint u = as_type<uint>(f);
  return (u & 0x80000000u) != 0u ? ~u : (u ^ 0x80000000u);
}

inline float ord_to_float(uint ord) {
  const uint u = (ord & 0x80000000u) != 0u ? (ord ^ 0x80000000u) : ~ord;
  return as_type<float>(u);
}

// Deterministic stateless Philox-4x32-10 PRNG keyed by per-turn `seed` and
// addressed by `(generation_index, subcounter, domain)`. Batch order, worker
// slot, and padding never enter the stream. Returns the first two uint32 words.
inline uint2 philox4x32_10_pair(ulong seed, ulong gen_idx, uint subcounter,
                                uint domain) {
  uint c0 = uint(gen_idx);
  uint c1 = uint(gen_idx >> 32u);
  uint c2 = subcounter;
  uint c3 = domain;
  uint k0 = uint(seed);
  uint k1 = uint(seed >> 32u);
  constexpr uint kMul0 = 0xD2511F53u;
  constexpr uint kMul1 = 0xCD9E8D57u;
  constexpr uint kWeyl0 = 0x9E3779B9u;
  constexpr uint kWeyl1 = 0xBB67AE85u;
#pragma unroll
  for (uint r = 0u; r < 10u; ++r) {
    const uint hi0 = mulhi(kMul0, c0);
    const uint lo0 = kMul0 * c0;
    const uint hi1 = mulhi(kMul1, c2);
    const uint lo1 = kMul1 * c2;
    c0 = hi1 ^ c1 ^ k0;
    c1 = lo1;
    c2 = hi0 ^ c3 ^ k1;
    c3 = lo0;
    k0 += kWeyl0;
    k1 += kWeyl1;
  }
  return uint2(c0, c1);
}

// Uniform float strictly in (0, 1): 23-bit mantissa midpoints
// `[0.5 / 2^23, (2^23 - 0.5) / 2^23]`, exact in IEEE 754 binary32 (never
// rounds to 0.0f or 1.0f).
inline float philox_uniform_open01(ulong seed, ulong gen_idx, uint subcounter,
                                   uint domain) {
  const uint2 r = philox4x32_10_pair(seed, gen_idx, subcounter, domain);
  return (float(r.x >> 9u) + 0.5f) * (1.0f / 8388608.0f);
}

// Standard Gumbel(0, 1) variate `-log(Exp(1))` using 47-bit resolution on the
// upper tail (`1 - u` near 0) so large vocabularies (V > 100k) suffer zero
// binary32 quantization or `+inf` bias at `u -> 1`.
inline float philox_gumbel(ulong seed, ulong gen_idx, uint subcounter,
                           uint domain) {
  const uint2 r = philox4x32_10_pair(seed, gen_idx, subcounter, domain);
  const float hi = float(r.x >> 9u) * (1.0f / 8388608.0f);
  const float lo =
      (float(r.y >> 8u) + 0.5f) * (1.0f / 140737488355328.0f);  // 2^-47
  const float v = hi + lo;
  // E = -log(1 - v) ~ Exp(1). Use 3-term Taylor series for small v to preserve
  // full precision when 1.0f - v would lose mantissa bits in FP32.
  float e;
  if (v < 1.0e-3f) {
    e = v * fma(v, fma(v, 1.0f / 3.0f, 0.5f), 1.0f);
  } else {
    e = -log(1.0f - min(v, 0.99999994f));
  }
  return -log(e);
}

// Exact mirror of `metallm::metal::detail::SamplingRowDesc`.
struct SamplingRowDesc {
  device const float* logits;
  ulong seed;
  ulong generation_index;
  float temperature;
  uint top_k;
  float top_p;
  uint orig_row_index;
  uint reserved0;
  uint reserved1;
};

// Exact mirror of `metallm::metal::detail::SamplingDispatchParams`.
struct SamplingDispatchParams {
  uint row_count;
  uint item_count;
  uint out_chunks;
  uint kept_blocks;
  uint out_stride;
  uint in_stride;
  uint flags;
  uint reserved;
};

// Exact SIMD bitonic sort network for `Q * 32` ScorePairs, writing top `k_out`
// pairs in descending score / ascending token ID order.
template <int Q>
inline void simd_select_tile(thread ScorePair (&a)[Q], device ScorePair* out,
                             uint k_out, uint lane) {
  if (k_out == 1u) {
    ScorePair best = a[0];
#pragma unroll
    for (int i = 1; i < Q; ++i) {
      best = score_first(best, a[i]);
    }
    const float v = simd_max(best.v);
    const uint id = simd_min(best.v == v ? best.id : 0xffffffffu);
    if (lane == 0u) {
      out[0] = {v, id};
    }
    return;
  }
#pragma unroll
  for (int width = 2; width <= 32 * Q; width *= 2) {
#pragma unroll
    for (int d = width / 2; d > 0; d /= 2) {
#pragma unroll
      for (int i = 0; i < Q; ++i) {
        const int index = i * 32 + int(lane);
        if (d >= 32) {
          const int j = i ^ (d / 32);
          if (j > i) {
            const ScorePair l = a[i];
            const ScorePair r = a[j];
            const bool swap = score_better(r, l) != ((index & width) != 0);
            a[i] = swap ? r : l;
            a[j] = swap ? l : r;
          }
        } else {
          const ScorePair l = a[i];
          const ScorePair r = {simd_shuffle_xor(l.v, ushort(d)),
                               simd_shuffle_xor(l.id, ushort(d))};
          const bool high = ((index & d) != 0) == ((index & width) != 0);
          a[i] = (score_better(l, r) == high) ? l : r;
        }
      }
    }
  }
  const uint waves = (k_out + 31u) / 32u;
  for (uint i = 0u; i < waves; ++i) {
    const uint pos = i * 32u + lane;
    if (pos < k_out) {
      out[pos] = a[i];
    }
  }
}

// ---------------------------------------------------------------------------
// Path A & B: Direct Greedy (`flags & 1 == 0`) & Temperature-Only Gumbel-Max
// (`flags & 1 == 1`).

kernel void sample_argmax_tile_256(constant SamplingDispatchParams& p
                                   [[buffer(0)]],
                                   device const SamplingRowDesc* rows
                                   [[buffer(1)]],
                                   device ScorePair* scratch_out [[buffer(2)]],
                                   device uint* out_token_ids [[buffer(3)]],
                                   uint2 g [[threadgroup_position_in_grid]],
                                   uint s [[simdgroup_index_in_threadgroup]],
                                   uint l [[thread_index_in_simdgroup]]) {
  const uint row = g.y;
  const uint chunk = g.x * 4u + s;
  if (row >= p.row_count || chunk >= p.out_chunks) {
    return;
  }
  const SamplingRowDesc desc = rows[row];
  const bool gumbel = (p.flags & 1u) != 0u;
  const float inv_temp = gumbel ? (1.0f / desc.temperature) : 1.0f;

  ScorePair best = kMissing;
#pragma unroll
  for (uint i = 0u; i < 8u; ++i) {
    const uint col = chunk * 256u + i * 32u + l;
    if (col < kDim0) {
      float v = desc.logits[col];
      if (gumbel) {
        const float g =
            philox_gumbel(desc.seed, desc.generation_index, col, 0u);
        v = (v * inv_temp) + g;
      }
      best = score_first(best, ScorePair{v, col});
    }
  }
  const float mv = simd_max(best.v);
  const uint mid = simd_min(best.v == mv ? best.id : 0xffffffffu);
  if (l == 0u) {
    if (p.out_chunks == 1u) {
      out_token_ids[desc.orig_row_index] = mid;
    } else {
      scratch_out[ulong(row) * ulong(p.out_stride) + ulong(chunk)] = {mv, mid};
    }
  }
}

// Single-threadgroup final argmax reduction per row over `p.item_count`
// ScorePairs -> writes winning token ID directly to
// `out_token_ids[desc.orig_row_index]`.
kernel void sample_argmax_final(
    constant SamplingDispatchParams& p [[buffer(0)]],
    device const SamplingRowDesc* rows [[buffer(1)]],
    device const ScorePair* scratch_in [[buffer(2)]],
    device uint* out_token_ids [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]) {
  if (tgid >= p.row_count) {
    return;
  }
  const SamplingRowDesc desc = rows[tgid];
  const ulong base = ulong(tgid) * ulong(p.in_stride);

  ScorePair best = kMissing;
  for (uint i = tid; i < p.item_count; i += kThreadsPerGroup) {
    best = score_first(best, scratch_in[base + ulong(i)]);
  }
  const float sv = simd_max(best.v);
  const uint sid = simd_min(best.v == sv ? best.id : 0xffffffffu);

  threadgroup float tg_v[32];
  threadgroup uint tg_id[32];
  if (simd_lane == 0u) {
    tg_v[simd_group] = sv;
    tg_id[simd_group] = sid;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (simd_group == 0u) {
    const float lv = (simd_lane < simd_groups) ? tg_v[simd_lane] : -INFINITY;
    const uint lid = (simd_lane < simd_groups) ? tg_id[simd_lane] : 0xffffffffu;
    const float fv = simd_max(lv);
    const uint fid = simd_min(lv == fv ? lid : 0xffffffffu);
    if (simd_lane == 0u) {
      out_token_ids[desc.orig_row_index] = fid;
    }
  }
}

// ---------------------------------------------------------------------------
// Path C: Bounded Top-K (Direct single-row tile reduction + Batched exact block
// selection for k<=20 (B=128) and 21<=k<=64 (B=256)) + Nucleus cutoff + Draw.

kernel void sample_topk_tile_256(constant SamplingDispatchParams& p
                                 [[buffer(0)]],
                                 device const SamplingRowDesc* rows
                                 [[buffer(1)]],
                                 device ScorePair* scratch_out [[buffer(2)]],
                                 uint2 g [[threadgroup_position_in_grid]],
                                 uint s [[simdgroup_index_in_threadgroup]],
                                 uint l [[thread_index_in_simdgroup]]) {
  const uint row = g.y;
  const uint chunk = g.x * 4u + s;
  if (row >= p.row_count || chunk >= p.out_chunks) {
    return;
  }
  const SamplingRowDesc desc = rows[row];
  ScorePair a[8];
#pragma unroll
  for (uint i = 0u; i < 8u; ++i) {
    const uint col = chunk * 256u + i * 32u + l;
    if (col < kDim0) {
      a[i] = {desc.logits[col] / desc.temperature, col};
    } else {
      a[i] = kMissing;
    }
  }
  simd_select_tile<8>(
      a,
      scratch_out + ulong(row) * ulong(p.out_stride) + ulong(chunk) * kTopKCap,
      kTopKCap, l);
}

kernel void sample_block_max(constant SamplingDispatchParams& p [[buffer(0)]],
                             device const SamplingRowDesc* rows [[buffer(1)]],
                             device ScorePair* blocks_out [[buffer(2)]],
                             uint2 g [[threadgroup_position_in_grid]],
                             uint s [[simdgroup_index_in_threadgroup]],
                             uint l [[thread_index_in_simdgroup]]) {
  const uint row = g.y;
  const uint blk = g.x * 4u + s;
  if (row >= p.row_count || blk >= p.out_chunks) {
    return;
  }
  const SamplingRowDesc desc = rows[row];
  const uint elems_per_lane = kBlockWidth / 32u;
  ScorePair best = kMissing;
  for (uint i = 0u; i < elems_per_lane; ++i) {
    const uint col = blk * kBlockWidth + i * 32u + l;
    if (col < kDim0) {
      const float v = desc.logits[col] / desc.temperature;
      best = score_first(best, ScorePair{v, col});
    }
  }
  const float mv = simd_max(best.v);
  const uint mid = simd_min(best.v == mv ? best.id : 0xffffffffu);
  if (l == 0u) {
    blocks_out[ulong(row) * ulong(p.out_stride) + ulong(blk)] = {mv, mid};
  }
}

kernel void sample_topk_merge_256(constant SamplingDispatchParams& p
                                  [[buffer(0)]],
                                  device const ScorePair* scratch_in
                                  [[buffer(1)]],
                                  device ScorePair* scratch_out [[buffer(2)]],
                                  uint2 g [[threadgroup_position_in_grid]],
                                  uint s [[simdgroup_index_in_threadgroup]],
                                  uint l [[thread_index_in_simdgroup]]) {
  const uint row = g.y;
  const uint chunk = g.x * 4u + s;
  if (row >= p.row_count || chunk >= p.out_chunks) {
    return;
  }
  const ulong in_base = ulong(row) * ulong(p.in_stride);
  ScorePair a[8];
#pragma unroll
  for (uint i = 0u; i < 8u; ++i) {
    const uint j = chunk * 256u + i * 32u + l;
    a[i] = (j < p.item_count) ? ScorePair(scratch_in[in_base + ulong(j)])
                              : ScorePair(kMissing);
  }
  simd_select_tile<8>(
      a,
      scratch_out + ulong(row) * ulong(p.out_stride) + ulong(chunk) * kTopKCap,
      kTopKCap, l);
}

kernel void sample_block_gather_select(
    constant SamplingDispatchParams& p [[buffer(0)]],
    device const SamplingRowDesc* rows [[buffer(1)]],
    device const ScorePair* winning_blocks [[buffer(2)]],
    device ScorePair* scratch_out [[buffer(3)]],
    uint2 g [[threadgroup_position_in_grid]],
    uint s [[simdgroup_index_in_threadgroup]],
    uint l [[thread_index_in_simdgroup]]) {
  const uint row = g.y;
  const uint chunk = g.x * 4u + s;
  if (row >= p.row_count || chunk >= p.out_chunks) {
    return;
  }
  const SamplingRowDesc desc = rows[row];
  const ulong blk_base = ulong(row) * ulong(p.in_stride);
  ScorePair a[8];
#pragma unroll
  for (uint i = 0u; i < 8u; ++i) {
    const uint j = chunk * 256u + i * 32u + l;
    const uint blk_slot = j / kBlockWidth;
    const uint col_in_blk = j % kBlockWidth;
    if (blk_slot < p.kept_blocks) {
      const uint blk_winner_id = winning_blocks[blk_base + ulong(blk_slot)].id;
      if (blk_winner_id < kDim0) {
        const uint col =
            (blk_winner_id / kBlockWidth) * kBlockWidth + col_in_blk;
        if (col < kDim0) {
          a[i] = {desc.logits[col] / desc.temperature, col};
        } else {
          a[i] = kMissing;
        }
      } else {
        a[i] = kMissing;
      }
    } else {
      a[i] = kMissing;
    }
  }
  simd_select_tile<8>(
      a,
      scratch_out + ulong(row) * ulong(p.out_stride) + ulong(chunk) * kTopKCap,
      kTopKCap, l);
}

// Applies exact requested `top_k` truncation, softmax normalization, optional
// nucleus `top_p` cutoff (including the crossing token), renormalization, and
// deterministic Philox draw on the sorted global top-`kTopKCap` candidate list.
kernel void sample_topk_nucleus_draw(constant SamplingDispatchParams& p
                                     [[buffer(0)]],
                                     device const SamplingRowDesc* rows
                                     [[buffer(1)]],
                                     device const ScorePair* cand_in
                                     [[buffer(2)]],
                                     device uint* out_token_ids [[buffer(3)]],
                                     uint tgid [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]]) {
  if (tgid >= p.row_count || tid != 0u) {
    return;
  }
  const SamplingRowDesc desc = rows[tgid];
  const ulong base = ulong(tgid) * ulong(p.in_stride);
  const uint eff_k = min(min(desc.top_k, kTopKCap), kDim0);
  if (eff_k == 0u) {
    out_token_ids[desc.orig_row_index] = 0u;
    return;
  }
  if (eff_k == 1u) {
    out_token_ids[desc.orig_row_index] = cand_in[base].id;
    return;
  }

  float weights[64];
  const float max_s = cand_in[base].v;
  float total_w = 0.0f;
  for (uint i = 0u; i < eff_k; ++i) {
    const float w = exp(cand_in[base + ulong(i)].v - max_s);
    weights[i] = w;
    total_w += w;
  }

  uint cutoff = eff_k;
  float surv_w = total_w;
  if (desc.top_p < 1.0f) {
    float cum_w = 0.0f;
    for (uint i = 0u; i < eff_k; ++i) {
      cum_w += weights[i];
      if ((cum_w / total_w) >= desc.top_p) {
        cutoff = i + 1u;
        surv_w = cum_w;
        break;
      }
    }
  }

  const float u =
      philox_uniform_open01(desc.seed, desc.generation_index, 0u, 1u);
  const float target = u * surv_w;
  float acc = 0.0f;
  uint picked = cutoff - 1u;
  for (uint i = 0u; i < cutoff; ++i) {
    acc += weights[i];
    if (acc >= target) {
      picked = i;
      break;
    }
  }
  out_token_ids[desc.orig_row_index] = cand_in[base + ulong(picked)].id;
}

// ---------------------------------------------------------------------------
// Path D: Exact general GPU sampling for any `V >= 1`, any `top_k` (`0` or
// `>= 1`), and any `top_p in (0, 1]` using 4-pass 256-bin radix histograms in
// threadgroup memory (zero device scratch, exact tie-breaking, exact filter
// order `scale -> top_k -> top_p -> renormalize -> draw`).

inline void tg_atomic_add_float(threadgroup atomic_uint* addr, float val) {
  uint expected = atomic_load_explicit(addr, memory_order_relaxed);
  for (;;) {
    const float updated = as_type<float>(expected) + val;
    const uint desired = as_type<uint>(updated);
    if (atomic_compare_exchange_weak_explicit(addr, &expected, desired,
                                              memory_order_relaxed,
                                              memory_order_relaxed)) {
      return;
    }
  }
}

inline float tg_reduce_sum(float val, uint simd_lane, uint simd_group,
                           uint simd_groups, threadgroup float* partials) {
  const float s = simd_sum(val);
  if (simd_lane == 0u) {
    partials[simd_group] = s;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simd_group == 0u) {
    const float lv = (simd_lane < simd_groups) ? partials[simd_lane] : 0.0f;
    const float tot = simd_sum(lv);
    if (simd_lane == 0u) {
      partials[0] = tot;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return partials[0];
}

inline float tg_reduce_max(float val, uint simd_lane, uint simd_group,
                           uint simd_groups, threadgroup float* partials) {
  const float m = simd_max(val);
  if (simd_lane == 0u) {
    partials[simd_group] = m;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simd_group == 0u) {
    const float lv =
        (simd_lane < simd_groups) ? partials[simd_lane] : -INFINITY;
    const float tot = simd_max(lv);
    if (simd_lane == 0u) {
      partials[0] = tot;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return partials[0];
}

inline uint tg_reduce_sum_uint(uint val, uint simd_lane, uint simd_group,
                               uint simd_groups, threadgroup uint* partials) {
  const uint s = simd_sum(val);
  if (simd_lane == 0u) {
    partials[simd_group] = s;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simd_group == 0u) {
    const uint lv = (simd_lane < simd_groups) ? partials[simd_lane] : 0u;
    const uint tot = simd_sum(lv);
    if (simd_lane == 0u) {
      partials[0] = tot;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return partials[0];
}

kernel void sample_general_row(constant SamplingDispatchParams& p [[buffer(0)]],
                               device const SamplingRowDesc* rows [[buffer(1)]],
                               device uint* out_token_ids [[buffer(3)]],
                               uint tgid [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint simd_lane [[thread_index_in_simdgroup]],
                               uint simd_group
                               [[simdgroup_index_in_threadgroup]],
                               uint simd_groups
                               [[simdgroups_per_threadgroup]]) {
  if (tgid >= p.row_count) {
    return;
  }
  const SamplingRowDesc desc = rows[tgid];
  if (kDim0 <= 1u) {
    if (tid == 0u) {
      out_token_ids[desc.orig_row_index] = 0u;
    }
    return;
  }

  threadgroup atomic_uint hist_cnt[256];
  threadgroup atomic_uint hist_mass[256];
  threadgroup float f_partials[32];
  threadgroup uint u_partials[32];
  threadgroup uint shared_u[8];
  threadgroup float shared_f[4];

  const float temp = desc.temperature;
  const uint req_k = desc.top_k;
  const bool apply_topk = (req_k > 0u && req_k < kDim0);

  // 1. Exact top-k threshold `(T_k, k_tie_max_id)`.
  uint t_k = 0u;
  uint k_tie_max_id = kDim0 - 1u;
  if (apply_topk) {
    uint prefix = 0u;
    uint prefix_mask = 0u;
    uint remaining = req_k;
    for (int shift = 24; shift >= 0; shift -= 8) {
      for (uint b = tid; b < 256u; b += kThreadsPerGroup) {
        atomic_store_explicit(&hist_cnt[b], 0u, memory_order_relaxed);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      for (uint id = tid; id < kDim0; id += kThreadsPerGroup) {
        const uint ord = float_to_ord(desc.logits[id] / temp);
        if ((ord & prefix_mask) == prefix) {
          const uint bin = (ord >> uint(shift)) & 0xffu;
          atomic_fetch_add_explicit(&hist_cnt[bin], 1u, memory_order_relaxed);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      if (tid == 0u) {
        uint acc = 0u;
        uint chosen = 0u;
        for (int b = 255; b >= 0; --b) {
          const uint c =
              atomic_load_explicit(&hist_cnt[b], memory_order_relaxed);
          if (acc + c >= remaining) {
            chosen = uint(b);
            shared_u[0] = chosen;
            shared_u[1] = remaining - acc;
            break;
          }
          acc += c;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      const uint chosen = shared_u[0];
      remaining = shared_u[1];
      prefix |= (chosen << uint(shift));
      prefix_mask |= (0xffu << uint(shift));
    }
    t_k = prefix;
    const uint tie_quota = remaining;

    // Find the `tie_quota`-th smallest token ID among tokens with `ord == t_k`.
    uint id_prefix = 0u;
    uint id_mask = 0u;
    uint id_rem = tie_quota;
    for (int shift = 24; shift >= 0; shift -= 8) {
      for (uint b = tid; b < 256u; b += kThreadsPerGroup) {
        atomic_store_explicit(&hist_cnt[b], 0u, memory_order_relaxed);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      for (uint id = tid; id < kDim0; id += kThreadsPerGroup) {
        if ((id & id_mask) == id_prefix) {
          const uint ord = float_to_ord(desc.logits[id] / temp);
          if (ord == t_k) {
            const uint bin = (id >> uint(shift)) & 0xffu;
            atomic_fetch_add_explicit(&hist_cnt[bin], 1u, memory_order_relaxed);
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      if (tid == 0u) {
        uint acc = 0u;
        for (uint b = 0u; b < 256u; ++b) {
          const uint c =
              atomic_load_explicit(&hist_cnt[b], memory_order_relaxed);
          if (acc + c >= id_rem) {
            shared_u[0] = b;
            shared_u[1] = id_rem - acc;
            break;
          }
          acc += c;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      id_prefix |= (shared_u[0] << uint(shift));
      id_mask |= (0xffu << uint(shift));
      id_rem = shared_u[1];
    }
    k_tie_max_id = id_prefix;
  }

  // 2. Compute `max_s` and `total_w` over top-k survivors.
  float local_max = -INFINITY;
  for (uint id = tid; id < kDim0; id += kThreadsPerGroup) {
    const float s = desc.logits[id] / temp;
    const uint ord = float_to_ord(s);
    const bool ok =
        !apply_topk || (ord > t_k) || (ord == t_k && id <= k_tie_max_id);
    if (ok) {
      local_max = max(local_max, s);
    }
  }
  const float max_s =
      tg_reduce_max(local_max, simd_lane, simd_group, simd_groups, f_partials);

  float local_sum = 0.0f;
  for (uint id = tid; id < kDim0; id += kThreadsPerGroup) {
    const float s = desc.logits[id] / temp;
    const uint ord = float_to_ord(s);
    const bool ok =
        !apply_topk || (ord > t_k) || (ord == t_k && id <= k_tie_max_id);
    if (ok) {
      local_sum += exp(s - max_s);
    }
  }
  const float total_w =
      tg_reduce_sum(local_sum, simd_lane, simd_group, simd_groups, f_partials);

  // 3. Exact top-p threshold `(T_p, p_tie_max_id)` on renormalized candidates.
  const bool apply_topp = (desc.top_p < 1.0f);
  uint t_p = 0u;
  uint p_tie_max_id = kDim0 - 1u;
  if (apply_topp) {
    const float target_mass = desc.top_p * total_w;
    uint prefix = 0u;
    uint prefix_mask = 0u;
    float mass_above = 0.0f;

    for (int shift = 24; shift >= 0; shift -= 8) {
      for (uint b = tid; b < 256u; b += kThreadsPerGroup) {
        atomic_store_explicit(&hist_cnt[b], 0u, memory_order_relaxed);
        atomic_store_explicit(&hist_mass[b], 0u, memory_order_relaxed);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      for (uint id = tid; id < kDim0; id += kThreadsPerGroup) {
        const float s = desc.logits[id] / temp;
        const uint ord = float_to_ord(s);
        const bool ok =
            !apply_topk || (ord > t_k) || (ord == t_k && id <= k_tie_max_id);
        if (ok && (ord & prefix_mask) == prefix) {
          const uint bin = (ord >> uint(shift)) & 0xffu;
          atomic_fetch_add_explicit(&hist_cnt[bin], 1u, memory_order_relaxed);
          tg_atomic_add_float(&hist_mass[bin], exp(s - max_s));
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      if (tid == 0u) {
        float acc = mass_above;
        uint chosen = 0u;
        bool found = false;
        uint last_nonempty = 0u;
        float last_acc_before = mass_above;
        for (int b = 255; b >= 0; --b) {
          const uint c =
              atomic_load_explicit(&hist_cnt[b], memory_order_relaxed);
          if (c == 0u) {
            continue;
          }
          const float bm = as_type<float>(
              atomic_load_explicit(&hist_mass[b], memory_order_relaxed));
          last_nonempty = uint(b);
          last_acc_before = acc;
          if ((acc + bm) / total_w >= desc.top_p || (acc + bm) >= target_mass) {
            chosen = uint(b);
            shared_u[0] = chosen;
            shared_f[0] = acc;
            found = true;
            break;
          }
          acc += bm;
        }
        if (!found) {
          shared_u[0] = last_nonempty;
          shared_f[0] = last_acc_before;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      prefix |= (shared_u[0] << uint(shift));
      prefix_mask |= (0xffu << uint(shift));
      mass_above = shared_f[0];
    }
    t_p = prefix;

    // Deterministically recompute `mass_above` (ord > t_p) and tie count at
    // `ord == t_p` to eliminate any atomic-add ordering variance.
    float local_above = 0.0f;
    uint local_ties = 0u;
    for (uint id = tid; id < kDim0; id += kThreadsPerGroup) {
      const float s = desc.logits[id] / temp;
      const uint ord = float_to_ord(s);
      const bool ok =
          !apply_topk || (ord > t_k) || (ord == t_k && id <= k_tie_max_id);
      if (ok) {
        if (ord > t_p) {
          local_above += exp(s - max_s);
        } else if (ord == t_p) {
          local_ties += 1u;
        }
      }
    }
    const float exact_above = tg_reduce_sum(local_above, simd_lane, simd_group,
                                            simd_groups, f_partials);
    const uint tie_count = tg_reduce_sum_uint(local_ties, simd_lane, simd_group,
                                              simd_groups, u_partials);

    const float w_tie = exp(ord_to_float(t_p) - max_s);
    uint need_ties = tie_count;
    if (tie_count <= 1u) {
      need_ties = 1u;
    } else if (w_tie > 0.0f) {
      const float gap = max(0.0f, target_mass - exact_above);
      uint est = uint(ceil(gap / w_tie));
      if (est < 1u) {
        est = 1u;
      }
      if (est > tie_count) {
        est = tie_count;
      }
      while (est > 1u && ((exact_above + float(est - 1u) * w_tie) / total_w) >=
                             desc.top_p) {
        --est;
      }
      while (est < tie_count &&
             ((exact_above + float(est) * w_tie) / total_w) < desc.top_p) {
        ++est;
      }
      need_ties = est;
    }

    uint id_prefix = 0u;
    uint id_mask = 0u;
    uint id_rem = need_ties;
    for (int shift = 24; shift >= 0; shift -= 8) {
      for (uint b = tid; b < 256u; b += kThreadsPerGroup) {
        atomic_store_explicit(&hist_cnt[b], 0u, memory_order_relaxed);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      for (uint id = tid; id < kDim0; id += kThreadsPerGroup) {
        if ((id & id_mask) == id_prefix) {
          const uint ord = float_to_ord(desc.logits[id] / temp);
          const bool ok =
              !apply_topk || (ord > t_k) || (ord == t_k && id <= k_tie_max_id);
          if (ok && ord == t_p) {
            const uint bin = (id >> uint(shift)) & 0xffu;
            atomic_fetch_add_explicit(&hist_cnt[bin], 1u, memory_order_relaxed);
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      if (tid == 0u) {
        uint acc = 0u;
        for (uint b = 0u; b < 256u; ++b) {
          const uint c =
              atomic_load_explicit(&hist_cnt[b], memory_order_relaxed);
          if (acc + c >= id_rem) {
            shared_u[0] = b;
            shared_u[1] = id_rem - acc;
            break;
          }
          acc += c;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      id_prefix |= (shared_u[0] << uint(shift));
      id_mask |= (0xffu << uint(shift));
      id_rem = shared_u[1];
    }
    p_tie_max_id = id_prefix;
  }

  // 4. Compute exact survivor normalization sum `surv_w`.
  float local_surv = 0.0f;
  for (uint id = tid; id < kDim0; id += kThreadsPerGroup) {
    const float s = desc.logits[id] / temp;
    const uint ord = float_to_ord(s);
    const bool ok_k =
        !apply_topk || (ord > t_k) || (ord == t_k && id <= k_tie_max_id);
    const bool ok_p =
        !apply_topp || (ord > t_p) || (ord == t_p && id <= p_tie_max_id);
    if (ok_k && ok_p) {
      local_surv += exp(s - max_s);
    }
  }
  const float surv_w =
      tg_reduce_sum(local_surv, simd_lane, simd_group, simd_groups, f_partials);

  // 5. Categorical draw from renormalized survivors in descending
  // `(score desc, id asc)` order using Philox subcounter `(0, domain=1)`.
  const float u =
      philox_uniform_open01(desc.seed, desc.generation_index, 0u, 1u);
  const float draw_target = u * surv_w;

  uint draw_prefix = 0u;
  uint draw_mask = 0u;
  float draw_above = 0.0f;
  for (int shift = 24; shift >= 0; shift -= 8) {
    for (uint b = tid; b < 256u; b += kThreadsPerGroup) {
      atomic_store_explicit(&hist_cnt[b], 0u, memory_order_relaxed);
      atomic_store_explicit(&hist_mass[b], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint id = tid; id < kDim0; id += kThreadsPerGroup) {
      const float s = desc.logits[id] / temp;
      const uint ord = float_to_ord(s);
      const bool ok_k =
          !apply_topk || (ord > t_k) || (ord == t_k && id <= k_tie_max_id);
      const bool ok_p =
          !apply_topp || (ord > t_p) || (ord == t_p && id <= p_tie_max_id);
      if (ok_k && ok_p && (ord & draw_mask) == draw_prefix) {
        const uint bin = (ord >> uint(shift)) & 0xffu;
        atomic_fetch_add_explicit(&hist_cnt[bin], 1u, memory_order_relaxed);
        tg_atomic_add_float(&hist_mass[bin], exp(s - max_s));
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
      float acc = draw_above;
      uint chosen = 0u;
      bool found = false;
      uint last_nonempty = 0u;
      float last_acc_before = draw_above;
      for (int b = 255; b >= 0; --b) {
        const uint c = atomic_load_explicit(&hist_cnt[b], memory_order_relaxed);
        if (c == 0u) {
          continue;
        }
        const float bm = as_type<float>(
            atomic_load_explicit(&hist_mass[b], memory_order_relaxed));
        last_nonempty = uint(b);
        last_acc_before = acc;
        if (acc + bm >= draw_target) {
          chosen = uint(b);
          shared_u[0] = chosen;
          shared_f[0] = acc;
          found = true;
          break;
        }
        acc += bm;
      }
      if (!found) {
        shared_u[0] = last_nonempty;
        shared_f[0] = last_acc_before;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    draw_prefix |= (shared_u[0] << uint(shift));
    draw_mask |= (0xffu << uint(shift));
    draw_above = shared_f[0];
  }
  const uint t_draw = draw_prefix;

  float local_draw_above = 0.0f;
  uint local_draw_ties = 0u;
  for (uint id = tid; id < kDim0; id += kThreadsPerGroup) {
    const float s = desc.logits[id] / temp;
    const uint ord = float_to_ord(s);
    const bool ok_k =
        !apply_topk || (ord > t_k) || (ord == t_k && id <= k_tie_max_id);
    const bool ok_p =
        !apply_topp || (ord > t_p) || (ord == t_p && id <= p_tie_max_id);
    if (ok_k && ok_p) {
      if (ord > t_draw) {
        local_draw_above += exp(s - max_s);
      } else if (ord == t_draw) {
        local_draw_ties += 1u;
      }
    }
  }
  const float exact_draw_above = tg_reduce_sum(
      local_draw_above, simd_lane, simd_group, simd_groups, f_partials);
  const uint draw_tie_count = tg_reduce_sum_uint(
      local_draw_ties, simd_lane, simd_group, simd_groups, u_partials);

  const float w_draw_tie = exp(ord_to_float(t_draw) - max_s);
  uint need_draw_tie = 1u;
  if (draw_tie_count > 1u && w_draw_tie > 0.0f) {
    const float gap = max(0.0f, draw_target - exact_draw_above);
    uint est = uint(ceil(gap / w_draw_tie));
    if (est < 1u) {
      est = 1u;
    }
    if (est > draw_tie_count) {
      est = draw_tie_count;
    }
    while (est > 1u &&
           (exact_draw_above + float(est - 1u) * w_draw_tie) >= draw_target) {
      --est;
    }
    while (est < draw_tie_count &&
           (exact_draw_above + float(est) * w_draw_tie) < draw_target) {
      ++est;
    }
    need_draw_tie = est;
  } else if (draw_tie_count > 1u) {
    need_draw_tie = draw_tie_count;
  }

  uint win_prefix = 0u;
  uint win_mask = 0u;
  uint win_rem = need_draw_tie;
  for (int shift = 24; shift >= 0; shift -= 8) {
    for (uint b = tid; b < 256u; b += kThreadsPerGroup) {
      atomic_store_explicit(&hist_cnt[b], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint id = tid; id < kDim0; id += kThreadsPerGroup) {
      if ((id & win_mask) == win_prefix) {
        const float s = desc.logits[id] / temp;
        const uint ord = float_to_ord(s);
        const bool ok_k =
            !apply_topk || (ord > t_k) || (ord == t_k && id <= k_tie_max_id);
        const bool ok_p =
            !apply_topp || (ord > t_p) || (ord == t_p && id <= p_tie_max_id);
        if (ok_k && ok_p && ord == t_draw) {
          const uint bin = (id >> uint(shift)) & 0xffu;
          atomic_fetch_add_explicit(&hist_cnt[bin], 1u, memory_order_relaxed);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
      uint acc = 0u;
      for (uint b = 0u; b < 256u; ++b) {
        const uint c = atomic_load_explicit(&hist_cnt[b], memory_order_relaxed);
        if (acc + c >= win_rem) {
          shared_u[0] = b;
          shared_u[1] = win_rem - acc;
          break;
        }
        acc += c;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    win_prefix |= (shared_u[0] << uint(shift));
    win_mask |= (0xffu << uint(shift));
    win_rem = shared_u[1];
  }

  if (tid == 0u) {
    out_token_ids[desc.orig_row_index] = win_prefix;
  }
}
