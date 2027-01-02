#include <metal_stdlib>

using namespace metal;

// Configuration-time specialized geometry constants.
constant uint kHiddenSize [[function_constant(0)]];
constant uint kThreadsPerGroup [[function_constant(2)]];

// Per-submission batch parameters bound at buffer slot 0.
struct SegmentDispatchParams {
  uint token_count;
  float epsilon;
  uint hidden_stride;
  uint reserved;
};

// Standalone BF16 token embedding gather:
//   residual_out[t, d] = embed_table[token_ids[t], d]
// One threadgroup per token row. Uses 64-bit table indexing and 2-byte aligned
// bfloat loads/stores so arbitrary safetensors offsets remain memory-safe while
// SIMD lanes coalesce contiguous reads and writes. Host admission guarantees
// `token_ids[t] < vocab_size` before encoding any command buffer.
kernel void qwen3_embedding_gather_bf16(
    constant SegmentDispatchParams& params [[buffer(0)]],
    device const uint* token_ids [[buffer(1)]],
    device const bfloat* embed_table [[buffer(2)]],
    device bfloat* residual_out [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  if (tgid >= params.token_count) {
    return;
  }
  const ulong src_base = ulong(token_ids[tgid]) * ulong(kHiddenSize);
  const ulong dst_base = ulong(tgid) * ulong(params.hidden_stride);

  for (uint d = tid; d < kHiddenSize; d += kThreadsPerGroup) {
    residual_out[dst_base + d] = embed_table[src_base + d];
  }
}

// Standalone BF16 RMSNorm with FP32 variance accumulation:
//   inv_rms = rsqrt(mean_d(float(residual_out[t, d])^2) + epsilon)
//   norm_out[t, d] = bfloat((float(residual_out[t, d]) * inv_rms) *
//                           float(norm_weight[d]))
// Expects an explicit Metal 4 intrapass barrier after any preceding writer to
// `residual_out`.
kernel void qwen3_rmsnorm_bf16(constant SegmentDispatchParams& params
                               [[buffer(0)]],
                               device const bfloat* norm_weight [[buffer(3)]],
                               device const bfloat* residual_in [[buffer(4)]],
                               device bfloat* norm_out [[buffer(5)]],
                               uint tgid [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint simd_lane [[thread_index_in_simdgroup]],
                               uint simd_group
                               [[simdgroup_index_in_threadgroup]],
                               uint simd_groups
                               [[simdgroups_per_threadgroup]]) {
  if (tgid >= params.token_count) {
    return;
  }
  const ulong row_base = ulong(tgid) * ulong(params.hidden_stride);
  threadgroup float simd_partials[32];

  // Both dimensions are pipeline constants. Keep four values and weights
  // per thread and let each SIMD group finish the reduction after one barrier.
  if (kHiddenSize == 1024u && kThreadsPerGroup == 256u) {
    float values[4];
    float weights[4];
    float sum_sq = 0.0f;
#pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
      const uint d = tid + i * kThreadsPerGroup;
      values[i] = float(residual_in[row_base + d]);
      weights[i] = float(norm_weight[d]);
      sum_sq = fma(values[i], values[i], sum_sq);
    }
    sum_sq = simd_sum(sum_sq);
    if (simd_lane == 0u) {
      simd_partials[simd_group] = sum_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float total_sq =
        simd_sum(simd_lane < simd_groups ? simd_partials[simd_lane] : 0.0f);
    const float inv_rms = rsqrt(total_sq / float(kHiddenSize) + params.epsilon);
#pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
      const uint d = tid + i * kThreadsPerGroup;
      norm_out[row_base + d] = bfloat((values[i] * inv_rms) * weights[i]);
    }
    return;
  }

  float sum_sq = 0.0f;
  for (uint d = tid; d < kHiddenSize; d += kThreadsPerGroup) {
    const float v = float(residual_in[row_base + d]);
    sum_sq = fma(v, v, sum_sq);
  }
  sum_sq = simd_sum(sum_sq);

  if (simd_lane == 0u) {
    simd_partials[simd_group] = sum_sq;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (simd_group == 0u) {
    const float lane_val =
        (simd_lane < simd_groups) ? simd_partials[simd_lane] : 0.0f;
    const float total_sq = simd_sum(lane_val);
    if (simd_lane == 0u) {
      simd_partials[0] = rsqrt(total_sq / float(kHiddenSize) + params.epsilon);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float inv_rms = simd_partials[0];
  for (uint d = tid; d < kHiddenSize; d += kThreadsPerGroup) {
    const float v = float(residual_in[row_base + d]);
    const float w = float(norm_weight[d]);
    norm_out[row_base + d] = bfloat((v * inv_rms) * w);
  }
}

// Handwritten fused BF16 embedding gather + layer 0 input RMSNorm.
// Preserves BOTH live outputs: writes the exact BF16 embedding to
// `residual_out` for the skip connection and keeps FP32 values in registers to
// compute `norm_out` without a second device-memory read or inter-dispatch
// barrier. Eligibility (kHiddenSize <= 16 * kThreadsPerGroup) is enforced at
// configuration time by KernelRegistry.
kernel void qwen3_fused_embedding_rmsnorm_bf16(
    constant SegmentDispatchParams& params [[buffer(0)]],
    device const uint* token_ids [[buffer(1)]],
    device const bfloat* embed_table [[buffer(2)]],
    device const bfloat* norm_weight [[buffer(3)]],
    device bfloat* residual_out [[buffer(4)]],
    device bfloat* norm_out [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]) {
  if (tgid >= params.token_count) {
    return;
  }
  const ulong src_base = ulong(token_ids[tgid]) * ulong(kHiddenSize);
  const ulong dst_base = ulong(tgid) * ulong(params.hidden_stride);

  float cached[16];
  float sum_sq = 0.0f;
  uint count = 0u;
  for (uint d = tid; d < kHiddenSize; d += kThreadsPerGroup) {
    const bfloat raw = embed_table[src_base + d];
    residual_out[dst_base + d] = raw;
    const float v = float(raw);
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
      simd_partials[0] = rsqrt(total_sq / float(kHiddenSize) + params.epsilon);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float inv_rms = simd_partials[0];
  uint idx = 0u;
  for (uint d = tid; d < kHiddenSize; d += kThreadsPerGroup) {
    const float w = float(norm_weight[d]);
    norm_out[dst_base + d] = bfloat((cached[idx++] * inv_rms) * w);
  }
}
