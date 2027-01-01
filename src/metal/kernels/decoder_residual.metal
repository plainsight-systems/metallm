#include <metal_stdlib>

using namespace metal;

// Configuration-time specialized geometry constants shared with
// `embedding_rmsnorm.metal`.
constant uint kHiddenSize [[function_constant(0)]];
constant uint kThreadsPerGroup [[function_constant(2)]];

// Exact mirror of `metallm::metal::detail::SegmentDispatchParams`.
struct SegmentDispatchParams {
  uint token_count;
  float epsilon;
  uint hidden_stride;
  uint reserved;
};

// Standalone BF16 residual addition with FP32 addition and BF16 output:
//   sum_out[t, d] = bfloat(float(skip_in[t, d]) + float(branch_in[t, d]))
// Covers any `kHiddenSize >= 1`. Alias-safe when `sum_out == skip_in` or
// `sum_out == branch_in` (each lane reads before writing its own channel).
kernel void decoder_residual_add_bf16(
    constant SegmentDispatchParams& params [[buffer(0)]],
    device const bfloat* skip_in [[buffer(1)]],
    device const bfloat* branch_in [[buffer(2)]],
    device bfloat* sum_out [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  if (tgid >= params.token_count) {
    return;
  }
  const ulong row_base = ulong(tgid) * ulong(params.hidden_stride);
  for (uint d = tid; d < kHiddenSize; d += kThreadsPerGroup) {
    const float sum =
        float(skip_in[row_base + d]) + float(branch_in[row_base + d]);
    sum_out[row_base + d] = bfloat(sum);
  }
}

// Fused BF16 residual addition + RMSNorm over the complete hidden group.
// Preserves BOTH exact logical outputs:
//  1. `sum_out[t, d] = bfloat(float(skip_in[t, d]) + float(branch_in[t, d]))`
//     (retained for the next skip connection).
//  2. `norm_out[t, d] = bfloat((float(sum_out[t, d]) * inv_rms) *
//                              float(norm_weight[d]))`
//     computed from the BF16-rounded sum with FP32 variance reduction across
//     all `kHiddenSize` channels.
// Used for both intra-layer `add1 + ffn_norm` and cross-layer
// `add2_L + input_norm_{L+1}` (binding layer L+1's weights and epsilon).
// Eligibility (`kHiddenSize <= 16 * kThreadsPerGroup`) is enforced at
// configuration time by KernelRegistry.
kernel void decoder_fused_residual_rmsnorm_bf16(
    constant SegmentDispatchParams& params [[buffer(0)]],
    device const bfloat* skip_in [[buffer(1)]],
    device const bfloat* branch_in [[buffer(2)]],
    device const bfloat* norm_weight [[buffer(3)]],
    device bfloat* sum_out [[buffer(4)]], device bfloat* norm_out [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]) {
  if (tgid >= params.token_count) {
    return;
  }
  const ulong row_base = ulong(tgid) * ulong(params.hidden_stride);

  float cached[16];
  float sum_sq = 0.0f;
  uint count = 0u;
  for (uint d = tid; d < kHiddenSize; d += kThreadsPerGroup) {
    const bfloat sum_bf =
        bfloat(float(skip_in[row_base + d]) + float(branch_in[row_base + d]));
    sum_out[row_base + d] = sum_bf;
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
      simd_partials[0] = rsqrt(total_sq / float(kHiddenSize) + params.epsilon);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float inv_rms = simd_partials[0];
  uint idx = 0u;
  for (uint d = tid; d < kHiddenSize; d += kThreadsPerGroup) {
    const float w = float(norm_weight[d]);
    norm_out[row_base + d] = bfloat((cached[idx++] * inv_rms) * w);
  }
}
