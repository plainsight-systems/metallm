#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

#include <metal_stdlib>

using namespace metal;
using namespace mpp::tensor_ops;

// Configuration-time specialized geometry and boundary-precision constants.
// Shared across models and layers with no checkpoint names or hard-coded sizes.
constant uint kInputDim [[function_constant(0)]];
constant uint kOutputDim [[function_constant(1)]];
constant uint kThreadsPerGroup [[function_constant(2)]];
constant bool kOutputF32 [[function_constant(3)]];
constant bool kRoundGateUpBf16 [[function_constant(4)]];
constant bool kUseRowIndices [[function_constant(5)]];
constant bool kAddResidual [[function_constant(6)]];

// Exact mirror of `metallm::metal::detail::LinearDispatchParams`.
struct LinearDispatchParams {
  uint rows;
  uint input_stride;
  uint output_stride;
  uint flags;
};

inline float silu_mul(float gate, float up) {
  if (kRoundGateUpBf16) {
    gate = float(bfloat(gate));
    up = float(bfloat(up));
  }
  return (gate / (1.0f + exp(-gate))) * up;
}

inline void store_output_elem(device uchar* y_raw,
                              device const bfloat* residual_in, ulong idx,
                              float val) {
  if (kOutputF32) {
    reinterpret_cast<device float*>(y_raw)[idx] = val;
  } else if (kAddResidual) {
    const float proj_rounded = float(bfloat(val));
    const float skip = float(residual_in[idx]);
    reinterpret_cast<device bfloat*>(y_raw)[idx] = bfloat(skip + proj_rounded);
  } else {
    reinterpret_cast<device bfloat*>(y_raw)[idx] = bfloat(val);
  }
}

// Handwritten BF16 matrix-vector / small-batch dot reduction (FP32 accumulate).
// 4 SIMD groups per threadgroup (128 threads); each SIMD group owns 1 output
// column across up to R rows. Uses a branch-free fast path for full tiles and
// an exact masked tail for partial tiles without reading past `p.rows`.
template <int R, bool FusedSwiGlu>
inline void linear_vec_impl(device const bfloat* x, device const bfloat* w,
                            device uchar* y_raw,
                            constant LinearDispatchParams& p,
                            device const uint* row_indices,
                            device const bfloat* residual_in, uint2 g, uint s,
                            uint l) {
  const uint n = g.x * 4u + s;
  const uint m = g.y * uint(R);
  if (n >= kOutputDim || m >= p.rows) {
    return;
  }

  const ulong w_row_base = ulong(n) * ulong(kInputDim);
  const ulong w_up_base =
      FusedSwiGlu ? ulong(n + kOutputDim) * ulong(kInputDim) : 0ul;

  if (m + uint(R) <= p.rows) {
    ulong x_bases[R];
#pragma unroll
    for (int i = 0; i < R; ++i) {
      const uint src_row =
          kUseRowIndices ? row_indices[m + uint(i)] : (m + uint(i));
      x_bases[i] = ulong(src_row) * ulong(p.input_stride);
    }

    float sum[R] = {};
    float up[R] = {};
    for (uint j = l * 4u; j < kInputDim; j += 128u) {
      const float4 a = float4(
          *reinterpret_cast<device const bfloat4*>(w + w_row_base + ulong(j)));
      float4 b;
      if constexpr (FusedSwiGlu) {
        b = float4(
            *reinterpret_cast<device const bfloat4*>(w + w_up_base + ulong(j)));
      }
#pragma unroll
      for (int i = 0; i < R; ++i) {
        const float4 v = float4(*reinterpret_cast<device const bfloat4*>(
            x + x_bases[i] + ulong(j)));
        sum[i] += dot(v, a);
        if constexpr (FusedSwiGlu) {
          up[i] += dot(v, b);
        }
      }
    }

#pragma unroll
    for (int i = 0; i < R; ++i) {
      float out_v = simd_sum(sum[i]);
      if constexpr (FusedSwiGlu) {
        out_v = silu_mul(out_v, simd_sum(up[i]));
      }
      if (l == 0u) {
        store_output_elem(
            y_raw, residual_in,
            ulong(m + uint(i)) * ulong(p.output_stride) + ulong(n), out_v);
      }
    }
    return;
  }

  // Exact partial-tile tail: touch only rows `< p.rows`.
  const uint active = p.rows - m;
  ulong x_bases[R];
  for (uint i = 0u; i < active; ++i) {
    const uint src_row = kUseRowIndices ? row_indices[m + i] : (m + i);
    x_bases[i] = ulong(src_row) * ulong(p.input_stride);
  }

  float sum[R] = {};
  float up[R] = {};
  for (uint j = l * 4u; j < kInputDim; j += 128u) {
    const float4 a = float4(
        *reinterpret_cast<device const bfloat4*>(w + w_row_base + ulong(j)));
    float4 b;
    if constexpr (FusedSwiGlu) {
      b = float4(
          *reinterpret_cast<device const bfloat4*>(w + w_up_base + ulong(j)));
    }
    for (uint i = 0u; i < active; ++i) {
      const float4 v = float4(
          *reinterpret_cast<device const bfloat4*>(x + x_bases[i] + ulong(j)));
      sum[i] += dot(v, a);
      if constexpr (FusedSwiGlu) {
        up[i] += dot(v, b);
      }
    }
  }

  for (uint i = 0u; i < active; ++i) {
    float out_v = simd_sum(sum[i]);
    if constexpr (FusedSwiGlu) {
      out_v = silu_mul(out_v, simd_sum(up[i]));
    }
    if (l == 0u) {
      store_output_elem(y_raw, residual_in,
                        ulong(m + i) * ulong(p.output_stride) + ulong(n),
                        out_v);
    }
  }
}

// Split-K BF16 reduction: all 4 SIMD groups cooperate across K for 1 output
// column per threadgroup (favored for longer K such as attention-out / down).
template <int R>
inline void linear_splitk_vec_impl(device const bfloat* x,
                                   device const bfloat* w, device uchar* y_raw,
                                   constant LinearDispatchParams& p,
                                   device const uint* row_indices,
                                   device const bfloat* residual_in, uint2 g,
                                   uint s, uint l, threadgroup float* sums) {
  const uint n = g.x;
  const uint m = g.y * uint(R);
  if (n >= kOutputDim || m >= p.rows) {
    return;
  }

  const ulong w_row_base = ulong(n) * ulong(kInputDim);
  const uint active = min(uint(R), p.rows - m);

  if (active == uint(R)) {
    ulong x_bases[R];
#pragma unroll
    for (int i = 0; i < R; ++i) {
      const uint src_row =
          kUseRowIndices ? row_indices[m + uint(i)] : (m + uint(i));
      x_bases[i] = ulong(src_row) * ulong(p.input_stride);
    }
    float acc[R] = {};
    for (uint j = (s * 32u + l) * 4u; j < kInputDim; j += 512u) {
      const float4 wt = float4(
          *reinterpret_cast<device const bfloat4*>(w + w_row_base + ulong(j)));
#pragma unroll
      for (int i = 0; i < R; ++i) {
        const float4 xv = float4(*reinterpret_cast<device const bfloat4*>(
            x + x_bases[i] + ulong(j)));
        acc[i] += dot(wt, xv);
      }
    }
#pragma unroll
    for (int i = 0; i < R; ++i) {
      const float val = simd_sum(acc[i]);
      if (l == 0u) {
        sums[i * 4 + int(s)] = val;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (s == 0u && l < uint(R)) {
      const float total = sums[l * 4u] + sums[l * 4u + 1u] + sums[l * 4u + 2u] +
                          sums[l * 4u + 3u];
      store_output_elem(y_raw, residual_in,
                        ulong(m + l) * ulong(p.output_stride) + ulong(n),
                        total);
    }
    return;
  }

  ulong x_bases[R];
  for (uint i = 0u; i < active; ++i) {
    const uint src_row = kUseRowIndices ? row_indices[m + i] : (m + i);
    x_bases[i] = ulong(src_row) * ulong(p.input_stride);
  }
  float acc[R] = {};
  for (uint j = (s * 32u + l) * 4u; j < kInputDim; j += 512u) {
    const float4 wt = float4(
        *reinterpret_cast<device const bfloat4*>(w + w_row_base + ulong(j)));
    for (uint i = 0u; i < active; ++i) {
      const float4 xv = float4(
          *reinterpret_cast<device const bfloat4*>(x + x_bases[i] + ulong(j)));
      acc[i] += dot(wt, xv);
    }
  }
  for (uint i = 0u; i < active; ++i) {
    const float val = simd_sum(acc[i]);
    if (l == 0u) {
      sums[i * 4u + s] = val;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (s == 0u && l < active) {
    const float total = sums[l * 4u] + sums[l * 4u + 1u] + sums[l * 4u + 2u] +
                        sums[l * 4u + 3u];
    store_output_elem(y_raw, residual_in,
                      ulong(m + l) * ulong(p.output_stride) + ulong(n), total);
  }
}

// Metal 4 BF16 TensorOps GEMM (FP32 accumulation, 4 SIMD groups, relaxed
// precision off). Uses exact runtime `p.rows` and `kOutputDim` extents so
// partial final tiles never read or write outside valid backing.
template <int R, int C, bool FusedSwiGlu>
inline void linear_tensorops_impl(device const bfloat* x,
                                  device const bfloat* w, device uchar* y_raw,
                                  constant LinearDispatchParams& p,
                                  device const bfloat* residual_in, uint2 g) {
  if (g.y * uint(R) >= p.rows || g.x * uint(C) >= kOutputDim) {
    return;
  }
  using E = dextents<int, 2>;
  const int rows_i = int(p.rows);
  const int k_i = int(kInputDim);
  const int n_i = int(kOutputDim);
  const int w_rows_i = FusedSwiGlu ? int(kOutputDim * 2u) : n_i;

  auto a = tensor(const_cast<device bfloat*>(x), E(k_i, rows_i),
                  array<int, 2>{1, int(p.input_stride)})
               .slice(0, int(g.y * uint(R)));
  auto b = tensor(const_cast<device bfloat*>(w), E(k_i, w_rows_i))
               .slice(0, int(g.x * uint(C)));

  constexpr auto desc =
      matmul2d_descriptor(R, C, int(dynamic_extent), false, true, false);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto z = op.template get_destination_cooperative_tensor<decltype(a),
                                                          decltype(b), float>();
#pragma unroll
  for (int i = 0; i < z.get_capacity(); ++i) {
    z[i] = 0.0f;
  }
  op.run(a, b, z);

  if constexpr (FusedSwiGlu) {
    auto b_up = tensor(const_cast<device bfloat*>(w), E(k_i, w_rows_i))
                    .slice(0, int(g.x * uint(C) + kOutputDim));
    auto zu =
        op.template get_destination_cooperative_tensor<decltype(a),
                                                       decltype(b_up), float>();
#pragma unroll
    for (int i = 0; i < zu.get_capacity(); ++i) {
      zu[i] = 0.0f;
    }
    op.run(a, b_up, zu);
#pragma unroll
    for (int i = 0; i < z.get_capacity(); ++i) {
      z[i] = silu_mul(z[i], zu[i]);
    }
  }

  if (kOutputF32) {
    auto c = tensor(reinterpret_cast<device float*>(y_raw), E(n_i, rows_i),
                    array<int, 2>{1, int(p.output_stride)})
                 .slice(int(g.x * uint(C)), int(g.y * uint(R)));
    z.store(c);
  } else {
    device bfloat* y_bf = reinterpret_cast<device bfloat*>(y_raw);
#pragma unroll
    for (int i = 0; i < z.get_capacity(); ++i) {
      if (z.is_valid_element(i)) {
        const auto ij = z.get_multidimensional_index(i);
        const uint row = g.y * uint(R) + uint(ij[1]);
        const uint col = g.x * uint(C) + uint(ij[0]);
        if (row < p.rows && col < kOutputDim) {
          const ulong out_idx =
              ulong(row) * ulong(p.output_stride) + ulong(col);
          if (kAddResidual) {
            const float proj_rounded = float(bfloat(z[i]));
            const float skip = float(residual_in[out_idx]);
            y_bf[out_idx] = bfloat(skip + proj_rounded);
          } else {
            y_bf[out_idx] = bfloat(z[i]);
          }
        }
      }
    }
  }
}

// General tail-safe BF16 dense projection covering any `kInputDim >= 1`
// (including non-multiple-of-4 hidden widths) with FP32 accumulation.
// 4 SIMD groups per threadgroup (128 threads); each SIMD group owns 1 output
// column for 1 row.
kernel void linear_bf16_general(device const bfloat* x [[buffer(0)]],
                                device const bfloat* w [[buffer(1)]],
                                device uchar* y_raw [[buffer(2)]],
                                constant LinearDispatchParams& p [[buffer(3)]],
                                device const uint* row_indices [[buffer(4)]],
                                device const bfloat* residual_in [[buffer(5)]],
                                uint2 g [[threadgroup_position_in_grid]],
                                uint s [[simdgroup_index_in_threadgroup]],
                                uint l [[thread_index_in_simdgroup]]) {
  const uint n = g.x * 4u + s;
  const uint m = g.y;
  if (n >= kOutputDim || m >= p.rows) {
    return;
  }
  const uint src_row = kUseRowIndices ? row_indices[m] : m;
  const ulong x_base = ulong(src_row) * ulong(p.input_stride);
  const ulong w_base = ulong(n) * ulong(kInputDim);
  float sum = 0.0f;
  for (uint j = l; j < kInputDim; j += 32u) {
    sum = fma(float(x[x_base + ulong(j)]), float(w[w_base + ulong(j)]), sum);
  }
  const float out_v = simd_sum(sum);
  if (l == 0u) {
    store_output_elem(y_raw, residual_in,
                      ulong(m) * ulong(p.output_stride) + ulong(n), out_v);
  }
}

#define LINEAR_VEC_KERNEL(NAME, R, FUSED)                                     \
  kernel void NAME(device const bfloat* x [[buffer(0)]],                      \
                   device const bfloat* w [[buffer(1)]],                      \
                   device uchar* y_raw [[buffer(2)]],                         \
                   constant LinearDispatchParams& p [[buffer(3)]],            \
                   device const uint* row_indices [[buffer(4)]],              \
                   device const bfloat* residual_in [[buffer(5)]],            \
                   uint2 g [[threadgroup_position_in_grid]],                  \
                   uint s [[simdgroup_index_in_threadgroup]],                 \
                   uint l [[thread_index_in_simdgroup]]) {                    \
    linear_vec_impl<R, FUSED>(x, w, y_raw, p, row_indices, residual_in, g, s, \
                              l);                                             \
  }

LINEAR_VEC_KERNEL(linear_bf16_vec1, 1, false)
LINEAR_VEC_KERNEL(linear_bf16_vec4, 4, false)
LINEAR_VEC_KERNEL(linear_bf16_vec8, 8, false)
LINEAR_VEC_KERNEL(linear_bf16_fused_swiglu_vec1, 1, true)
LINEAR_VEC_KERNEL(linear_bf16_fused_swiglu_vec4, 4, true)
LINEAR_VEC_KERNEL(linear_bf16_fused_swiglu_vec8, 8, true)

#define LINEAR_SPLITK_KERNEL(NAME, R)                                         \
  kernel void NAME(device const bfloat* x [[buffer(0)]],                      \
                   device const bfloat* w [[buffer(1)]],                      \
                   device uchar* y_raw [[buffer(2)]],                         \
                   constant LinearDispatchParams& p [[buffer(3)]],            \
                   device const uint* row_indices [[buffer(4)]],              \
                   device const bfloat* residual_in [[buffer(5)]],            \
                   uint2 g [[threadgroup_position_in_grid]],                  \
                   uint s [[simdgroup_index_in_threadgroup]],                 \
                   uint l [[thread_index_in_simdgroup]]) {                    \
    threadgroup float sums[R * 4];                                            \
    linear_splitk_vec_impl<R>(x, w, y_raw, p, row_indices, residual_in, g, s, \
                              l, sums);                                       \
  }

LINEAR_SPLITK_KERNEL(linear_bf16_splitk_vec1, 1)
LINEAR_SPLITK_KERNEL(linear_bf16_splitk_vec4, 4)
LINEAR_SPLITK_KERNEL(linear_bf16_splitk_vec8, 8)

#define LINEAR_TO_KERNEL(NAME, R, C, FUSED)                             \
  kernel void NAME(device const bfloat* x [[buffer(0)]],                \
                   device const bfloat* w [[buffer(1)]],                \
                   device uchar* y_raw [[buffer(2)]],                   \
                   constant LinearDispatchParams& p [[buffer(3)]],      \
                   device const bfloat* residual_in [[buffer(5)]],      \
                   uint2 g [[threadgroup_position_in_grid]]) {          \
    linear_tensorops_impl<R, C, FUSED>(x, w, y_raw, p, residual_in, g); \
  }

LINEAR_TO_KERNEL(linear_bf16_to_8x32, 8, 32, false)
LINEAR_TO_KERNEL(linear_bf16_to_16x32, 16, 32, false)
LINEAR_TO_KERNEL(linear_bf16_to_32x32, 32, 32, false)
LINEAR_TO_KERNEL(linear_bf16_to_64x64, 64, 64, false)
LINEAR_TO_KERNEL(linear_bf16_fused_swiglu_to_16x32, 16, 32, true)
LINEAR_TO_KERNEL(linear_bf16_fused_swiglu_to_32x32, 32, 32, true)

// Standalone SwiGLU activation over contiguous `[rows, 2 * kOutputDim]` gate|up
// buffer (BF16 when `kRoundGateUpBf16`, FP32 otherwise) -> `[rows,
// kOutputDim]`.
kernel void swiglu_bf16_act(device const uchar* in_raw [[buffer(0)]],
                            device uchar* out_raw [[buffer(2)]],
                            constant LinearDispatchParams& p [[buffer(3)]],
                            uint2 gid [[thread_position_in_grid]]) {
  const uint col = gid.x;
  const uint row = gid.y;
  if (row >= p.rows || col >= kOutputDim) {
    return;
  }
  const ulong base = ulong(row) * ulong(p.input_stride);
  float gate = 0.0f;
  float up = 0.0f;
  if (kRoundGateUpBf16) {
    device const bfloat* in_bf = reinterpret_cast<device const bfloat*>(in_raw);
    gate = float(in_bf[base + ulong(col)]);
    up = float(in_bf[base + ulong(col + kOutputDim)]);
  } else {
    device const float* in_f32 = reinterpret_cast<device const float*>(in_raw);
    gate = in_f32[base + ulong(col)];
    up = in_f32[base + ulong(col + kOutputDim)];
  }
  const float out_v = (gate / (1.0f + exp(-gate))) * up;
  store_output_elem(out_raw, nullptr,
                    ulong(row) * ulong(p.output_stride) + ulong(col), out_v);
}

// Compacts `p.rows` selected rows from `x[row_indices[r], 0..kInputDim)` into
// contiguous `[p.rows, kInputDim]` BF16 scratch for TensorOps consumption.
kernel void gather_rows_bf16(device const bfloat* x [[buffer(0)]],
                             device bfloat* dst [[buffer(2)]],
                             constant LinearDispatchParams& p [[buffer(3)]],
                             device const uint* row_indices [[buffer(4)]],
                             uint tgid [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]]) {
  if (tgid >= p.rows) {
    return;
  }
  const ulong src_base = ulong(row_indices[tgid]) * ulong(p.input_stride);
  const ulong dst_base = ulong(tgid) * ulong(p.output_stride);
  for (uint d = tid; d < kInputDim; d += kThreadsPerGroup) {
    dst[dst_base + ulong(d)] = x[src_base + ulong(d)];
  }
}
