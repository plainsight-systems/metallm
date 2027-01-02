#include <metal_stdlib>

using namespace metal;

// Configuration-time specialized attention geometry, normalization, RoPE,
// cache encoding, and decode grouping constants. Shared across checkpoints and
// layers with zero family-specific assumptions.
constant uint kNumQHeads [[function_constant(0)]];
constant uint kNumKvHeads [[function_constant(1)]];
constant uint kHeadDim [[function_constant(2)]];
constant uint kRopeDim [[function_constant(3)]];
constant uint kRopeFreqDim [[function_constant(4)]];
constant uint kQNormKind [[function_constant(5)]];  // 0=none, 1=rms, 2=unscaled
constant uint kKNormKind [[function_constant(6)]];  // 0=none, 1=rms, 2=unscaled
constant uint kVNormKind [[function_constant(7)]];  // 0=none, 2=unscaled
constant uint kKvEncoding [[function_constant(8)]];  // 1=F16, 2=BF16
constant uint kPageTokens [[function_constant(9)]];
constant uint kThreadsPerGroup [[function_constant(10)]];
constant uint kQueriesPerSimd [[function_constant(11)]];

constant uint kNormNone = 0u;
constant uint kNormRms = 1u;

constant uint kKvEncF16 = 1u;

// Exact host mirror of `metallm::metal::detail::AttentionRowMeta`.
struct AttentionRowMeta {
  uint token_offset;
  uint valid_tokens;
  uint start_position;
  uint kv_length;
  uint visible_start;
  uint page_table_offset;
  uint page_table_base_page;
  uint page_table_length;
};

// Exact host mirror of `metallm::metal::detail::AttentionTokenMeta`.
struct AttentionTokenMeta {
  uint row_index;
  uint abs_position;
};

// Exact host mirror of `metallm::metal::detail::AttentionDispatchParams`.
struct AttentionDispatchParams {
  uint total_tokens;
  uint num_rows;
  uint qkv_stride;
  uint k_offset_in_qkv;
  uint v_offset_in_qkv;
  uint q_stride;
  uint out_stride;
  uint num_splits;
  float scale;
  float q_norm_eps;
  float k_norm_eps;
  float v_norm_eps;
  float rope_theta;
  uint sliding_window;
  uint write_kv;
  uint max_row_tokens;
  ulong k_page_stride_bytes;
  ulong k_row_stride_bytes;
  ulong v_page_stride_bytes;
  ulong v_row_stride_bytes;
};

inline float load_kv_elem(device const uchar* plane_base, ulong row_byte_off,
                          uint elem_idx) {
  if (kKvEncoding == kKvEncF16) {
    return float(reinterpret_cast<device const half*>(plane_base +
                                                      row_byte_off)[elem_idx]);
  }
  return float(reinterpret_cast<device const bfloat*>(plane_base +
                                                      row_byte_off)[elem_idx]);
}

inline void store_kv_elem(device uchar* plane_base, ulong row_byte_off,
                          uint elem_idx, float val) {
  if (kKvEncoding == kKvEncF16) {
    reinterpret_cast<device half*>(plane_base + row_byte_off)[elem_idx] =
        half(val);
  } else {
    reinterpret_cast<device bfloat*>(plane_base + row_byte_off)[elem_idx] =
        bfloat(val);
  }
}

inline ulong paged_row_byte_offset(uint abs_pos, constant AttentionRowMeta& rm,
                                   device const uint* page_table,
                                   ulong page_stride_bytes,
                                   ulong row_stride_bytes) {
  const uint lp = abs_pos / kPageTokens;
  const uint in_page = abs_pos - lp * kPageTokens;
  const uint pt_idx = lp - rm.page_table_base_page;
  const uint phys_page = page_table[rm.page_table_offset + pt_idx];
  return ulong(phys_page) * page_stride_bytes +
         ulong(in_page) * row_stride_bytes;
}

inline ulong paged_row_byte_offset_dev(uint abs_pos, AttentionRowMeta rm,
                                       device const uint* page_table,
                                       ulong page_stride_bytes,
                                       ulong row_stride_bytes) {
  const uint lp = abs_pos / kPageTokens;
  const uint in_page = abs_pos - lp * kPageTokens;
  const uint pt_idx = lp - rm.page_table_base_page;
  const uint phys_page = page_table[rm.page_table_offset + pt_idx];
  return ulong(phys_page) * page_stride_bytes +
         ulong(in_page) * row_stride_bytes;
}

inline float rope_inv_freq(uint pair_idx, float theta) {
  const float exponent = -2.0f * float(pair_idx) / float(kRopeFreqDim);
  return precise::pow(theta, exponent);
}

inline float tg_reduce_sum(float val, uint simd_lane, uint simd_group,
                           uint simd_groups, threadgroup float* scratch) {
  val = simd_sum(val);
  if (simd_groups <= 1u) {
    return val;
  }
  if (simd_lane == 0u) {
    scratch[simd_group] = val;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simd_group == 0u) {
    const float lane_v = (simd_lane < simd_groups) ? scratch[simd_lane] : 0.0f;
    const float total = simd_sum(lane_v);
    if (simd_lane == 0u) {
      scratch[0] = total;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return scratch[0];
}

// ============================================================================
// 1. Standalone head normalization (Q, K, and V with distinct transforms even
//    when K and V share their projection input).
// Grid: (kNumQHeads + 2 * kNumKvHeads, total_tokens, 1)
// ============================================================================
kernel void attn_head_rmsnorm_bf16(
    constant AttentionDispatchParams& params [[buffer(0)]],
    device const bfloat* qkv_in [[buffer(1)]],
    device const bfloat* q_norm_w [[buffer(2)]],
    device const bfloat* k_norm_w [[buffer(3)]],
    device bfloat* q_out [[buffer(4)]], device bfloat* k_out [[buffer(5)]],
    device bfloat* v_out [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]) {
  const uint head_slot = tgid.x;
  const uint tok = tgid.y;
  if (tok >= params.total_tokens) {
    return;
  }

  const ulong qkv_base = ulong(tok) * ulong(params.qkv_stride);
  device const bfloat* src = nullptr;
  device const bfloat* weight = nullptr;
  device bfloat* dst = nullptr;
  uint norm_kind = kNormNone;
  float eps = 0.0f;

  if (head_slot < kNumQHeads) {
    const uint qh = head_slot;
    src = qkv_in + qkv_base + ulong(qh) * ulong(kHeadDim);
    weight = q_norm_w;
    dst = q_out + ulong(tok) * ulong(params.q_stride) +
          ulong(qh) * ulong(kHeadDim);
    norm_kind = kQNormKind;
    eps = params.q_norm_eps;
  } else if (head_slot < kNumQHeads + kNumKvHeads) {
    if (params.write_kv == 0u) {
      return;
    }
    const uint kh = head_slot - kNumQHeads;
    src = qkv_in + qkv_base + ulong(params.k_offset_in_qkv) +
          ulong(kh) * ulong(kHeadDim);
    weight = k_norm_w;
    dst = k_out + ulong(tok) * ulong(kNumKvHeads * kHeadDim) +
          ulong(kh) * ulong(kHeadDim);
    norm_kind = kKNormKind;
    eps = params.k_norm_eps;
  } else if (head_slot < kNumQHeads + 2u * kNumKvHeads) {
    if (params.write_kv == 0u) {
      return;
    }
    const uint kh = head_slot - kNumQHeads - kNumKvHeads;
    src = qkv_in + qkv_base + ulong(params.v_offset_in_qkv) +
          ulong(kh) * ulong(kHeadDim);
    dst = v_out + ulong(tok) * ulong(kNumKvHeads * kHeadDim) +
          ulong(kh) * ulong(kHeadDim);
    norm_kind = kVNormKind;
    eps = params.v_norm_eps;
  } else {
    return;
  }

  if (norm_kind == kNormNone) {
    for (uint d = tid; d < kHeadDim; d += kThreadsPerGroup) {
      dst[d] = src[d];
    }
    return;
  }

  float sum_sq = 0.0f;
  for (uint d = tid; d < kHeadDim; d += kThreadsPerGroup) {
    const float v = float(src[d]);
    sum_sq = fma(v, v, sum_sq);
  }
  threadgroup float partials[32];
  const float total_sq =
      tg_reduce_sum(sum_sq, simd_lane, simd_group, simd_groups, partials);
  const float inv_rms = rsqrt(total_sq / float(kHeadDim) + eps);

  for (uint d = tid; d < kHeadDim; d += kThreadsPerGroup) {
    const float normed = float(src[d]) * inv_rms;
    const float out_v =
        (norm_kind == kNormRms) ? (normed * float(weight[d])) : normed;
    dst[d] = bfloat(out_v);
  }
}

// ============================================================================
// 2. Standalone rotary positional encoding (NeoX / half-split) at true
//    absolute positions `token_meta[t].abs_position`.
// Grid: (kNumQHeads + kNumKvHeads, total_tokens, 1)
// ============================================================================
kernel void attn_rope_bf16(constant AttentionDispatchParams& params
                           [[buffer(0)]],
                           device const AttentionTokenMeta* token_meta
                           [[buffer(1)]],
                           device bfloat* q_buf [[buffer(4)]],
                           device bfloat* k_buf [[buffer(5)]],
                           uint2 tgid [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]]) {
  if (kRopeDim == 0u) {
    return;
  }
  const uint head_slot = tgid.x;
  const uint tok = tgid.y;
  if (tok >= params.total_tokens) {
    return;
  }

  device bfloat* vec = nullptr;
  if (head_slot < kNumQHeads) {
    vec = q_buf + ulong(tok) * ulong(params.q_stride) +
          ulong(head_slot) * ulong(kHeadDim);
  } else if (head_slot < kNumQHeads + kNumKvHeads) {
    if (params.write_kv == 0u) {
      return;
    }
    const uint kh = head_slot - kNumQHeads;
    vec = k_buf + ulong(tok) * ulong(kNumKvHeads * kHeadDim) +
          ulong(kh) * ulong(kHeadDim);
  } else {
    return;
  }

  const uint abs_pos = token_meta[tok].abs_position;
  const uint half_rot = kRopeDim >> 1;
  for (uint i = tid; i < half_rot; i += kThreadsPerGroup) {
    const float angle = float(abs_pos) * rope_inv_freq(i, params.rope_theta);
    const float c = precise::cos(angle);
    const float s = precise::sin(angle);
    const float x0 = float(vec[i]);
    const float x1 = float(vec[i + half_rot]);
    vec[i] = bfloat(x0 * c - x1 * s);
    vec[i + half_rot] = bfloat(x1 * c + x0 * s);
  }
}

// ============================================================================
// 3. Standalone direct paged K/V cache writer.
// Grid: (kNumKvHeads, total_tokens, 1)
// ============================================================================
kernel void attn_kv_write_paged(
    constant AttentionDispatchParams& params [[buffer(0)]],
    device const AttentionRowMeta* row_meta [[buffer(1)]],
    device const AttentionTokenMeta* token_meta [[buffer(2)]],
    device const uint* page_table [[buffer(3)]],
    device const bfloat* k_in [[buffer(5)]],
    device const bfloat* v_in [[buffer(6)]],
    device uchar* k_plane [[buffer(7)]], device uchar* v_plane [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  if (params.write_kv == 0u) {
    return;
  }
  const uint kh = tgid.x;
  const uint tok = tgid.y;
  if (kh >= kNumKvHeads || tok >= params.total_tokens) {
    return;
  }

  const AttentionTokenMeta tm = token_meta[tok];
  const AttentionRowMeta rm = row_meta[tm.row_index];
  const ulong k_off = paged_row_byte_offset_dev(tm.abs_position, rm, page_table,
                                                params.k_page_stride_bytes,
                                                params.k_row_stride_bytes);
  const ulong v_off = paged_row_byte_offset_dev(tm.abs_position, rm, page_table,
                                                params.v_page_stride_bytes,
                                                params.v_row_stride_bytes);

  const ulong src_base =
      ulong(tok) * ulong(kNumKvHeads * kHeadDim) + ulong(kh) * ulong(kHeadDim);
  const uint dst_head_base = kh * kHeadDim;
  for (uint d = tid; d < kHeadDim; d += kThreadsPerGroup) {
    store_kv_elem(k_plane, k_off, dst_head_base + d, float(k_in[src_base + d]));
    store_kv_elem(v_plane, v_off, dst_head_base + d, float(v_in[src_base + d]));
  }
}

// ============================================================================
// 4. Fused head normalization + RoPE + Q scratch write + direct paged K/V
//    cache write (preserves BF16 norm->RoPE rounding boundary, keeps
//    intermediates in registers/TG memory, eliminates temporary K/V buffers).
//    Supports kHeadDim <= 512.
// Grid: (kNumQHeads + 2 * kNumKvHeads, total_tokens, 1)
// ============================================================================
kernel void attn_prep_fused(
    constant AttentionDispatchParams& params [[buffer(0)]],
    device const AttentionRowMeta* row_meta [[buffer(1)]],
    device const AttentionTokenMeta* token_meta [[buffer(2)]],
    device const uint* page_table [[buffer(3)]],
    device const bfloat* qkv_in [[buffer(4)]],
    device const bfloat* q_norm_w [[buffer(5)]],
    device const bfloat* k_norm_w [[buffer(6)]],
    device bfloat* q_out [[buffer(7)]], device uchar* k_plane [[buffer(8)]],
    device uchar* v_plane [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]) {
  const uint head_slot = tgid.x;
  const uint tok = tgid.y;
  if (tok >= params.total_tokens) {
    return;
  }

  const ulong qkv_base = ulong(tok) * ulong(params.qkv_stride);
  const bool is_q = (head_slot < kNumQHeads);
  const bool is_k = (!is_q && head_slot < kNumQHeads + kNumKvHeads);
  const bool is_v =
      (!is_q && !is_k && head_slot < kNumQHeads + 2u * kNumKvHeads);
  if (!is_q && !is_k && !is_v) {
    return;
  }
  if (!is_q && params.write_kv == 0u) {
    return;
  }

  const uint local_head = is_q
                              ? head_slot
                              : (is_k ? (head_slot - kNumQHeads)
                                      : (head_slot - kNumQHeads - kNumKvHeads));
  device const bfloat* src =
      is_q ? (qkv_in + qkv_base + ulong(local_head) * ulong(kHeadDim))
           : (is_k ? (qkv_in + qkv_base + ulong(params.k_offset_in_qkv) +
                      ulong(local_head) * ulong(kHeadDim))
                   : (qkv_in + qkv_base + ulong(params.v_offset_in_qkv) +
                      ulong(local_head) * ulong(kHeadDim)));
  device const bfloat* weight = is_q ? q_norm_w : (is_k ? k_norm_w : nullptr);
  const uint norm_kind = is_q ? kQNormKind : (is_k ? kKNormKind : kVNormKind);
  const float eps =
      is_q ? params.q_norm_eps : (is_k ? params.k_norm_eps : params.v_norm_eps);

  threadgroup float head_buf[512];
  threadgroup float partials[32];

  float sum_sq = 0.0f;
  for (uint d = tid; d < kHeadDim; d += kThreadsPerGroup) {
    const float v = float(src[d]);
    head_buf[d] = v;
    if (norm_kind != kNormNone) {
      sum_sq = fma(v, v, sum_sq);
    }
  }

  float inv_rms = 1.0f;
  if (norm_kind != kNormNone) {
    const float total_sq =
        tg_reduce_sum(sum_sq, simd_lane, simd_group, simd_groups, partials);
    inv_rms = rsqrt(total_sq / float(kHeadDim) + eps);
    for (uint d = tid; d < kHeadDim; d += kThreadsPerGroup) {
      const float normed = head_buf[d] * inv_rms;
      const float scaled =
          (norm_kind == kNormRms) ? (normed * float(weight[d])) : normed;
      // Preserve the exact BF16 norm->RoPE rounding boundary.
      head_buf[d] = float(bfloat(scaled));
    }
  }

  const bool do_rope = (is_q || is_k) && (kRopeDim > 0u);
  if (do_rope) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (is_q) {
    device bfloat* dst = q_out + ulong(tok) * ulong(params.q_stride) +
                         ulong(local_head) * ulong(kHeadDim);
    const uint half_rot = kRopeDim >> 1;
    if (do_rope) {
      const uint abs_pos = token_meta[tok].abs_position;
      for (uint i = tid; i < half_rot; i += kThreadsPerGroup) {
        const float angle =
            float(abs_pos) * rope_inv_freq(i, params.rope_theta);
        const float c = precise::cos(angle);
        const float s = precise::sin(angle);
        const float x0 = head_buf[i];
        const float x1 = head_buf[i + half_rot];
        dst[i] = bfloat(x0 * c - x1 * s);
        dst[i + half_rot] = bfloat(x1 * c + x0 * s);
      }
      for (uint d = kRopeDim + tid; d < kHeadDim; d += kThreadsPerGroup) {
        dst[d] = bfloat(head_buf[d]);
      }
    } else {
      for (uint d = tid; d < kHeadDim; d += kThreadsPerGroup) {
        dst[d] = bfloat(head_buf[d]);
      }
    }
    return;
  }

  const AttentionTokenMeta tm = token_meta[tok];
  const AttentionRowMeta rm = row_meta[tm.row_index];
  const uint dst_head_base = local_head * kHeadDim;

  if (is_k) {
    const ulong k_off = paged_row_byte_offset_dev(
        tm.abs_position, rm, page_table, params.k_page_stride_bytes,
        params.k_row_stride_bytes);
    const uint half_rot = kRopeDim >> 1;
    if (do_rope) {
      for (uint i = tid; i < half_rot; i += kThreadsPerGroup) {
        const float angle =
            float(tm.abs_position) * rope_inv_freq(i, params.rope_theta);
        const float c = precise::cos(angle);
        const float s = precise::sin(angle);
        const float x0 = head_buf[i];
        const float x1 = head_buf[i + half_rot];
        // Preserve the exact BF16 rotary rounding boundary before converting
        // to the cache encoding (BF16 or FP16) so standalone and fused paths
        // produce identical cached keys for the same inputs.
        store_kv_elem(k_plane, k_off, dst_head_base + i,
                      float(bfloat(x0 * c - x1 * s)));
        store_kv_elem(k_plane, k_off, dst_head_base + i + half_rot,
                      float(bfloat(x1 * c + x0 * s)));
      }
      for (uint d = kRopeDim + tid; d < kHeadDim; d += kThreadsPerGroup) {
        store_kv_elem(k_plane, k_off, dst_head_base + d, head_buf[d]);
      }
    } else {
      for (uint d = tid; d < kHeadDim; d += kThreadsPerGroup) {
        store_kv_elem(k_plane, k_off, dst_head_base + d, head_buf[d]);
      }
    }
    return;
  }

  // V head write.
  const ulong v_off = paged_row_byte_offset_dev(tm.abs_position, rm, page_table,
                                                params.v_page_stride_bytes,
                                                params.v_row_stride_bytes);
  for (uint d = tid; d < kHeadDim; d += kThreadsPerGroup) {
    store_kv_elem(v_plane, v_off, dst_head_base + d, head_buf[d]);
  }
}

// ============================================================================
// 5. General paged causal / sliding-window online-softmax prefill attention.
//    Covers any valid even head_dim <= 512, any GQA ratio, any page_tokens,
//    fresh/resumed/chunked/sliding-window queries, partial tiles, and
//    multiple concurrent rows with distinct lengths and page tables.
// Grid: (ceil(max_row_tokens / 4), kNumQHeads, num_rows)
// Threadgroup: 128 threads (4 SIMD groups, 1 query per SIMD group)
// ============================================================================
kernel void attn_prefill_paged_general(
    constant AttentionDispatchParams& params [[buffer(0)]],
    device const AttentionRowMeta* row_meta [[buffer(1)]],
    device const uint* page_table [[buffer(3)]],
    device const bfloat* q_in [[buffer(4)]],
    device const uchar* k_plane [[buffer(5)]],
    device const uchar* v_plane [[buffer(6)]],
    device bfloat* attn_out [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]) {
  const uint row_idx = tgid.z;
  const uint qh = tgid.y;
  if (row_idx >= params.num_rows || qh >= kNumQHeads) {
    return;
  }
  const AttentionRowMeta rm = row_meta[row_idx];
  const uint local_q = tgid.x * 4u + simd_group;
  if (local_q >= rm.valid_tokens) {
    return;
  }

  const uint gqa_ratio = kNumQHeads / kNumKvHeads;
  const uint kh = qh / gqa_ratio;
  const uint kv_head_base = kh * kHeadDim;

  const uint abs_pos = rm.start_position + local_q;
  const uint kv_end = abs_pos + 1u;
  uint kv_start = rm.visible_start;
  if (params.sliding_window > 0u && kv_end > params.sliding_window) {
    kv_start = max(kv_start, kv_end - params.sliding_window);
  }

  const uint tok_idx = rm.token_offset + local_q;
  device const bfloat* q_ptr = q_in + ulong(tok_idx) * ulong(params.q_stride) +
                               ulong(qh) * ulong(kHeadDim);

  float q_reg[16];
  float acc[16];
  const uint iters = (kHeadDim + 31u) >> 5;
  for (uint i = 0u; i < iters; ++i) {
    const uint d = simd_lane + (i << 5);
    q_reg[i] = (d < kHeadDim) ? float(q_ptr[d]) : 0.0f;
    acc[i] = 0.0f;
  }

  float m = -INFINITY;
  float l = 0.0f;

  for (uint k_pos = kv_start; k_pos < kv_end; ++k_pos) {
    const ulong k_off = paged_row_byte_offset_dev(k_pos, rm, page_table,
                                                  params.k_page_stride_bytes,
                                                  params.k_row_stride_bytes);
    const ulong v_off = paged_row_byte_offset_dev(k_pos, rm, page_table,
                                                  params.v_page_stride_bytes,
                                                  params.v_row_stride_bytes);

    float dot_val = 0.0f;
    for (uint i = 0u; i < iters; ++i) {
      const uint d = simd_lane + (i << 5);
      if (d < kHeadDim) {
        dot_val = fma(q_reg[i], load_kv_elem(k_plane, k_off, kv_head_base + d),
                      dot_val);
      }
    }
    const float score = simd_sum(dot_val) * params.scale;
    const float m_new = max(m, score);
    const float alpha = isfinite(m) ? exp(m - m_new) : 0.0f;
    const float pw = exp(score - m_new);
    l = fma(l, alpha, pw);
    for (uint i = 0u; i < iters; ++i) {
      const uint d = simd_lane + (i << 5);
      if (d < kHeadDim) {
        const float v_val = load_kv_elem(v_plane, v_off, kv_head_base + d);
        acc[i] = fma(acc[i], alpha, pw * v_val);
      }
    }
    m = m_new;
  }

  const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
  device bfloat* out_ptr = attn_out +
                           ulong(tok_idx) * ulong(params.out_stride) +
                           ulong(qh) * ulong(kHeadDim);
  for (uint i = 0u; i < iters; ++i) {
    const uint d = simd_lane + (i << 5);
    if (d < kHeadDim) {
      out_ptr[d] = bfloat(acc[i] * inv_l);
    }
  }
}

// ============================================================================
// 6. Tiled shared-memory paged causal / sliding-window online-softmax prefill.
//    Reuses each staged BK=16 KV tile across BQ=8 queries sharing a query head
//    and rescales online-softmax accumulators once per KV tile.
//    Supports kHeadDim <= 128 (tile width independent of kPageTokens).
// Grid: (ceil(max_row_tokens / 8), kNumQHeads, num_rows)
// Threadgroup: 256 threads (8 SIMD groups)
// ============================================================================
kernel void attn_prefill_paged_tiled_d128(
    constant AttentionDispatchParams& params [[buffer(0)]],
    device const AttentionRowMeta* row_meta [[buffer(1)]],
    device const uint* page_table [[buffer(3)]],
    device const bfloat* q_in [[buffer(4)]],
    device const uchar* k_plane [[buffer(5)]],
    device const uchar* v_plane [[buffer(6)]],
    device bfloat* attn_out [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]) {
  constexpr uint kBq = 8u;
  constexpr uint kBk = 16u;

  const uint row_idx = tgid.z;
  const uint qh = tgid.y;
  if (row_idx >= params.num_rows || qh >= kNumQHeads) {
    return;
  }
  const AttentionRowMeta rm = row_meta[row_idx];
  const uint q_base = tgid.x * kBq;
  if (q_base >= rm.valid_tokens) {
    return;
  }

  const uint gqa_ratio = kNumQHeads / kNumKvHeads;
  const uint kh = qh / gqa_ratio;
  const uint kv_head_base = kh * kHeadDim;

  const uint local_q = q_base + simd_group;
  const bool q_active = (local_q < rm.valid_tokens);
  const uint last_q = min(q_base + kBq, rm.valid_tokens) - 1u;

  const uint first_pos = rm.start_position + q_base;
  const uint last_pos = rm.start_position + last_q;
  const uint tile_kv_end = last_pos + 1u;
  uint tile_kv_start = rm.visible_start;
  if (params.sliding_window > 0u && first_pos + 1u > params.sliding_window) {
    tile_kv_start = max(tile_kv_start, first_pos + 1u - params.sliding_window);
  }

  const uint my_abs_pos = rm.start_position + local_q;
  const uint my_kv_end = my_abs_pos + 1u;
  uint my_kv_start = rm.visible_start;
  if (params.sliding_window > 0u && my_kv_end > params.sliding_window) {
    my_kv_start = max(my_kv_start, my_kv_end - params.sliding_window);
  }

  float q_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  const uint iters = (kHeadDim + 31u) >> 5;
  if (q_active) {
    const uint tok_idx = rm.token_offset + local_q;
    device const bfloat* q_ptr = q_in +
                                 ulong(tok_idx) * ulong(params.q_stride) +
                                 ulong(qh) * ulong(kHeadDim);
    for (uint i = 0u; i < iters; ++i) {
      const uint d = simd_lane + (i << 5);
      q_reg[i] = (d < kHeadDim) ? float(q_ptr[d]) : 0.0f;
    }
  }

  float m = -INFINITY;
  float l = 0.0f;

  // 16 x 128 x 2 B = 4 KiB each (8 KiB total TG memory).
  threadgroup ushort k_tile[kBk * 128u];
  threadgroup ushort v_tile[kBk * 128u];
  threadgroup ulong k_offs[kBk];
  threadgroup ulong v_offs[kBk];

  for (uint t_start = tile_kv_start; t_start < tile_kv_end; t_start += kBk) {
    const uint tile_len = min(kBk, tile_kv_end - t_start);
    if (tid < tile_len) {
      const uint k_pos = t_start + tid;
      k_offs[tid] = paged_row_byte_offset_dev(k_pos, rm, page_table,
                                              params.k_page_stride_bytes,
                                              params.k_row_stride_bytes);
      v_offs[tid] = paged_row_byte_offset_dev(k_pos, rm, page_table,
                                              params.v_page_stride_bytes,
                                              params.v_row_stride_bytes);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint total_tile_elems = tile_len * kHeadDim;
    for (uint idx = tid; idx < total_tile_elems; idx += 256u) {
      const uint k_row = idx / kHeadDim;
      const uint d = idx - k_row * kHeadDim;
      const uint dst_idx = k_row * 128u + d;
      k_tile[dst_idx] = reinterpret_cast<device const ushort*>(
          k_plane + k_offs[k_row])[kv_head_base + d];
      v_tile[dst_idx] = reinterpret_cast<device const ushort*>(
          v_plane + v_offs[k_row])[kv_head_base + d];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (q_active) {
      float scores[kBk];
      float m_block = -INFINITY;
      for (uint k = 0u; k < tile_len; ++k) {
        const uint abs_k = t_start + k;
        if (abs_k >= my_kv_start && abs_k < my_kv_end) {
          float dot_val = 0.0f;
          const uint row_off = k * 128u;
          for (uint i = 0u; i < iters; ++i) {
            const uint d = simd_lane + (i << 5);
            if (d < kHeadDim) {
              const ushort raw = k_tile[row_off + d];
              const float kv = (kKvEncoding == kKvEncF16)
                                   ? float(as_type<half>(raw))
                                   : float(as_type<bfloat>(raw));
              dot_val = fma(q_reg[i], kv, dot_val);
            }
          }
          const float sc = simd_sum(dot_val) * params.scale;
          scores[k] = sc;
          m_block = max(m_block, sc);
        } else {
          scores[k] = -INFINITY;
        }
      }

      if (isfinite(m_block)) {
        const float m_new = max(m, m_block);
        const float alpha = isfinite(m) ? exp(m - m_new) : 0.0f;
        l *= alpha;
        for (uint i = 0u; i < iters; ++i) {
          acc[i] *= alpha;
        }
        for (uint k = 0u; k < tile_len; ++k) {
          if (isfinite(scores[k])) {
            const float pw = exp(scores[k] - m_new);
            l += pw;
            const uint row_off = k * 128u;
            for (uint i = 0u; i < iters; ++i) {
              const uint d = simd_lane + (i << 5);
              if (d < kHeadDim) {
                const ushort raw = v_tile[row_off + d];
                const float vv = (kKvEncoding == kKvEncF16)
                                     ? float(as_type<half>(raw))
                                     : float(as_type<bfloat>(raw));
                acc[i] = fma(pw, vv, acc[i]);
              }
            }
          }
        }
        m = m_new;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (q_active) {
    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    const uint tok_idx = rm.token_offset + local_q;
    device bfloat* out_ptr = attn_out +
                             ulong(tok_idx) * ulong(params.out_stride) +
                             ulong(qh) * ulong(kHeadDim);
    for (uint i = 0u; i < iters; ++i) {
      const uint d = simd_lane + (i << 5);
      if (d < kHeadDim) {
        out_ptr[d] = bfloat(acc[i] * inv_l);
      }
    }
  }
}

// ============================================================================
// 7. Single-pass paged GQA decode attention with configurable query grouping
//    (`kQueriesPerSimd` in {1, 2, 4}) and multi-SIMD-group cooperation +
//    in-threadgroup stable online-softmax merge. Requires ZERO global
//    partition scratch.
// Grid: (num_q_groups_per_kv * kNumKvHeads, num_rows, 1)
// Threadgroup: kThreadsPerGroup (e.g. 128 = 4 SIMD groups or 256 = 8 SIMD grps)
// ============================================================================
template <uint MaxIters, uint MaxQGrp>
inline void decode_single_pass_impl(
    constant AttentionDispatchParams& params,
    device const AttentionRowMeta* row_meta, device const uint* page_table,
    device const bfloat* q_in, device const uchar* k_plane,
    device const uchar* v_plane, device bfloat* attn_out, uint2 tgid,
    uint simd_lane, uint simd_group, uint simd_groups, threadgroup float* tg_m,
    threadgroup float* tg_l, threadgroup float* tg_v) {
  const uint row_idx = tgid.y;
  if (row_idx >= params.num_rows) {
    return;
  }
  const AttentionRowMeta rm = row_meta[row_idx];
  if (rm.valid_tokens == 0u) {
    return;
  }

  const uint gqa_ratio = kNumQHeads / kNumKvHeads;
  const uint q_groups_per_kv =
      (gqa_ratio + kQueriesPerSimd - 1u) / kQueriesPerSimd;
  const uint total_q_groups = kNumKvHeads * q_groups_per_kv;
  if (tgid.x >= total_q_groups) {
    return;
  }

  const uint kh = tgid.x / q_groups_per_kv;
  const uint grp_in_kv = tgid.x - kh * q_groups_per_kv;
  const uint qh_base = kh * gqa_ratio + grp_in_kv * kQueriesPerSimd;
  const uint qh_end = min((kh + 1u) * gqa_ratio, qh_base + kQueriesPerSimd);
  const uint active_q = qh_end - qh_base;
  const uint kv_head_base = kh * kHeadDim;

  const uint abs_pos = rm.start_position;
  const uint kv_end = abs_pos + 1u;
  uint kv_start = rm.visible_start;
  if (params.sliding_window > 0u && kv_end > params.sliding_window) {
    kv_start = max(kv_start, kv_end - params.sliding_window);
  }
  const uint total_k = (kv_end > kv_start) ? (kv_end - kv_start) : 0u;

  const uint tok_idx = rm.token_offset;
  const uint iters = (kHeadDim + 31u) >> 5;

  float q_reg[MaxQGrp][MaxIters];
  float acc[MaxQGrp][MaxIters];
  float m[MaxQGrp];
  float l[MaxQGrp];

  for (uint g = 0u; g < MaxQGrp; ++g) {
    m[g] = -INFINITY;
    l[g] = 0.0f;
    for (uint i = 0u; i < MaxIters; ++i) {
      acc[g][i] = 0.0f;
      q_reg[g][i] = 0.0f;
    }
    if (g < active_q) {
      device const bfloat* q_ptr = q_in +
                                   ulong(tok_idx) * ulong(params.q_stride) +
                                   ulong(qh_base + g) * ulong(kHeadDim);
      for (uint i = 0u; i < iters; ++i) {
        const uint d = simd_lane + (i << 5);
        if (d < kHeadDim) {
          q_reg[g][i] = float(q_ptr[d]);
        }
      }
    }
  }

  // Partition visible history contiguously across SIMD groups in this TG.
  const uint per_sg = (total_k + simd_groups - 1u) / simd_groups;
  const uint sg_start = kv_start + simd_group * per_sg;
  const uint sg_end = min(kv_end, sg_start + per_sg);

  for (uint k_pos = sg_start; k_pos < sg_end; ++k_pos) {
    const ulong k_off = paged_row_byte_offset_dev(k_pos, rm, page_table,
                                                  params.k_page_stride_bytes,
                                                  params.k_row_stride_bytes);
    const ulong v_off = paged_row_byte_offset_dev(k_pos, rm, page_table,
                                                  params.v_page_stride_bytes,
                                                  params.v_row_stride_bytes);

    float k_val[MaxIters];
    for (uint i = 0u; i < iters; ++i) {
      const uint d = simd_lane + (i << 5);
      k_val[i] = (d < kHeadDim) ? load_kv_elem(k_plane, k_off, kv_head_base + d)
                                : 0.0f;
    }

    float v_val[MaxIters];
    for (uint i = 0u; i < iters; ++i) {
      const uint d = simd_lane + (i << 5);
      v_val[i] = (d < kHeadDim) ? load_kv_elem(v_plane, v_off, kv_head_base + d)
                                : 0.0f;
    }

    for (uint g = 0u; g < active_q; ++g) {
      float dot_val = 0.0f;
      for (uint i = 0u; i < iters; ++i) {
        dot_val = fma(q_reg[g][i], k_val[i], dot_val);
      }
      const float score = simd_sum(dot_val) * params.scale;
      const float m_new = max(m[g], score);
      const float alpha = isfinite(m[g]) ? exp(m[g] - m_new) : 0.0f;
      const float pw = exp(score - m_new);
      l[g] = fma(l[g], alpha, pw);
      for (uint i = 0u; i < iters; ++i) {
        acc[g][i] = fma(acc[g][i], alpha, pw * v_val[i]);
      }
      m[g] = m_new;
    }
  }

  // Merge SIMD group partials in threadgroup memory, one query head at a time.
  for (uint g = 0u; g < active_q; ++g) {
    if (simd_lane == 0u) {
      tg_m[simd_group] = m[g];
      tg_l[simd_group] = l[g];
    }
    for (uint i = 0u; i < iters; ++i) {
      const uint d = simd_lane + (i << 5);
      if (d < kHeadDim) {
        tg_v[simd_group * kHeadDim + d] = acc[g][i];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_group == 0u) {
      float m_max = -INFINITY;
      for (uint s = 0u; s < simd_groups; ++s) {
        if (tg_l[s] > 0.0f) {
          m_max = max(m_max, tg_m[s]);
        }
      }
      float l_tot = 0.0f;
      float v_tot[MaxIters];
      for (uint i = 0u; i < iters; ++i) {
        v_tot[i] = 0.0f;
      }
      if (isfinite(m_max)) {
        for (uint s = 0u; s < simd_groups; ++s) {
          if (tg_l[s] > 0.0f) {
            const float w = exp(tg_m[s] - m_max);
            l_tot = fma(w, tg_l[s], l_tot);
            for (uint i = 0u; i < iters; ++i) {
              const uint d = simd_lane + (i << 5);
              if (d < kHeadDim) {
                v_tot[i] = fma(w, tg_v[s * kHeadDim + d], v_tot[i]);
              }
            }
          }
        }
      }
      const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
      device bfloat* out_ptr = attn_out +
                               ulong(tok_idx) * ulong(params.out_stride) +
                               ulong(qh_base + g) * ulong(kHeadDim);
      for (uint i = 0u; i < iters; ++i) {
        const uint d = simd_lane + (i << 5);
        if (d < kHeadDim) {
          out_ptr[d] = bfloat(v_tot[i] * inv_l);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// General single-pass decode: supports any even head_dim <= 512, G=1, up to 4
// SIMD groups (128 threads -> 4 * 512 * 4 = 8 KiB TG memory).
kernel void attn_decode_single_pass_general(
    constant AttentionDispatchParams& params [[buffer(0)]],
    device const AttentionRowMeta* row_meta [[buffer(1)]],
    device const uint* page_table [[buffer(3)]],
    device const bfloat* q_in [[buffer(4)]],
    device const uchar* k_plane [[buffer(5)]],
    device const uchar* v_plane [[buffer(6)]],
    device bfloat* attn_out [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]) {
  threadgroup float tg_m[8];
  threadgroup float tg_l[8];
  threadgroup float tg_v[4u * 512u];
  decode_single_pass_impl<16u, 1u>(params, row_meta, page_table, q_in, k_plane,
                                   v_plane, attn_out, tgid, simd_lane,
                                   simd_group, simd_groups, tg_m, tg_l, tg_v);
}

// Grouped single-pass decode for head_dim <= 128, up to 4 queries/SIMD group
// and up to 8 SIMD groups (256 threads -> 8 * 128 * 4 = 4 KiB TG memory).
kernel void attn_decode_single_pass_d128(
    constant AttentionDispatchParams& params [[buffer(0)]],
    device const AttentionRowMeta* row_meta [[buffer(1)]],
    device const uint* page_table [[buffer(3)]],
    device const bfloat* q_in [[buffer(4)]],
    device const uchar* k_plane [[buffer(5)]],
    device const uchar* v_plane [[buffer(6)]],
    device bfloat* attn_out [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]) {
  threadgroup float tg_m[8];
  threadgroup float tg_l[8];
  threadgroup float tg_v[8u * 128u];
  if (kQueriesPerSimd == 1u) {
    decode_single_pass_impl<4u, 1u>(params, row_meta, page_table, q_in, k_plane,
                                    v_plane, attn_out, tgid, simd_lane,
                                    simd_group, simd_groups, tg_m, tg_l, tg_v);
  } else if (kQueriesPerSimd == 2u) {
    decode_single_pass_impl<4u, 2u>(params, row_meta, page_table, q_in, k_plane,
                                    v_plane, attn_out, tgid, simd_lane,
                                    simd_group, simd_groups, tg_m, tg_l, tg_v);
  } else {
    decode_single_pass_impl<4u, 4u>(params, row_meta, page_table, q_in, k_plane,
                                    v_plane, attn_out, tgid, simd_lane,
                                    simd_group, simd_groups, tg_m, tg_l, tg_v);
  }
}

// ============================================================================
// 8. Split-KV paged GQA decode + stable GPU merge.
//    Each partition j writes local FP32 (m_j, s_j) and unnormalized v_j[D].
//    Empty/inactive partitions write (-INFINITY, 0.0f) and contribute zero.
// Grid (split): (num_splits, num_q_groups_per_kv * kNumKvHeads, num_rows)
// Grid (merge): (kNumQHeads, num_rows, 1)
// ============================================================================
template <uint MaxIters, uint MaxQGrp>
inline void decode_split_kv_impl(
    constant AttentionDispatchParams& params,
    device const AttentionRowMeta* row_meta, device const uint* page_table,
    device const bfloat* q_in, device const uchar* k_plane,
    device const uchar* v_plane, device float2* partial_ms,
    device float* partial_v, uint3 tgid, uint simd_lane, uint simd_group,
    uint simd_groups, threadgroup float* tg_m, threadgroup float* tg_l,
    threadgroup float* tg_v) {
  const uint split_idx = tgid.x;
  const uint row_idx = tgid.z;
  if (split_idx >= params.num_splits || row_idx >= params.num_rows) {
    return;
  }
  const AttentionRowMeta rm = row_meta[row_idx];
  const uint gqa_ratio = kNumQHeads / kNumKvHeads;
  const uint q_groups_per_kv =
      (gqa_ratio + kQueriesPerSimd - 1u) / kQueriesPerSimd;
  const uint total_q_groups = kNumKvHeads * q_groups_per_kv;
  if (tgid.y >= total_q_groups) {
    return;
  }

  const uint kh = tgid.y / q_groups_per_kv;
  const uint grp_in_kv = tgid.y - kh * q_groups_per_kv;
  const uint qh_base = kh * gqa_ratio + grp_in_kv * kQueriesPerSimd;
  const uint qh_end = min((kh + 1u) * gqa_ratio, qh_base + kQueriesPerSimd);
  const uint active_q = qh_end - qh_base;
  const uint kv_head_base = kh * kHeadDim;

  const uint abs_pos = rm.start_position;
  const uint kv_end = (rm.valid_tokens > 0u) ? (abs_pos + 1u) : 0u;
  uint kv_start = rm.visible_start;
  if (params.sliding_window > 0u && kv_end > params.sliding_window) {
    kv_start = max(kv_start, kv_end - params.sliding_window);
  }
  const uint total_k = (kv_end > kv_start) ? (kv_end - kv_start) : 0u;
  const uint part_size = (total_k + params.num_splits - 1u) / params.num_splits;
  const uint part_start = kv_start + split_idx * part_size;
  const uint part_end = min(kv_end, part_start + part_size);

  if (rm.valid_tokens == 0u || part_size == 0u || part_start >= part_end) {
    if (simd_group == 0u && simd_lane < active_q) {
      const uint qh = qh_base + simd_lane;
      const ulong ms_idx = (ulong(row_idx) * ulong(kNumQHeads) + ulong(qh)) *
                               ulong(params.num_splits) +
                           ulong(split_idx);
      partial_ms[ms_idx] = float2(-INFINITY, 0.0f);
    }
    return;
  }

  const uint tok_idx = rm.token_offset;
  const uint iters = (kHeadDim + 31u) >> 5;

  float q_reg[MaxQGrp][MaxIters];
  float acc[MaxQGrp][MaxIters];
  float m[MaxQGrp];
  float l[MaxQGrp];

  for (uint g = 0u; g < MaxQGrp; ++g) {
    m[g] = -INFINITY;
    l[g] = 0.0f;
    for (uint i = 0u; i < MaxIters; ++i) {
      acc[g][i] = 0.0f;
      q_reg[g][i] = 0.0f;
    }
    if (g < active_q) {
      device const bfloat* q_ptr = q_in +
                                   ulong(tok_idx) * ulong(params.q_stride) +
                                   ulong(qh_base + g) * ulong(kHeadDim);
      for (uint i = 0u; i < iters; ++i) {
        const uint d = simd_lane + (i << 5);
        if (d < kHeadDim) {
          q_reg[g][i] = float(q_ptr[d]);
        }
      }
    }
  }

  const uint part_len = part_end - part_start;
  const uint per_sg = (part_len + simd_groups - 1u) / simd_groups;
  const uint sg_start = part_start + simd_group * per_sg;
  const uint sg_end = min(part_end, sg_start + per_sg);

  for (uint k_pos = sg_start; k_pos < sg_end; ++k_pos) {
    const ulong k_off = paged_row_byte_offset_dev(k_pos, rm, page_table,
                                                  params.k_page_stride_bytes,
                                                  params.k_row_stride_bytes);
    const ulong v_off = paged_row_byte_offset_dev(k_pos, rm, page_table,
                                                  params.v_page_stride_bytes,
                                                  params.v_row_stride_bytes);

    float k_val[MaxIters];
    for (uint i = 0u; i < iters; ++i) {
      const uint d = simd_lane + (i << 5);
      k_val[i] = (d < kHeadDim) ? load_kv_elem(k_plane, k_off, kv_head_base + d)
                                : 0.0f;
    }
    float v_val[MaxIters];
    for (uint i = 0u; i < iters; ++i) {
      const uint d = simd_lane + (i << 5);
      v_val[i] = (d < kHeadDim) ? load_kv_elem(v_plane, v_off, kv_head_base + d)
                                : 0.0f;
    }
    for (uint g = 0u; g < active_q; ++g) {
      float dot_val = 0.0f;
      for (uint i = 0u; i < iters; ++i) {
        dot_val = fma(q_reg[g][i], k_val[i], dot_val);
      }
      const float score = simd_sum(dot_val) * params.scale;
      const float m_new = max(m[g], score);
      const float alpha = isfinite(m[g]) ? exp(m[g] - m_new) : 0.0f;
      const float pw = exp(score - m_new);
      l[g] = fma(l[g], alpha, pw);
      for (uint i = 0u; i < iters; ++i) {
        acc[g][i] = fma(acc[g][i], alpha, pw * v_val[i]);
      }
      m[g] = m_new;
    }
  }

  for (uint g = 0u; g < active_q; ++g) {
    if (simd_lane == 0u) {
      tg_m[simd_group] = m[g];
      tg_l[simd_group] = l[g];
    }
    for (uint i = 0u; i < iters; ++i) {
      const uint d = simd_lane + (i << 5);
      if (d < kHeadDim) {
        tg_v[simd_group * kHeadDim + d] = acc[g][i];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_group == 0u) {
      float m_max = -INFINITY;
      for (uint s = 0u; s < simd_groups; ++s) {
        if (tg_l[s] > 0.0f) {
          m_max = max(m_max, tg_m[s]);
        }
      }
      float l_tot = 0.0f;
      float v_tot[MaxIters];
      for (uint i = 0u; i < iters; ++i) {
        v_tot[i] = 0.0f;
      }
      if (isfinite(m_max)) {
        for (uint s = 0u; s < simd_groups; ++s) {
          if (tg_l[s] > 0.0f) {
            const float w = exp(tg_m[s] - m_max);
            l_tot = fma(w, tg_l[s], l_tot);
            for (uint i = 0u; i < iters; ++i) {
              const uint d = simd_lane + (i << 5);
              if (d < kHeadDim) {
                v_tot[i] = fma(w, tg_v[s * kHeadDim + d], v_tot[i]);
              }
            }
          }
        }
      }

      const uint qh = qh_base + g;
      const ulong ms_idx = (ulong(row_idx) * ulong(kNumQHeads) + ulong(qh)) *
                               ulong(params.num_splits) +
                           ulong(split_idx);
      if (simd_lane == 0u) {
        partial_ms[ms_idx] = float2(m_max, l_tot);
      }
      const ulong v_base = ms_idx * ulong(kHeadDim);
      for (uint i = 0u; i < iters; ++i) {
        const uint d = simd_lane + (i << 5);
        if (d < kHeadDim) {
          partial_v[v_base + ulong(d)] = v_tot[i];
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

kernel void attn_decode_split_kv_general(
    constant AttentionDispatchParams& params [[buffer(0)]],
    device const AttentionRowMeta* row_meta [[buffer(1)]],
    device const uint* page_table [[buffer(3)]],
    device const bfloat* q_in [[buffer(4)]],
    device const uchar* k_plane [[buffer(5)]],
    device const uchar* v_plane [[buffer(6)]],
    device float2* partial_ms [[buffer(7)]],
    device float* partial_v [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]) {
  threadgroup float tg_m[8];
  threadgroup float tg_l[8];
  threadgroup float tg_v[4u * 512u];
  decode_split_kv_impl<16u, 1u>(params, row_meta, page_table, q_in, k_plane,
                                v_plane, partial_ms, partial_v, tgid, simd_lane,
                                simd_group, simd_groups, tg_m, tg_l, tg_v);
}

kernel void attn_decode_split_kv_d128(
    constant AttentionDispatchParams& params [[buffer(0)]],
    device const AttentionRowMeta* row_meta [[buffer(1)]],
    device const uint* page_table [[buffer(3)]],
    device const bfloat* q_in [[buffer(4)]],
    device const uchar* k_plane [[buffer(5)]],
    device const uchar* v_plane [[buffer(6)]],
    device float2* partial_ms [[buffer(7)]],
    device float* partial_v [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]) {
  threadgroup float tg_m[8];
  threadgroup float tg_l[8];
  threadgroup float tg_v[4u * 128u];
  if (kQueriesPerSimd == 1u) {
    decode_split_kv_impl<4u, 1u>(
        params, row_meta, page_table, q_in, k_plane, v_plane, partial_ms,
        partial_v, tgid, simd_lane, simd_group, simd_groups, tg_m, tg_l, tg_v);
  } else if (kQueriesPerSimd == 2u) {
    decode_split_kv_impl<4u, 2u>(
        params, row_meta, page_table, q_in, k_plane, v_plane, partial_ms,
        partial_v, tgid, simd_lane, simd_group, simd_groups, tg_m, tg_l, tg_v);
  } else {
    decode_split_kv_impl<4u, 4u>(
        params, row_meta, page_table, q_in, k_plane, v_plane, partial_ms,
        partial_v, tgid, simd_lane, simd_group, simd_groups, tg_m, tg_l, tg_v);
  }
}

// 16 partitions, one thread per head element. The first 16 lanes of each
// SIMD group compute the rescaling factors. Broadcast in partition order to
// preserve the FP32 accumulation order of the general merge.
kernel void attn_decode_split_merge_16_d128(
    constant AttentionDispatchParams& params [[buffer(0)]],
    device const AttentionRowMeta* row_meta [[buffer(1)]],
    device const float2* partial_ms [[buffer(7)]],
    device const float* partial_v [[buffer(8)]],
    device bfloat* attn_out [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint qh = tgid.x;
  const uint row_idx = tgid.y;
  if (qh >= kNumQHeads || row_idx >= params.num_rows) {
    return;
  }
  const AttentionRowMeta rm = row_meta[row_idx];
  if (rm.valid_tokens == 0u) {
    return;
  }

  const ulong base = (ulong(row_idx) * kNumQHeads + qh) * 16ul;
  const float2 ms =
      lane < 16u ? partial_ms[base + lane] : float2(-INFINITY, 0.0f);
  const bool live = ms.y > 0.0f && isfinite(ms.x);
  const float m_max = simd_max(live ? ms.x : -INFINITY);
  const float factor = live ? exp(ms.x - m_max) : 0.0f;
  float s_tot = 0.0f;
  float v_tot = 0.0f;
#pragma unroll
  for (ushort s = 0; s < 16; ++s) {
    const float w = simd_broadcast(factor, s);
    const float sum = simd_broadcast(live ? ms.y : 0.0f, s);
    // Empty partitions have no initialized value vector.
    if (sum > 0.0f) {
      s_tot = fma(w, sum, s_tot);
      v_tot = fma(w, partial_v[(base + s) * kHeadDim + tid], v_tot);
    }
  }
  const float inv_s = s_tot > 0.0f ? 1.0f / s_tot : 0.0f;
  const ulong dst =
      ulong(rm.token_offset) * params.out_stride + ulong(qh) * kHeadDim + tid;
  attn_out[dst] = bfloat(v_tot * inv_s);
}

kernel void attn_decode_split_merge(constant AttentionDispatchParams& params
                                    [[buffer(0)]],
                                    device const AttentionRowMeta* row_meta
                                    [[buffer(1)]],
                                    device const float2* partial_ms
                                    [[buffer(7)]],
                                    device const float* partial_v [[buffer(8)]],
                                    device bfloat* attn_out [[buffer(9)]],
                                    uint2 tgid [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]]) {
  const uint qh = tgid.x;
  const uint row_idx = tgid.y;
  if (qh >= kNumQHeads || row_idx >= params.num_rows) {
    return;
  }
  const AttentionRowMeta rm = row_meta[row_idx];
  if (rm.valid_tokens == 0u) {
    return;
  }

  const ulong head_split_base =
      (ulong(row_idx) * ulong(kNumQHeads) + ulong(qh)) *
      ulong(params.num_splits);

  float m_max = -INFINITY;
  for (uint s = 0u; s < params.num_splits; ++s) {
    const float2 ms = partial_ms[head_split_base + ulong(s)];
    if (ms.y > 0.0f && isfinite(ms.x)) {
      m_max = max(m_max, ms.x);
    }
  }

  device bfloat* out_ptr = attn_out +
                           ulong(rm.token_offset) * ulong(params.out_stride) +
                           ulong(qh) * ulong(kHeadDim);
  if (!isfinite(m_max)) {
    for (uint d = tid; d < kHeadDim; d += kThreadsPerGroup) {
      out_ptr[d] = bfloat(0.0f);
    }
    return;
  }

  float s_tot = 0.0f;
  for (uint s = 0u; s < params.num_splits; ++s) {
    const float2 ms = partial_ms[head_split_base + ulong(s)];
    if (ms.y > 0.0f && isfinite(ms.x)) {
      s_tot = fma(exp(ms.x - m_max), ms.y, s_tot);
    }
  }
  const float inv_s = (s_tot > 0.0f) ? (1.0f / s_tot) : 0.0f;

  for (uint d = tid; d < kHeadDim; d += kThreadsPerGroup) {
    float v_tot = 0.0f;
    for (uint s = 0u; s < params.num_splits; ++s) {
      const float2 ms = partial_ms[head_split_base + ulong(s)];
      if (ms.y > 0.0f && isfinite(ms.x)) {
        const float w = exp(ms.x - m_max);
        const ulong v_idx =
            (head_split_base + ulong(s)) * ulong(kHeadDim) + ulong(d);
        v_tot = fma(w, partial_v[v_idx], v_tot);
      }
    }
    out_ptr[d] = bfloat(v_tot * inv_s);
  }
}
