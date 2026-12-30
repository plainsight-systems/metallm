#include <metal_stdlib>

using namespace metal;

constant uint kCacheEncF16 = 1u;
constant uint kCacheEncBF16 = 2u;

struct CachePlaneGpuDesc {
  ulong base_offset_bytes;
  ulong page_or_slot_stride_bytes;
  ulong row_stride_bytes;
  ulong staging_offset_bytes;
  uint logical_page_tokens;
  uint token_to_row_divisor;
  uint rows_per_page;
  uint dst_encoding;
};

struct CacheTransferParams {
  uint plane_count;
  uint src_page_or_slot;
  uint dst_page_or_slot;
  uint valid_tokens;
  uint padded_tokens;
  uint src_encoding;
  uint chunks_per_plane;
  uint reserved;
  ulong start_token;
  ulong page_table_base_logical_page;
};

inline void copy_bytes_strided(device const uchar* src, device uchar* dst,
                               ulong total_bytes, uint lane, uint stride) {
  if (total_bytes == 0ul) {
    return;
  }
  const bool aligned16 = ((reinterpret_cast<ulong>(src) & 15ul) == 0ul) &&
                         ((reinterpret_cast<ulong>(dst) & 15ul) == 0ul);
  if (aligned16 && total_bytes >= 16ul) {
    const ulong vec_count = total_bytes >> 4;
    device const uint4* s4 = reinterpret_cast<device const uint4*>(src);
    device uint4* d4 = reinterpret_cast<device uint4*>(dst);
    for (ulong i = ulong(lane); i < vec_count; i += ulong(stride)) {
      d4[i] = s4[i];
    }
    const ulong tail_start = vec_count << 4;
    for (ulong i = tail_start + ulong(lane); i < total_bytes;
         i += ulong(stride)) {
      dst[i] = src[i];
    }
    return;
  }
  for (ulong i = ulong(lane); i < total_bytes; i += ulong(stride)) {
    dst[i] = src[i];
  }
}

inline void copy_or_convert_row(device const uchar* src, device uchar* dst,
                                ulong row_bytes, uint src_enc, uint dst_enc,
                                uint lane, uint stride) {
  if (src_enc == kCacheEncF16 && dst_enc == kCacheEncBF16) {
    const ulong elems = row_bytes >> 1;
    device const half* s16 = reinterpret_cast<device const half*>(src);
    device bfloat* d16 = reinterpret_cast<device bfloat*>(dst);
    for (ulong i = ulong(lane); i < elems; i += ulong(stride)) {
      d16[i] = bfloat(float(s16[i]));
    }
    return;
  }
  if (src_enc == kCacheEncBF16 && dst_enc == kCacheEncF16) {
    const ulong elems = row_bytes >> 1;
    device const bfloat* s16 = reinterpret_cast<device const bfloat*>(src);
    device half* d16 = reinterpret_cast<device half*>(dst);
    for (ulong i = ulong(lane); i < elems; i += ulong(stride)) {
      d16[i] = half(float(s16[i]));
    }
    return;
  }
  copy_bytes_strided(src, dst, row_bytes, lane, stride);
}

// Copies ONLY the valid prefix rows (`valid_tokens / token_to_row_divisor`) of
// a shared partial tail page from `src_page_or_slot` to `dst_page_or_slot`
// across every plane in the dispatch.
// Grid: (chunks_per_plane, plane_count, 1).
kernel void cache_copy_partial_page_rows(
    constant CacheTransferParams& params [[buffer(0)]],
    device const CachePlaneGpuDesc* planes [[buffer(1)]],
    device uchar* pool_bytes [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_size [[threads_per_threadgroup]]) {
  const uint plane_idx = tgid.y;
  if (plane_idx >= params.plane_count) {
    return;
  }
  const CachePlaneGpuDesc desc = planes[plane_idx];
  const uint div = max(desc.token_to_row_divisor, 1u);
  const uint rows = params.valid_tokens / div;
  if (rows == 0u) {
    return;
  }
  const ulong total_bytes = ulong(rows) * desc.row_stride_bytes;
  const ulong src_off =
      desc.base_offset_bytes +
      ulong(params.src_page_or_slot) * desc.page_or_slot_stride_bytes;
  const ulong dst_off =
      desc.base_offset_bytes +
      ulong(params.dst_page_or_slot) * desc.page_or_slot_stride_bytes;

  const uint linear_tid = tgid.x * tg_size.x + tid;
  const uint linear_stride = max(params.chunks_per_plane, 1u) * tg_size.x;
  copy_bytes_strided(pool_bytes + src_off, pool_bytes + dst_off, total_bytes,
                     linear_tid, linear_stride);
}

// Copies complete fixed-size state slots (recurrent matrix, conv window,
// indexer tail, n-gram state) from `src_page_or_slot` to `dst_page_or_slot`
// across all planes in the group.
// Grid: (chunks_per_plane, plane_count, 1).
kernel void cache_copy_fixed_checkpoint(
    constant CacheTransferParams& params [[buffer(0)]],
    device const CachePlaneGpuDesc* planes [[buffer(1)]],
    device uchar* pool_bytes [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_size [[threads_per_threadgroup]]) {
  const uint plane_idx = tgid.y;
  if (plane_idx >= params.plane_count) {
    return;
  }
  const CachePlaneGpuDesc desc = planes[plane_idx];
  const ulong total_bytes = desc.row_stride_bytes;
  const ulong src_off =
      desc.base_offset_bytes +
      ulong(params.src_page_or_slot) * desc.page_or_slot_stride_bytes;
  const ulong dst_off =
      desc.base_offset_bytes +
      ulong(params.dst_page_or_slot) * desc.page_or_slot_stride_bytes;

  const uint linear_tid = tgid.x * tg_size.x + tid;
  const uint linear_stride = max(params.chunks_per_plane, 1u) * tg_size.x;
  copy_bytes_strided(pool_bytes + src_off, pool_bytes + dst_off, total_bytes,
                     linear_tid, linear_stride);
}

// Appends `valid_tokens` starting at `start_token` from `staging_bytes` into
// paged planes via `page_table` (supporting `token_to_row_divisor` and optional
// FP16 <-> BF16 conversion). For fixed-slot groups (`logical_page_tokens ==
// 0`), writes `dst_page_or_slot` directly from staging. Grid: (max_rows_or_1,
// plane_count, 1).
kernel void cache_paged_append_rows(constant CacheTransferParams& params
                                    [[buffer(0)]],
                                    device const CachePlaneGpuDesc* planes
                                    [[buffer(1)]],
                                    device const uint* page_table [[buffer(2)]],
                                    device uchar* pool_bytes [[buffer(3)]],
                                    device const uchar* staging_bytes
                                    [[buffer(4)]],
                                    uint2 tgid [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]],
                                    uint2 tg_size [[threads_per_threadgroup]]) {
  const uint plane_idx = tgid.y;
  if (plane_idx >= params.plane_count) {
    return;
  }
  const CachePlaneGpuDesc desc = planes[plane_idx];
  if (desc.logical_page_tokens == 0u) {
    if (tgid.x != 0u) {
      return;
    }
    const ulong dst_off =
        desc.base_offset_bytes +
        ulong(params.dst_page_or_slot) * desc.page_or_slot_stride_bytes;
    copy_or_convert_row(staging_bytes + desc.staging_offset_bytes,
                        pool_bytes + dst_off, desc.row_stride_bytes,
                        params.src_encoding, desc.dst_encoding, tid, tg_size.x);
    return;
  }

  const uint div = max(desc.token_to_row_divisor, 1u);
  const ulong start_row = params.start_token / ulong(div);
  const ulong end_row =
      (params.start_token + ulong(params.valid_tokens)) / ulong(div);
  const ulong rel_row = ulong(tgid.x);
  if (start_row + rel_row >= end_row) {
    return;
  }
  const ulong abs_row = start_row + rel_row;
  const uint rows_per_page = max(desc.rows_per_page, 1u);
  const ulong logical_page = abs_row / ulong(rows_per_page);
  const ulong row_in_page = abs_row % ulong(rows_per_page);
  const uint phys_page =
      page_table[logical_page - params.page_table_base_logical_page];

  const ulong dst_off = desc.base_offset_bytes +
                        ulong(phys_page) * desc.page_or_slot_stride_bytes +
                        row_in_page * desc.row_stride_bytes;
  const ulong src_off =
      desc.staging_offset_bytes + rel_row * desc.row_stride_bytes;
  copy_or_convert_row(staging_bytes + src_off, pool_bytes + dst_off,
                      desc.row_stride_bytes, params.src_encoding,
                      desc.dst_encoding, tid, tg_size.x);
}

// Scatters `valid_tokens` out of a `padded_tokens`-strided staging buffer into
// paged planes via `page_table`, converting precision when destination planes
// use BF16, and leaving padding rows (`[valid_tokens, padded_tokens)`) unread
// and untouched.
// Grid: (valid_tokens, plane_count, 1).
kernel void cache_scatter_staged_handoff(
    constant CacheTransferParams& params [[buffer(0)]],
    device const CachePlaneGpuDesc* planes [[buffer(1)]],
    device const uint* page_table [[buffer(2)]],
    device uchar* pool_bytes [[buffer(3)]],
    device const uchar* staging_bytes [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_size [[threads_per_threadgroup]]) {
  const uint plane_idx = tgid.y;
  if (plane_idx >= params.plane_count) {
    return;
  }
  const CachePlaneGpuDesc desc = planes[plane_idx];
  const uint div = max(desc.token_to_row_divisor, 1u);
  const ulong start_row = params.start_token / ulong(div);
  const ulong end_row =
      (params.start_token + ulong(params.valid_tokens)) / ulong(div);
  const ulong rel_row = ulong(tgid.x);
  if (start_row + rel_row >= end_row) {
    return;
  }
  const ulong abs_row = start_row + rel_row;
  const uint rows_per_page = max(desc.rows_per_page, 1u);
  const ulong logical_page = abs_row / ulong(rows_per_page);
  const ulong row_in_page = abs_row % ulong(rows_per_page);
  const uint phys_page =
      page_table[logical_page - params.page_table_base_logical_page];

  const ulong dst_off = desc.base_offset_bytes +
                        ulong(phys_page) * desc.page_or_slot_stride_bytes +
                        row_in_page * desc.row_stride_bytes;
  const ulong src_off =
      desc.staging_offset_bytes + rel_row * desc.row_stride_bytes;
  copy_or_convert_row(staging_bytes + src_off, pool_bytes + dst_off,
                      desc.row_stride_bytes, params.src_encoding,
                      desc.dst_encoding, tid, tg_size.x);
}

// Gathers `valid_tokens` starting at `start_token` from paged planes via
// `page_table` (or one fixed slot when `logical_page_tokens == 0`) into
// `staging_bytes` for storage-fidelity verification and benchmarking.
// Grid: (max_rows_or_1, plane_count, 1).
kernel void cache_gather_paged_rows(constant CacheTransferParams& params
                                    [[buffer(0)]],
                                    device const CachePlaneGpuDesc* planes
                                    [[buffer(1)]],
                                    device const uint* page_table [[buffer(2)]],
                                    device const uchar* pool_bytes
                                    [[buffer(3)]],
                                    device uchar* staging_bytes [[buffer(4)]],
                                    uint2 tgid [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]],
                                    uint2 tg_size [[threads_per_threadgroup]]) {
  const uint plane_idx = tgid.y;
  if (plane_idx >= params.plane_count) {
    return;
  }
  const CachePlaneGpuDesc desc = planes[plane_idx];
  if (desc.logical_page_tokens == 0u) {
    if (tgid.x != 0u) {
      return;
    }
    const ulong src_off =
        desc.base_offset_bytes +
        ulong(params.src_page_or_slot) * desc.page_or_slot_stride_bytes;
    copy_bytes_strided(pool_bytes + src_off,
                       staging_bytes + desc.staging_offset_bytes,
                       desc.row_stride_bytes, tid, tg_size.x);
    return;
  }

  const uint div = max(desc.token_to_row_divisor, 1u);
  const ulong start_row = params.start_token / ulong(div);
  const ulong end_row =
      (params.start_token + ulong(params.valid_tokens)) / ulong(div);
  const ulong rel_row = ulong(tgid.x);
  if (start_row + rel_row >= end_row) {
    return;
  }
  const ulong abs_row = start_row + rel_row;
  const uint rows_per_page = max(desc.rows_per_page, 1u);
  const ulong logical_page = abs_row / ulong(rows_per_page);
  const ulong row_in_page = abs_row % ulong(rows_per_page);
  const uint phys_page =
      page_table[logical_page - params.page_table_base_logical_page];

  const ulong src_off = desc.base_offset_bytes +
                        ulong(phys_page) * desc.page_or_slot_stride_bytes +
                        row_in_page * desc.row_stride_bytes;
  const ulong dst_off =
      desc.staging_offset_bytes + rel_row * desc.row_stride_bytes;
  copy_bytes_strided(pool_bytes + src_off, staging_bytes + dst_off,
                     desc.row_stride_bytes, tid, tg_size.x);
}
