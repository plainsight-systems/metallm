#ifndef METALLM_TESTS_SUPPORT_METAL_CACHE_TEST_PRODUCER_HPP_
#define METALLM_TESTS_SUPPORT_METAL_CACHE_TEST_PRODUCER_HPP_

// TEST-ONLY controlled `metal::CacheRowProducer` for Metal 4 GPU integration
// tests and `alloc_diag` steady-state verification.
//
// Populates deterministic, token-keyed byte patterns into caller-leased
// staging slices or direct shared FP16 views and supplies controlled sampled
// tokens without performing any steady-state heap allocations. Production code
// never links or depends on this header.

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <span>
#include <vector>

#include "metallm/core/error.hpp"
#include "metallm/metal/runtime.hpp"
#include "metallm/runtime/preparation.hpp"

namespace metallm::testing {

// Deterministic 16-bit word keyed by (tag, plane_index, row, word_index).
inline std::uint16_t cache_test_pattern_word(std::uint32_t tag,
                                             std::uint32_t plane_index,
                                             std::uint64_t row,
                                             std::uint32_t word_idx) noexcept {
  const std::uint64_t mix =
      (static_cast<std::uint64_t>(tag) * 0x9E3779B97F4A7C15ULL) ^
      (static_cast<std::uint64_t>(plane_index + 1U) * 0xBF58476D1CE4E5B9ULL) ^
      ((row + 1ULL) * 0x94D049BB133111EBULL) ^
      (static_cast<std::uint64_t>(word_idx) * 0x517CC1B727220A95ULL);
  return static_cast<std::uint16_t>((mix >> 17U) ^ (mix & 0xFFFFU));
}

inline void fill_cache_test_row_bytes(std::span<std::byte> dst,
                                      std::uint32_t tag,
                                      std::uint32_t plane_index,
                                      std::uint64_t row) noexcept {
  const std::size_t words = dst.size() / 2U;
  for (std::size_t w = 0; w < words; ++w) {
    const std::uint16_t v = cache_test_pattern_word(
        tag, plane_index, row, static_cast<std::uint32_t>(w));
    std::memcpy(dst.data() + w * 2U, &v, 2U);
  }
  if ((dst.size() & 1U) != 0U) {
    dst.back() = static_cast<std::byte>((tag ^ plane_index ^ row) & 0xFFU);
  }
}

class ControlledCacheRowProducer final : public metal::CacheRowProducer {
 public:
  struct Config {
    std::shared_ptr<const runtime::PreparedModel> prepared_model;
    std::vector<std::uint32_t> scripted_tokens = {65U, 66U, 258U};
    Encoding staged_encoding = Encoding::kF16;
    bool produce_state = true;
    bool reject_direct_backing = false;
  };

  explicit ControlledCacheRowProducer(Config cfg)
      : prepared_model_(std::move(cfg.prepared_model)),
        scripted_tokens_(cfg.scripted_tokens.empty()
                             ? std::vector<std::uint32_t>{65U, 66U, 258U}
                             : std::move(cfg.scripted_tokens)),
        staged_encoding_(cfg.staged_encoding),
        produce_state_(cfg.produce_state),
        reject_direct_backing_(cfg.reject_direct_backing) {
    if (prepared_model_) {
      planes_.assign(prepared_model_->cache_planes().begin(),
                     prepared_model_->cache_planes().end());
      groups_.assign(
          prepared_model_->plan().cache_geometry().physical_groups.begin(),
          prepared_model_->plan().cache_geometry().physical_groups.end());
    }
  }

  void set_produce_state(bool v) noexcept {
    produce_state_.store(v, std::memory_order_release);
  }

  void set_reject_direct_backing(bool v) noexcept {
    reject_direct_backing_.store(v, std::memory_order_release);
  }

  void set_omit_staged_at_start_position(
      std::optional<std::uint64_t> pos) noexcept {
    omit_staged_at_start_position_.store(pos.value_or(UINT64_MAX),
                                         std::memory_order_release);
  }

  void set_short_write_at_start_position(
      std::optional<std::uint64_t> pos) noexcept {
    short_write_at_start_position_.store(pos.value_or(UINT64_MAX),
                                         std::memory_order_release);
  }

  std::uint64_t direct_calls() const noexcept {
    return direct_calls_.load(std::memory_order_relaxed);
  }
  std::uint64_t staged_calls() const noexcept {
    return staged_calls_.load(std::memory_order_relaxed);
  }
  std::uint64_t sample_calls() const noexcept {
    return sample_calls_.load(std::memory_order_relaxed);
  }

  Result<metal::CacheProducedRow> produce_direct_ane_row(
      const inference::BatchRow& row, std::uint32_t /*physical_group_id*/,
      std::span<const metal::DirectAnePlaneView> views,
      std::span<const void*> out_returned_ptrs) const override {
    direct_calls_.fetch_add(1U, std::memory_order_relaxed);
    const bool ok_state = produce_state_.load(std::memory_order_acquire);
    const bool reject = reject_direct_backing_.load(std::memory_order_acquire);
    for (std::size_t i = 0; i < views.size(); ++i) {
      const metal::DirectAnePlaneView& v = views[i];
      if (reject) {
        out_returned_ptrs[i] = &dummy_mismatch_backing_;
        continue;
      }
      out_returned_ptrs[i] = v.data;
      if (!ok_state || v.data == nullptr) {
        continue;
      }
      auto* base = static_cast<std::byte*>(v.data);
      const std::uint32_t valid = std::min(row.valid_tokens, v.padded_tokens);
      for (std::uint32_t r = 0; r < valid; ++r) {
        const std::uint32_t tok =
            r < row.input_tokens.size() ? row.input_tokens[r] : 0U;
        const std::uint64_t abs_row = row.start_position + r;
        fill_cache_test_row_bytes(
            std::span(base + static_cast<std::size_t>(r) * v.row_stride_bytes,
                      static_cast<std::size_t>(v.row_stride_bytes)),
            token_tag(tok), v.plane_index, abs_row);
      }
    }
    return metal::CacheProducedRow{.produced_state = ok_state && !reject,
                                   .source_encoding = Encoding::kF16};
  }

  Result<metal::CacheProducedRow> produce_staged_group_row(
      const inference::BatchRow& row, std::uint32_t physical_group_id,
      std::span<std::byte> dst_staging,
      std::uint64_t& out_bytes_written) const override {
    staged_calls_.fetch_add(1U, std::memory_order_relaxed);
    out_bytes_written = 0;
    const bool ok_state = produce_state_.load(std::memory_order_acquire);
    if (!ok_state) {
      return metal::CacheProducedRow{.produced_state = false,
                                     .source_encoding = staged_encoding_};
    }
    const bool group_matches = !failure_group_id_.has_value() ||
                               *failure_group_id_ == physical_group_id;
    const std::uint64_t omit_pos =
        omit_staged_at_start_position_.load(std::memory_order_acquire);
    if (group_matches && omit_pos != UINT64_MAX &&
        row.start_position == omit_pos) {
      return metal::CacheProducedRow{.produced_state = false,
                                     .source_encoding = staged_encoding_};
    }

    bool is_fixed = false;
    for (const auto& g : groups_) {
      if (g.group_id == physical_group_id) {
        is_fixed =
            (g.kind == runtime::CachePhysicalGroupKind::kFixedCheckpointSlots);
        break;
      }
    }

    const bool is_staged =
        (row.phase == inference::BatchRowPhase::kPrefillChunk &&
         (row.prefill_route == inference::PrefillHandoffRoute::kAneStaged ||
          row.prefill_route == inference::PrefillHandoffRoute::kAneDirect));
    const std::uint32_t stride_tokens =
        (is_staged && row.padded_tokens > row.valid_tokens) ? row.padded_tokens
                                                            : row.valid_tokens;
    const std::uint32_t end_tok =
        !row.input_tokens.empty() ? row.input_tokens.back() : 0U;

    std::uint64_t off = 0;
    for (std::uint32_t pi = 0; pi < planes_.size(); ++pi) {
      const auto& p = planes_[pi];
      if (p.physical_group_id != physical_group_id) {
        continue;
      }
      if (is_fixed) {
        if (off + p.row_stride_bytes > dst_staging.size()) {
          return metal::CacheProducedRow{.produced_state = false,
                                         .source_encoding = staged_encoding_};
        }
        fill_cache_test_row_bytes(
            dst_staging.subspan(static_cast<std::size_t>(off),
                                static_cast<std::size_t>(p.row_stride_bytes)),
            token_tag(end_tok), pi, row.start_position + row.valid_tokens);
        off += p.row_stride_bytes;
        continue;
      }

      const std::uint32_t div =
          std::max<std::uint32_t>(1U, p.token_to_row_divisor);
      const std::uint64_t r0 = row.start_position / div;
      const std::uint64_t r1 = (row.start_position + row.valid_tokens) / div;
      const std::uint64_t r_cnt = r1 > r0 ? (r1 - r0) : 0ULL;
      const std::uint64_t stg_rows =
          is_staged ? ((stride_tokens + div - 1U) / div) : r_cnt;
      const std::uint64_t plane_bytes = stg_rows * p.row_stride_bytes;
      if (off + plane_bytes > dst_staging.size()) {
        return metal::CacheProducedRow{.produced_state = false,
                                       .source_encoding = staged_encoding_};
      }
      for (std::uint64_t lr = 0; lr < r_cnt; ++lr) {
        const std::uint64_t abs_r = r0 + lr;
        const std::uint64_t rep_tok_pos = abs_r * div + (div - 1U);
        const std::size_t local_idx =
            rep_tok_pos >= row.start_position
                ? static_cast<std::size_t>(rep_tok_pos - row.start_position)
                : 0U;
        const std::uint32_t tok = local_idx < row.input_tokens.size()
                                      ? row.input_tokens[local_idx]
                                      : end_tok;
        fill_cache_test_row_bytes(
            dst_staging.subspan(
                static_cast<std::size_t>(off + lr * p.row_stride_bytes),
                static_cast<std::size_t>(p.row_stride_bytes)),
            token_tag(tok), pi, abs_r);
      }
      off += plane_bytes;
    }

    const std::uint64_t short_pos =
        short_write_at_start_position_.load(std::memory_order_acquire);
    if (group_matches && short_pos != UINT64_MAX &&
        row.start_position == short_pos && off > 0) {
      out_bytes_written = off - 1ULL;
      return metal::CacheProducedRow{.produced_state = true,
                                     .source_encoding = staged_encoding_};
    }
    out_bytes_written = off;
    return metal::CacheProducedRow{.produced_state = true,
                                   .source_encoding = staged_encoding_};
  }

  Result<metal::CacheProducedRow> sample_row(
      const inference::BatchRow& row) const override {
    sample_calls_.fetch_add(1U, std::memory_order_relaxed);
    const std::size_t bucket =
        static_cast<std::size_t>(row.turn_id % kTurnBuckets);
    std::uint64_t prev_turn =
        cursor_turn_[bucket].load(std::memory_order_relaxed);
    std::size_t step = 0;
    if (prev_turn != row.turn_id) {
      cursor_turn_[bucket].store(row.turn_id, std::memory_order_relaxed);
      cursor_step_[bucket].store(1U, std::memory_order_relaxed);
      step = 0;
    } else {
      step = cursor_step_[bucket].fetch_add(1U, std::memory_order_relaxed);
    }
    const std::uint32_t tok = scripted_tokens_[step % scripted_tokens_.size()];
    return metal::CacheProducedRow{
        .produced_state = produce_state_.load(std::memory_order_acquire),
        .source_encoding = staged_encoding_,
        .produced_token = true,
        .sampled_token_id = tok,
        .sampled_token_processed = false};
  }

  static std::uint32_t token_tag(std::uint32_t token_id) noexcept {
    return 1000U + token_id;
  }

 private:
  static constexpr std::size_t kTurnBuckets = 64;
  std::shared_ptr<const runtime::PreparedModel> prepared_model_;
  std::vector<runtime::PreparedCachePlane> planes_;
  std::vector<runtime::PhysicalStateGroup> groups_;
  std::vector<std::uint32_t> scripted_tokens_;
  Encoding staged_encoding_ = Encoding::kF16;
  std::atomic<bool> produce_state_{true};
  std::atomic<bool> reject_direct_backing_{false};
  std::atomic<std::uint64_t> omit_staged_at_start_position_{UINT64_MAX};
  std::atomic<std::uint64_t> short_write_at_start_position_{UINT64_MAX};
  std::optional<std::uint32_t> failure_group_id_;
  mutable std::atomic<std::uint64_t> direct_calls_{0};
  mutable std::atomic<std::uint64_t> staged_calls_{0};
  mutable std::atomic<std::uint64_t> sample_calls_{0};
  mutable std::array<std::atomic<std::uint64_t>, kTurnBuckets> cursor_turn_{};
  mutable std::array<std::atomic<std::size_t>, kTurnBuckets> cursor_step_{};
  int dummy_mismatch_backing_ = 0;
};

}  // namespace metallm::testing

#endif  // METALLM_TESTS_SUPPORT_METAL_CACHE_TEST_PRODUCER_HPP_
