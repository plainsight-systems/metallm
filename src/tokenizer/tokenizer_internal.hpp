#ifndef METALLM_SRC_TOKENIZER_TOKENIZER_INTERNAL_HPP_
#define METALLM_SRC_TOKENIZER_TOKENIZER_INTERNAL_HPP_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <memory_resource>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "core/files.hpp"
#include "metallm/tokenizer/tokenizer.hpp"
#include "tokenizer/binary_format.hpp"
#include "tokenizer/unicode_regex.hpp"

namespace metallm::tokenizer {

// Contiguous bounded scratch arena backing all per-encode and prompt-formatting
// transient containers. Allocates a single buffer once at construction; never
// falls back to general-purpose heap allocation in steady state (MEM.1, MEM.9).
// Enforces `used() <= limit` strictly and immediately coalesces freed blocks.
class ScratchBudget final : public std::pmr::memory_resource {
 public:
  struct Exhausted {};

  static constexpr std::size_t backing_bytes_for(std::size_t limit) noexcept {
    if (limit == 0) {
      return 0;
    }
    const std::size_t aligned_limit = align_up(limit, kAlign);
    // Modest bounded headroom for 16-byte block headers so small explicit
    // limits (e.g. 256B in unit tests) are governed by requested payload bytes
    // rather than failing prematurely on allocator metadata.
    const std::size_t headroom =
        std::min<std::size_t>(aligned_limit, 64U << 10U) + 1024U;
    return align_up(aligned_limit + headroom, kAlign);
  }

  explicit ScratchBudget(std::size_t limit) : limit_(limit) {
    if (limit_ == 0) {
      return;
    }
    backing_bytes_ = backing_bytes_for(limit_);
    storage_ = std::make_unique<AlignedUnit[]>(backing_bytes_ / kAlign);
    arena_begin_ = reinterpret_cast<std::byte*>(storage_.get());
    arena_end_ = arena_begin_ + backing_bytes_;
    auto* initial = reinterpret_cast<BlockHeader*>(arena_begin_);
    initial->size_and_flags = backing_bytes_ | kFreeFlag;
    initial->prev_size = 0;
    link_free(initial);
  }

  std::size_t used() const noexcept { return used_; }
  std::size_t peak_used() const noexcept {
#ifdef METALLM_DIAGNOSTICS
    return peak_used_;
#else
    return 0;
#endif
  }
  std::size_t limit() const noexcept { return limit_; }
  std::size_t backing_bytes() const noexcept { return backing_bytes_; }

 private:
  static constexpr std::size_t kAlign = 16;
  static constexpr std::size_t kFreeFlag = 1;

  struct alignas(kAlign) AlignedUnit {
    std::byte raw[kAlign];
  };
  struct alignas(kAlign) BlockHeader {
    std::size_t size_and_flags = 0;
    std::size_t prev_size = 0;
  };
  struct FreeLinks {
    BlockHeader* prev_free = nullptr;
    BlockHeader* next_free = nullptr;
  };
  static_assert(sizeof(BlockHeader) == kAlign);
  static_assert(sizeof(FreeLinks) <= kAlign);
  static constexpr std::size_t kMinBlockSize = sizeof(BlockHeader) + kAlign;

  static constexpr std::size_t align_up(std::size_t n,
                                        std::size_t align) noexcept {
    return (n + align - 1) & ~(align - 1);
  }

  static FreeLinks* links_of(BlockHeader* blk) noexcept {
    return reinterpret_cast<FreeLinks*>(reinterpret_cast<std::byte*>(blk) +
                                        sizeof(BlockHeader));
  }

  void link_free(BlockHeader* blk) noexcept {
    auto* l = links_of(blk);
    l->prev_free = nullptr;
    l->next_free = free_head_;
    if (free_head_ != nullptr) {
      links_of(free_head_)->prev_free = blk;
    }
    free_head_ = blk;
  }

  void unlink_free(BlockHeader* blk) noexcept {
    auto* l = links_of(blk);
    if (l->prev_free != nullptr) {
      links_of(l->prev_free)->next_free = l->next_free;
    } else {
      free_head_ = l->next_free;
    }
    if (l->next_free != nullptr) {
      links_of(l->next_free)->prev_free = l->prev_free;
    }
    l->prev_free = nullptr;
    l->next_free = nullptr;
  }

  // NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
  void* do_allocate(std::size_t bytes, std::size_t alignment) override {
    if (bytes > limit_ - used_ || arena_begin_ == nullptr) {
      throw Exhausted{};
    }
    const std::size_t eff_align = std::max<std::size_t>(alignment, kAlign);
    const std::size_t req_size = std::max<std::size_t>(
        kMinBlockSize, align_up(sizeof(BlockHeader) + bytes, kAlign));

    for (BlockHeader* blk = free_head_; blk != nullptr;
         blk = links_of(blk)->next_free) {
      std::size_t blk_size = blk->size_and_flags & ~kFreeFlag;
      std::size_t prefix_size = 0;
      if (eff_align > kAlign) {
        const auto base_addr = reinterpret_cast<std::uintptr_t>(blk);
        const std::uintptr_t payload_addr = base_addr + sizeof(BlockHeader);
        if ((payload_addr & (eff_align - 1)) != 0) {
          const std::uintptr_t aligned_payload =
              align_up(payload_addr + kMinBlockSize, eff_align);
          prefix_size =
              static_cast<std::size_t>(aligned_payload - payload_addr);
        }
      }
      if (prefix_size + req_size > blk_size) {
        continue;
      }

      unlink_free(blk);
      if (prefix_size > 0) {
        auto* aligned_blk = reinterpret_cast<BlockHeader*>(
            reinterpret_cast<std::byte*>(blk) + prefix_size);
        blk->size_and_flags = prefix_size | kFreeFlag;
        aligned_blk->prev_size = prefix_size;
        blk_size -= prefix_size;
        link_free(blk);
        blk = aligned_blk;
      }

      if (blk_size - req_size >= kMinBlockSize) {
        const std::size_t rem_size = blk_size - req_size;
        auto* rem_blk = reinterpret_cast<BlockHeader*>(
            reinterpret_cast<std::byte*>(blk) + req_size);
        rem_blk->size_and_flags = rem_size | kFreeFlag;
        rem_blk->prev_size = req_size;
        std::byte* after_rem = reinterpret_cast<std::byte*>(rem_blk) + rem_size;
        if (after_rem < arena_end_) {
          reinterpret_cast<BlockHeader*>(after_rem)->prev_size = rem_size;
        }
        link_free(rem_blk);
        blk_size = req_size;
      } else {
        std::byte* after_blk = reinterpret_cast<std::byte*>(blk) + blk_size;
        if (after_blk < arena_end_) {
          reinterpret_cast<BlockHeader*>(after_blk)->prev_size = blk_size;
        }
      }

      blk->size_and_flags = blk_size;
      used_ += bytes;
#ifdef METALLM_DIAGNOSTICS
      peak_used_ = std::max(peak_used_, used_);
#endif
      return reinterpret_cast<std::byte*>(blk) + sizeof(BlockHeader);
    }
    throw Exhausted{};
  }

  void do_deallocate(void* ptr, std::size_t bytes,
                     std::size_t /*alignment*/) override {
    if (ptr == nullptr) {
      return;
    }
    used_ -= bytes;
    auto* blk = reinterpret_cast<BlockHeader*>(static_cast<std::byte*>(ptr) -
                                               sizeof(BlockHeader));
    std::size_t size = blk->size_and_flags & ~kFreeFlag;

    std::byte* next_addr = reinterpret_cast<std::byte*>(blk) + size;
    if (next_addr < arena_end_) {
      auto* next_blk = reinterpret_cast<BlockHeader*>(next_addr);
      if ((next_blk->size_and_flags & kFreeFlag) != 0) {
        unlink_free(next_blk);
        size += (next_blk->size_and_flags & ~kFreeFlag);
      }
    }

    if (blk->prev_size > 0) {
      auto* prev_blk = reinterpret_cast<BlockHeader*>(
          reinterpret_cast<std::byte*>(blk) - blk->prev_size);
      if ((prev_blk->size_and_flags & kFreeFlag) != 0) {
        unlink_free(prev_blk);
        size += (prev_blk->size_and_flags & ~kFreeFlag);
        blk = prev_blk;
      }
    }

    blk->size_and_flags = size | kFreeFlag;
    std::byte* after_addr = reinterpret_cast<std::byte*>(blk) + size;
    if (after_addr < arena_end_) {
      reinterpret_cast<BlockHeader*>(after_addr)->prev_size = size;
    }
    link_free(blk);
  }

  bool do_is_equal(
      const std::pmr::memory_resource& other) const noexcept override {
    return this == &other;
  }

  std::size_t limit_ = 0;
  std::size_t used_ = 0;
#ifdef METALLM_DIAGNOSTICS
  std::size_t peak_used_ = 0;
#endif
  std::size_t backing_bytes_ = 0;
  std::unique_ptr<AlignedUnit[]> storage_;
  std::byte* arena_begin_ = nullptr;
  std::byte* arena_end_ = nullptr;
  BlockHeader* free_head_ = nullptr;
};

// Mutable per-encode scratch owned exclusively by one caller.
struct EncodingScratch::State {
  explicit State(EncodingScratch::Config cfg)
      : max_input_bytes(cfg.max_input_bytes),
        max_scratch_bytes(cfg.max_scratch_bytes) {}

  std::size_t max_input_bytes = EncodingScratch::kDefaultMaxInputBytes;
  std::size_t max_scratch_bytes = EncodingScratch::kDefaultMaxScratchBytes;
  ScratchBudget budget{max_scratch_bytes};
  std::pmr::string norm_buf{&budget};
  std::pmr::string piece_buf{&budget};
  // Linked-list BPE symbol scratch.
  struct BpeNode {
    std::uint32_t token_id = 0;
    std::uint32_t byte_start = 0;
    std::uint32_t byte_len = 0;
    std::int32_t prev = -1;
    std::int32_t next = -1;
    std::uint32_t version = 0;
    bool alive = false;
  };
  struct MergeCandidate {
    std::uint32_t rank = 0;
    std::int32_t left_idx = 0;
    std::uint32_t left_ver = 0;
    std::uint32_t right_ver = 0;
    std::uint32_t merged_id = 0;
  };
  std::pmr::vector<BpeNode> bpe_nodes{&budget};
  std::pmr::vector<MergeCandidate> merge_heap{&budget};
  // Unigram Viterbi DP scratch.
  std::pmr::vector<double> dp_score{&budget};
  std::pmr::vector<std::int32_t> dp_prev{&budget};
  std::pmr::vector<std::uint32_t> dp_token{&budget};

  std::uint64_t allocated_bytes() const noexcept { return budget.used(); }
  std::uint64_t peak_allocated_bytes() const noexcept {
    return budget.peak_used();
  }
};

struct CompiledChatMLMeta {
  std::string prefix;
  std::string role_prefix = "<|im_start|>";
  std::string mid = "\n";
  std::string suffix = "<|im_end|>\n";
  std::string gen_prompt = "<|im_start|>assistant\n";
};

// Immutable shared runtime state of a mapped tokenizer.bin.
struct PreparedTokenizer::State {
  std::shared_ptr<const internal::MappedFile> mapping;
  detail::BinaryHeader header{};
  std::string derived_id;
  TokenizerResourceRequirements resources{};

  // Validated read-only views directly into `mapping->bytes()`.
  std::span<const detail::TokenEntry> tokens;
  std::string_view string_pool;
  std::span<const detail::VocabHashSlot> vocab_table;
  std::span<const detail::MergeHashSlot> merge_table;
  std::span<const detail::AddedTokenEntry> added_tokens;
  std::span<const std::uint32_t> byte_tokens;  // 256 entries.
  std::span<const std::uint32_t> eos_tokens;
  std::string_view regex_pattern;
  std::string_view prompt_meta;

  // Process-local compiled regex initialized once on load.
  std::shared_ptr<const detail::CompiledRegex> regex;
  // Pre-parsed GenericChatML metadata (avoids per-turn JSON parse).
  CompiledChatMLMeta chatml_meta;

  // Added-token acceleration sorted by descending length for longest-match.
  struct SpecialMatcherEntry {
    std::string_view text;
    std::uint32_t token_id = 0;
    std::uint32_t flags = 0;
  };
  std::vector<SpecialMatcherEntry> all_added_sorted;
  std::array<bool, 256> added_first_byte{};
  std::size_t max_added_len = 0;
  std::size_t max_decoded_bytes_skip_special = 1;
  std::size_t max_decoded_bytes_with_special = 1;

  // Fast O(1) lookup helpers over mapped read-only tables.
  std::string_view token_string(std::uint32_t id) const noexcept {
    const auto& entry = tokens[id];
    return {string_pool.data() + entry.str_offset, entry.str_length};
  }

  std::optional<std::uint32_t> lookup_vocab(
      std::string_view text) const noexcept {
    if (vocab_table.empty()) {
      return std::nullopt;
    }
    const std::uint64_t h = detail::hash_bytes(text);
    const std::size_t mask = vocab_table.size() - 1;
    std::size_t idx = static_cast<std::size_t>(h) & mask;
    for (std::size_t probe = 0; probe < vocab_table.size(); ++probe) {
      const auto& slot = vocab_table[idx];
      if (slot.token_id == detail::kNoToken) {
        return std::nullopt;
      }
      if (slot.hash == h && token_string(slot.token_id) == text) {
        return slot.token_id;
      }
      idx = (idx + 1) & mask;
    }
    return std::nullopt;
  }

  std::optional<std::pair<std::uint32_t, std::uint32_t>> lookup_merge(
      std::uint32_t left, std::uint32_t right) const noexcept {
    if (merge_table.empty()) {
      return std::nullopt;
    }
    const std::uint64_t key = detail::make_merge_key(left, right);
    const std::uint64_t h = detail::mix64(key);
    const std::size_t mask = merge_table.size() - 1;
    std::size_t idx = static_cast<std::size_t>(h) & mask;
    for (std::size_t probe = 0; probe < merge_table.size(); ++probe) {
      const auto& slot = merge_table[idx];
      if (slot.pair_key == detail::kEmptyMergeKey) {
        return std::nullopt;
      }
      if (slot.pair_key == key) {
        return std::pair{slot.rank, slot.merged_id};
      }
      idx = (idx + 1) & mask;
    }
    return std::nullopt;
  }
};

namespace detail {

// Validates a mapped tokenizer binary and constructs a PreparedTokenizer::State
// without copying vocab or merge tables.
Result<std::unique_ptr<PreparedTokenizer::State>> bind_mapped_tokenizer(
    std::shared_ptr<const internal::MappedFile> mapping,
    const std::string& file_label,
    std::optional<std::string_view> expected_derived_id = std::nullopt);

// Token output sink supporting fixed caller-supplied spans (zero heap
// allocation, bounded capacity) and scratch-backed pmr vectors.
struct TokenSink {
  std::uint32_t* fixed_data = nullptr;
  std::size_t fixed_cap = 0;
  std::size_t count = 0;
  std::pmr::vector<std::uint32_t>* pmr_vec = nullptr;

  static TokenSink from_span(std::span<std::uint32_t> out) noexcept {
    return TokenSink{.fixed_data = out.data(), .fixed_cap = out.size()};
  }
  static TokenSink from_pmr_vector(
      std::pmr::vector<std::uint32_t>& out) noexcept {
    return TokenSink{.pmr_vec = &out};
  }

  bool push(std::uint32_t id) {
    if (pmr_vec != nullptr) {
      pmr_vec->push_back(id);
      ++count;
      return true;
    }
    if (count >= fixed_cap) {
      return false;
    }
    fixed_data[count++] = id;
    return true;
  }
};

// Encodes one segment (ordinary or with special/added tokens) into `sink`.
Result<void> encode_segment_into(const PreparedTokenizer::State& state,
                                 std::string_view text, bool allow_special,
                                 EncodingScratch::State& scratch,
                                 TokenSink& sink);

}  // namespace detail
}  // namespace metallm::tokenizer

#endif  // METALLM_SRC_TOKENIZER_TOKENIZER_INTERNAL_HPP_
