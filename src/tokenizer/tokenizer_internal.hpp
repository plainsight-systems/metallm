#ifndef METALLM_SRC_TOKENIZER_TOKENIZER_INTERNAL_HPP_
#define METALLM_SRC_TOKENIZER_TOKENIZER_INTERNAL_HPP_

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

// Account for every live scratch allocation, including overlapping old and
// new storage during container growth. Output IDs belong to the caller.
class ScratchBudget final : public std::pmr::memory_resource {
 public:
  struct Exhausted {};
  explicit ScratchBudget(std::size_t limit) : limit_(limit) {}
  std::size_t used() const noexcept { return used_; }

 private:
  void* do_allocate(std::size_t bytes, std::size_t alignment) override {
    if (bytes > limit_ - used_) throw Exhausted{};
    void* ptr = std::pmr::new_delete_resource()->allocate(bytes, alignment);
    used_ += bytes;
    return ptr;
  }
  void do_deallocate(void* ptr, std::size_t bytes,
                     std::size_t alignment) override {
    std::pmr::new_delete_resource()->deallocate(ptr, bytes, alignment);
    used_ -= bytes;
  }
  bool do_is_equal(
      const std::pmr::memory_resource& other) const noexcept override {
    return this == &other;
  }
  std::size_t limit_;
  std::size_t used_ = 0;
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

  // Added-token acceleration sorted by descending length for longest-match.
  struct SpecialMatcherEntry {
    std::string_view text;
    std::uint32_t token_id = 0;
    std::uint32_t flags = 0;
  };
  std::vector<SpecialMatcherEntry> all_added_sorted;
  std::array<bool, 256> added_first_byte{};
  std::size_t max_added_len = 0;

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

// Encodes one segment (ordinary or with special/added tokens) appending into
// `out_ids`.
Result<void> encode_segment_into(const PreparedTokenizer::State& state,
                                 std::string_view text, bool allow_special,
                                 EncodingScratch::State& scratch,
                                 std::vector<std::uint32_t>& out_ids);

}  // namespace detail
}  // namespace metallm::tokenizer

#endif  // METALLM_SRC_TOKENIZER_TOKENIZER_INTERNAL_HPP_
