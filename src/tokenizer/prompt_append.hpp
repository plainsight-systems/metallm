#ifndef METALLM_SRC_TOKENIZER_PROMPT_APPEND_HPP_
#define METALLM_SRC_TOKENIZER_PROMPT_APPEND_HPP_

#include <mutex>
#include <vector>

#include "metallm/tokenizer/tokenizer.hpp"

namespace metallm::tokenizer::detail {

struct PromptCapacityBounds {
  std::size_t max_tokens = 0;
  std::size_t max_segments = 0;
};

// Preallocated session-owned backing for an encoded prompt and its segment
// boundaries. Reserved once when opening a Session; never grows in steady
// state.
struct PromptBuffer {
  std::vector<std::uint32_t> token_ids;
  std::vector<PromptSegment> segments;
  std::size_t reused_prefix_tokens = 0;
  bool reused_segments = false;

  void reserve(PromptCapacityBounds bounds) {
    token_ids.reserve(bounds.max_tokens);
    segments.reserve(bounds.max_segments);
  }

  EncodedPrompt view() const noexcept {
    return EncodedPrompt{.token_ids = token_ids,
                         .segments = segments,
                         .reused_prefix_tokens = reused_prefix_tokens,
                         .reused_segments = reused_segments};
  }
};

// Preallocated reusable rollback buffer for zero-allocation in-place session
// prompt tail exchange. Reserved once when opening a Session.
struct PromptUndoBuffer {
  std::size_t keep_tokens = 0;
  std::size_t keep_segments = 0;
  std::size_t prev_reused_prefix_tokens = 0;
  bool prev_reused_segments = false;
  std::vector<std::uint32_t> displaced_tokens;
  std::vector<PromptSegment> displaced_segments;

  void reserve(PromptCapacityBounds bounds) {
    displaced_tokens.reserve(bounds.max_tokens);
    displaced_segments.reserve(bounds.max_segments);
  }

  void restore(PromptBuffer& target) {
    target.token_ids.resize(keep_tokens);
    target.token_ids.insert(target.token_ids.end(), displaced_tokens.begin(),
                            displaced_tokens.end());
    target.segments.resize(keep_segments);
    target.segments.insert(target.segments.end(), displaced_segments.begin(),
                           displaced_segments.end());
    target.reused_prefix_tokens = prev_reused_prefix_tokens;
    target.reused_segments = prev_reused_segments;
    displaced_tokens.clear();
    displaced_segments.clear();
  }
};

struct PromptAppend {
  // Allocation-free in-place append on a pre-reserved `target` prompt using
  // non-owning messages and a pre-reserved `undo` buffer. Validates `bounds`
  // before mutating `target`. When `exchange_mutex` is non-null, acquires it
  // solely around the in-memory `undo`/`target` swap and sets
  // `*has_active_undo_out = true` under the same lock so concurrent readers
  // observe a consistent committed token view.
  static Result<void> prepare_and_exchange_in_place(
      const PreparedTokenizer& tokenizer, PromptBuffer& target,
      std::span<const PromptMessage> committed,
      std::span<const PromptMessage> appended, const PromptOptions& options,
      EncodingScratch& scratch, PromptCapacityBounds bounds,
      PromptUndoBuffer& undo, std::mutex* exchange_mutex = nullptr,
      bool* has_active_undo_out = nullptr);
};

}  // namespace metallm::tokenizer::detail

#endif  // METALLM_SRC_TOKENIZER_PROMPT_APPEND_HPP_
