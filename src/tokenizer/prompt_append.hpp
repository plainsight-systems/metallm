#ifndef METALLM_SRC_TOKENIZER_PROMPT_APPEND_HPP_
#define METALLM_SRC_TOKENIZER_PROMPT_APPEND_HPP_

#include "metallm/tokenizer/tokenizer.hpp"

namespace metallm::tokenizer::detail {

// A replacement tail. Segment offsets refer to the complete prompt.
// Prepare reads immutable history. Applying the tail leaves the stable
// prefix in place and returns the displaced tail for rollback.
struct PromptAppend {
  std::size_t keep_tokens = 0;
  std::size_t keep_segments = 0;
  EncodedPrompt tail;

  static Result<PromptAppend> prepare(const PreparedTokenizer& tokenizer,
                                      const EncodedPrompt& previous,
                                      std::span<const PromptMessage> committed,
                                      std::span<const PromptMessage> appended,
                                      const PromptOptions& options,
                                      EncodingScratch& scratch);

  PromptAppend exchange(EncodedPrompt& target) &&;
  void apply(EncodedPrompt& target) &&;
};

}  // namespace metallm::tokenizer::detail

#endif  // METALLM_SRC_TOKENIZER_PROMPT_APPEND_HPP_
