#ifndef METALLM_SRC_TOKENIZER_UNICODE_REGEX_HPP_
#define METALLM_SRC_TOKENIZER_UNICODE_REGEX_HPP_

#include <cstddef>
#include <functional>
#include <memory>
#include <memory_resource>
#include <string>
#include <string_view>

#include "metallm/core/error.hpp"

namespace metallm::tokenizer::detail {

// Applies Unicode Normalization Form C (NFC) using Apple CoreFoundation.
// Fast-paths pure ASCII inputs. Rejects invalid UTF-8 with kMalformed.
Result<void> normalize_nfc(std::string_view input, std::pmr::string& output);

// Immutable, thread-safe compiled ICU regular expression (Foundation
// NSRegularExpression) initialized once per loaded tokenizer.
class CompiledRegex {
 public:
  static Result<std::shared_ptr<const CompiledRegex>> compile(
      std::string_view pattern);

  ~CompiledRegex();
  CompiledRegex(const CompiledRegex&) = delete;
  CompiledRegex& operator=(const CompiledRegex&) = delete;

  // Non-allocating visitor callback across the Objective-C++ boundary.
  using PieceFn = Result<void> (*)(void* ctx, std::string_view piece);

  // Visit each match and intervening gap in input order without buffering
  // an offset map or match list, and without std::function heap allocation.
  Result<void> for_each_piece(std::string_view text, PieceFn fn,
                              void* ctx) const;

  template <typename Fn>
  Result<void> for_each_piece(std::string_view text, Fn&& visit) const {
    auto thunk = [](void* raw, std::string_view piece) -> Result<void> {
      return (*static_cast<std::remove_reference_t<Fn>*>(raw))(piece);
    };
    return for_each_piece(text, thunk, std::addressof(visit));
  }

  std::uint64_t approx_bytes() const;

  struct Impl;
  explicit CompiledRegex(std::unique_ptr<Impl> impl);

 private:
  std::unique_ptr<Impl> impl_;
};

}  // namespace metallm::tokenizer::detail

#endif  // METALLM_SRC_TOKENIZER_UNICODE_REGEX_HPP_
