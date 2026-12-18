#ifndef METALLM_SRC_CORE_ERRORS_HPP_
#define METALLM_SRC_CORE_ERRORS_HPP_

#include <cstddef>
#include <string>
#include <utility>

#include "metallm/core/error.hpp"

namespace metallm::internal {

inline std::unexpected<Error> fail(
    Stage stage, ErrorCode code, ErrorDetail detail, std::string file = {},
    Retryability retry = Retryability::kPermanent) {
  return std::unexpected(Error{.stage = stage,
                               .code = code,
                               .retryability = retry,
                               .artifact = {},
                               .file = std::move(file),
                               .detail = std::move(detail)});
}

// Allocation-free error helper for steady-state bounded-resource refusals.
// `detail` must be a static string literal.
template <std::size_t N>
inline std::unexpected<Error> fail_static(
    Stage stage, ErrorCode code, const char (&detail)[N],
    Retryability retry = Retryability::kPermanent) noexcept {
  return std::unexpected(
      Error{.stage = stage,
            .code = code,
            .retryability = retry,
            .artifact = {},
            .file = {},
            .detail = ErrorDetail::from_static_literal(detail)});
}

// Returns `error` with a different stage, keeping everything else. Used where
// a shared helper reports on behalf of a specific pipeline stage.
inline Error restage(Error error, Stage stage) {
  error.stage = stage;
  return error;
}

}  // namespace metallm::internal

#endif  // METALLM_SRC_CORE_ERRORS_HPP_
