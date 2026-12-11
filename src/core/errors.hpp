#ifndef METALLM_SRC_CORE_ERRORS_HPP_
#define METALLM_SRC_CORE_ERRORS_HPP_

#include <string>
#include <utility>

#include "metallm/core/error.hpp"

namespace metallm::internal {

inline std::unexpected<Error> fail(
    Stage stage, ErrorCode code, std::string detail, std::string file = {},
    Retryability retry = Retryability::kPermanent) {
  return std::unexpected(Error{.stage = stage,
                               .code = code,
                               .retryability = retry,
                               .artifact = {},
                               .file = std::move(file),
                               .detail = std::move(detail)});
}

// Returns `error` with a different stage, keeping everything else. Used where
// a shared helper reports on behalf of a specific pipeline stage.
inline Error restage(Error error, Stage stage) {
  error.stage = stage;
  return error;
}

}  // namespace metallm::internal

#endif  // METALLM_SRC_CORE_ERRORS_HPP_
