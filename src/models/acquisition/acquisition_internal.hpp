#ifndef METALLM_SRC_MODELS_ACQUISITION_ACQUISITION_INTERNAL_HPP_
#define METALLM_SRC_MODELS_ACQUISITION_ACQUISITION_INTERNAL_HPP_

#include <memory>
#include <optional>
#include <string>
#include <string_view>

#include "metallm/models/acquisition.hpp"
#include "models/acquisition/http.hpp"

namespace metallm::models {

struct AcquisitionService::State {
  ModelStore store;
  std::shared_ptr<HttpTransport> transport;
  Credentials credentials;
  AcquisitionLimits limits;
};

namespace acquisition {

inline constexpr std::string_view kDefaultEndpoint = "https://huggingface.co";

// A Hugging Face source identity's locator is the repository ID for the
// default endpoint and "<endpoint origin>/<repository>" for any other, so the
// endpoint (and therefore the only host that may receive the token) is part
// of the pinned identity.
std::string hub_locator(const Url& endpoint, std::string_view repository);

struct HubLocation {
  Url endpoint;
  std::string repository;
};
Result<HubLocation> parse_hub_locator(std::string_view locator);

// An exchange that sends the token only to `token_origin`'s host.
inline Exchange make_exchange(HttpTransport& transport,
                              const Credentials& credentials,
                              const AcquisitionLimits& limits,
                              std::optional<Url> token_origin) {
  return Exchange(transport,
                  token_origin ? credentials.hugging_face_token : std::nullopt,
                  std::move(token_origin), limits.max_redirects);
}

}  // namespace acquisition
}  // namespace metallm::models

#endif  // METALLM_SRC_MODELS_ACQUISITION_ACQUISITION_INTERNAL_HPP_
