#ifndef METALLM_SRC_MODELS_ACQUISITION_HTTP_HPP_
#define METALLM_SRC_MODELS_ACQUISITION_HTTP_HPP_

#include <cstdint>
#include <optional>
#include <stop_token>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "metallm/core/error.hpp"
#include "metallm/models/acquisition.hpp"

// HTTP policy shared by every remote source. Acquisition, not the transport,
// follows redirects, so this layer decides where each hop may go and which
// headers it may carry.
//
// Policy:
//  - Every URL, including every redirect target, is https://. Plain http is
//    rejected for all hosts, loopback included.
//  - URLs never carry user info; credentials travel only in headers.
//  - The bearer token is attached per hop, and only when the hop's host
//    equals the configured Hugging Face endpoint host (exact, case-insensitive
//    host and port match). A redirect to a CDN never receives it.
namespace metallm::models::acquisition {

struct Url {
  std::string host;  // Lowercase.
  std::uint16_t port = 443;
  std::string path_and_query;  // Begins with '/'.

  std::string origin() const;  // "https://host[:port]"
  std::string text() const { return origin() + path_and_query; }
};

// Parses an absolute https URL. kInvalidArgument for other schemes, user
// info, fragments, control characters or a missing host.
Result<Url> parse_https_url(std::string_view text, Stage stage);

// Resolves a Location header value against the URL it was received from.
// Absolute URLs, scheme-relative ("//host/...") and absolute-path ("/...")
// references are accepted; the result must again be https.
Result<Url> resolve_location(const Url& base, std::string_view location,
                             Stage stage);

// Percent-encodes one path segment (RFC 3986 unreserved characters kept).
std::string encode_segment(std::string_view segment);
// Percent-encodes a '/'-separated path, keeping the separators.
std::string encode_path(std::string_view path);

const std::string* find_header(const std::vector<HttpHeader>& headers,
                               std::string_view name);

// The target URL of a Link header entry with rel="next", if any.
std::optional<std::string> next_link(std::string_view link_header);

// Maps a final (non-2xx, non-3xx) status to a typed error. Hugging Face's
// X-Error-Code / X-Error-Message headers refine the code when present.
Error status_error(const HttpResponseHead& head, Stage stage,
                   const std::string& what);

// Performs a request, following redirects as acquisition policy requires.
// `sink` sees only the final response: redirect responses (301, 302, 303,
// 307, 308 with a Location header) are consumed here. A 303 turns the request
// into GET; others keep method and headers. Returns the final response head;
// a non-2xx final status is returned as a head, not an error, so callers can
// interpret 206/416/304 themselves.
class Exchange {
 public:
  Exchange(HttpTransport& transport, std::optional<std::string> token,
           std::optional<Url> token_origin, std::uint32_t max_redirects)
      : transport_(transport),
        token_(std::move(token)),
        token_origin_(std::move(token_origin)),
        max_redirects_(max_redirects) {}

  Result<HttpResponseHead> fetch(HttpRequest::Method method, const Url& url,
                                 std::vector<HttpHeader> headers,
                                 HttpBodySink& sink, Stage stage,
                                 const std::stop_token& stop) const;

  // GETs a whole body of at most `max_bytes` into memory. Any final status
  // other than 200 is returned as the mapped status error.
  Result<std::string> fetch_text(
      const Url& url, std::uint64_t max_bytes, Stage stage,
      const std::stop_token& stop,
      std::vector<HttpHeader>* response_headers = nullptr) const;

 private:
  bool may_receive_token(const Url& url) const;

  HttpTransport& transport_;
  std::optional<std::string> token_;
  std::optional<Url> token_origin_;
  std::uint32_t max_redirects_;
};

// Parses "bytes first-last/total" (total may be "*").
struct ContentRange {
  std::uint64_t first;
  std::uint64_t last;
  std::optional<std::uint64_t> total;
};
std::optional<ContentRange> parse_content_range(std::string_view value);

}  // namespace metallm::models::acquisition

#endif  // METALLM_SRC_MODELS_ACQUISITION_HTTP_HPP_
