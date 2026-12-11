#include "models/acquisition/http.hpp"

#include <charconv>
#include <string>
#include <utility>

#include "core/errors.hpp"

namespace metallm::models::acquisition {

using internal::fail;

namespace {

char ascii_lower(char c) {
  return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
}

bool iequals(std::string_view a, std::string_view b) {
  if (a.size() != b.size()) {
    return false;
  }
  for (std::size_t i = 0; i < a.size(); ++i) {
    if (ascii_lower(a[i]) != ascii_lower(b[i])) {
      return false;
    }
  }
  return true;
}

bool starts_with_ci(std::string_view text, std::string_view prefix) {
  return text.size() >= prefix.size() &&
         iequals(text.substr(0, prefix.size()), prefix);
}

std::optional<std::uint64_t> parse_decimal(std::string_view text) {
  if (text.empty()) {
    return std::nullopt;
  }
  std::uint64_t value = 0;
  const auto [ptr, ec] =
      std::from_chars(text.data(), text.data() + text.size(), value);
  if (ec != std::errc() || ptr != text.data() + text.size()) {
    return std::nullopt;
  }
  return value;
}

std::string_view trim(std::string_view text) {
  while (!text.empty() && (text.front() == ' ' || text.front() == '\t')) {
    text.remove_prefix(1);
  }
  while (!text.empty() && (text.back() == ' ' || text.back() == '\t')) {
    text.remove_suffix(1);
  }
  return text;
}

bool is_redirect(int status) {
  return status == 301 || status == 302 || status == 303 || status == 307 ||
         status == 308;
}

// Discards a redirect body and records the head; forwards the final response.
class RedirectFilter final : public HttpBodySink {
 public:
  explicit RedirectFilter(HttpBodySink& sink) : sink_(sink) {}

  Result<void> on_head(const HttpResponseHead& head) override {
    redirect_ = is_redirect(head.status) &&
                find_header(head.headers, "location") != nullptr;
    return redirect_ ? Result<void>{} : sink_.on_head(head);
  }
  Result<void> on_data(std::span<const std::byte> chunk) override {
    return redirect_ ? Result<void>{} : sink_.on_data(chunk);
  }

 private:
  HttpBodySink& sink_;
  bool redirect_ = false;
};

class TextSink final : public HttpBodySink {
 public:
  TextSink(std::uint64_t max_bytes, Stage stage)
      : max_bytes_(max_bytes), stage_(stage) {}

  Result<void> on_head(const HttpResponseHead& head) override {
    status_ = head.status;
    text_.clear();
    return {};
  }
  Result<void> on_data(std::span<const std::byte> chunk) override {
    if (status_ != 200) {
      return {};  // Error bodies are not needed.
    }
    if (chunk.size() > max_bytes_ - text_.size()) {
      return fail(stage_, ErrorCode::kLimitExceeded,
                  "response exceeds " + std::to_string(max_bytes_) + " bytes");
    }
    text_.append(reinterpret_cast<const char*>(chunk.data()), chunk.size());
    return {};
  }
  std::string take() { return std::move(text_); }

 private:
  std::uint64_t max_bytes_;
  Stage stage_;
  int status_ = 0;
  std::string text_;
};

}  // namespace

std::string Url::origin() const {
  std::string text = "https://" + host;
  if (port != 443) {
    text += ":" + std::to_string(port);
  }
  return text;
}

Result<Url> parse_https_url(std::string_view text, Stage stage) {
  const auto invalid = [&](const char* why) {
    return fail(stage, ErrorCode::kInvalidArgument,
                std::string("invalid URL: ") + why);
  };
  for (const char c : text) {
    if (static_cast<unsigned char>(c) <= 0x20 || c == 0x7F) {
      return invalid("contains whitespace or control characters");
    }
  }
  if (!starts_with_ci(text, "https://")) {
    return invalid("only https:// URLs are accepted");
  }
  if (text.find('#') != std::string_view::npos) {
    return invalid("fragments are not accepted");
  }
  std::string_view rest = text.substr(8);
  const std::size_t authority_end = rest.find_first_of("/?");
  const std::string_view authority = rest.substr(0, authority_end);
  if (authority.find('@') != std::string_view::npos) {
    return invalid("user information is not accepted");
  }
  Url url;
  std::string_view host = authority;
  if (!authority.empty() && authority.front() == '[') {
    const std::size_t close = authority.find(']');
    if (close == std::string_view::npos) {
      return invalid("unterminated IPv6 literal");
    }
    host = authority.substr(0, close + 1);
    const std::string_view after = authority.substr(close + 1);
    if (!after.empty()) {
      if (after.front() != ':') {
        return invalid("malformed authority");
      }
      host = authority.substr(0, close + 1);
      const auto port = parse_decimal(after.substr(1));
      if (!port || *port == 0 || *port > 65535) {
        return invalid("invalid port");
      }
      url.port = static_cast<std::uint16_t>(*port);
    }
  } else if (const std::size_t colon = authority.rfind(':');
             colon != std::string_view::npos) {
    host = authority.substr(0, colon);
    const auto port = parse_decimal(authority.substr(colon + 1));
    if (!port || *port == 0 || *port > 65535) {
      return invalid("invalid port");
    }
    url.port = static_cast<std::uint16_t>(*port);
  }
  if (host.empty()) {
    return invalid("missing host");
  }
  url.host.reserve(host.size());
  for (const char c : host) {
    url.host.push_back(ascii_lower(c));
  }
  url.path_and_query = authority_end == std::string_view::npos
                           ? std::string("/")
                           : std::string(rest.substr(authority_end));
  if (url.path_and_query.front() == '?') {
    url.path_and_query.insert(0, "/");
  }
  return url;
}

Result<Url> resolve_location(const Url& base, std::string_view location,
                             Stage stage) {
  location = trim(location);
  if (location.starts_with("//")) {
    return parse_https_url("https:" + std::string(location), stage);
  }
  if (location.starts_with("/")) {
    return parse_https_url(base.origin() + std::string(location), stage);
  }
  return parse_https_url(location, stage);
}

std::string encode_segment(std::string_view segment) {
  static constexpr char kHex[] = "0123456789ABCDEF";
  std::string out;
  out.reserve(segment.size());
  for (const char c : segment) {
    const auto u = static_cast<unsigned char>(c);
    const bool unreserved = (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
                            (c >= '0' && c <= '9') || c == '-' || c == '.' ||
                            c == '_' || c == '~';
    if (unreserved) {
      out.push_back(c);
    } else {
      out.push_back('%');
      out.push_back(kHex[u >> 4U]);
      out.push_back(kHex[u & 0xFU]);
    }
  }
  return out;
}

std::string encode_path(std::string_view path) {
  std::string out;
  std::size_t start = 0;
  while (true) {
    const std::size_t slash = path.find('/', start);
    out += encode_segment(path.substr(start, slash - start));
    if (slash == std::string_view::npos) {
      break;
    }
    out.push_back('/');
    start = slash + 1;
  }
  return out;
}

const std::string* find_header(const std::vector<HttpHeader>& headers,
                               std::string_view name) {
  for (const auto& header : headers) {
    if (iequals(header.name, name)) {
      return &header.value;
    }
  }
  return nullptr;
}

std::optional<std::string> next_link(std::string_view link_header) {
  // Entries: <url>; param; param, <url>; ...
  std::size_t position = 0;
  while (position < link_header.size()) {
    const std::size_t open = link_header.find('<', position);
    if (open == std::string_view::npos) {
      break;
    }
    const std::size_t close = link_header.find('>', open);
    if (close == std::string_view::npos) {
      break;
    }
    const std::string_view target =
        link_header.substr(open + 1, close - open - 1);
    std::size_t end = link_header.find('<', close);
    const std::string_view params = link_header.substr(
        close + 1,
        (end == std::string_view::npos ? link_header.size() : end) - close - 1);
    std::size_t p = 0;
    while (p < params.size()) {
      const std::size_t semi = params.find(';', p);
      std::string_view param = trim(params.substr(
          p, (semi == std::string_view::npos ? params.size() : semi) - p));
      while (!param.empty() && param.back() == ',') {
        param.remove_suffix(1);
      }
      param = trim(param);
      if (iequals(param, "rel=\"next\"") || iequals(param, "rel=next")) {
        return std::string(target);
      }
      if (semi == std::string_view::npos) {
        break;
      }
      p = semi + 1;
    }
    position = close + 1;
  }
  return std::nullopt;
}

Error status_error(const HttpResponseHead& head, Stage stage,
                   const std::string& what) {
  const std::string* hf_code = find_header(head.headers, "x-error-code");
  const std::string* hf_message = find_header(head.headers, "x-error-message");
  std::string detail = what + ": HTTP " + std::to_string(head.status);
  if (hf_code != nullptr) {
    detail += " " + *hf_code;
  }
  if (hf_message != nullptr) {
    detail += " (" + *hf_message + ")";
  }
  ErrorCode code = ErrorCode::kProtocol;
  Retryability retry = Retryability::kPermanent;
  const auto hf_is = [&](std::string_view value) {
    return hf_code != nullptr && *hf_code == value;
  };
  const bool not_found =
      hf_is("RepoNotFound") || hf_is("RevisionNotFound") ||
      hf_is("EntryNotFound") ||
      (!hf_is("GatedRepo") && (head.status == 404 || head.status == 410));
  if (not_found) {
    // The Hub answers 401 for repositories that are missing or invisible to
    // the caller; it cannot be distinguished without credentials.
    code = ErrorCode::kNotFound;
  } else if (hf_is("GatedRepo") || head.status == 401 || head.status == 403) {
    code = ErrorCode::kPermissionDenied;
  } else if (head.status == 408 || head.status == 429 || head.status >= 500) {
    code = ErrorCode::kNetwork;
    retry = Retryability::kTransient;
  }
  return Error{.stage = stage,
               .code = code,
               .retryability = retry,
               .artifact = {},
               .file = {},
               .detail = std::move(detail)};
}

bool Exchange::may_receive_token(const Url& url) const {
  return token_ && token_origin_ && url.host == token_origin_->host &&
         url.port == token_origin_->port;
}

Result<HttpResponseHead> Exchange::fetch(HttpRequest::Method method,
                                         const Url& url,
                                         std::vector<HttpHeader> headers,
                                         HttpBodySink& sink, Stage stage,
                                         const std::stop_token& stop) const {
  // Callers never pass credentials directly; this layer owns them.
  std::erase_if(headers, [](const HttpHeader& header) {
    return iequals(header.name, "authorization");
  });
  Url current = url;
  for (std::uint32_t hop = 0;; ++hop) {
    HttpRequest request{
        .method = method, .url = current.text(), .headers = headers};
    if (token_ && may_receive_token(current)) {
      request.headers.push_back(
          HttpHeader{.name = "Authorization", .value = "Bearer " + *token_});
    }
    RedirectFilter filter(sink);
    auto head = transport_.fetch(request, filter, stop);
    if (!head) {
      return std::unexpected(internal::restage(head.error(), stage));
    }
    const std::string* location = find_header(head->headers, "location");
    if (!is_redirect(head->status) || location == nullptr) {
      return head;
    }
    if (hop >= max_redirects_) {
      return fail(stage, ErrorCode::kProtocol,
                  "more than " + std::to_string(max_redirects_) + " redirects");
    }
    auto next = resolve_location(current, *location, stage);
    if (!next) {
      Error error = next.error();
      error.code = ErrorCode::kProtocol;
      error.detail = "redirect rejected: " + error.detail;
      return std::unexpected(std::move(error));
    }
    if (head->status == 303) {
      method = HttpRequest::Method::kGet;
    }
    current = std::move(*next);
  }
}

Result<std::string> Exchange::fetch_text(
    const Url& url, std::uint64_t max_bytes, Stage stage,
    const std::stop_token& stop,
    std::vector<HttpHeader>* response_headers) const {
  TextSink sink(max_bytes, stage);
  auto head = fetch(HttpRequest::Method::kGet, url,
                    {HttpHeader{.name = "Accept", .value = "application/json"}},
                    sink, stage, stop);
  if (!head) {
    return std::unexpected(head.error());
  }
  if (head->status != 200) {
    return std::unexpected(status_error(*head, stage, "GET " + url.text()));
  }
  if (response_headers != nullptr) {
    *response_headers = head->headers;
  }
  return sink.take();
}

std::optional<ContentRange> parse_content_range(std::string_view value) {
  value = trim(value);
  if (!starts_with_ci(value, "bytes ")) {
    return std::nullopt;
  }
  value.remove_prefix(6);
  const std::size_t dash = value.find('-');
  const std::size_t slash = value.find('/');
  if (dash == std::string_view::npos || slash == std::string_view::npos ||
      dash > slash) {
    return std::nullopt;
  }
  const auto first = parse_decimal(value.substr(0, dash));
  const auto last = parse_decimal(value.substr(dash + 1, slash - dash - 1));
  const std::string_view total_text = value.substr(slash + 1);
  if (!first || !last || *last < *first) {
    return std::nullopt;
  }
  ContentRange range{.first = *first, .last = *last, .total = std::nullopt};
  if (total_text != "*") {
    const auto total = parse_decimal(total_text);
    if (!total || *total <= *last) {
      return std::nullopt;
    }
    range.total = total;
  }
  return range;
}

}  // namespace metallm::models::acquisition
