#ifndef METALLM_TESTS_SUPPORT_SCRIPTED_TRANSPORT_HPP_
#define METALLM_TESTS_SUPPORT_SCRIPTED_TRANSPORT_HPP_

// TEST-ONLY HttpTransport. Serves scripted, byte-exact responses from memory
// and records every request it receives. It implements the HttpTransport
// contract (no redirect following, sequential sink calls, kCancelled on stop,
// kNetwork when a scripted connection drops) so acquisition logic is
// exercised against real protocol behaviour without a network. Never linked
// into the library.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <map>
#include <mutex>
#include <optional>
#include <span>
#include <stop_token>
#include <string>
#include <utility>
#include <vector>

#include "metallm/models/acquisition.hpp"

namespace metallm::testing {

struct ScriptedResponse {
  int status = 200;
  std::vector<models::HttpHeader> headers;
  std::string body;
  // Deliver at most this many body bytes, then fail with kNetwork as if the
  // connection dropped.
  std::optional<std::size_t> drop_after;
  std::size_t chunk_bytes = 7;  // Small chunks exercise buffering.
};

inline ScriptedResponse reply(int status,
                              std::vector<models::HttpHeader> headers = {},
                              std::string body = {}) {
  ScriptedResponse response;
  response.status = status;
  response.headers = std::move(headers);
  response.body = std::move(body);
  return response;
}

inline ScriptedResponse redirect(int status, std::string location) {
  return reply(status, {{"Location", std::move(location)}});
}

// A file served with HTTP range support: GET honours "Range: bytes=N-" and
// "bytes=N-M" with 206 and Content-Range, and If-Range against `etag`.
struct ScriptedResource {
  std::string body;
  std::string etag;  // Empty: no ETag header.
  bool ranges = true;
  std::vector<models::HttpHeader> extra_headers;
};

class ScriptedTransport final : public models::HttpTransport {
 public:
  // One-shot responses are served first, in order, for their URL.
  void enqueue(const std::string& url, ScriptedResponse response) {
    const std::lock_guard guard(mutex_);
    queued_[url].push_back(std::move(response));
  }
  void serve(const std::string& url, ScriptedResource resource) {
    const std::lock_guard guard(mutex_);
    resources_[url] = std::move(resource);
  }
  // Calls `stop_source.request_stop()` after this many body bytes of `url`.
  void stop_after(const std::string& url, std::size_t bytes,
                  std::stop_source stop) {
    const std::lock_guard guard(mutex_);
    stops_[url] = {bytes, std::move(stop)};
  }

  std::vector<models::HttpRequest> requests() const {
    const std::lock_guard guard(mutex_);
    return requests_;
  }
  std::vector<models::HttpRequest> requests_for(const std::string& url) const {
    const std::lock_guard guard(mutex_);
    std::vector<models::HttpRequest> result;
    for (const auto& request : requests_) {
      if (request.url == url) {
        result.push_back(request);
      }
    }
    return result;
  }

  static const std::string* header(const models::HttpRequest& request,
                                   const std::string& name) {
    for (const auto& h : request.headers) {
      if (lower(h.name) == lower(name)) {
        return &h.value;
      }
    }
    return nullptr;
  }

  Result<models::HttpResponseHead> fetch(const models::HttpRequest& request,
                                         models::HttpBodySink& sink,
                                         const std::stop_token& stop) override {
    ScriptedResponse response;
    std::optional<std::pair<std::size_t, std::stop_source>> stop_hook;
    {
      const std::lock_guard guard(mutex_);
      requests_.push_back(request);
      if (stop.stop_requested()) {
        return cancelled();
      }
      auto queued = queued_.find(request.url);
      if (queued != queued_.end() && !queued->second.empty()) {
        response = std::move(queued->second.front());
        queued->second.pop_front();
      } else if (auto resource = resources_.find(request.url);
                 resource != resources_.end()) {
        response = respond(request, resource->second);
      } else {
        response.status = 404;
        response.body = "not scripted";
      }
      if (auto hook = stops_.find(request.url); hook != stops_.end()) {
        stop_hook = hook->second;
      }
    }
    models::HttpResponseHead head{.status = response.status,
                                  .headers = response.headers};
    if (auto ok = sink.on_head(head); !ok) {
      return std::unexpected(ok.error());
    }
    if (request.method == models::HttpRequest::Method::kHead) {
      return head;
    }
    const std::string& body = response.body;
    std::size_t sent = 0;
    const std::size_t limit =
        std::min(body.size(), response.drop_after.value_or(body.size()));
    while (sent < limit) {
      if (stop.stop_requested()) {
        return cancelled();
      }
      const std::size_t n = std::min(response.chunk_bytes, limit - sent);
      if (auto ok = sink.on_data(
              {reinterpret_cast<const std::byte*>(body.data() + sent), n});
          !ok) {
        return std::unexpected(ok.error());
      }
      sent += n;
      if (stop_hook && sent >= stop_hook->first) {
        stop_hook->second.request_stop();
      }
    }
    if (stop.stop_requested() && sent < body.size()) {
      return cancelled();
    }
    if (response.drop_after && *response.drop_after < body.size()) {
      return std::unexpected(Error{.stage = Stage::kTransfer,
                                   .code = ErrorCode::kNetwork,
                                   .retryability = Retryability::kTransient,
                                   .artifact = {},
                                   .file = {},
                                   .detail = "scripted connection drop"});
    }
    return head;
  }

 private:
  static std::string lower(std::string text) {
    for (char& c : text) {
      if (c >= 'A' && c <= 'Z') {
        c = static_cast<char>(c - 'A' + 'a');
      }
    }
    return text;
  }

  static Result<models::HttpResponseHead> cancelled() {
    return std::unexpected(Error{.stage = Stage::kTransfer,
                                 .code = ErrorCode::kCancelled,
                                 .retryability = Retryability::kTransient,
                                 .artifact = {},
                                 .file = {},
                                 .detail = "scripted cancellation"});
  }

  static ScriptedResponse respond(const models::HttpRequest& request,
                                  const ScriptedResource& resource) {
    ScriptedResponse response;
    response.headers = resource.extra_headers;
    if (!resource.etag.empty()) {
      response.headers.push_back({"ETag", resource.etag});
    }
    const std::string* range = header(request, "range");
    const std::string* if_range = header(request, "if-range");
    const bool range_allowed =
        resource.ranges && range != nullptr &&
        (if_range == nullptr || *if_range == resource.etag);
    const std::size_t size = resource.body.size();
    if (range_allowed && range->starts_with("bytes=")) {
      const std::string spec = range->substr(6);
      const std::size_t dash = spec.find('-');
      const std::size_t first = std::stoull(spec.substr(0, dash));
      std::size_t last = size == 0 ? 0 : size - 1;
      if (dash + 1 < spec.size()) {
        last = std::min<std::size_t>(std::stoull(spec.substr(dash + 1)), last);
      }
      if (first >= size) {
        response.status = 416;
        response.headers.push_back(
            {"Content-Range", "bytes */" + std::to_string(size)});
        return response;
      }
      response.status = 206;
      response.body = resource.body.substr(first, last - first + 1);
      response.headers.push_back(
          {"Content-Range", "bytes " + std::to_string(first) + "-" +
                                std::to_string(last) + "/" +
                                std::to_string(size)});
      response.headers.push_back(
          {"Content-Length", std::to_string(response.body.size())});
      return response;
    }
    response.status = 200;
    response.body = resource.body;
    response.headers.push_back({"Content-Length", std::to_string(size)});
    return response;
  }

  mutable std::mutex mutex_;
  std::map<std::string, std::deque<ScriptedResponse>> queued_;
  std::map<std::string, ScriptedResource> resources_;
  std::map<std::string, std::pair<std::size_t, std::stop_source>> stops_;
  std::vector<models::HttpRequest> requests_;
};

}  // namespace metallm::testing

#endif  // METALLM_TESTS_SUPPORT_SCRIPTED_TRANSPORT_HPP_
