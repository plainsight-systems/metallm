// NSURLSession implementation of HttpTransport.
//
// Each fetch runs one data task in its own session with a private serial
// delegate queue, so concurrent fetches stream in parallel and calls into a
// sink are sequential. Redirects are refused (the 3xx response is delivered),
// responses are never cached, and no cookie or credential storage exists.

#import <Foundation/Foundation.h>

#include <condition_variable>
#include <mutex>
#include <optional>
#include <span>
#include <stop_token>
#include <string>
#include <utility>

#include "core/errors.hpp"
#include "metallm/models/acquisition.hpp"

namespace metallm::models {
namespace {

// UTF-8 copy of a possibly nil string.
std::string utf8(NSString* text) {
  const char* bytes = text != nil ? text.UTF8String : nullptr;
  return bytes != nullptr ? std::string(bytes) : std::string();
}

using internal::fail;

struct FetchContext {
  explicit FetchContext(HttpBodySink& s) : sink(s) {}

  HttpBodySink& sink;
  std::mutex mutex;
  std::condition_variable finished;
  bool done = false;
  std::optional<HttpResponseHead> head;
  std::optional<Error> sink_error;
  NSError* __strong network_error = nil;
};

}  // namespace
}  // namespace metallm::models

@interface MetallmTaskDelegate : NSObject <NSURLSessionDataDelegate>
- (instancetype)initWithContext:(metallm::models::FetchContext*)context;
@end

@implementation MetallmTaskDelegate {
  metallm::models::FetchContext* _context;
}

- (instancetype)initWithContext:(metallm::models::FetchContext*)context {
  self = [super init];
  if (self != nil) {
    _context = context;
  }
  return self;
}

- (void)URLSession:(NSURLSession*)session
                          task:(NSURLSessionTask*)task
    willPerformHTTPRedirection:(NSHTTPURLResponse*)response
                    newRequest:(NSURLRequest*)request
             completionHandler:(void (^)(NSURLRequest*))completionHandler {
  completionHandler(nil);  // Acquisition follows redirects itself.
}

- (void)URLSession:(NSURLSession*)session
                   task:(NSURLSessionTask*)task
    didReceiveChallenge:(NSURLAuthenticationChallenge*)challenge
      completionHandler:
          (void (^)(NSURLSessionAuthChallengeDisposition, NSURLCredential*))completionHandler {
  // Server trust uses the system evaluation; nothing supplies credentials.
  completionHandler(NSURLSessionAuthChallengePerformDefaultHandling, nil);
}

- (void)URLSession:(NSURLSession*)session
              dataTask:(NSURLSessionDataTask*)dataTask
    didReceiveResponse:(NSURLResponse*)response
     completionHandler:(void (^)(NSURLSessionResponseDisposition))completionHandler {
  __block metallm::models::HttpResponseHead head;
  if ([response isKindOfClass:[NSHTTPURLResponse class]]) {
    auto* http = static_cast<NSHTTPURLResponse*>(response);
    head.status = static_cast<int>(http.statusCode);
    [http.allHeaderFields enumerateKeysAndObjectsUsingBlock:^(id key, id value, BOOL* stop) {
      (void)stop;
      if ([key isKindOfClass:[NSString class]] && [value isKindOfClass:[NSString class]]) {
        head.headers.push_back(metallm::models::HttpHeader{
            .name = metallm::models::utf8(static_cast<NSString*>(key)),
            .value = metallm::models::utf8(static_cast<NSString*>(value))});
      }
    }];
  }
  _context->head = head;
  auto accepted = _context->sink.on_head(head);
  if (!accepted) {
    _context->sink_error = accepted.error();
    completionHandler(NSURLSessionResponseCancel);
    return;
  }
  completionHandler(NSURLSessionResponseAllow);
}

- (void)URLSession:(NSURLSession*)session
          dataTask:(NSURLSessionDataTask*)dataTask
    didReceiveData:(NSData*)data {
  if (_context->sink_error) {
    return;
  }
  [data enumerateByteRangesUsingBlock:^(const void* bytes, NSRange range, BOOL* stop) {
    auto accepted = _context->sink.on_data(
        std::span<const std::byte>(static_cast<const std::byte*>(bytes), range.length));
    if (!accepted) {
      _context->sink_error = accepted.error();
      *stop = YES;
    }
  }];
  if (_context->sink_error) {
    [dataTask cancel];
  }
}

- (void)URLSession:(NSURLSession*)session
             dataTask:(NSURLSessionDataTask*)dataTask
    willCacheResponse:(NSCachedURLResponse*)proposedResponse
    completionHandler:(void (^)(NSCachedURLResponse*))completionHandler {
  completionHandler(nil);
}

- (void)URLSession:(NSURLSession*)session
                    task:(NSURLSessionTask*)task
    didCompleteWithError:(NSError*)error {
  const std::lock_guard guard(_context->mutex);
  _context->network_error = error;
  _context->done = true;
  _context->finished.notify_all();
}

@end

namespace metallm::models {
namespace {

constexpr Stage kStage = Stage::kTransfer;

bool is_https(const std::string& url) {
  if (url.size() < 8) {
    return false;
  }
  std::string scheme = url.substr(0, 8);
  for (char& c : scheme) {
    if (c >= 'A' && c <= 'Z') {
      c = static_cast<char>(c - 'A' + 'a');
    }
  }
  return scheme == "https://";
}

NSString* to_ns(const std::string& text) {
  return [[NSString alloc] initWithBytes:text.data()
                                  length:text.size()
                                encoding:NSUTF8StringEncoding];
}

class SystemTransport final : public HttpTransport {
 public:
  SystemTransport() {
    NSURLSessionConfiguration* configuration =
        [NSURLSessionConfiguration ephemeralSessionConfiguration];
    configuration.HTTPCookieStorage = nil;
    configuration.HTTPCookieAcceptPolicy = NSHTTPCookieAcceptPolicyNever;
    configuration.HTTPShouldSetCookies = NO;
    configuration.URLCredentialStorage = nil;
    configuration.URLCache = nil;
    configuration.requestCachePolicy = NSURLRequestReloadIgnoringLocalAndRemoteCacheData;
    configuration.timeoutIntervalForRequest = 60;
    configuration.waitsForConnectivity = NO;
    configuration_ = configuration;
  }

  Result<HttpResponseHead> fetch(const HttpRequest& request, HttpBodySink& sink,
                                 const std::stop_token& stop) override {
    if (!is_https(request.url)) {
      return fail(kStage, ErrorCode::kInvalidArgument, "the transport accepts only https URLs");
    }
    if (stop.stop_requested()) {
      return fail(kStage, ErrorCode::kCancelled, "request cancelled", {}, Retryability::kTransient);
    }
    FetchContext context(sink);
    NSURLSessionDataTask* task = nil;
    NSURLSession* session = nil;
    @autoreleasepool {
      NSURL* url = [NSURL URLWithString:to_ns(request.url)];
      if (url == nil) {
        return fail(kStage, ErrorCode::kInvalidArgument, "URL is not well formed");
      }
      NSMutableURLRequest* ns_request = [NSMutableURLRequest requestWithURL:url];
      ns_request.HTTPMethod = request.method == HttpRequest::Method::kHead ? @"HEAD" : @"GET";
      ns_request.HTTPShouldHandleCookies = NO;
      ns_request.cachePolicy = NSURLRequestReloadIgnoringLocalAndRemoteCacheData;
      for (const auto& header : request.headers) {
        [ns_request addValue:to_ns(header.value) forHTTPHeaderField:to_ns(header.name)];
      }
      NSOperationQueue* queue = [[NSOperationQueue alloc] init];
      queue.maxConcurrentOperationCount = 1;
      MetallmTaskDelegate* delegate = [[MetallmTaskDelegate alloc] initWithContext:&context];
      session = [NSURLSession sessionWithConfiguration:configuration_
                                              delegate:delegate
                                         delegateQueue:queue];
      task = [session dataTaskWithRequest:ns_request];
    }
    {
      const std::stop_callback cancel(stop, [task] { [task cancel]; });
      [task resume];
      std::unique_lock lock(context.mutex);
      context.finished.wait(lock, [&] { return context.done; });
    }
    // Releases the session's strong reference to its delegate.
    [session finishTasksAndInvalidate];

    if (context.sink_error) {
      return std::unexpected(*context.sink_error);
    }
    if (context.network_error != nil) {
      if (stop.stop_requested()) {
        return fail(kStage, ErrorCode::kCancelled, "request cancelled", {},
                    Retryability::kTransient);
      }
      const NSInteger code = context.network_error.code;
      const bool tls = [context.network_error.domain isEqualToString:NSURLErrorDomain] &&
                       (code == NSURLErrorServerCertificateUntrusted ||
                        code == NSURLErrorServerCertificateHasBadDate ||
                        code == NSURLErrorServerCertificateHasUnknownRoot ||
                        code == NSURLErrorServerCertificateNotYetValid ||
                        code == NSURLErrorSecureConnectionFailed);
      return fail(kStage, ErrorCode::kNetwork,
                  std::string("network error ") + std::to_string(code) + ": " +
                      utf8(context.network_error.localizedDescription),
                  {}, tls ? Retryability::kPermanent : Retryability::kTransient);
    }
    if (!context.head) {
      return fail(kStage, ErrorCode::kNetwork, "no response received", {},
                  Retryability::kTransient);
    }
    return *context.head;
  }

 private:
  NSURLSessionConfiguration* __strong configuration_;
};

}  // namespace

Result<std::shared_ptr<HttpTransport>> make_system_transport() {
  return std::shared_ptr<HttpTransport>(std::make_shared<SystemTransport>());
}

}  // namespace metallm::models
