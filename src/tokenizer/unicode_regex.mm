#import <CoreFoundation/CoreFoundation.h>
#import <Foundation/Foundation.h>

#include <cstring>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

#include "core/alloc_diag.hpp"
#include "core/errors.hpp"
#include "tokenizer/byte_level.hpp"
#include "tokenizer/unicode_regex.hpp"

namespace metallm::tokenizer::detail {

namespace {

bool is_pure_ascii(std::string_view s) noexcept {
  for (const char ch : s) {
    if (static_cast<unsigned char>(ch) >= 0x80U) {
      return false;
    }
  }
  return true;
}

}  // namespace

Result<void> normalize_nfc(std::string_view input, std::pmr::string& output) {
  output.clear();
  if (input.empty()) {
    return {};
  }
  if (is_pure_ascii(input)) {
    output.assign(input.data(), input.size());
    return {};
  }
  if (!is_valid_utf8(input)) {
    return internal::fail(Stage::kTokenization, ErrorCode::kMalformed,
                          "input text is not valid UTF-8");
  }
  @autoreleasepool {
    METALLM_DIAG_OWNER(kFramework);
    CFStringRef cf_in =
        CFStringCreateWithBytes(kCFAllocatorDefault, reinterpret_cast<const UInt8*>(input.data()),
                                static_cast<CFIndex>(input.size()), kCFStringEncodingUTF8, false);
    if (cf_in == nullptr) {
      return internal::fail(Stage::kTokenization, ErrorCode::kMalformed,
                            "failed to decode UTF-8 string for NFC");
    }
    CFMutableStringRef cf_mut = CFStringCreateMutableCopy(kCFAllocatorDefault, 0, cf_in);
    CFRelease(cf_in);
    if (cf_mut == nullptr) {
      return internal::fail(Stage::kTokenization, ErrorCode::kResourceExhausted,
                            "failed to allocate mutable string for NFC");
    }
    CFStringNormalize(cf_mut, kCFStringNormalizationFormC);
    const CFIndex len = CFStringGetLength(cf_mut);
    // Keep the CF object alive through conversion and release on allocation failure.
    const std::unique_ptr<std::remove_pointer_t<CFMutableStringRef>, decltype(&CFRelease)> owner(
        cf_mut, &CFRelease);
    CFIndex max_bytes = 0;
    CFStringGetBytes(cf_mut, CFRangeMake(0, len), kCFStringEncodingUTF8, 0, false, nullptr, 0,
                     &max_bytes);
    if (max_bytes < 0) {
      return internal::fail(Stage::kTokenization, ErrorCode::kLimitExceeded,
                            "NFC output size exceeds bounds");
    }
    {
      METALLM_DIAG_OWNER(kMetallm);
      output.resize(static_cast<std::size_t>(max_bytes));
    }
    CFIndex used_bytes = 0;
    const CFIndex converted =
        CFStringGetBytes(cf_mut, CFRangeMake(0, len), kCFStringEncodingUTF8, 0, false,
                         reinterpret_cast<UInt8*>(output.data()), max_bytes, &used_bytes);
    if (converted != len || used_bytes < 0) {
      output.clear();
      return internal::fail(Stage::kTokenization, ErrorCode::kMalformed,
                            "failed to encode normalized string as UTF-8");
    }
    output.resize(static_cast<std::size_t>(used_bytes));
  }
  return {};
}

struct CompiledRegex::Impl {
  NSRegularExpression* regex = nil;
  std::uint64_t pattern_bytes = 0;
};

CompiledRegex::CompiledRegex(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}

CompiledRegex::~CompiledRegex() = default;

Result<std::shared_ptr<const CompiledRegex>> CompiledRegex::compile(std::string_view pattern) {
  if (!is_valid_utf8(pattern)) {
    return internal::fail(Stage::kTokenization, ErrorCode::kMalformed,
                          "regex pattern is not valid UTF-8");
  }
  @autoreleasepool {
    NSString* ns_pattern = [[NSString alloc] initWithBytes:pattern.data()
                                                    length:pattern.size()
                                                  encoding:NSUTF8StringEncoding];
    if (ns_pattern == nil) {
      return internal::fail(Stage::kTokenization, ErrorCode::kMalformed,
                            "failed to decode regex pattern as UTF-8");
    }
    NSError* error = nil;
    NSRegularExpression* regex = [NSRegularExpression regularExpressionWithPattern:ns_pattern
                                                                           options:0
                                                                             error:&error];
    if (regex == nil) {
      std::string detail = "failed to compile pre-tokenization regex";
      if (error != nil && error.localizedDescription != nil) {
        if (const char* utf8 = error.localizedDescription.UTF8String; utf8 != nullptr) {
          detail.append(": ");
          detail.append(utf8);
        }
      }
      return internal::fail(Stage::kTokenization, ErrorCode::kUnsupported, std::move(detail));
    }
    auto impl = std::make_unique<Impl>();
    impl->regex = regex;
    impl->pattern_bytes = pattern.size();
    return std::make_shared<const CompiledRegex>(std::move(impl));
  }
}

Result<void> CompiledRegex::for_each_piece(std::string_view text, PieceFn visit, void* ctx) const {
  if (text.empty()) return {};
  @autoreleasepool {
    METALLM_DIAG_OWNER(kFramework);
    NSString* ns_text = [[NSString alloc] initWithBytesNoCopy:const_cast<char*>(text.data())
                                                       length:text.size()
                                                     encoding:NSUTF8StringEncoding
                                                 freeWhenDone:NO];
    if (ns_text == nil) {
      return internal::fail(Stage::kTokenization, ErrorCode::kMalformed,
                            "failed to create UTF-8 view for regex matching");
    }
    // Matches are ordered. Advance a single UTF-16/UTF-8 cursor over the
    // original bytes, including gaps. ASCII offsets already agree.
    const bool ascii = is_pure_ascii(text);
    std::size_t units = 0;
    std::size_t bytes = 0;
    std::optional<Error> error;
    auto emit_until = [&](std::size_t end) -> bool {
      const auto start = bytes;
      if (ascii) {
        bytes = end;
      } else {
        while (units < end) {
          const auto len = utf8_char_len(text, bytes);
          if (len == 0 || (len == 4 && units + 1 == end)) {
            error = internal::fail(Stage::kTokenization, ErrorCode::kMalformed,
                                   "invalid UTF-8 regex boundary")
                        .error();
            return false;
          }
          bytes += len;
          units += len == 4 ? 2U : 1U;
        }
      }
      if (start == bytes) return true;
      METALLM_DIAG_OWNER(kMetallm);
      if (auto ok = visit(ctx, text.substr(start, bytes - start)); !ok) {
        error = std::move(ok.error());
        return false;
      }
      return true;
    };
    [impl_->regex
        enumerateMatchesInString:ns_text
                         options:0
                           range:NSMakeRange(0, ns_text.length)
                      usingBlock:^(NSTextCheckingResult* match, NSMatchingFlags, BOOL* stop) {
                        if (match != nil && match.range.location != NSNotFound &&
                            match.range.length != 0 &&
                            (!emit_until(match.range.location) ||
                             !emit_until(NSMaxRange(match.range)))) {
                          *stop = YES;
                        }
                      }];
    if (error || !emit_until(ns_text.length)) return std::unexpected(std::move(*error));
    return {};
  }
}

std::uint64_t CompiledRegex::approx_bytes() const {
  // Conservative estimate for ICU compiled bytecode & pattern storage.
  return 4096ULL + impl_->pattern_bytes * 16ULL;
}

}  // namespace metallm::tokenizer::detail
