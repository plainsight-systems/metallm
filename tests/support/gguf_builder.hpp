#ifndef METALLM_TESTS_SUPPORT_GGUF_BUILDER_HPP_
#define METALLM_TESTS_SUPPORT_GGUF_BUILDER_HPP_

// Test-only GGUF writer following the GGUF specification (ggml
// docs/gguf.md, "File Structure"): header, key/values, tensor infos, padding
// to the alignment, tensor data.

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "support/fixtures.hpp"

namespace metallm::testing {

class GgufBuilder {
 public:
  GgufBuilder& version(std::uint32_t v) {
    version_ = v;
    return *this;
  }
  GgufBuilder& kv_u32(const std::string& key, std::uint32_t value) {
    Bytes b;
    b.put<std::uint32_t>(4).put(value);
    kvs_.emplace_back(key, b.take());
    return *this;
  }
  GgufBuilder& kv_u16(const std::string& key, std::uint16_t value) {
    Bytes b;
    b.put<std::uint32_t>(2).put(value);
    kvs_.emplace_back(key, b.take());
    return *this;
  }
  GgufBuilder& kv_i32(const std::string& key, std::int32_t value) {
    Bytes b;
    b.put<std::uint32_t>(5).put(value);
    kvs_.emplace_back(key, b.take());
    return *this;
  }
  GgufBuilder& kv_f32(const std::string& key, float value) {
    Bytes b;
    b.put<std::uint32_t>(6).put(value);
    kvs_.emplace_back(key, b.take());
    return *this;
  }
  GgufBuilder& kv_bool(const std::string& key, std::uint8_t value) {
    Bytes b;
    b.put<std::uint32_t>(7).put(value);
    kvs_.emplace_back(key, b.take());
    return *this;
  }
  // NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
  GgufBuilder& kv_string(const std::string& key, const std::string& value) {
    Bytes b;
    b.put<std::uint32_t>(8);
    put_string(b, value);
    kvs_.emplace_back(key, b.take());
    return *this;
  }
  GgufBuilder& kv_string_array(const std::string& key,
                               const std::vector<std::string>& values) {
    Bytes b;
    b.put<std::uint32_t>(9).put<std::uint32_t>(8).put<std::uint64_t>(
        values.size());
    for (const auto& v : values) {
      put_string(b, v);
    }
    kvs_.emplace_back(key, b.take());
    return *this;
  }
  // A value with an arbitrary type code and payload.
  GgufBuilder& kv_raw(const std::string& key, std::uint32_t type,
                      std::vector<std::byte> payload) {
    Bytes b;
    b.put(type).raw(payload);
    kvs_.emplace_back(key, b.take());
    return *this;
  }
  GgufBuilder& alignment(std::uint32_t value) {
    alignment_ = value;
    return kv_u32("general.alignment", value);
  }
  // Adds a tensor of `bytes` data bytes. Without an explicit offset it is
  // placed after the previous tensor at the next aligned offset.
  GgufBuilder& tensor(const std::string& name, std::vector<std::uint64_t> dims,
                      std::uint32_t type, std::uint64_t bytes,
                      std::optional<std::uint64_t> offset = std::nullopt) {
    std::uint64_t at = offset.value_or(next_offset_);
    tensors_.push_back(Tensor{name, std::move(dims), type, at, bytes});
    std::uint64_t end = at + bytes;
    next_offset_ = (end + alignment_ - 1) / alignment_ * alignment_;
    data_end_ = std::max(data_end_, end);
    return *this;
  }
  // Bytes appended after the data region (or removed when negative).
  GgufBuilder& data_adjust(std::int64_t delta) {
    data_adjust_ = delta;
    return *this;
  }

  std::vector<std::byte> build() const {
    Bytes b;
    b.raw("GGUF").put(version_).put<std::uint64_t>(tensors_.size());
    b.put<std::uint64_t>(kvs_.size());
    for (const auto& [key, value] : kvs_) {
      put_string(b, key);
      b.raw(value);
    }
    for (const auto& t : tensors_) {
      put_string(b, t.name);
      b.put<std::uint32_t>(static_cast<std::uint32_t>(t.dims.size()));
      for (const auto d : t.dims) {
        b.put(d);
      }
      b.put(t.type).put(t.offset);
    }
    b.pad_to(alignment_);
    const std::size_t data_start = b.size();
    std::vector<std::byte> data(data_end_);
    for (std::size_t i = 0; i < data.size(); ++i) {
      data[i] = static_cast<std::byte>(i & 0xFFU);
    }
    b.raw(data);
    std::vector<std::byte> out = b.take();
    const auto target =
        static_cast<std::int64_t>(data_start + data_end_) + data_adjust_;
    out.resize(static_cast<std::size_t>(target));
    return out;
  }

 private:
  struct Tensor {
    std::string name;
    std::vector<std::uint64_t> dims;
    std::uint32_t type;
    std::uint64_t offset;
    std::uint64_t bytes;
  };
  static void put_string(Bytes& b, const std::string& s) {
    b.put<std::uint64_t>(s.size()).raw(s);
  }

  std::uint32_t version_ = 3;
  std::uint64_t alignment_ = 32;
  std::vector<std::pair<std::string, std::vector<std::byte>>> kvs_;
  std::vector<Tensor> tensors_;
  std::uint64_t next_offset_ = 0;
  std::uint64_t data_end_ = 0;
  std::int64_t data_adjust_ = 0;
};

}  // namespace metallm::testing

#endif  // METALLM_TESTS_SUPPORT_GGUF_BUILDER_HPP_
