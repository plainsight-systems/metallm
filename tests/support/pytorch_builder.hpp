#ifndef METALLM_TESTS_SUPPORT_PYTORCH_BUILDER_HPP_
#define METALLM_TESTS_SUPPORT_PYTORCH_BUILDER_HPP_

// Test-only writers for torch.save ZIP checkpoints: a stored-member ZIP
// archive (PKWARE APPNOTE 4.3) and the protocol-2 pickle torch emits for an
// OrderedDict state dictionary (torch/serialization.py, torch/_utils.py).

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "support/fixtures.hpp"

namespace metallm::testing {

// Opcode-level pickle writer.
class PickleWriter {
 public:
  PickleWriter() { b_.put<std::uint8_t>(0x80).put<std::uint8_t>(2); }
  PickleWriter& op(std::uint8_t code) {
    b_.put(code);
    return *this;
  }
  PickleWriter& mark() { return op('('); }
  PickleWriter& global(const std::string& module, const std::string& name) {
    op('c');
    b_.raw(module).raw("\n").raw(name).raw("\n");
    return *this;
  }
  PickleWriter& string(const std::string& text) {
    op('X');
    b_.put<std::uint32_t>(static_cast<std::uint32_t>(text.size())).raw(text);
    return *this;
  }
  PickleWriter& integer(std::int32_t value) {
    op('J');
    b_.put(value);
    return *this;
  }
  PickleWriter& int_tuple(const std::vector<std::int32_t>& values) {
    mark();
    for (const auto v : values) {
      integer(v);
    }
    return op('t');
  }
  PickleWriter& empty_ordered_dict() {
    global("collections", "OrderedDict");
    return op(')').op('R');
  }
  // _rebuild_tensor_v2(storage, offset, size, stride, False, OrderedDict())
  PickleWriter& tensor(const std::string& storage_class, const std::string& key,
                       std::int32_t numel, std::int32_t offset,
                       const std::vector<std::int32_t>& size,
                       const std::vector<std::int32_t>& stride) {
    global("torch._utils", "_rebuild_tensor_v2");
    mark();
    // Persistent id ('storage', class, key, 'cpu', numel).
    mark().string("storage").global("torch", storage_class).string(key);
    string("cpu").integer(numel).op('t').op('Q');
    integer(offset).int_tuple(size).int_tuple(stride).op(0x89);
    empty_ordered_dict();
    return op('t').op('R');
  }
  std::vector<std::byte> finish() {
    op('.');
    return b_.take();
  }
  std::vector<std::byte> raw_bytes() { return b_.take(); }

 private:
  Bytes b_;
};

struct ZipMember {
  std::string name;
  std::vector<std::byte> data;
  std::uint16_t method = 0;
};

// Writes a stored archive. With `zip64`, sizes and offsets in the central
// directory are moved to ZIP64 extra fields and ZIP64 end records are added.
inline std::vector<std::byte> zip_archive(const std::vector<ZipMember>& members,
                                          bool zip64 = false) {
  Bytes b;
  std::vector<std::uint64_t> offsets;
  for (const auto& m : members) {
    offsets.push_back(b.size());
    b.put<std::uint32_t>(0x04034b50)
        .put<std::uint16_t>(20)
        .put<std::uint16_t>(0);
    b.put(m.method).put<std::uint32_t>(0).put<std::uint32_t>(0);
    b.put<std::uint32_t>(static_cast<std::uint32_t>(m.data.size()));
    b.put<std::uint32_t>(static_cast<std::uint32_t>(m.data.size()));
    b.put<std::uint16_t>(static_cast<std::uint16_t>(m.name.size()));
    b.put<std::uint16_t>(0).raw(m.name).raw(m.data);
  }
  const std::uint64_t cd_offset = b.size();
  for (std::size_t i = 0; i < members.size(); ++i) {
    const auto& m = members[i];
    const std::uint32_t sentinel = 0xFFFFFFFFU;
    b.put<std::uint32_t>(0x02014b50)
        .put<std::uint16_t>(45)
        .put<std::uint16_t>(45);
    b.put<std::uint16_t>(0)
        .put(m.method)
        .put<std::uint32_t>(0)
        .put<std::uint32_t>(0);
    if (zip64) {
      b.put(sentinel).put(sentinel);
    } else {
      b.put<std::uint32_t>(static_cast<std::uint32_t>(m.data.size()));
      b.put<std::uint32_t>(static_cast<std::uint32_t>(m.data.size()));
    }
    b.put<std::uint16_t>(static_cast<std::uint16_t>(m.name.size()));
    b.put<std::uint16_t>(zip64 ? 28 : 0).put<std::uint16_t>(0);
    b.put<std::uint16_t>(0).put<std::uint16_t>(0).put<std::uint32_t>(0);
    b.put(zip64 ? sentinel : static_cast<std::uint32_t>(offsets[i]));
    b.raw(m.name);
    if (zip64) {
      b.put<std::uint16_t>(1).put<std::uint16_t>(24);
      b.put<std::uint64_t>(m.data.size()).put<std::uint64_t>(m.data.size());
      b.put<std::uint64_t>(offsets[i]);
    }
  }
  const std::uint64_t cd_size = b.size() - cd_offset;
  if (zip64) {
    const std::uint64_t record = b.size();
    b.put<std::uint32_t>(0x06064b50).put<std::uint64_t>(44);
    b.put<std::uint16_t>(45).put<std::uint16_t>(45);
    b.put<std::uint32_t>(0).put<std::uint32_t>(0);
    b.put<std::uint64_t>(members.size()).put<std::uint64_t>(members.size());
    b.put(cd_size).put(cd_offset);
    b.put<std::uint32_t>(0x07064b50).put<std::uint32_t>(0).put(record);
    b.put<std::uint32_t>(1);
  }
  b.put<std::uint32_t>(0x06054b50).put<std::uint16_t>(0).put<std::uint16_t>(0);
  const auto count =
      static_cast<std::uint16_t>(zip64 ? 0xFFFF : members.size());
  b.put(count).put(count);
  b.put<std::uint32_t>(zip64 ? 0xFFFFFFFFU
                             : static_cast<std::uint32_t>(cd_size));
  b.put<std::uint32_t>(zip64 ? 0xFFFFFFFFU
                             : static_cast<std::uint32_t>(cd_offset));
  b.put<std::uint16_t>(0);
  return b.take();
}

inline std::vector<std::byte> patterned(std::size_t count) {
  std::vector<std::byte> out(count);
  for (std::size_t i = 0; i < count; ++i) {
    out[i] = static_cast<std::byte>(i & 0xFFU);
  }
  return out;
}

}  // namespace metallm::testing

#endif  // METALLM_TESTS_SUPPORT_PYTORCH_BUILDER_HPP_
