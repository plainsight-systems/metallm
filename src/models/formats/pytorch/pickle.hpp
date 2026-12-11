#ifndef METALLM_SRC_MODELS_FORMATS_PYTORCH_PICKLE_HPP_
#define METALLM_SRC_MODELS_FORMATS_PYTORCH_PICKLE_HPP_

#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "metallm/core/error.hpp"
#include "metallm/core/tensor.hpp"

// Restricted interpreter for the data.pkl record of a torch.save ZIP
// archive. It accepts pickle protocols 2-5 limited to the opcodes a state
// dictionary uses and to an allowlist of globals: collections.OrderedDict,
// torch._utils tensor and parameter rebuild functions, and torch storage
// classes named in persistent IDs. Nothing is executed; recognized calls
// build plain records. Reference: CPython Lib/pickletools.py opcode table;
// torch/serialization.py persistent_id and torch/_utils.py rebuild
// functions.
namespace metallm::models::formats::pickle {

struct StorageRecord {
  std::string key;  // Archive member data/<key>.
  Encoding encoding;
  std::uint64_t elements;
};

struct TensorRecord {
  std::string name;  // Dotted path of nested dictionary keys.
  std::uint32_t storage;
  std::uint64_t storage_offset;  // Elements.
  std::vector<std::uint64_t> size;
  std::vector<std::int64_t> stride;
};

struct StateDict {
  std::vector<StorageRecord> storages;
  std::vector<TensorRecord> tensors;  // In dictionary order.
};

struct Limits {
  std::uint64_t max_objects;
  std::uint64_t max_string_bytes;
  std::uint32_t max_marks;
};

// kUnsupported for opcodes, protocols and globals outside the profile and
// for non-tensor dictionary values; kMalformed for invalid pickles.
Result<StateDict> read_state_dict(std::span<const std::byte> pickle,
                                  const Limits& limits,
                                  const std::string& file);

}  // namespace metallm::models::formats::pickle

#endif  // METALLM_SRC_MODELS_FORMATS_PYTORCH_PICKLE_HPP_
