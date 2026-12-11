// MIL Program → GraphProgram (dialect "coreml-mil").
//
// Representation:
//  - Each MIL function becomes a graph named after it, built from the block
//    specialization for the function's opset. The default function (or
//    "main") is graphs[0]; nested operation blocks follow as further graphs,
//    referenced from their operation's "blocks" attribute.
//  - MIL operations name their inputs. Node::inputs lists every bound value
//    name in parameter order, and an attribute "input:<parameter>" (a string
//    list) records which names bind to which parameter. A rank-0 inline
//    argument is a scalar attribute named "<parameter>" (or
//    "<parameter>/<k>" for the k-th argument) instead of an input.
//  - MIL value names are scoped to a function; TensorSet names are
//    program-wide, so a constant name reused across functions is
//    kUnsupported.
//  - Constant values become tensors. A const operation's value is named
//    after its output; other values get a synthetic name beginning with '#'
//    ("#<node>/<attribute>" or "#<node>/<parameter>/<k>"), which MIL value
//    names cannot collide with in practice and which are checked for
//    uniqueness. Rank-0 numeric and string immediates become scalar
//    attributes instead.
//  - Blob file values resolve into the package's weight files, validated
//    against the MIL blob storage format (header version 2, sentinel, data
//    type, size and bounds).
//
// Blocks are parsed from a work queue, so nesting depth never reaches the
// call stack; it is bounded by ParseLimits::max_nesting_depth.

#include <algorithm>
#include <cstring>
#include <deque>
#include <map>
#include <set>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "core/checked.hpp"
#include "core/errors.hpp"
#include "core/files.hpp"
#include "models/formats/coreml/coreml_internal.hpp"
#include "models/formats/onnx/proto_fields.hpp"

namespace metallm::models::formats::coreml {

namespace {

using internal::ProtoField;
using internal::ProtoReader;
using WireType = ProtoField::WireType;

struct TensorType {
  bool is_tensor = false;
  std::uint64_t data_type = 0;
  std::int64_t rank = 0;
  std::vector<std::optional<std::uint64_t>> dims;  // nullopt: unknown.
};

struct ParsedValue {
  ProtoField type{.number = 0,
                  .wire_type = WireType::kLengthDelimited,
                  .varint = 0,
                  .bytes = {},
                  .offset = 0};
  std::optional<ProtoField> immediate;
  std::optional<ProtoField> blob;
};

std::int64_t opset_version(std::string_view opset) {
  std::size_t digits = opset.size();
  while (digits > 0 && opset[digits - 1] >= '0' && opset[digits - 1] <= '9') {
    --digits;
  }
  std::int64_t version = 0;
  for (std::size_t i = digits; i < opset.size() && i < digits + 9; ++i) {
    version = version * 10 + (opset[i] - '0');
  }
  return version;
}

class MilParser {
 public:
  // NOLINTBEGIN(bugprone-easily-swappable-parameters)
  MilParser(InspectionContext& context, std::uint32_t file_index,
            std::string_view weights_base, std::string_view default_function)
      // NOLINTEND(bugprone-easily-swappable-parameters)
      : context_(context),
        limits_(context.limits()),
        file_index_(file_index),
        path_(context.manifest().files[file_index].path),
        weights_base_(weights_base),
        default_function_(default_function) {}

  Result<GraphProgram> run(const ProtoField& program);

 private:
  struct BlockTask {
    std::uint32_t graph;
    ProtoField block;
    std::uint32_t depth;
    std::string name;
    std::vector<ValueInfo> inputs;  // Function inputs; empty for blocks.
    std::uint32_t function;         // Index of the enclosing function.
  };

  std::unexpected<Error> error(ErrorCode code, std::string detail) const {
    return context_.error(code, std::move(detail), file_index_);
  }
  Result<ProtoReader> message(const ProtoReader& parent,
                              const ProtoField& field) const {
    if (field.wire_type != WireType::kLengthDelimited) {
      return parent.malformed("field " + std::to_string(field.number) +
                              " is not a message");
    }
    return parent.nested(field);
  }
  Result<std::string> text(const ProtoReader& r, const ProtoField& f) const {
    return proto::string_field(r, f, limits_.max_string_bytes);
  }

  Result<std::pair<std::string, ProtoField>> map_entry(
      const ProtoReader& parent, const ProtoField& field) const;
  Result<TensorType> parse_value_type(const ProtoReader& parent,
                                      const ProtoField& field) const;
  Result<ValueInfo> parse_named_value_type(const ProtoReader& parent,
                                           const ProtoField& field) const;
  Result<ParsedValue> parse_value(const ProtoReader& parent,
                                  const ProtoField& field) const;
  Result<Attribute> convert_value(const ProtoReader& parent,
                                  const ParsedValue& value, std::string name,
                                  const std::string& tensor_name);
  Result<std::uint32_t> add_tensor(const ProtoReader& parent,
                                   const ParsedValue& value,
                                   const TensorType& type,
                                   const std::string& name);
  Result<StorageRange> blob_storage(const ProtoReader& parent,
                                    const ProtoField& blob, Encoding encoding,
                                    std::uint64_t elements,
                                    std::uint64_t& extent);
  Result<std::uint32_t> enqueue_block(const ProtoReader& parent,
                                      const ProtoField& block,
                                      std::uint32_t depth, std::string name,
                                      std::vector<ValueInfo> inputs,
                                      std::uint32_t function);
  Result<void> parse_block(const BlockTask& task);
  Result<Node> parse_operation(const ProtoReader& parent,
                               const ProtoField& field, std::uint32_t depth,
                               std::vector<ValueInfo>& value_info);

  InspectionContext& context_;
  const ParseLimits& limits_;
  std::uint32_t file_index_;
  std::string path_;
  std::string weights_base_;
  std::string default_function_;
  GraphProgram program_;
  // Value name → the function defining it. MIL names are scoped to a
  // function, but TensorSet names are program-wide, so a constant name
  // reused in another function cannot be represented.
  std::unordered_map<std::string, std::uint32_t> tensor_functions_;
  std::uint32_t current_function_ = 0;
  std::deque<BlockTask> pending_;
  std::uint64_t operation_count_ = 0;
  std::set<std::uint32_t> validated_blob_files_;
};

Result<std::pair<std::string, ProtoField>> MilParser::map_entry(
    const ProtoReader& parent, const ProtoField& field) const {
  auto r = message(parent, field);
  if (!r) {
    return std::unexpected(r.error());
  }
  std::pair<std::string, ProtoField> entry{
      std::string{}, ProtoField{.number = 0,
                                .wire_type = WireType::kLengthDelimited,
                                .varint = 0,
                                .bytes = {},
                                .offset = field.offset}};
  bool has_value = false;
  while (!r->done()) {
    auto f = r->next();
    if (!f) {
      return std::unexpected(f.error());
    }
    if (f->number == kMapKey) {
      auto key = text(*r, *f);
      if (!key) {
        return std::unexpected(key.error());
      }
      entry.first = std::move(*key);
    } else if (f->number == kMapValue) {
      if (f->wire_type != WireType::kLengthDelimited) {
        return r->malformed("map value is not a message");
      }
      entry.second = *f;
      has_value = true;
    }
  }
  if (!has_value) {
    // An absent message value is the default (empty) message.
    entry.second.number = kMapValue;
  }
  return entry;
}

Result<TensorType> MilParser::parse_value_type(const ProtoReader& parent,
                                               const ProtoField& field) const {
  auto r = message(parent, field);
  if (!r) {
    return std::unexpected(r.error());
  }
  TensorType type;
  while (!r->done()) {
    auto f = r->next();
    if (!f) {
      return std::unexpected(f.error());
    }
    if (f->number != kValueTypeTensor) {
      continue;  // List, tuple, dictionary and state types stay opaque.
    }
    type.is_tensor = true;
    auto t = message(*r, *f);
    if (!t) {
      return std::unexpected(t.error());
    }
    while (!t->done()) {
      auto tf = t->next();
      if (!tf) {
        return std::unexpected(tf.error());
      }
      if (tf->number == kTensorTypeDataType) {
        auto value = proto::varint_field(*t, *tf);
        if (!value) {
          return std::unexpected(value.error());
        }
        type.data_type = *value;
      } else if (tf->number == kTensorTypeRank) {
        auto value = proto::varint_field(*t, *tf);
        if (!value) {
          return std::unexpected(value.error());
        }
        type.rank = proto::signed_from_varint(*value);
      } else if (tf->number == kTensorTypeDimensions) {
        if (type.dims.size() >= limits_.max_array_elements) {
          return error(ErrorCode::kLimitExceeded, "tensor type is too long");
        }
        auto d = message(*t, *tf);
        if (!d) {
          return std::unexpected(d.error());
        }
        std::optional<std::uint64_t> extent;
        while (!d->done()) {
          auto df = d->next();
          if (!df) {
            return std::unexpected(df.error());
          }
          if (df->number != kDimensionConstant) {
            continue;  // Unknown dimension.
          }
          auto c = message(*d, *df);
          if (!c) {
            return std::unexpected(c.error());
          }
          extent = 0;
          while (!c->done()) {
            auto cf = c->next();
            if (!cf) {
              return std::unexpected(cf.error());
            }
            if (cf->number == kConstantDimensionSize) {
              auto size = proto::varint_field(*c, *cf);
              if (!size) {
                return std::unexpected(size.error());
              }
              extent = *size;
            }
          }
        }
        type.dims.push_back(extent);
      }
    }
  }
  if (type.is_tensor && type.rank >= 0 &&
      type.dims.size() != static_cast<std::uint64_t>(type.rank)) {
    return r->malformed("tensor rank does not match its dimensions");
  }
  return type;
}

Result<ValueInfo> MilParser::parse_named_value_type(
    const ProtoReader& parent, const ProtoField& field) const {
  auto r = message(parent, field);
  if (!r) {
    return std::unexpected(r.error());
  }
  ValueInfo info{.name = {}, .encoding = std::nullopt, .shape = std::nullopt};
  while (!r->done()) {
    auto f = r->next();
    if (!f) {
      return std::unexpected(f.error());
    }
    if (f->number == kNamedValueTypeName) {
      auto name = text(*r, *f);
      if (!name) {
        return std::unexpected(name.error());
      }
      info.name = std::move(*name);
    } else if (f->number == kNamedValueTypeType) {
      auto type = parse_value_type(*r, *f);
      if (!type) {
        return std::unexpected(type.error());
      }
      if (type->is_tensor) {
        info.encoding = mil_encoding(type->data_type);
        if (type->rank >= 0) {
          std::vector<Dimension> dims;
          dims.reserve(type->dims.size());
          for (const auto& extent : type->dims) {
            // Unknown extents are unnamed symbols (empty name).
            dims.push_back(extent ? Dimension{*extent}
                                  : Dimension{std::string{}});
          }
          info.shape = std::move(dims);
        }
      }
    }
  }
  return info;
}

Result<ParsedValue> MilParser::parse_value(const ProtoReader& parent,
                                           const ProtoField& field) const {
  auto r = message(parent, field);
  if (!r) {
    return std::unexpected(r.error());
  }
  ParsedValue value;
  bool has_type = false;
  while (!r->done()) {
    auto f = r->next();
    if (!f) {
      return std::unexpected(f.error());
    }
    if (f->wire_type != WireType::kLengthDelimited) {
      continue;
    }
    if (f->number == kValueType) {
      value.type = *f;
      has_type = true;
    } else if (f->number == kValueImmediate) {
      value.immediate = *f;
    } else if (f->number == kValueBlobFile) {
      value.blob = *f;
    }
  }
  if (!has_type) {
    return r->malformed("value has no type");
  }
  if (value.immediate.has_value() == value.blob.has_value()) {
    return r->malformed("value must be either immediate or a blob file");
  }
  return value;
}

Result<StorageRange> MilParser::blob_storage(const ProtoReader& parent,
                                             const ProtoField& blob,
                                             Encoding encoding,
                                             std::uint64_t elements,
                                             std::uint64_t& extent) {
  auto r = message(parent, blob);
  if (!r) {
    return std::unexpected(r.error());
  }
  std::string file_name;
  std::uint64_t offset = 0;
  while (!r->done()) {
    auto f = r->next();
    if (!f) {
      return std::unexpected(f.error());
    }
    if (f->number == kBlobFileName) {
      auto name = text(*r, *f);
      if (!name) {
        return std::unexpected(name.error());
      }
      file_name = std::move(*name);
    } else if (f->number == kBlobOffset) {
      auto value = proto::varint_field(*r, *f);
      if (!value) {
        return std::unexpected(value.error());
      }
      offset = *value;
    }
  }
  // "@model_path/" names the directory of the model specification.
  std::string_view relative = file_name;
  constexpr std::string_view kModelPath = "@model_path/";
  if (relative.starts_with(kModelPath)) {
    relative.remove_prefix(kModelPath.size());
  }
  const std::string path = weights_base_.empty()
                               ? std::string(relative)
                               : weights_base_ + "/" + std::string(relative);
  const auto index = internal::is_safe_relative_path(relative)
                         ? context_.find(path)
                         : std::nullopt;
  if (!index) {
    return error(
        ErrorCode::kInconsistent,
        "blob file " + file_name + " is not a file inside the artifact");
  }
  auto bytes = context_.bytes(*index);
  if (!bytes) {
    return std::unexpected(bytes.error());
  }
  const auto blob_error = [&](ErrorCode code, const std::string& detail) {
    return context_.error(
        code, "MIL blob at offset " + std::to_string(offset) + ": " + detail,
        *index);
  };
  const auto read32 = [&](std::uint64_t at) {
    std::uint32_t value = 0;
    std::memcpy(&value, bytes->data() + at, sizeof(value));
    return value;
  };
  const auto read64 = [&](std::uint64_t at) {
    std::uint64_t value = 0;
    std::memcpy(&value, bytes->data() + at, sizeof(value));
    return value;
  };
  if (!validated_blob_files_.contains(*index)) {
    if (bytes->size() < kBlobHeaderBytes) {
      return blob_error(ErrorCode::kMalformed, "file has no storage header");
    }
    if (read32(4) != kBlobStorageVersion) {
      return blob_error(ErrorCode::kUnsupported,
                        "blob storage version " + std::to_string(read32(4)));
    }
    validated_blob_files_.insert(*index);
  }
  if (offset < kBlobHeaderBytes ||
      !internal::range_within(offset, kBlobMetadataBytes, bytes->size())) {
    return blob_error(ErrorCode::kMalformed, "metadata is out of bounds");
  }
  if (read32(offset) != kBlobMetadataSentinel) {
    return blob_error(ErrorCode::kMalformed, "metadata sentinel mismatch");
  }
  const std::optional<Encoding> stored = blob_encoding(read32(offset + 4));
  if (!stored) {
    return blob_error(ErrorCode::kUnsupported,
                      "blob data type " + std::to_string(read32(offset + 4)));
  }
  if (*stored != encoding) {
    return blob_error(ErrorCode::kInconsistent,
                      "blob data type does not match the value type");
  }
  const std::uint64_t size = read64(offset + 8);
  const std::uint64_t data_offset = read64(offset + 16);
  const std::uint64_t padding_bits = read64(offset + 24);
  const std::uint32_t bits = encoding_layout(encoding).block_bits;
  const auto value_bits = internal::checked_mul(elements, bits);
  const auto size_bits = internal::checked_mul(size, 8);
  if (!value_bits || !size_bits) {
    return blob_error(ErrorCode::kLimitExceeded, "size overflows 64 bits");
  }
  if (bits % 8 == 0) {
    if (*size_bits != *value_bits) {
      return blob_error(ErrorCode::kMalformed,
                        "blob size does not match the value shape");
    }
  } else if (*size_bits < *value_bits ||
             *size_bits - *value_bits != padding_bits || padding_bits >= 8) {
    return blob_error(ErrorCode::kMalformed,
                      "sub-byte blob size and padding do not match the shape");
  }
  if (!internal::range_within(data_offset, size, bytes->size())) {
    return blob_error(ErrorCode::kMalformed, "data is out of bounds");
  }
  extent = size;
  return StorageRange{.file_index = *index,
                      .offset = data_offset,
                      .length = size,
                      .form = StorageRange::Form::kRaw,
                      .varint_element_bytes = 0};
}

Result<std::uint32_t> MilParser::add_tensor(const ProtoReader& parent,
                                            const ParsedValue& value,
                                            const TensorType& type,
                                            const std::string& name) {
  const auto fail_tensor = [&](ErrorCode code, const std::string& detail) {
    return error(code, "value " + name + ": " + detail);
  };
  if (!type.is_tensor) {
    return fail_tensor(ErrorCode::kUnsupported,
                       "list, tuple and dictionary values are not supported");
  }
  const std::optional<Encoding> encoding = mil_encoding(type.data_type);
  if (!encoding) {
    return fail_tensor(ErrorCode::kUnsupported,
                       "data type " + std::to_string(type.data_type));
  }
  if (type.rank < 0) {
    return fail_tensor(ErrorCode::kMalformed, "constant has no rank");
  }
  if (type.dims.size() > TensorDescriptor::kMaxTensorRank) {
    return fail_tensor(ErrorCode::kUnsupported, "rank exceeds the limit");
  }
  std::vector<std::uint64_t> dims;
  std::uint64_t elements = 1;
  for (const auto& extent : type.dims) {
    if (!extent) {
      return fail_tensor(ErrorCode::kMalformed,
                         "constant has an unknown dimension");
    }
    const auto product = internal::checked_mul(elements, *extent);
    if (!product) {
      return fail_tensor(ErrorCode::kLimitExceeded, "element count overflows");
    }
    elements = *product;
    dims.push_back(*extent);
  }
  const std::uint32_t bits = encoding_layout(*encoding).block_bits;
  const auto total_bits = internal::checked_mul(elements, bits);
  if (!total_bits || *total_bits > UINT64_MAX - 7) {
    return fail_tensor(ErrorCode::kLimitExceeded, "size overflows 64 bits");
  }
  const std::uint64_t dense = (*total_bits + 7) / 8;

  StorageRange storage{.file_index = file_index_,
                       .offset = 0,
                       .length = 0,
                       .form = StorageRange::Form::kRaw,
                       .varint_element_bytes = 0};
  std::uint64_t extent = dense;
  if (value.blob) {
    auto range = blob_storage(parent, *value.blob, *encoding, elements, extent);
    if (!range) {
      return std::unexpected(range.error());
    }
    storage = *range;
  } else if (value.immediate) {
    // ImmediateValue → TensorValue → Repeated* → values.
    auto immediate = message(parent, *value.immediate);
    if (!immediate) {
      return std::unexpected(immediate.error());
    }
    std::optional<ProtoField> tensor_value;
    while (!immediate->done()) {
      auto f = immediate->next();
      if (!f) {
        return std::unexpected(f.error());
      }
      if (f->number == kImmediateTensor) {
        tensor_value = *f;
      } else {
        return fail_tensor(ErrorCode::kUnsupported,
                           "tuple, list and dictionary immediates are not "
                           "supported");
      }
    }
    if (!tensor_value) {
      return fail_tensor(ErrorCode::kMalformed, "immediate has no tensor");
    }
    auto tv = message(*immediate, *tensor_value);
    if (!tv) {
      return std::unexpected(tv.error());
    }
    std::optional<ProtoField> repeated;
    while (!tv->done()) {
      auto f = tv->next();
      if (!f) {
        return std::unexpected(f.error());
      }
      if (repeated) {
        return fail_tensor(ErrorCode::kMalformed,
                           "tensor value has several value fields");
      }
      repeated = *f;
    }
    if (!repeated) {
      if (elements != 0) {
        return fail_tensor(ErrorCode::kMalformed, "tensor value is empty");
      }
    } else {
      if (repeated->number == kTensorValueStrings) {
        return fail_tensor(ErrorCode::kUnsupported, "string tensors");
      }
      auto values_message = message(*tv, *repeated);
      if (!values_message) {
        return std::unexpected(values_message.error());
      }
      std::optional<ProtoField> values;
      while (!values_message->done()) {
        auto f = values_message->next();
        if (!f) {
          return std::unexpected(f.error());
        }
        if (f->number != kRepeatedValues) {
          continue;
        }
        if (values || f->wire_type != WireType::kLengthDelimited) {
          return fail_tensor(ErrorCode::kUnsupported,
                             "values split over several fields");
        }
        values = *f;
      }
      const std::span<const std::byte> payload =
          values ? values->bytes : std::span<const std::byte>{};
      storage.offset = values ? values->offset : 0;
      storage.length = payload.size();
      const Encoding e = *encoding;
      std::uint8_t width = 0;
      bool type_matches = true;
      switch (repeated->number) {
        case kTensorValueFloats:
          type_matches = e == Encoding::kF32;
          break;
        case kTensorValueDoubles:
          type_matches = e == Encoding::kF64;
          break;
        case kTensorValueBytes:
          break;
        case kTensorValueBools:
          type_matches = e == Encoding::kBool;
          width = 1;
          break;
        case kTensorValueLongInts:
          type_matches = e == Encoding::kI64 || e == Encoding::kU64;
          width = 8;
          break;
        case kTensorValueInts:
          if (e == Encoding::kI32 || e == Encoding::kU32) {
            width = 4;
          } else if (e == Encoding::kI16 || e == Encoding::kU16) {
            width = 2;
          } else if (e == Encoding::kI8 || e == Encoding::kU8) {
            width = 1;
          } else {
            type_matches = false;
          }
          break;
        default:
          return fail_tensor(ErrorCode::kMalformed,
                             "unknown tensor value kind");
      }
      if (!type_matches) {
        return fail_tensor(ErrorCode::kInconsistent,
                           "tensor value kind does not match its type");
      }
      if (width == 0) {
        if (storage.length != dense) {
          return fail_tensor(ErrorCode::kMalformed,
                             "tensor value length does not match the shape");
        }
      } else {
        const auto count = proto::count_varints(payload);
        if (!count) {
          return fail_tensor(ErrorCode::kMalformed, "truncated packed varint");
        }
        if (*count != elements) {
          return fail_tensor(ErrorCode::kMalformed,
                             "tensor value count does not match the shape");
        }
        const auto decoded = internal::checked_mul(elements, width);
        if (!decoded || *decoded > limits_.max_decoded_bytes) {
          return fail_tensor(ErrorCode::kLimitExceeded,
                             "decoded value exceeds the decoded limit");
        }
        storage.form = StorageRange::Form::kPackedVarint;
        storage.varint_element_bytes = width;
        extent = *decoded;
      }
    }
  } else {
    return fail_tensor(ErrorCode::kMalformed, "value has no content");
  }
  auto& tensors = program_.tensors;
  if (tensors.tensors.size() >= limits_.max_tensors) {
    return error(ErrorCode::kLimitExceeded, "too many tensors");
  }
  if (const auto [it, inserted] =
          tensor_functions_.emplace(name, current_function_);
      !inserted) {
    if (it->second == current_function_) {
      return fail_tensor(ErrorCode::kMalformed, "duplicate value name");
    }
    return fail_tensor(ErrorCode::kUnsupported,
                       "constant name is reused in another function; tensor "
                       "names are program-wide");
  }
  const auto storage_index =
      static_cast<std::uint32_t>(tensors.storages.size());
  tensors.storages.push_back(storage);
  tensors.tensors.push_back(
      TensorDescriptor{.name = name,
                       .encoding = *encoding,
                       .order = DimensionOrder::kOutermostFirst,
                       .byte_order = ByteOrder::kLittle,
                       .dims = std::move(dims),
                       .strides = {},
                       .storage = storage_index,
                       .byte_offset = 0,
                       .byte_extent = extent});
  return static_cast<std::uint32_t>(tensors.tensors.size() - 1);
}

// A rank-0 numeric or string immediate as a scalar attribute value; nullopt
// when the value is not such a scalar.
Result<std::optional<decltype(Attribute::value)>> scalar_value(
    const ProtoReader& parent, const ParsedValue& value, const TensorType& type,
    std::uint64_t max_string) {
  if (!value.immediate || !type.is_tensor || type.rank != 0) {
    return std::optional<decltype(Attribute::value)>();
  }
  ProtoReader immediate = parent.nested(*value.immediate);
  std::optional<ProtoField> tensor_value;
  while (!immediate.done()) {
    auto f = immediate.next();
    if (!f) {
      return std::unexpected(f.error());
    }
    if (f->number == kImmediateTensor &&
        f->wire_type == WireType::kLengthDelimited) {
      tensor_value = *f;
    }
  }
  if (!tensor_value) {
    return std::optional<decltype(Attribute::value)>();
  }
  ProtoReader tv = immediate.nested(*tensor_value);
  while (!tv.done()) {
    auto f = tv.next();
    if (!f) {
      return std::unexpected(f.error());
    }
    if (f->wire_type != WireType::kLengthDelimited) {
      return tv.malformed("tensor value is not a message");
    }
    // The value kind must match the declared type. Scalars that do not fit an
    // int64 attribute (uint64), and kinds without a scalar attribute form
    // (bytes), stay tensors.
    constexpr std::uint64_t kMilStringType = 2;
    const std::optional<Encoding> e = mil_encoding(type.data_type);
    bool matches = false;
    switch (f->number) {
      case kTensorValueFloats:
        matches = e == Encoding::kF32;
        break;
      case kTensorValueDoubles:
        matches = e == Encoding::kF64;
        break;
      case kTensorValueInts:
        matches = e == Encoding::kI8 || e == Encoding::kI16 ||
                  e == Encoding::kI32 || e == Encoding::kU8 ||
                  e == Encoding::kU16 || e == Encoding::kU32;
        break;
      case kTensorValueLongInts:
        if (e == Encoding::kU64) {
          return std::optional<decltype(Attribute::value)>();
        }
        matches = e == Encoding::kI64;
        break;
      case kTensorValueBools:
        matches = e == Encoding::kBool;
        break;
      case kTensorValueStrings:
        matches = type.data_type == kMilStringType;
        break;
      default:
        return std::optional<decltype(Attribute::value)>();
    }
    if (!matches) {
      return tv.malformed("scalar value kind does not match its type");
    }
    ProtoReader repeated = tv.nested(*f);
    std::vector<std::uint64_t> numbers;
    std::vector<std::string> strings;
    while (!repeated.done()) {
      auto rf = repeated.next();
      if (!rf) {
        return std::unexpected(rf.error());
      }
      if (rf->number != kRepeatedValues) {
        continue;
      }
      Result<void> step{};
      switch (f->number) {
        case kTensorValueFloats:
          step = proto::append_fixed(repeated, *rf, 4, 2, numbers);
          break;
        case kTensorValueDoubles:
          step = proto::append_fixed(repeated, *rf, 8, 2, numbers);
          break;
        case kTensorValueInts:
        case kTensorValueBools:
        case kTensorValueLongInts:
          step = proto::append_varints(repeated, *rf, 2, numbers);
          break;
        case kTensorValueStrings: {
          auto s = proto::string_field(repeated, *rf, max_string);
          if (!s) {
            return std::unexpected(s.error());
          }
          strings.push_back(std::move(*s));
          break;
        }
        default:
          return std::optional<decltype(Attribute::value)>();
      }
      if (!step) {
        return std::unexpected(step.error());
      }
    }
    if (f->number == kTensorValueStrings) {
      if (strings.size() != 1) {
        return tv.malformed("scalar string value has " +
                            std::to_string(strings.size()) + " elements");
      }
      return std::optional<decltype(Attribute::value)>(std::move(strings[0]));
    }
    if (numbers.size() != 1) {
      return tv.malformed("scalar value does not have exactly one element");
    }
    switch (f->number) {
      case kTensorValueFloats:
        return std::optional<decltype(Attribute::value)>(
            proto::float_from_bits(numbers[0]));
      case kTensorValueDoubles:
        return std::optional<decltype(Attribute::value)>(
            proto::double_from_bits(numbers[0]));
      case kTensorValueInts:
        // int32 values travel as sign-extended varints.
        return std::optional<decltype(Attribute::value)>(
            proto::signed_from_varint(numbers[0]));
      default:
        return std::optional<decltype(Attribute::value)>(
            proto::signed_from_varint(numbers[0]));
    }
  }
  return std::optional<decltype(Attribute::value)>();
}

// NOLINTBEGIN(bugprone-easily-swappable-parameters)
Result<Attribute> MilParser::convert_value(const ProtoReader& parent,
                                           const ParsedValue& value,
                                           std::string name,
                                           const std::string& tensor_name) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  auto type = parse_value_type(parent, value.type);
  if (!type) {
    return std::unexpected(type.error());
  }
  auto scalar = scalar_value(parent, value, *type, limits_.max_string_bytes);
  if (!scalar) {
    return std::unexpected(scalar.error());
  }
  if (*scalar) {
    return Attribute{.name = std::move(name), .value = std::move(**scalar)};
  }
  auto tensor = add_tensor(parent, value, *type, tensor_name);
  if (!tensor) {
    return std::unexpected(tensor.error());
  }
  return Attribute{.name = std::move(name),
                   .value = Attribute::TensorRef{*tensor}};
}

Result<std::uint32_t> MilParser::enqueue_block(
    const ProtoReader& parent, const ProtoField& block, std::uint32_t depth,
    std::string name, std::vector<ValueInfo> inputs, std::uint32_t function) {
  if (block.wire_type != WireType::kLengthDelimited) {
    return parent.malformed("block is not a message");
  }
  if (depth > limits_.max_nesting_depth) {
    return error(ErrorCode::kLimitExceeded,
                 "nested blocks exceed the nesting limit");
  }
  if (program_.graphs.size() >= limits_.max_graph_nodes) {
    return error(ErrorCode::kLimitExceeded, "too many blocks");
  }
  const auto index = static_cast<std::uint32_t>(program_.graphs.size());
  program_.graphs.emplace_back();
  pending_.push_back(BlockTask{.graph = index,
                               .block = block,
                               .depth = depth,
                               .name = std::move(name),
                               .inputs = std::move(inputs),
                               .function = function});
  return index;
}

Result<Node> MilParser::parse_operation(const ProtoReader& parent,
                                        const ProtoField& field,
                                        std::uint32_t depth,
                                        std::vector<ValueInfo>& value_info) {
  auto r = message(parent, field);
  if (!r) {
    return std::unexpected(r.error());
  }
  if (++operation_count_ > limits_.max_graph_nodes) {
    return error(ErrorCode::kLimitExceeded, "program exceeds the node limit");
  }
  Node node;
  std::vector<ProtoField> input_entries;
  std::vector<ProtoField> blocks;
  std::vector<ProtoField> attribute_entries;
  while (!r->done()) {
    auto f = r->next();
    if (!f) {
      return std::unexpected(f.error());
    }
    switch (f->number) {
      case kOperationType: {
        auto type = text(*r, *f);
        if (!type) {
          return std::unexpected(type.error());
        }
        node.op_type = std::move(*type);
        break;
      }
      case kOperationInputs:
        input_entries.push_back(*f);
        break;
      case kOperationOutputs: {
        auto output = parse_named_value_type(*r, *f);
        if (!output) {
          return std::unexpected(output.error());
        }
        node.outputs.push_back(output->name);
        value_info.push_back(std::move(*output));
        break;
      }
      case kOperationBlocks:
        blocks.push_back(*f);
        break;
      case kOperationAttributes:
        attribute_entries.push_back(*f);
        break;
      default:
        break;
    }
  }
  // Attributes first: "name" labels the node and its synthetic values.
  std::vector<std::pair<std::string, ParsedValue>> attributes;
  for (const ProtoField& entry_field : attribute_entries) {
    auto entry = map_entry(*r, entry_field);
    if (!entry) {
      return std::unexpected(entry.error());
    }
    auto value = parse_value(*r, entry->second);
    if (!value) {
      return std::unexpected(value.error());
    }
    attributes.emplace_back(std::move(entry->first), *value);
  }
  for (const auto& [name, value] : attributes) {
    if (name != "name") {
      continue;
    }
    auto type = parse_value_type(*r, value.type);
    if (!type) {
      return std::unexpected(type.error());
    }
    auto scalar = scalar_value(*r, value, *type, limits_.max_string_bytes);
    if (!scalar) {
      return std::unexpected(scalar.error());
    }
    if (*scalar && std::holds_alternative<std::string>(**scalar)) {
      node.name = std::get<std::string>(**scalar);
    }
  }
  if (node.name.empty() && !node.outputs.empty()) {
    node.name = node.outputs.front();
  }
  const std::string label =
      node.name.empty() ? "op" + std::to_string(operation_count_) : node.name;
  for (auto& [name, value] : attributes) {
    // A const operation's value carries the name of its output.
    std::string tensor_name;
    if (node.op_type == "const" && name == "val" && node.outputs.size() == 1) {
      tensor_name = node.outputs.front();
    } else {
      tensor_name = "#";
      tensor_name += label;
      tensor_name += '/';
      tensor_name += name;
    }
    auto attribute = convert_value(*r, value, name, tensor_name);
    if (!attribute) {
      return std::unexpected(attribute.error());
    }
    node.attributes.push_back(std::move(*attribute));
  }
  for (const ProtoField& entry_field : input_entries) {
    auto entry = map_entry(*r, entry_field);
    if (!entry) {
      return std::unexpected(entry.error());
    }
    auto argument = message(*r, entry->second);
    if (!argument) {
      return std::unexpected(argument.error());
    }
    std::vector<std::string> bound;
    std::size_t argument_index = 0;
    while (!argument->done()) {
      auto af = argument->next();
      if (!af) {
        return std::unexpected(af.error());
      }
      if (af->number != kArgumentArguments) {
        continue;
      }
      const std::size_t k = argument_index++;
      bool scalar_bound = false;
      auto binding = message(*argument, *af);
      if (!binding) {
        return std::unexpected(binding.error());
      }
      std::optional<std::string> name;
      while (!binding->done()) {
        auto bf = binding->next();
        if (!bf) {
          return std::unexpected(bf.error());
        }
        if (bf->number == kBindingName) {
          auto value_name = text(*binding, *bf);
          if (!value_name) {
            return std::unexpected(value_name.error());
          }
          name = std::move(*value_name);
        } else if (bf->number == kBindingValue) {
          auto value = parse_value(*binding, *bf);
          if (!value) {
            return std::unexpected(value.error());
          }
          auto type = parse_value_type(*binding, value->type);
          if (!type) {
            return std::unexpected(type.error());
          }
          // A rank-0 inline value is a scalar attribute named after its
          // parameter ("<parameter>/<k>" past the first argument).
          auto scalar =
              scalar_value(*binding, *value, *type, limits_.max_string_bytes);
          if (!scalar) {
            return std::unexpected(scalar.error());
          }
          if (*scalar) {
            node.attributes.push_back(Attribute{
                .name = k == 0 ? entry->first
                               : entry->first + "/" + std::to_string(k),
                .value = std::move(**scalar)});
            scalar_bound = true;
            name = std::string{};
            continue;
          }
          const std::string synthetic =
              "#" + label + "/" + entry->first + "/" + std::to_string(k);
          auto tensor = add_tensor(*binding, *value, *type, synthetic);
          if (!tensor) {
            return std::unexpected(tensor.error());
          }
          name = synthetic;
        }
      }
      if (!name) {
        return argument->malformed("argument binding is empty");
      }
      if (scalar_bound) {
        continue;
      }
      if (node.inputs.size() >= limits_.max_array_elements) {
        return error(ErrorCode::kLimitExceeded,
                     "operation has too many inputs");
      }
      node.inputs.push_back(*name);
      bound.push_back(std::move(*name));
    }
    if (!bound.empty()) {
      node.attributes.push_back(Attribute{.name = "input:" + entry->first,
                                          .value = std::move(bound)});
    }
  }
  if (!blocks.empty()) {
    std::vector<Attribute::GraphRef> refs;
    for (const ProtoField& block : blocks) {
      auto index = enqueue_block(*r, block, depth + 1,
                                 label + "/block" + std::to_string(refs.size()),
                                 {}, current_function_);
      if (!index) {
        return std::unexpected(index.error());
      }
      refs.push_back(Attribute::GraphRef{*index});
    }
    node.attributes.push_back(
        Attribute{.name = "blocks", .value = std::move(refs)});
  }
  return node;
}

Result<void> MilParser::parse_block(const BlockTask& task) {
  ProtoReader r(task.block.bytes, task.block.offset, Stage::kInspection, path_);
  current_function_ = task.function;
  Graph graph;
  graph.name = task.name;
  graph.inputs = task.inputs;
  std::vector<std::string> outputs;
  while (!r.done()) {
    auto f = r.next();
    if (!f) {
      return std::unexpected(f.error());
    }
    switch (f->number) {
      case kBlockInputs: {
        auto input = parse_named_value_type(r, *f);
        if (!input) {
          return std::unexpected(input.error());
        }
        graph.inputs.push_back(std::move(*input));
        break;
      }
      case kBlockOutputs: {
        auto name = text(r, *f);
        if (!name) {
          return std::unexpected(name.error());
        }
        outputs.push_back(std::move(*name));
        break;
      }
      case kBlockOperations: {
        auto node = parse_operation(r, *f, task.depth, graph.value_info);
        if (!node) {
          return std::unexpected(node.error());
        }
        graph.nodes.push_back(std::move(*node));
        break;
      }
      default:
        break;
    }
  }
  for (std::string& name : outputs) {
    ValueInfo info{
        .name = name, .encoding = std::nullopt, .shape = std::nullopt};
    for (const ValueInfo& known : graph.value_info) {
      if (known.name == name) {
        info = known;
        break;
      }
    }
    for (const ValueInfo& known : graph.inputs) {
      if (known.name == name) {
        info = known;
        break;
      }
    }
    graph.outputs.push_back(std::move(info));
  }
  program_.graphs[task.graph] = std::move(graph);
  return {};
}

Result<GraphProgram> MilParser::run(const ProtoField& program) {
  program_.dialect = "coreml-mil";
  ProtoReader r(program.bytes, program.offset, Stage::kInspection, path_);
  struct FunctionEntry {
    std::string name;
    ProtoField field;
  };
  std::vector<FunctionEntry> functions;
  while (!r.done()) {
    auto f = r.next();
    if (!f) {
      return std::unexpected(f.error());
    }
    if (f->number == kProgramVersion) {
      auto version = proto::varint_field(r, *f);
      if (!version) {
        return std::unexpected(version.error());
      }
      program_.ir_version = proto::signed_from_varint(*version);
    } else if (f->number == kProgramFunctions) {
      auto entry = map_entry(r, *f);
      if (!entry) {
        return std::unexpected(entry.error());
      }
      functions.push_back(FunctionEntry{.name = std::move(entry->first),
                                        .field = entry->second});
    }
  }
  if (functions.empty()) {
    return error(ErrorCode::kMalformed, "ML program has no functions");
  }
  // The entry graph first: the default function, else "main".
  const std::string entry_name =
      default_function_.empty() ? std::string("main") : default_function_;
  const auto entry = std::find_if(
      functions.begin(), functions.end(),
      [&](const FunctionEntry& e) { return e.name == entry_name; });
  if (entry == functions.end()) {
    return error(ErrorCode::kMalformed,
                 "ML program has no entry function " + entry_name);
  }
  std::rotate(functions.begin(), entry, std::next(entry));
  std::set<std::string> seen_names;
  std::uint32_t function_index = 0;
  for (const FunctionEntry& function : functions) {
    if (!seen_names.insert(function.name).second) {
      return error(ErrorCode::kMalformed,
                   "duplicate function " + function.name);
    }
    auto fr = message(r, function.field);
    if (!fr) {
      return std::unexpected(fr.error());
    }
    std::vector<ValueInfo> inputs;
    std::string opset;
    std::vector<std::pair<std::string, ProtoField>> specializations;
    while (!fr->done()) {
      auto f = fr->next();
      if (!f) {
        return std::unexpected(f.error());
      }
      if (f->number == kFunctionInputs) {
        auto input = parse_named_value_type(*fr, *f);
        if (!input) {
          return std::unexpected(input.error());
        }
        inputs.push_back(std::move(*input));
      } else if (f->number == kFunctionOpset) {
        auto name = text(*fr, *f);
        if (!name) {
          return std::unexpected(name.error());
        }
        opset = std::move(*name);
      } else if (f->number == kFunctionBlockSpecializations) {
        auto entry = map_entry(*fr, *f);
        if (!entry) {
          return std::unexpected(entry.error());
        }
        specializations.push_back(std::move(*entry));
      }
    }
    const auto block =
        std::find_if(specializations.begin(), specializations.end(),
                     [&](const auto& s) { return s.first == opset; });
    if (block == specializations.end()) {
      return error(
          ErrorCode::kMalformed,
          "function " + function.name + " has no block for its opset " + opset);
    }
    if (std::none_of(program_.opsets.begin(), program_.opsets.end(),
                     [&](const OperatorSet& o) { return o.domain == opset; })) {
      program_.opsets.push_back(
          OperatorSet{.domain = opset, .version = opset_version(opset)});
    }
    auto index = enqueue_block(*fr, block->second, 1, function.name,
                               std::move(inputs), function_index++);
    if (!index) {
      return std::unexpected(index.error());
    }
  }
  while (!pending_.empty()) {
    const BlockTask task = pending_.front();
    pending_.pop_front();
    if (auto ok = parse_block(task); !ok) {
      return std::unexpected(ok.error());
    }
  }
  return std::move(program_);
}

}  // namespace

Result<GraphProgram> parse_mil_program(InspectionContext& context,
                                       std::uint32_t file_index,
                                       const internal::ProtoField& program,
                                       std::string_view weights_base,
                                       std::string_view default_function) {
  MilParser parser(context, file_index, weights_base, default_function);
  return parser.run(program);
}

}  // namespace metallm::models::formats::coreml
