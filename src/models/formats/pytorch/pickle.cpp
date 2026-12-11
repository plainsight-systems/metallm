#include "models/formats/pytorch/pickle.hpp"

#include <bit>
#include <cstring>
#include <optional>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include "core/bytes.hpp"
#include "core/errors.hpp"

namespace metallm::models::formats::pickle {

namespace {

// Opcodes (pickletools).
enum Op : std::uint8_t {
  kMark = '(',
  kStop = '.',
  kPop = '0',
  kPopMark = '1',
  kDup = '2',
  kBinFloat = 'G',
  kBinInt = 'J',
  kBinInt1 = 'K',
  kBinInt2 = 'M',
  kNone = 'N',
  kBinPersId = 'Q',
  kReduce = 'R',
  kBinUnicode = 'X',
  kEmptyList = ']',
  kAppend = 'a',
  kBuild = 'b',
  kGlobal = 'c',
  kAppends = 'e',
  kBinGet = 'h',
  kLongBinGet = 'j',
  kEmptyDict = '}',
  kBinPut = 'q',
  kLongBinPut = 'r',
  kSetItem = 's',
  kTuple = 't',
  kSetItems = 'u',
  kEmptyTuple = ')',
  kProto = 0x80,
  kTuple1 = 0x85,
  kTuple2 = 0x86,
  kTuple3 = 0x87,
  kNewTrue = 0x88,
  kNewFalse = 0x89,
  kLong1 = 0x8a,
  kShortBinUnicode = 0x8c,
  kBinUnicode8 = 0x8d,
  kStackGlobal = 0x93,
  kMemoize = 0x94,
  kFrame = 0x95,
};

constexpr std::size_t kMaxGlobalLine = 256;

enum class Callable : std::uint8_t {
  kOrderedDict,
  kRebuildTensorV2,
  kRebuildTensor,
  kRebuildParameter,
  kRebuildParameterWithState,
  kStorageClass,
};

struct GlobalInfo {
  Callable callable;
  Encoding encoding = Encoding::kU8;  // For storage classes.
};

std::optional<GlobalInfo> allowed_global(std::string_view module,
                                         std::string_view name) {
  if (module == "collections" && name == "OrderedDict") {
    return GlobalInfo{.callable = Callable::kOrderedDict};
  }
  if (module == "torch._utils") {
    if (name == "_rebuild_tensor_v2") {
      return GlobalInfo{.callable = Callable::kRebuildTensorV2};
    }
    if (name == "_rebuild_tensor") {
      return GlobalInfo{.callable = Callable::kRebuildTensor};
    }
    if (name == "_rebuild_parameter") {
      return GlobalInfo{.callable = Callable::kRebuildParameter};
    }
    if (name == "_rebuild_parameter_with_state") {
      return GlobalInfo{.callable = Callable::kRebuildParameterWithState};
    }
    return std::nullopt;
  }
  if (module != "torch") {
    return std::nullopt;
  }
  struct Entry {
    std::string_view name;
    Encoding encoding;
  };
  // Typed storage classes torch names in persistent IDs.
  static constexpr Entry kStorages[] = {
      {"DoubleStorage", Encoding::kF64},
      {"FloatStorage", Encoding::kF32},
      {"HalfStorage", Encoding::kF16},
      {"BFloat16Storage", Encoding::kBF16},
      {"LongStorage", Encoding::kI64},
      {"IntStorage", Encoding::kI32},
      {"ShortStorage", Encoding::kI16},
      {"CharStorage", Encoding::kI8},
      {"ByteStorage", Encoding::kU8},
      {"BoolStorage", Encoding::kBool},
      {"UInt16Storage", Encoding::kU16},
      {"UInt32Storage", Encoding::kU32},
      {"UInt64Storage", Encoding::kU64},
      {"ComplexFloatStorage", Encoding::kComplex64},
      {"ComplexDoubleStorage", Encoding::kComplex128},
      {"Float8_e4m3fnStorage", Encoding::kF8E4M3},
      {"Float8_e5m2Storage", Encoding::kF8E5M2},
      {"Float8_e4m3fnuzStorage", Encoding::kF8E4M3Fnuz},
      {"Float8_e5m2fnuzStorage", Encoding::kF8E5M2Fnuz},
  };
  for (const auto& entry : kStorages) {
    if (entry.name == name) {
      return GlobalInfo{.callable = Callable::kStorageClass,
                        .encoding = entry.encoding};
    }
  }
  return std::nullopt;
}

struct Object {
  enum class Kind : std::uint8_t {
    kNone,
    kBool,
    kInt,
    kFloat,
    kString,
    kTuple,
    kList,
    kDict,
    kGlobal,
    kStorage,
    kTensor,
  };
  Kind kind = Kind::kNone;
  std::int64_t integer = 0;  // kBool, kInt; storage/tensor index.
  double number = 0.0;
  std::string text;  // kString; "module.name" for kGlobal.
  GlobalInfo global{};
  std::vector<std::uint32_t> items;  // kTuple, kList.
  std::vector<std::pair<std::uint32_t, std::uint32_t>> entries;  // kDict.
};

Object scalar(Object::Kind kind, std::int64_t integer = 0) {
  Object object;
  object.kind = kind;
  object.integer = integer;
  return object;
}

Object number_object(double number) {
  Object object;
  object.kind = Object::Kind::kFloat;
  object.number = number;
  return object;
}

Object text_object(Object::Kind kind, std::string text) {
  Object object;
  object.kind = kind;
  object.text = std::move(text);
  return object;
}

Object global_object(std::string text, GlobalInfo info) {
  Object object = text_object(Object::Kind::kGlobal, std::move(text));
  object.global = info;
  return object;
}

Object tuple_object(std::vector<std::uint32_t> items) {
  Object object;
  object.kind = Object::Kind::kTuple;
  object.items = std::move(items);
  return object;
}

struct RawTensor {
  std::uint32_t storage;
  std::uint64_t storage_offset;
  std::vector<std::uint64_t> size;
  std::vector<std::int64_t> stride;
};

class Machine {
 public:
  Machine(std::span<const std::byte> pickle, const Limits& limits,
          const std::string& file)
      : reader_(pickle, Stage::kInspection, file),
        limits_(limits),
        file_(file) {}

  Result<StateDict> run();

 private:
  std::unexpected<Error> malformed(std::string detail) const {
    return internal::fail(Stage::kInspection, ErrorCode::kMalformed,
                          "pickle: " + std::move(detail), file_);
  }
  std::unexpected<Error> unsupported(std::string detail) const {
    return internal::fail(Stage::kInspection, ErrorCode::kUnsupported,
                          "pickle: " + std::move(detail), file_);
  }

  Result<std::uint32_t> make(Object object) {
    if (objects_.size() >= limits_.max_objects) {
      return internal::fail(Stage::kInspection, ErrorCode::kLimitExceeded,
                            "pickle: too many objects", file_);
    }
    objects_.push_back(std::move(object));
    return static_cast<std::uint32_t>(objects_.size() - 1);
  }
  Result<void> push(std::uint32_t id) {
    if (stack_.size() >= limits_.max_objects) {
      return internal::fail(Stage::kInspection, ErrorCode::kLimitExceeded,
                            "pickle: stack too deep", file_);
    }
    stack_.push_back(id);
    return {};
  }
  Result<void> push_new(Object object) {
    auto id = make(std::move(object));
    if (!id) {
      return std::unexpected(id.error());
    }
    return push(*id);
  }
  Result<std::uint32_t> pop() {
    const std::size_t floor = marks_.empty() ? 0 : marks_.back();
    if (stack_.size() <= floor) {
      return malformed("stack underflow");
    }
    const std::uint32_t id = stack_.back();
    stack_.pop_back();
    return id;
  }
  // Pops everything above the topmost mark, in push order.
  Result<std::vector<std::uint32_t>> pop_to_mark() {
    if (marks_.empty()) {
      return malformed("no mark on the stack");
    }
    const std::size_t floor = marks_.back();
    marks_.pop_back();
    std::vector<std::uint32_t> items(
        stack_.begin() + static_cast<std::ptrdiff_t>(floor), stack_.end());
    stack_.resize(floor);
    return items;
  }
  Result<std::string> read_string(std::uint64_t length) {
    if (length > limits_.max_string_bytes) {
      return internal::fail(Stage::kInspection, ErrorCode::kLimitExceeded,
                            "pickle: string exceeds the limit", file_);
    }
    auto text = reader_.take_string(length);
    if (!text) {
      return malformed("truncated string");
    }
    return std::string(*text);
  }
  Result<std::string> read_line() {
    std::string line;
    while (true) {
      auto c = reader_.read<char>();
      if (!c) {
        return malformed("truncated global");
      }
      if (*c == '\n') {
        return line;
      }
      if (line.size() >= kMaxGlobalLine) {
        return malformed("global name too long");
      }
      line.push_back(*c);
    }
  }
  Result<void> push_global(const std::string& module, const std::string& name) {
    const auto info = allowed_global(module, name);
    if (!info) {
      return unsupported("global " + module + "." + name + " is not allowed");
    }
    return push_new(global_object(module + "." + name, *info));
  }
  Result<void> memo_put(std::uint64_t index) {
    if (stack_.empty()) {
      return malformed("memo put on empty stack");
    }
    if (memo_.size() >= limits_.max_objects && !memo_.contains(index)) {
      return internal::fail(Stage::kInspection, ErrorCode::kLimitExceeded,
                            "pickle: memo too large", file_);
    }
    memo_[index] = stack_.back();
    return {};
  }
  Result<void> memo_get(std::uint64_t index) {
    const auto it = memo_.find(index);
    if (it == memo_.end()) {
      return malformed("memo entry " + std::to_string(index) + " is unset");
    }
    return push(it->second);
  }

  Result<void> step(std::uint8_t op);
  Result<void> reduce();
  Result<void> persistent_id();
  Result<std::vector<std::uint64_t>> int_tuple(std::uint32_t id,
                                               std::string_view what,
                                               bool allow_negative,
                                               std::vector<std::int64_t>* out);
  Result<StateDict> collect(std::uint32_t root);

  internal::ByteReader reader_;
  Limits limits_;
  std::string file_;
  std::vector<Object> objects_;
  std::vector<std::uint32_t> stack_;
  std::vector<std::size_t> marks_;
  std::unordered_map<std::uint64_t, std::uint32_t> memo_;
  std::vector<StorageRecord> storages_;
  std::unordered_map<std::string, std::uint32_t> storage_by_key_;
  std::vector<RawTensor> tensors_;
  std::optional<std::uint32_t> result_;
};

Result<std::vector<std::uint64_t>> Machine::int_tuple(
    std::uint32_t id, std::string_view what, bool allow_negative,
    std::vector<std::int64_t>* out) {
  const Object& object = objects_[id];
  if (object.kind != Object::Kind::kTuple) {
    return malformed(std::string(what) + " is not a tuple");
  }
  if (object.items.size() > TensorDescriptor::kMaxTensorRank) {
    return unsupported(std::string(what) + " rank exceeds " +
                       std::to_string(TensorDescriptor::kMaxTensorRank));
  }
  std::vector<std::uint64_t> values;
  for (const std::uint32_t item : object.items) {
    const Object& value = objects_[item];
    if (value.kind != Object::Kind::kInt ||
        (!allow_negative && value.integer < 0)) {
      return malformed(std::string(what) + " holds a non-integer");
    }
    if (out != nullptr) {
      out->push_back(value.integer);
    }
    values.push_back(static_cast<std::uint64_t>(value.integer));
  }
  return values;
}

Result<void> Machine::persistent_id() {
  auto id = pop();
  if (!id) {
    return std::unexpected(id.error());
  }
  const Object& pid = objects_[*id];
  // ('storage', storage_class, key, location, numel)
  if (pid.kind != Object::Kind::kTuple || pid.items.size() != 5) {
    return unsupported("persistent id is not a storage record");
  }
  const Object& tag = objects_[pid.items[0]];
  const Object& type = objects_[pid.items[1]];
  const Object& key = objects_[pid.items[2]];
  const Object& location = objects_[pid.items[3]];
  const Object& numel = objects_[pid.items[4]];
  if (tag.kind != Object::Kind::kString || tag.text != "storage") {
    return unsupported("persistent id is not a storage record");
  }
  if (type.kind != Object::Kind::kGlobal ||
      type.global.callable != Callable::kStorageClass) {
    return unsupported("persistent id names no storage class");
  }
  if (key.kind != Object::Kind::kString || key.text.empty() ||
      key.text.find('/') != std::string::npos ||
      location.kind != Object::Kind::kString ||
      numel.kind != Object::Kind::kInt || numel.integer < 0) {
    return malformed("invalid storage record");
  }
  const auto elements = static_cast<std::uint64_t>(numel.integer);
  std::uint32_t index = 0;
  if (const auto it = storage_by_key_.find(key.text);
      it != storage_by_key_.end()) {
    index = it->second;
    const StorageRecord& existing = storages_[index];
    if (existing.encoding != type.global.encoding ||
        existing.elements != elements) {
      return internal::fail(
          Stage::kInspection, ErrorCode::kInconsistent,
          "pickle: storage " + key.text + " is referenced with different types",
          file_);
    }
  } else {
    index = static_cast<std::uint32_t>(storages_.size());
    storages_.push_back(StorageRecord{.key = key.text,
                                      .encoding = type.global.encoding,
                                      .elements = elements});
    storage_by_key_.emplace(key.text, index);
  }
  return push_new(scalar(Object::Kind::kStorage, index));
}

Result<void> Machine::reduce() {
  auto args_id = pop();
  if (!args_id) {
    return std::unexpected(args_id.error());
  }
  auto callable_id = pop();
  if (!callable_id) {
    return std::unexpected(callable_id.error());
  }
  const Object& callable = objects_[*callable_id];
  const Object& args = objects_[*args_id];
  if (callable.kind != Object::Kind::kGlobal) {
    return unsupported("REDUCE of a non-global callable");
  }
  if (args.kind != Object::Kind::kTuple) {
    return malformed("REDUCE arguments are not a tuple");
  }
  const std::vector<std::uint32_t> items = args.items;
  switch (callable.global.callable) {
    case Callable::kOrderedDict:
      if (!items.empty()) {
        return unsupported("OrderedDict with constructor arguments");
      }
      return push_new(scalar(Object::Kind::kDict));
    case Callable::kRebuildParameter:
    case Callable::kRebuildParameterWithState: {
      const std::size_t expected =
          callable.global.callable == Callable::kRebuildParameter ? 3 : 4;
      if (items.size() != expected ||
          objects_[items[0]].kind != Object::Kind::kTensor) {
        return malformed(callable.text + " arguments are invalid");
      }
      return push(items[0]);
    }
    case Callable::kRebuildTensorV2:
    case Callable::kRebuildTensor: {
      const bool v2 = callable.global.callable == Callable::kRebuildTensorV2;
      // v2: (storage, offset, size, stride, requires_grad, hooks[, meta]).
      const bool arity_ok =
          v2 ? (items.size() == 6 || items.size() == 7) : items.size() == 4;
      if (!arity_ok) {
        return malformed(callable.text + " has " +
                         std::to_string(items.size()) + " arguments");
      }
      const Object& storage = objects_[items[0]];
      const Object& offset = objects_[items[1]];
      if (storage.kind != Object::Kind::kStorage ||
          offset.kind != Object::Kind::kInt || offset.integer < 0) {
        return malformed(callable.text + " arguments are invalid");
      }
      if (v2 && (objects_[items[4]].kind != Object::Kind::kBool ||
                 objects_[items[5]].kind != Object::Kind::kDict)) {
        return malformed(callable.text + " arguments are invalid");
      }
      auto size = int_tuple(items[2], "size", false, nullptr);
      if (!size) {
        return std::unexpected(size.error());
      }
      std::vector<std::int64_t> stride;
      auto stride_values = int_tuple(items[3], "stride", true, &stride);
      if (!stride_values) {
        return std::unexpected(stride_values.error());
      }
      if (stride.size() != size->size()) {
        return malformed("size and stride ranks differ");
      }
      for (const std::int64_t s : stride) {
        if (s < 0) {
          return unsupported("negative tensor strides");
        }
      }
      const auto index = static_cast<std::int64_t>(tensors_.size());
      tensors_.push_back(RawTensor{
          .storage = static_cast<std::uint32_t>(storage.integer),
          .storage_offset = static_cast<std::uint64_t>(offset.integer),
          .size = std::move(*size),
          .stride = std::move(stride)});
      return push_new(scalar(Object::Kind::kTensor, index));
    }
    case Callable::kStorageClass:
      break;
  }
  return unsupported("REDUCE of " + callable.text);
}

Result<void> Machine::step(std::uint8_t op) {
  switch (op) {
    case kFrame: {
      auto length = reader_.read<std::uint64_t>();
      if (!length || *length > reader_.remaining()) {
        return malformed("invalid frame");
      }
      return {};
    }
    case kMark:
      if (marks_.size() >= limits_.max_marks) {
        return internal::fail(Stage::kInspection, ErrorCode::kLimitExceeded,
                              "pickle: marks nested too deeply", file_);
      }
      marks_.push_back(stack_.size());
      return {};
    case kStop: {
      auto id = pop();
      if (!id) {
        return std::unexpected(id.error());
      }
      result_ = *id;
      return {};
    }
    case kPop: {
      auto id = pop();
      return id ? Result<void>{} : std::unexpected(id.error());
    }
    case kPopMark: {
      auto items = pop_to_mark();
      return items ? Result<void>{} : std::unexpected(items.error());
    }
    case kDup:
      if (stack_.empty()) {
        return malformed("DUP on empty stack");
      }
      return push(stack_.back());
    case kNone:
      return push_new(scalar(Object::Kind::kNone));
    case kNewTrue:
    case kNewFalse:
      return push_new(scalar(Object::Kind::kBool, op == kNewTrue));
    case kBinInt: {
      auto value = reader_.read<std::int32_t>();
      if (!value) {
        return malformed("truncated BININT");
      }
      return push_new(scalar(Object::Kind::kInt, *value));
    }
    case kBinInt1: {
      auto value = reader_.read<std::uint8_t>();
      if (!value) {
        return malformed("truncated BININT1");
      }
      return push_new(scalar(Object::Kind::kInt, *value));
    }
    case kBinInt2: {
      auto value = reader_.read<std::uint16_t>();
      if (!value) {
        return malformed("truncated BININT2");
      }
      return push_new(scalar(Object::Kind::kInt, *value));
    }
    case kLong1: {
      auto length = reader_.read<std::uint8_t>();
      if (!length) {
        return malformed("truncated LONG1");
      }
      if (*length > 8) {
        return unsupported("integers wider than 64 bits");
      }
      auto bytes = reader_.take(*length);
      if (!bytes) {
        return malformed("truncated LONG1");
      }
      std::uint64_t raw = 0;
      for (std::size_t i = 0; i < bytes->size(); ++i) {
        raw |= static_cast<std::uint64_t>((*bytes)[i]) << (8 * i);
      }
      // Two's complement of `length` bytes, sign-extended.
      if (*length > 0 && *length < 8 &&
          (static_cast<std::uint8_t>(bytes->back()) & 0x80U) != 0) {
        raw |= ~std::uint64_t{0} << (8U * *length);
      }
      return push_new(
          scalar(Object::Kind::kInt, std::bit_cast<std::int64_t>(raw)));
    }
    case kBinFloat: {
      auto raw = reader_.read<std::uint64_t>();
      if (!raw) {
        return malformed("truncated BINFLOAT");
      }
      return push_new(
          number_object(std::bit_cast<double>(__builtin_bswap64(*raw))));
    }
    case kShortBinUnicode:
    case kBinUnicode:
    case kBinUnicode8: {
      std::uint64_t length = 0;
      if (op == kShortBinUnicode) {
        auto n = reader_.read<std::uint8_t>();
        if (!n) {
          return malformed("truncated string length");
        }
        length = *n;
      } else if (op == kBinUnicode) {
        auto n = reader_.read<std::uint32_t>();
        if (!n) {
          return malformed("truncated string length");
        }
        length = *n;
      } else {
        auto n = reader_.read<std::uint64_t>();
        if (!n) {
          return malformed("truncated string length");
        }
        length = *n;
      }
      auto text = read_string(length);
      if (!text) {
        return std::unexpected(text.error());
      }
      return push_new(text_object(Object::Kind::kString, std::move(*text)));
    }
    case kEmptyTuple:
      return push_new(scalar(Object::Kind::kTuple));
    case kEmptyList:
      return push_new(scalar(Object::Kind::kList));
    case kEmptyDict:
      return push_new(scalar(Object::Kind::kDict));
    case kTuple1:
    case kTuple2:
    case kTuple3: {
      const std::size_t count = op - kTuple1 + 1U;
      std::vector<std::uint32_t> items(count);
      for (std::size_t i = count; i-- > 0;) {
        auto id = pop();
        if (!id) {
          return std::unexpected(id.error());
        }
        items[i] = *id;
      }
      return push_new(tuple_object(std::move(items)));
    }
    case kTuple: {
      auto items = pop_to_mark();
      if (!items) {
        return std::unexpected(items.error());
      }
      return push_new(tuple_object(std::move(*items)));
    }
    case kAppend:
    case kAppends: {
      std::vector<std::uint32_t> items;
      if (op == kAppend) {
        auto id = pop();
        if (!id) {
          return std::unexpected(id.error());
        }
        items.push_back(*id);
      } else {
        auto popped = pop_to_mark();
        if (!popped) {
          return std::unexpected(popped.error());
        }
        items = std::move(*popped);
      }
      if (stack_.empty() ||
          objects_[stack_.back()].kind != Object::Kind::kList) {
        return malformed("APPEND target is not a list");
      }
      auto& list = objects_[stack_.back()].items;
      list.insert(list.end(), items.begin(), items.end());
      return {};
    }
    case kSetItem:
    case kSetItems: {
      std::vector<std::uint32_t> items;
      if (op == kSetItem) {
        auto value = pop();
        auto key = value ? pop() : value;
        if (!value || !key) {
          return malformed("stack underflow in SETITEM");
        }
        items = {*key, *value};
      } else {
        auto popped = pop_to_mark();
        if (!popped) {
          return std::unexpected(popped.error());
        }
        items = std::move(*popped);
      }
      if (items.size() % 2 != 0) {
        return malformed("SETITEMS with an odd item count");
      }
      if (stack_.empty() ||
          objects_[stack_.back()].kind != Object::Kind::kDict) {
        return malformed("SETITEM target is not a dictionary");
      }
      auto& entries = objects_[stack_.back()].entries;
      for (std::size_t i = 0; i < items.size(); i += 2) {
        entries.emplace_back(items[i], items[i + 1]);
      }
      return {};
    }
    case kBinPut: {
      auto index = reader_.read<std::uint8_t>();
      return index ? memo_put(*index) : malformed("truncated BINPUT");
    }
    case kLongBinPut: {
      auto index = reader_.read<std::uint32_t>();
      return index ? memo_put(*index) : malformed("truncated LONG_BINPUT");
    }
    case kMemoize:
      return memo_put(memo_.size());
    case kBinGet: {
      auto index = reader_.read<std::uint8_t>();
      return index ? memo_get(*index) : malformed("truncated BINGET");
    }
    case kLongBinGet: {
      auto index = reader_.read<std::uint32_t>();
      return index ? memo_get(*index) : malformed("truncated LONG_BINGET");
    }
    case kGlobal: {
      auto module = read_line();
      if (!module) {
        return std::unexpected(module.error());
      }
      auto name = read_line();
      if (!name) {
        return std::unexpected(name.error());
      }
      return push_global(*module, *name);
    }
    case kStackGlobal: {
      auto name = pop();
      auto module = name ? pop() : name;
      if (!name || !module || objects_[*name].kind != Object::Kind::kString ||
          objects_[*module].kind != Object::Kind::kString) {
        return malformed("STACK_GLOBAL needs two strings");
      }
      return push_global(objects_[*module].text, objects_[*name].text);
    }
    case kReduce:
      return reduce();
    case kBinPersId:
      return persistent_id();
    case kBuild: {
      auto state = pop();
      if (!state) {
        return std::unexpected(state.error());
      }
      // OrderedDict state carries only its _metadata attribute.
      if (stack_.empty() ||
          objects_[stack_.back()].kind != Object::Kind::kDict) {
        return unsupported("BUILD of an object other than a dictionary");
      }
      return {};
    }
    default:
      break;
  }
  return unsupported(
      "opcode 0x" + std::string(1, "0123456789abcdef"[op >> 4U]) +
      std::string(1, "0123456789abcdef"[op & 0xFU]) + " is not supported");
}

Result<StateDict> Machine::collect(std::uint32_t root) {
  if (objects_[root].kind != Object::Kind::kDict) {
    return unsupported("checkpoint root is not a dictionary");
  }
  StateDict out;
  out.storages = std::move(storages_);
  std::unordered_set<std::uint32_t> visited;
  struct Pending {
    std::uint32_t dict;
    std::string prefix;
  };
  std::vector<Pending> pending{{root, ""}};
  std::unordered_set<std::string> names;
  while (!pending.empty()) {
    Pending current = std::move(pending.back());
    pending.pop_back();
    if (!visited.insert(current.dict).second) {
      return malformed("dictionary is reachable more than once");
    }
    const auto& entries = objects_[current.dict].entries;
    std::vector<Pending> nested;
    for (const auto& [key_id, value_id] : entries) {
      const Object& key = objects_[key_id];
      if (key.kind != Object::Kind::kString) {
        return unsupported("dictionary key is not a string");
      }
      std::string name = current.prefix + key.text;
      const Object& value = objects_[value_id];
      if (value.kind == Object::Kind::kDict) {
        nested.push_back(Pending{value_id, name + "."});
        continue;
      }
      if (value.kind != Object::Kind::kTensor) {
        return unsupported("entry " + name + " is not a tensor");
      }
      if (!names.insert(name).second) {
        return malformed("duplicate tensor name " + name);
      }
      RawTensor& raw = tensors_[static_cast<std::size_t>(value.integer)];
      out.tensors.push_back(TensorRecord{.name = std::move(name),
                                         .storage = raw.storage,
                                         .storage_offset = raw.storage_offset,
                                         .size = raw.size,
                                         .stride = raw.stride});
    }
    // Reverse push keeps nested dictionaries in source order.
    for (auto it = nested.rbegin(); it != nested.rend(); ++it) {
      pending.push_back(std::move(*it));
    }
  }
  return out;
}

Result<StateDict> Machine::run() {
  auto first = reader_.read<std::uint8_t>();
  if (!first || *first != kProto) {
    return unsupported("pickle protocol below 2");
  }
  auto protocol = reader_.read<std::uint8_t>();
  if (!protocol || *protocol < 2 || *protocol > 5) {
    return unsupported("pickle protocol " +
                       std::to_string(protocol ? *protocol : 0));
  }
  while (!result_) {
    auto op = reader_.read<std::uint8_t>();
    if (!op) {
      return malformed("missing STOP");
    }
    if (auto ok = step(*op); !ok) {
      return std::unexpected(ok.error());
    }
  }
  if (reader_.remaining() != 0) {
    return malformed("data after STOP");
  }
  return collect(*result_);
}

}  // namespace

Result<StateDict> read_state_dict(std::span<const std::byte> pickle,
                                  const Limits& limits,
                                  const std::string& file) {
  return Machine(pickle, limits, file).run();
}

}  // namespace metallm::models::formats::pickle
