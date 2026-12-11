#ifndef METALLM_SRC_MODELS_FORMATS_ONNX_ONNX_INTERNAL_HPP_
#define METALLM_SRC_MODELS_FORMATS_ONNX_ONNX_INTERNAL_HPP_

// Shared definitions of the ONNX reader. Field numbers follow onnx.in.proto
// at onnx/onnx 417261e2c324a46bdb21d279f73456b9bc1b06b3.

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

#include "metallm/core/error.hpp"
#include "metallm/core/tensor.hpp"

namespace metallm::models::formats::onnx {

// ModelProto.
inline constexpr std::uint32_t kModelIrVersion = 1;
inline constexpr std::uint32_t kModelProducerName = 2;
inline constexpr std::uint32_t kModelProducerVersion = 3;
inline constexpr std::uint32_t kModelGraph = 7;
inline constexpr std::uint32_t kModelOpsetImport = 8;
inline constexpr std::uint32_t kModelMetadataProps = 14;
inline constexpr std::uint32_t kModelTrainingInfo = 20;
inline constexpr std::uint32_t kModelFunctions = 25;
// OperatorSetIdProto.
inline constexpr std::uint32_t kOpsetDomain = 1;
inline constexpr std::uint32_t kOpsetVersion = 2;
// StringStringEntryProto.
inline constexpr std::uint32_t kEntryKey = 1;
inline constexpr std::uint32_t kEntryValue = 2;
// GraphProto.
inline constexpr std::uint32_t kGraphNode = 1;
inline constexpr std::uint32_t kGraphName = 2;
inline constexpr std::uint32_t kGraphInitializer = 5;
inline constexpr std::uint32_t kGraphInput = 11;
inline constexpr std::uint32_t kGraphOutput = 12;
inline constexpr std::uint32_t kGraphValueInfo = 13;
inline constexpr std::uint32_t kGraphSparseInitializer = 15;
// NodeProto.
inline constexpr std::uint32_t kNodeInput = 1;
inline constexpr std::uint32_t kNodeOutput = 2;
inline constexpr std::uint32_t kNodeName = 3;
inline constexpr std::uint32_t kNodeOpType = 4;
inline constexpr std::uint32_t kNodeAttribute = 5;
inline constexpr std::uint32_t kNodeDomain = 7;
// AttributeProto.
inline constexpr std::uint32_t kAttrName = 1;
inline constexpr std::uint32_t kAttrF = 2;
inline constexpr std::uint32_t kAttrI = 3;
inline constexpr std::uint32_t kAttrS = 4;
inline constexpr std::uint32_t kAttrT = 5;
inline constexpr std::uint32_t kAttrG = 6;
inline constexpr std::uint32_t kAttrFloats = 7;
inline constexpr std::uint32_t kAttrInts = 8;
inline constexpr std::uint32_t kAttrStrings = 9;
inline constexpr std::uint32_t kAttrTensors = 10;
inline constexpr std::uint32_t kAttrGraphs = 11;
inline constexpr std::uint32_t kAttrTp = 14;
inline constexpr std::uint32_t kAttrTypeProtos = 15;
inline constexpr std::uint32_t kAttrType = 20;
inline constexpr std::uint32_t kAttrRefAttrName = 21;
inline constexpr std::uint32_t kAttrSparseTensor = 22;
inline constexpr std::uint32_t kAttrSparseTensors = 23;
// AttributeProto.AttributeType.
enum class AttributeType : std::uint8_t {
  kUndefined = 0,
  kFloat = 1,
  kInt = 2,
  kString = 3,
  kTensor = 4,
  kGraph = 5,
  kFloats = 6,
  kInts = 7,
  kStrings = 8,
  kTensors = 9,
  kGraphs = 10,
  kSparseTensor = 11,
  kSparseTensors = 12,
  kTypeProto = 13,
  kTypeProtos = 14,
};
// ValueInfoProto / TypeProto / TensorShapeProto.
inline constexpr std::uint32_t kValueInfoName = 1;
inline constexpr std::uint32_t kValueInfoType = 2;
inline constexpr std::uint32_t kTypeTensor = 1;
inline constexpr std::uint32_t kTensorTypeElem = 1;
inline constexpr std::uint32_t kTensorTypeShape = 2;
inline constexpr std::uint32_t kShapeDim = 1;
inline constexpr std::uint32_t kDimValue = 1;
inline constexpr std::uint32_t kDimParam = 2;
// TensorProto.
inline constexpr std::uint32_t kTensorDims = 1;
inline constexpr std::uint32_t kTensorDataType = 2;
inline constexpr std::uint32_t kTensorSegment = 3;
inline constexpr std::uint32_t kTensorFloatData = 4;
inline constexpr std::uint32_t kTensorInt32Data = 5;
inline constexpr std::uint32_t kTensorStringData = 6;
inline constexpr std::uint32_t kTensorInt64Data = 7;
inline constexpr std::uint32_t kTensorName = 8;
inline constexpr std::uint32_t kTensorRawData = 9;
inline constexpr std::uint32_t kTensorDoubleData = 10;
inline constexpr std::uint32_t kTensorUint64Data = 11;
inline constexpr std::uint32_t kTensorExternalData = 13;
inline constexpr std::uint32_t kTensorDataLocation = 14;
inline constexpr std::uint64_t kDataLocationExternal = 1;
// SparseTensorProto.
inline constexpr std::uint32_t kSparseValues = 1;
inline constexpr std::uint32_t kSparseIndices = 2;
// TrainingInfoProto.
inline constexpr std::uint32_t kTrainingInitialization = 1;
inline constexpr std::uint32_t kTrainingAlgorithm = 2;
// FunctionProto.
inline constexpr std::uint32_t kFunctionName = 1;
inline constexpr std::uint32_t kFunctionInput = 4;
inline constexpr std::uint32_t kFunctionOutput = 5;
inline constexpr std::uint32_t kFunctionAttribute = 6;
inline constexpr std::uint32_t kFunctionNode = 7;
inline constexpr std::uint32_t kFunctionOpsetImport = 9;
inline constexpr std::uint32_t kFunctionDomain = 10;
inline constexpr std::uint32_t kFunctionAttributeProto = 11;

// TensorProto.DataType values without an Encoding (STRING, UINT2, INT2) and
// unknown values map to nullopt.
std::optional<Encoding> encoding_of(std::uint64_t data_type);

// Bytes of `elements` densely packed elements; sub-byte encodings pack
// across the whole tensor and round up, as the ONNX raw_data rules state.
Result<std::uint64_t> dense_bytes(Encoding encoding, std::uint64_t elements,
                                  Stage stage, const std::string& file);

// The package path named by an external-data `location`, which is relative
// to the directory of the model file. Nullopt when the location is not a safe
// relative path.
std::optional<std::string> resolve_location(std::string_view model_path,
                                            std::string_view location);

}  // namespace metallm::models::formats::onnx

#endif  // METALLM_SRC_MODELS_FORMATS_ONNX_ONNX_INTERNAL_HPP_
