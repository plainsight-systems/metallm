#ifndef METALLM_SRC_MODELS_FORMATS_COREML_COREML_INTERNAL_HPP_
#define METALLM_SRC_MODELS_FORMATS_COREML_COREML_INTERNAL_HPP_

// Shared definitions of the Core ML reader. Field numbers follow
// mlmodel/format/{Model,FeatureTypes,MIL}.proto, the MIL blob storage format
// follows mlmodel/src/MILBlob/Blob/{StorageFormat,BlobDataType}.hpp, and the
// package manifest follows modelpackage/src/ModelPackage.cpp, all at
// apple/coremltools a207b1a3452eafe02f2d870f486287834af2c82d.

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "core/protobuf.hpp"
#include "metallm/models/artifact.hpp"
#include "models/formats/reader.hpp"

namespace metallm::models::formats::coreml {

// Model.
inline constexpr std::uint32_t kModelSpecificationVersion = 1;
inline constexpr std::uint32_t kModelDescription = 2;
inline constexpr std::uint32_t kModelMlProgram = 502;
inline constexpr std::uint32_t kModelFirstTypeField = 200;
// ModelDescription.
inline constexpr std::uint32_t kDescriptionInput = 1;
inline constexpr std::uint32_t kDescriptionOutput = 10;
inline constexpr std::uint32_t kDescriptionState = 13;
inline constexpr std::uint32_t kDescriptionFunctions = 20;
inline constexpr std::uint32_t kDescriptionDefaultFunction = 21;
inline constexpr std::uint32_t kDescriptionMetadata = 100;
// FunctionDescription.
inline constexpr std::uint32_t kFunctionDescriptionName = 1;
inline constexpr std::uint32_t kFunctionDescriptionInput = 2;
inline constexpr std::uint32_t kFunctionDescriptionOutput = 3;
inline constexpr std::uint32_t kFunctionDescriptionState = 6;
// Metadata.
inline constexpr std::uint32_t kMetadataShortDescription = 1;
inline constexpr std::uint32_t kMetadataVersionString = 2;
inline constexpr std::uint32_t kMetadataAuthor = 3;
inline constexpr std::uint32_t kMetadataLicense = 4;
inline constexpr std::uint32_t kMetadataUserDefined = 100;
// Protobuf map entries.
inline constexpr std::uint32_t kMapKey = 1;
inline constexpr std::uint32_t kMapValue = 2;
// FeatureDescription / FeatureType.
inline constexpr std::uint32_t kFeatureName = 1;
inline constexpr std::uint32_t kFeatureType = 3;
inline constexpr std::uint32_t kTypeInt64 = 1;
inline constexpr std::uint32_t kTypeDouble = 2;
inline constexpr std::uint32_t kTypeString = 3;
inline constexpr std::uint32_t kTypeImage = 4;
inline constexpr std::uint32_t kTypeMultiArray = 5;
inline constexpr std::uint32_t kTypeDictionary = 6;
inline constexpr std::uint32_t kTypeSequence = 7;
inline constexpr std::uint32_t kTypeState = 8;
inline constexpr std::uint32_t kImageWidth = 1;
inline constexpr std::uint32_t kImageHeight = 2;
inline constexpr std::uint32_t kArrayShape = 1;
inline constexpr std::uint32_t kArrayDataType = 2;
inline constexpr std::uint32_t kStateArrayType = 1;

// MIL Program / Function / Block / Operation.
inline constexpr std::uint32_t kProgramVersion = 1;
inline constexpr std::uint32_t kProgramFunctions = 2;
inline constexpr std::uint32_t kFunctionInputs = 1;
inline constexpr std::uint32_t kFunctionOpset = 2;
inline constexpr std::uint32_t kFunctionBlockSpecializations = 3;
inline constexpr std::uint32_t kBlockInputs = 1;
inline constexpr std::uint32_t kBlockOutputs = 2;
inline constexpr std::uint32_t kBlockOperations = 3;
inline constexpr std::uint32_t kOperationType = 1;
inline constexpr std::uint32_t kOperationInputs = 2;
inline constexpr std::uint32_t kOperationOutputs = 3;
inline constexpr std::uint32_t kOperationBlocks = 4;
inline constexpr std::uint32_t kOperationAttributes = 5;
inline constexpr std::uint32_t kArgumentArguments = 1;
inline constexpr std::uint32_t kBindingName = 1;
inline constexpr std::uint32_t kBindingValue = 2;
inline constexpr std::uint32_t kNamedValueTypeName = 1;
inline constexpr std::uint32_t kNamedValueTypeType = 2;
inline constexpr std::uint32_t kValueTypeTensor = 1;
inline constexpr std::uint32_t kTensorTypeDataType = 1;
inline constexpr std::uint32_t kTensorTypeRank = 2;
inline constexpr std::uint32_t kTensorTypeDimensions = 3;
inline constexpr std::uint32_t kDimensionConstant = 1;
inline constexpr std::uint32_t kDimensionUnknown = 2;
inline constexpr std::uint32_t kConstantDimensionSize = 1;
inline constexpr std::uint32_t kValueType = 2;
inline constexpr std::uint32_t kValueImmediate = 3;
inline constexpr std::uint32_t kValueBlobFile = 5;
inline constexpr std::uint32_t kImmediateTensor = 1;
inline constexpr std::uint32_t kBlobFileName = 1;
inline constexpr std::uint32_t kBlobOffset = 2;
inline constexpr std::uint32_t kTensorValueFloats = 1;
inline constexpr std::uint32_t kTensorValueInts = 2;
inline constexpr std::uint32_t kTensorValueBools = 3;
inline constexpr std::uint32_t kTensorValueStrings = 4;
inline constexpr std::uint32_t kTensorValueLongInts = 5;
inline constexpr std::uint32_t kTensorValueDoubles = 6;
inline constexpr std::uint32_t kTensorValueBytes = 7;
inline constexpr std::uint32_t kRepeatedValues = 1;

// MIL blob storage format (version 2).
inline constexpr std::uint64_t kBlobHeaderBytes = 64;
inline constexpr std::uint64_t kBlobMetadataBytes = 64;
inline constexpr std::uint32_t kBlobStorageVersion = 2;
inline constexpr std::uint32_t kBlobMetadataSentinel = 0xDEADBEEF;

// MIL DataType → Encoding; nullopt for STRING and the sub-byte unsigned
// types without an Encoding (UINT1, UINT2, UINT3, UINT6).
std::optional<Encoding> mil_encoding(std::uint64_t data_type);
// BlobDataType → Encoding, with the same exclusions.
std::optional<Encoding> blob_encoding(std::uint32_t data_type);
// ArrayFeatureType.ArrayDataType → Encoding.
std::optional<Encoding> array_encoding(std::uint64_t data_type);
// Model type oneof field number → name, e.g. 502 → "mlProgram".
std::string model_type_name(std::uint32_t field);

struct Specification {
  std::int64_t specification_version = 0;
  std::string model_type;
  std::vector<FeatureBinding> inputs;
  std::vector<FeatureBinding> outputs;
  std::vector<FeatureBinding> states;
  std::string default_function;  // Multifunction models only.
  std::optional<internal::ProtoField> ml_program;
};

// Parses a Model specification. Appends Core ML metadata entries.
Result<Specification> parse_specification(InspectionContext& context,
                                          std::uint32_t file_index,
                                          std::span<const std::byte> bytes,
                                          std::vector<MetadataEntry>& metadata);

// Converts an mlProgram into a GraphProgram (dialect "coreml-mil"). Blob
// file references resolve relative to `weights_base`, the directory of the
// model specification inside the artifact ("" for the artifact root).
Result<GraphProgram> parse_mil_program(InspectionContext& context,
                                       std::uint32_t file_index,
                                       const internal::ProtoField& program,
                                       std::string_view weights_base,
                                       std::string_view default_function);

// Package roots and standalone specifications named by package paths.
struct ProgramLocation {
  enum class Kind : std::uint8_t { kSpecification, kPackage, kCompiled };
  Kind kind;
  std::string root;  // The .mlmodel path or the package directory path.
};
std::optional<ProgramLocation> program_location(std::string_view path);

}  // namespace metallm::models::formats::coreml

#endif  // METALLM_SRC_MODELS_FORMATS_COREML_COREML_INTERNAL_HPP_
