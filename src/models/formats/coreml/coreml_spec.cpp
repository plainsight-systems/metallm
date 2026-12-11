// Core ML model specification: version, model type, feature bindings and
// metadata. Field numbers: see coreml_internal.hpp.

#include <string>
#include <utility>
#include <vector>

#include "core/errors.hpp"
#include "models/formats/coreml/coreml_internal.hpp"
#include "models/formats/format_paths.hpp"
#include "models/formats/onnx/proto_fields.hpp"

namespace metallm::models::formats::coreml {

namespace {

using internal::ProtoField;
using internal::ProtoReader;
using WireType = ProtoField::WireType;

Result<ProtoReader> message(const ProtoReader& parent,
                            const ProtoField& field) {
  if (field.wire_type != WireType::kLengthDelimited) {
    return parent.malformed("field " + std::to_string(field.number) +
                            " is not a message");
  }
  return parent.nested(field);
}

// ArrayFeatureType: default shape and data type. Flexible shapes (enumerated
// or ranged) are described by their default shape.
Result<void> parse_array(const ProtoReader& parent, const ProtoField& field,
                         const ParseLimits& limits, FeatureBinding& binding) {
  auto r = message(parent, field);
  if (!r) {
    return std::unexpected(r.error());
  }
  std::vector<std::uint64_t> shape;
  while (!r->done()) {
    auto f = r->next();
    if (!f) {
      return std::unexpected(f.error());
    }
    if (f->number == kArrayShape) {
      if (auto ok =
              proto::append_varints(*r, *f, limits.max_array_elements, shape);
          !ok) {
        return ok;
      }
    } else if (f->number == kArrayDataType) {
      auto value = proto::varint_field(*r, *f);
      if (!value) {
        return std::unexpected(value.error());
      }
      binding.encoding = array_encoding(*value);
    }
  }
  if (!shape.empty()) {
    std::vector<Dimension> dims;
    dims.reserve(shape.size());
    for (const std::uint64_t extent : shape) {
      if (proto::signed_from_varint(extent) < 0) {
        return r->malformed("negative array dimension");
      }
      dims.emplace_back(extent);
    }
    binding.shape = std::move(dims);
  }
  return {};
}

Result<FeatureBinding> parse_feature(const ProtoReader& parent,
                                     const ProtoField& field,
                                     const ParseLimits& limits) {
  auto r = message(parent, field);
  if (!r) {
    return std::unexpected(r.error());
  }
  FeatureBinding binding{.name = {},
                         .kind = FeatureBinding::Kind::kMultiArray,
                         .encoding = std::nullopt,
                         .shape = std::nullopt};
  bool typed = false;
  while (!r->done()) {
    auto f = r->next();
    if (!f) {
      return std::unexpected(f.error());
    }
    if (f->number == kFeatureName) {
      auto name = proto::string_field(*r, *f, limits.max_string_bytes);
      if (!name) {
        return std::unexpected(name.error());
      }
      binding.name = std::move(*name);
      continue;
    }
    if (f->number != kFeatureType) {
      continue;
    }
    auto type = message(*r, *f);
    if (!type) {
      return std::unexpected(type.error());
    }
    while (!type->done()) {
      auto tf = type->next();
      if (!tf) {
        return std::unexpected(tf.error());
      }
      switch (tf->number) {
        case kTypeInt64:
          binding.kind = FeatureBinding::Kind::kInt64;
          typed = true;
          break;
        case kTypeDouble:
          binding.kind = FeatureBinding::Kind::kDouble;
          typed = true;
          break;
        case kTypeString:
          binding.kind = FeatureBinding::Kind::kString;
          typed = true;
          break;
        case kTypeDictionary:
          binding.kind = FeatureBinding::Kind::kDictionary;
          typed = true;
          break;
        case kTypeSequence:
          binding.kind = FeatureBinding::Kind::kSequence;
          typed = true;
          break;
        case kTypeImage: {
          binding.kind = FeatureBinding::Kind::kImage;
          typed = true;
          auto image = message(*type, *tf);
          if (!image) {
            return std::unexpected(image.error());
          }
          std::int64_t width = 0;
          std::int64_t height = 0;
          while (!image->done()) {
            auto imf = image->next();
            if (!imf) {
              return std::unexpected(imf.error());
            }
            if (imf->number == kImageWidth || imf->number == kImageHeight) {
              auto value = proto::varint_field(*image, *imf);
              if (!value) {
                return std::unexpected(value.error());
              }
              (imf->number == kImageWidth ? width : height) =
                  proto::signed_from_varint(*value);
            }
          }
          if (width > 0 && height > 0) {
            binding.shape =
                std::vector<Dimension>{static_cast<std::uint64_t>(height),
                                       static_cast<std::uint64_t>(width)};
          }
          break;
        }
        case kTypeMultiArray: {
          binding.kind = FeatureBinding::Kind::kMultiArray;
          typed = true;
          if (auto ok = parse_array(*type, *tf, limits, binding); !ok) {
            return std::unexpected(ok.error());
          }
          break;
        }
        case kTypeState: {
          binding.kind = FeatureBinding::Kind::kState;
          typed = true;
          auto state = message(*type, *tf);
          if (!state) {
            return std::unexpected(state.error());
          }
          while (!state->done()) {
            auto sf = state->next();
            if (!sf) {
              return std::unexpected(sf.error());
            }
            if (sf->number == kStateArrayType) {
              if (auto ok = parse_array(*state, *sf, limits, binding); !ok) {
                return std::unexpected(ok.error());
              }
            }
          }
          break;
        }
        default:
          break;  // isOptional and future fields.
      }
    }
  }
  if (!typed) {
    return r->malformed("feature " + binding.name + " has no type");
  }
  return binding;
}

struct Interface {
  std::vector<FeatureBinding> inputs;
  std::vector<FeatureBinding> outputs;
  std::vector<FeatureBinding> states;
};

Result<void> add_feature(const ProtoReader& r, const ProtoField& f,
                         const ParseLimits& limits,
                         std::vector<FeatureBinding>& list) {
  if (list.size() >= limits.max_array_elements) {
    return internal::fail(r.stage(), ErrorCode::kLimitExceeded,
                          "too many features", r.file());
  }
  auto feature = parse_feature(r, f, limits);
  if (!feature) {
    return std::unexpected(feature.error());
  }
  list.push_back(std::move(*feature));
  return {};
}

Result<std::pair<std::string, Interface>> parse_function_description(
    const ProtoReader& parent, const ProtoField& field,
    const ParseLimits& limits) {
  auto r = message(parent, field);
  if (!r) {
    return std::unexpected(r.error());
  }
  std::pair<std::string, Interface> function;
  while (!r->done()) {
    auto f = r->next();
    if (!f) {
      return std::unexpected(f.error());
    }
    Result<void> step{};
    switch (f->number) {
      case kFunctionDescriptionName: {
        auto name = proto::string_field(*r, *f, limits.max_string_bytes);
        if (!name) {
          return std::unexpected(name.error());
        }
        function.first = std::move(*name);
        break;
      }
      case kFunctionDescriptionInput:
        step = add_feature(*r, *f, limits, function.second.inputs);
        break;
      case kFunctionDescriptionOutput:
        step = add_feature(*r, *f, limits, function.second.outputs);
        break;
      case kFunctionDescriptionState:
        step = add_feature(*r, *f, limits, function.second.states);
        break;
      default:
        break;
    }
    if (!step) {
      return std::unexpected(step.error());
    }
  }
  return function;
}

Result<void> parse_metadata(const ProtoReader& parent, const ProtoField& field,
                            const ParseLimits& limits, std::uint32_t file_index,
                            std::vector<MetadataEntry>& metadata) {
  auto r = message(parent, field);
  if (!r) {
    return std::unexpected(r.error());
  }
  const auto add = [&](std::string key, std::string value) -> Result<void> {
    if (metadata.size() >= limits.max_metadata_entries) {
      return internal::fail(r->stage(), ErrorCode::kLimitExceeded,
                            "too many metadata entries", r->file());
    }
    metadata.push_back(
        MetadataEntry{.key = std::move(key),
                      .value = MetadataValue{std::move(value)},
                      .origin = MetadataEntry::Origin::kCoreMlMetadata,
                      .file_index = file_index});
    return {};
  };
  while (!r->done()) {
    auto f = r->next();
    if (!f) {
      return std::unexpected(f.error());
    }
    const char* key = nullptr;
    switch (f->number) {
      case kMetadataShortDescription:
        key = "shortDescription";
        break;
      case kMetadataVersionString:
        key = "versionString";
        break;
      case kMetadataAuthor:
        key = "author";
        break;
      case kMetadataLicense:
        key = "license";
        break;
      case kMetadataUserDefined: {
        auto entry = message(*r, *f);
        if (!entry) {
          return std::unexpected(entry.error());
        }
        std::string k;
        std::string v;
        while (!entry->done()) {
          auto ef = entry->next();
          if (!ef) {
            return std::unexpected(ef.error());
          }
          if (ef->number == kMapKey || ef->number == kMapValue) {
            auto text =
                proto::string_field(*entry, *ef, limits.max_string_bytes);
            if (!text) {
              return std::unexpected(text.error());
            }
            (ef->number == kMapKey ? k : v) = std::move(*text);
          }
        }
        if (auto ok = add("userDefined." + k, std::move(v)); !ok) {
          return ok;
        }
        continue;
      }
      default:
        continue;
    }
    auto text = proto::string_field(*r, *f, limits.max_string_bytes);
    if (!text) {
      return std::unexpected(text.error());
    }
    if (auto ok = add(key, std::move(*text)); !ok) {
      return ok;
    }
  }
  return {};
}

}  // namespace

std::optional<Encoding> mil_encoding(std::uint64_t data_type) {
  switch (data_type) {
    case 1:
      return Encoding::kBool;
    case 10:
      return Encoding::kF16;
    case 11:
      return Encoding::kF32;
    case 12:
      return Encoding::kF64;
    case 13:
      return Encoding::kBF16;
    case 21:
      return Encoding::kI8;
    case 22:
      return Encoding::kI16;
    case 23:
      return Encoding::kI32;
    case 24:
      return Encoding::kI64;
    case 25:
      return Encoding::kI4;
    case 31:
      return Encoding::kU8;
    case 32:
      return Encoding::kU16;
    case 33:
      return Encoding::kU32;
    case 34:
      return Encoding::kU64;
    case 35:
      return Encoding::kU4;
    case 40:  // FLOAT8E4M3FN
      return Encoding::kF8E4M3;
    case 41:
      return Encoding::kF8E5M2;
    default:
      return std::nullopt;
  }
}

std::optional<Encoding> blob_encoding(std::uint32_t data_type) {
  switch (data_type) {
    case 1:
      return Encoding::kF16;
    case 2:
      return Encoding::kF32;
    case 3:
      return Encoding::kU8;
    case 4:
      return Encoding::kI8;
    case 5:
      return Encoding::kBF16;
    case 6:
      return Encoding::kI16;
    case 7:
      return Encoding::kU16;
    case 8:
      return Encoding::kI4;
    case 11:
      return Encoding::kU4;
    case 14:
      return Encoding::kI32;
    case 15:
      return Encoding::kU32;
    case 16:  // Float8E4M3FN
      return Encoding::kF8E4M3;
    case 17:
      return Encoding::kF8E5M2;
    default:
      return std::nullopt;
  }
}

std::optional<Encoding> array_encoding(std::uint64_t data_type) {
  switch (data_type) {
    case 65568:
      return Encoding::kF32;
    case 65600:
      return Encoding::kF64;
    case 131104:
      return Encoding::kI32;
    case 131080:
      return Encoding::kI8;
    case 65552:
      return Encoding::kF16;
    default:
      return std::nullopt;
  }
}

std::string model_type_name(std::uint32_t field) {
  switch (field) {
    case 200:
      return "pipelineClassifier";
    case 201:
      return "pipelineRegressor";
    case 202:
      return "pipeline";
    case 300:
      return "glmRegressor";
    case 301:
      return "supportVectorRegressor";
    case 302:
      return "treeEnsembleRegressor";
    case 303:
      return "neuralNetworkRegressor";
    case 304:
      return "bayesianProbitRegressor";
    case 400:
      return "glmClassifier";
    case 401:
      return "supportVectorClassifier";
    case 402:
      return "treeEnsembleClassifier";
    case 403:
      return "neuralNetworkClassifier";
    case 404:
      return "kNearestNeighborsClassifier";
    case 500:
      return "neuralNetwork";
    case 501:
      return "itemSimilarityRecommender";
    case 502:
      return "mlProgram";
    case 555:
      return "customModel";
    case 556:
      return "linkedModel";
    case 560:
      return "classConfidenceThresholding";
    case 600:
      return "oneHotEncoder";
    case 601:
      return "imputer";
    case 602:
      return "featureVectorizer";
    case 603:
      return "dictVectorizer";
    case 604:
      return "scaler";
    case 606:
      return "categoricalMapping";
    case 607:
      return "normalizer";
    case 609:
      return "arrayFeatureExtractor";
    case 610:
      return "nonMaximumSuppression";
    case 900:
      return "identity";
    case 2000:
      return "textClassifier";
    case 2001:
      return "wordTagger";
    case 2002:
      return "visionFeaturePrint";
    case 2003:
      return "soundAnalysisPreprocessing";
    case 2004:
      return "gazetteer";
    case 2005:
      return "wordEmbedding";
    case 2006:
      return "audioFeaturePrint";
    case 3000:
      return "serializedModel";
    default:
      return {};
  }
}

Result<Specification> parse_specification(
    InspectionContext& context, std::uint32_t file_index,
    std::span<const std::byte> bytes, std::vector<MetadataEntry>& metadata) {
  const ParseLimits& limits = context.limits();
  const std::string& path = context.manifest().files[file_index].path;
  ProtoReader r(bytes, 0, Stage::kInspection, path);
  Specification spec;
  Interface top;
  std::vector<std::pair<std::string, Interface>> functions;
  std::optional<std::uint32_t> type_field;
  while (!r.done()) {
    auto f = r.next();
    if (!f) {
      return std::unexpected(f.error());
    }
    if (f->number == kModelSpecificationVersion) {
      auto value = proto::varint_field(r, *f);
      if (!value) {
        return std::unexpected(value.error());
      }
      spec.specification_version = proto::signed_from_varint(*value);
      continue;
    }
    if (f->number == kModelDescription) {
      auto d = message(r, *f);
      if (!d) {
        return std::unexpected(d.error());
      }
      while (!d->done()) {
        auto df = d->next();
        if (!df) {
          return std::unexpected(df.error());
        }
        Result<void> step{};
        switch (df->number) {
          case kDescriptionInput:
            step = add_feature(*d, *df, limits, top.inputs);
            break;
          case kDescriptionOutput:
            step = add_feature(*d, *df, limits, top.outputs);
            break;
          case kDescriptionState:
            step = add_feature(*d, *df, limits, top.states);
            break;
          case kDescriptionFunctions: {
            auto function = parse_function_description(*d, *df, limits);
            if (!function) {
              return std::unexpected(function.error());
            }
            functions.push_back(std::move(*function));
            break;
          }
          case kDescriptionDefaultFunction: {
            auto name = proto::string_field(*d, *df, limits.max_string_bytes);
            if (!name) {
              return std::unexpected(name.error());
            }
            spec.default_function = std::move(*name);
            break;
          }
          case kDescriptionMetadata:
            step = parse_metadata(*d, *df, limits, file_index, metadata);
            break;
          default:
            break;
        }
        if (!step) {
          return std::unexpected(step.error());
        }
      }
      continue;
    }
    if (f->number >= kModelFirstTypeField) {
      if (type_field) {
        return r.malformed("model has more than one type");
      }
      type_field = f->number;
      if (f->number == kModelMlProgram) {
        if (f->wire_type != WireType::kLengthDelimited) {
          return r.malformed("mlProgram is not a message");
        }
        spec.ml_program = *f;
      }
    }
  }
  if (!type_field) {
    return context.error(ErrorCode::kMalformed,
                         "model specification has no type", file_index);
  }
  spec.model_type = model_type_name(*type_field);
  if (spec.model_type.empty()) {
    return context.error(
        ErrorCode::kUnsupported,
        "unknown Core ML model type field " + std::to_string(*type_field),
        file_index);
  }
  if (functions.empty()) {
    spec.inputs = std::move(top.inputs);
    spec.outputs = std::move(top.outputs);
    spec.states = std::move(top.states);
    return spec;
  }
  // Multifunction model: bindings of the default function.
  if (spec.default_function.empty() && functions.size() == 1) {
    spec.default_function = functions.front().first;
  }
  for (auto& [name, interface] : functions) {
    if (name == spec.default_function) {
      spec.inputs = std::move(interface.inputs);
      spec.outputs = std::move(interface.outputs);
      spec.states = std::move(interface.states);
      return spec;
    }
  }
  return context.error(
      ErrorCode::kMalformed,
      "default function " + spec.default_function + " is not described",
      file_index);
}

std::optional<ProgramLocation> program_location(std::string_view path) {
  const std::string lowered = ascii_lower(path);
  struct Package {
    std::string_view suffix;
    ProgramLocation::Kind kind;
  };
  for (const Package package :
       {Package{".mlpackage", ProgramLocation::Kind::kPackage},
        Package{".mlmodelc", ProgramLocation::Kind::kCompiled}}) {
    const std::size_t inside = lowered.find(std::string(package.suffix) + "/");
    if (inside != std::string::npos) {
      return ProgramLocation{
          .kind = package.kind,
          .root = std::string(path.substr(0, inside + package.suffix.size()))};
    }
    if (lowered.ends_with(package.suffix)) {
      return ProgramLocation{.kind = package.kind, .root = std::string(path)};
    }
  }
  if (lowered.ends_with(".mlmodel")) {
    return ProgramLocation{.kind = ProgramLocation::Kind::kSpecification,
                           .root = std::string(path)};
  }
  return std::nullopt;
}

}  // namespace metallm::models::formats::coreml
