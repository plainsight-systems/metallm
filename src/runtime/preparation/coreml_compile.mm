// Core ML compilation into the store's derived assets. Objective-C++ (ARC).

#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>
#include <sys/stat.h>
#include <sys/sysctl.h>

#include <algorithm>
#include <cerrno>
#include <string>
#include <utility>
#include <vector>

#include "core/bytes.hpp"
#include "core/errors.hpp"
#include "core/json.hpp"
#include "core/sha256.hpp"
#include "metallm/runtime/preparation.hpp"
#include "models/store/store_internal.hpp"

namespace metallm::runtime {

using internal::fail;

namespace {

constexpr Stage kStage = Stage::kPreparation;

std::string os_build() {
  char buffer[64] = {};
  std::size_t size = sizeof(buffer);
  if (::sysctlbyname("kern.osversion", buffer, &size, nullptr, 0) != 0) {
    return "unknown";
  }
  return std::string(buffer);
}

NSURL* file_url(const std::filesystem::path& path) {
  std::error_code ec;
  return [NSURL fileURLWithFileSystemRepresentation:path.c_str()
                                        isDirectory:std::filesystem::is_directory(path, ec)
                                      relativeToURL:nil];
}

// UTF-8 copy of a possibly nil string.
std::string utf8(NSString* text) {
  const char* bytes = text != nil ? text.UTF8String : nullptr;
  return bytes != nullptr ? std::string(bytes) : std::string();
}

std::string ns_error_text(NSError* error) {
  return error != nil ? utf8(error.localizedDescription) : std::string("unknown Core ML error");
}

// The package root inside the artifact: the .mlmodel file itself, or the
// .mlpackage / .mlmodelc directory containing the listed files.
std::optional<std::string> package_root(const models::ArtifactDescription& artifact,
                                        const models::FrameworkProgram& program) {
  for (const std::uint32_t index : program.files) {
    const std::string& path = artifact.manifest.files[index].path;
    for (const std::string_view suffix : {".mlpackage/", ".mlmodelc/"}) {
      if (const auto at = path.find(suffix); at != std::string::npos) {
        return path.substr(0, at + suffix.size() - 1);
      }
    }
    if (path.ends_with(".mlmodel")) {
      return path;
    }
  }
  return std::nullopt;
}

std::optional<Encoding> encoding_of(MLMultiArrayDataType type) {
  switch (type) {
    case MLMultiArrayDataTypeFloat16:
      return Encoding::kF16;
    case MLMultiArrayDataTypeFloat32:
      return Encoding::kF32;
    case MLMultiArrayDataTypeDouble:
      return Encoding::kF64;
    case MLMultiArrayDataTypeInt32:
      return Encoding::kI32;
    default:
      return std::nullopt;
  }
}

models::FeatureBinding binding_of(MLFeatureDescription* feature) {
  models::FeatureBinding binding{.name = utf8(feature.name),
                                 .kind = models::FeatureBinding::Kind::kDouble,
                                 .encoding = std::nullopt,
                                 .shape = std::nullopt};
  const auto shape_of = [](NSArray<NSNumber*>* dims) {
    std::vector<models::Dimension> shape;
    for (NSNumber* dim in dims) {
      shape.emplace_back(static_cast<std::uint64_t>(dim.unsignedLongLongValue));
    }
    return shape;
  };
  switch (feature.type) {
    case MLFeatureTypeMultiArray:
      binding.kind = models::FeatureBinding::Kind::kMultiArray;
      binding.encoding = encoding_of(feature.multiArrayConstraint.dataType);
      binding.shape = shape_of(feature.multiArrayConstraint.shape);
      break;
    case MLFeatureTypeImage:
      binding.kind = models::FeatureBinding::Kind::kImage;
      break;
    case MLFeatureTypeInt64:
      binding.kind = models::FeatureBinding::Kind::kInt64;
      break;
    case MLFeatureTypeDouble:
      binding.kind = models::FeatureBinding::Kind::kDouble;
      break;
    case MLFeatureTypeString:
      binding.kind = models::FeatureBinding::Kind::kString;
      break;
    case MLFeatureTypeDictionary:
      binding.kind = models::FeatureBinding::Kind::kDictionary;
      break;
    case MLFeatureTypeSequence:
      binding.kind = models::FeatureBinding::Kind::kSequence;
      break;
    case MLFeatureTypeState:
      binding.kind = models::FeatureBinding::Kind::kState;
      binding.encoding = encoding_of(feature.stateConstraint.dataType);
      binding.shape = shape_of(feature.stateConstraint.bufferShape);
      break;
    default:
      break;
  }
  return binding;
}

std::vector<models::FeatureBinding> bindings_of(
    NSDictionary<NSString*, MLFeatureDescription*>* features) {
  std::vector<models::FeatureBinding> bindings;
  for (NSString* name in features) {
    bindings.push_back(binding_of(features[name]));
  }
  std::sort(bindings.begin(), bindings.end(),
            [](const auto& a, const auto& b) { return a.name < b.name; });
  return bindings;
}

}  // namespace

Result<CompiledFrameworkProgram> prepare_framework_program(
    const models::ArtifactDescription& artifact, const models::ModelStore& store,
    const std::stop_token& stop) {
  @autoreleasepool {
    const models::FrameworkProgram* program = artifact.framework ? &*artifact.framework : nullptr;
    if (program == nullptr || program->framework != models::FrameworkProgram::Framework::kCoreMl) {
      return fail(kStage, ErrorCode::kInvalidArgument, "artifact has no Core ML program");
    }
    const auto root = package_root(artifact, *program);
    if (!root) {
      return fail(kStage, ErrorCode::kInvalidArgument, "Core ML program lists no package files");
    }
    auto lease = store.open_artifact(artifact.manifest.id);
    if (!lease) {
      return std::unexpected(internal::restage(lease.error(), kStage));
    }
    const std::filesystem::path source = lease->directory() / *root;
    std::filesystem::path compiled = source;

    if (program->form != models::FrameworkProgram::Form::kCompiled) {
      // Key: content digests of the package files and the OS build that
      // compiles them.
      using internal::JsonValue;
      std::vector<JsonValue> digests;
      for (const std::uint32_t index : program->files) {
        const auto& file = artifact.manifest.files[index];
        digests.push_back(
            JsonValue::make_array({JsonValue::make_string(file.path),
                                   JsonValue::make_string(internal::to_hex(file.content_digest))}));
      }
      const std::string key = internal::to_hex(
          internal::sha256(internal::as_bytes(internal::write_json(JsonValue::make_object({
              {"metallm_coreml_compile", JsonValue::make_unsigned(1)},
              {"files", JsonValue::make_array(std::move(digests))},
              {"os_build", JsonValue::make_string(os_build())},
          })))));
      const auto& store_state = *store.state();
      const auto destination = store_state.derived / key;
      compiled = destination / "model.mlmodelc";
      std::error_code ec;
      if (!std::filesystem::is_directory(compiled, ec)) {
        if (stop.stop_requested()) {
          return fail(kStage, ErrorCode::kCancelled, "preparation was cancelled");
        }
        NSError* error = nil;
        NSURL* source_url = file_url(source);
        NSURL* temporary = [MLModel compileModelAtURL:source_url error:&error];
        if (temporary == nil) {
          return fail(kStage, ErrorCode::kMalformed,
                      "Core ML compilation failed: " + ns_error_text(error), *root);
        }
        // Move the compiler's output into staging, then publish by rename.
        const std::filesystem::path produced(utf8(temporary.path));
        auto assembly =
            models::store_internal::create_staging_directory(store_state, "coreml-", kStage);
        if (!assembly) {
          std::filesystem::remove_all(produced, ec);
          return std::unexpected(assembly.error());
        }
        std::filesystem::rename(produced, assembly->path() / "model.mlmodelc", ec);
        if (ec) {
          std::filesystem::remove_all(produced, ec);
          return fail(kStage, ErrorCode::kIo, "cannot stage compiled Core ML model");
        }
        ::chmod(assembly->path().c_str(), 0755);
        if (::rename(assembly->path().c_str(), destination.c_str()) != 0) {
          const int code = errno;
          // Another preparation may have published the same key first.
          if (!std::filesystem::is_directory(compiled, ec)) {
            errno = code;
            return internal::errno_error(kStage, "publish compiled model", destination.string());
          }
        } else {
          assembly->release();
          if (auto synced = internal::sync_directory(store_state.derived, kStage); !synced) {
            return std::unexpected(synced.error());
          }
        }
      }
    }

    NSError* error = nil;
    NSURL* compiled_url = file_url(compiled);
    MLModel* model = [MLModel modelWithContentsOfURL:compiled_url error:&error];
    if (model == nil) {
      return fail(kStage, ErrorCode::kMalformed,
                  "Core ML cannot load the compiled model: " + ns_error_text(error), *root);
    }
    MLModelDescription* description = model.modelDescription;
    return CompiledFrameworkProgram{.source = *lease,
                                    .compiled_package = compiled,
                                    .inputs = bindings_of(description.inputDescriptionsByName),
                                    .outputs = bindings_of(description.outputDescriptionsByName),
                                    .states = bindings_of(description.stateDescriptionsByName)};
  }
}

}  // namespace metallm::runtime
