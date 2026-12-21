#include <dispatch/dispatch.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <bit>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "core/checked.hpp"
#include "core/errors.hpp"
#include "core/files.hpp"
#include "metal/metal_internal.hpp"
#include "metal/segment_benchmark.hpp"
#include "metallm/metal/runtime.hpp"

namespace metallm::metal {

namespace detail {

namespace {

std::string ns_error_detail(const NS::Error* err) {
  if (err == nullptr || err->localizedDescription() == nullptr ||
      err->localizedDescription()->utf8String() == nullptr) {
    return "unknown Metal error";
  }
  return err->localizedDescription()->utf8String();
}

}  // namespace

Result<void> validate_compiled_pipeline_limits(
    const MTL::ComputePipelineState& pso, const PipelineSpec& spec,
    const MTL::Device& device, Stage stage) {
  if (pso.maxTotalThreadsPerThreadgroup() < spec.threads_per_group) {
    return internal::fail(
        stage, ErrorCode::kUnsupported,
        "compiled pipeline '" + spec.entry_point +
            "' maxTotalThreadsPerThreadgroup (" +
            std::to_string(pso.maxTotalThreadsPerThreadgroup()) +
            ") is below required threads_per_group (" +
            std::to_string(spec.threads_per_group) + ")");
  }
  if (spec.multiple_of_execution_width &&
      (spec.threads_per_group % pso.threadExecutionWidth()) != 0U) {
    return internal::fail(stage, ErrorCode::kUnsupported,
                          "compiled pipeline '" + spec.entry_point +
                              "' threadExecutionWidth (" +
                              std::to_string(pso.threadExecutionWidth()) +
                              ") does not divide threads_per_group (" +
                              std::to_string(spec.threads_per_group) + ")");
  }
  if (pso.staticThreadgroupMemoryLength() >
      device.maxThreadgroupMemoryLength()) {
    return internal::fail(
        stage, ErrorCode::kUnsupported,
        "compiled pipeline '" + spec.entry_point +
            "' static threadgroup memory exceeds device limit");
  }
  return {};
}

Result<OwnedMtl<MTL::Library>> load_bundled_metallib(MTL::Device& device) {
  const std::span<const std::byte> bytes = embedded_metallib_bytes();
  if (bytes.empty()) {
    return internal::fail(
        Stage::kPreparation, ErrorCode::kNotFound,
        "bundled Metal kernel library is unavailable in this host-only build");
  }
  dispatch_data_t data = ::dispatch_data_create(
      bytes.data(), bytes.size(), nullptr, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
  if (data == nullptr) {
    return internal::fail(Stage::kPreparation, ErrorCode::kResourceExhausted,
                          "could not wrap embedded Metal library bytes");
  }
  NS::Error* ns_err = nullptr;
  auto lib = own_mtl(device.newLibrary(data, &ns_err));
  ::dispatch_release(data);
  if (!lib) {
    return internal::fail(Stage::kPreparation, ErrorCode::kIntegrity,
                          "failed to load bundled Metal kernel library: " +
                              ns_error_detail(ns_err));
  }
  return lib;
}

Result<OwnedMtl<MTL4::ComputePipelineDescriptor>> make_compute_pipeline_desc(
    const PipelineSpec& spec, MTL::Library* library) {
  auto lib_fn = own_mtl(MTL4::LibraryFunctionDescriptor::alloc()->init());
  if (!lib_fn) {
    return internal::fail(Stage::kPreparation, ErrorCode::kResourceExhausted,
                          "failed to allocate MTL4LibraryFunctionDescriptor");
  }
  lib_fn->setLibrary(library);
  lib_fn->setName(
      NS::String::string(spec.entry_point.c_str(), NS::UTF8StringEncoding));

  auto constants = own_mtl(MTL::FunctionConstantValues::alloc()->init());
  if (!constants) {
    return internal::fail(Stage::kPreparation, ErrorCode::kResourceExhausted,
                          "failed to allocate MTLFunctionConstantValues");
  }
  constants->setConstantValue(&spec.hidden_size, MTL::DataTypeUInt,
                              kFcHiddenSize);
  constants->setConstantValue(&spec.threads_per_group, MTL::DataTypeUInt,
                              kFcThreadsPerGroup);

  auto spec_fn = own_mtl(MTL4::SpecializedFunctionDescriptor::alloc()->init());
  if (!spec_fn) {
    return internal::fail(
        Stage::kPreparation, ErrorCode::kResourceExhausted,
        "failed to allocate MTL4SpecializedFunctionDescriptor");
  }
  spec_fn->setFunctionDescriptor(lib_fn.get());
  spec_fn->setConstantValues(constants.get());

  auto pipe_desc = own_mtl(MTL4::ComputePipelineDescriptor::alloc()->init());
  if (!pipe_desc) {
    return internal::fail(Stage::kPreparation, ErrorCode::kResourceExhausted,
                          "failed to allocate MTL4ComputePipelineDescriptor");
  }
  pipe_desc->setComputeFunctionDescriptor(spec_fn.get());
  pipe_desc->setMaxTotalThreadsPerThreadgroup(spec.threads_per_group);
  pipe_desc->setThreadGroupSizeIsMultipleOfThreadExecutionWidth(
      spec.multiple_of_execution_width);
  return pipe_desc;
}

}  // namespace detail

namespace {

using detail::kBindingAbiVersion;
using detail::kImplementationVersion;
using detail::MetalDispatchProgram;
using detail::own_mtl;
using detail::OwnedMtl;
using detail::PipelineSpec;
using detail::PreparedMetalProgramAsset;
using detail::SegmentExecutionMode;

std::string build_impl_id(const MetalExecutionOptions& options,
                          SegmentExecutionMode seg_mode) {
  if (seg_mode == SegmentExecutionMode::kBenchmarkSegment) {
    return "metal4-bench-qwen3-embed-norm0-" +
           std::string(kernel_selection_mode_name(options.selection_mode));
  }
#ifdef METALLM_DIAGNOSTICS
  if (seg_mode == SegmentExecutionMode::kDiagnosticSegment) {
    return "metal4-diag-qwen3-embed-norm0-" +
           std::string(kernel_selection_mode_name(options.selection_mode));
  }
#endif
  return "metal4";
}

// File identity used to scope verified pipeline-asset reuse strictly to the
// exact unchanged manifest and archive files on disk.
struct FileIdentity {
  std::uint64_t dev = 0;
  std::uint64_t ino = 0;
  std::uint64_t size = 0;
  std::int64_t mtime_sec = 0;
  std::int64_t mtime_nsec = 0;
  friend bool operator==(const FileIdentity&, const FileIdentity&) = default;
};

std::optional<FileIdentity> stat_regular_file(
    const std::filesystem::path& path) noexcept {
  struct stat st{};
  if (::stat(path.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) {
    return std::nullopt;
  }
  return FileIdentity{
      .dev = static_cast<std::uint64_t>(st.st_dev),
      .ino = static_cast<std::uint64_t>(st.st_ino),
      .size = static_cast<std::uint64_t>(st.st_size),
      .mtime_sec = static_cast<std::int64_t>(st.st_mtimespec.tv_sec),
      .mtime_nsec = static_cast<std::int64_t>(st.st_mtimespec.tv_nsec),
  };
}

struct VerifiedAssetCacheKey {
  std::string asset_key;
  std::filesystem::path derived_root;
  FileIdentity manifest_file;
  FileIdentity archive_file;
  std::uint64_t device_registry_id = 0;
  models::ArtifactId artifact_id;
  models::ModelSelection selection;
  friend bool operator==(const VerifiedAssetCacheKey&,
                         const VerifiedAssetCacheKey&) = default;
};

// Opens an existing Metal 4 binary archive on disk, resolves and validates
// every required pipeline WITHOUT invoking `MTL4::Compiler` or mutating disk,
// and returns the reusable bound `PreparedMetalProgramAsset`.
Result<std::shared_ptr<const PreparedMetalProgramAsset>>
load_and_verify_archive_asset(std::string asset_key, MetalDispatchProgram prog,
                              const std::filesystem::path& archive_path,
                              MTL::Device& device, MTL::Library* library,
                              const std::stop_token& stop, Stage stage) {
  const auto pool = own_mtl(NS::AutoreleasePool::alloc()->init());
  const NS::String* ns_path =
      NS::String::string(archive_path.c_str(), NS::UTF8StringEncoding);
  const NS::URL* url = NS::URL::fileURLWithPath(ns_path);
  NS::Error* ns_err = nullptr;
  auto archive = own_mtl(device.newArchive(url, &ns_err));
  if (!archive) {
    std::string msg = "failed to open Metal 4 pipeline archive";
    if (ns_err != nullptr && ns_err->localizedDescription() != nullptr) {
      msg += ": ";
      msg += ns_err->localizedDescription()->utf8String();
    }
    return internal::fail(stage, ErrorCode::kIntegrity, std::move(msg),
                          archive_path.string());
  }

  std::vector<OwnedMtl<MTL::ComputePipelineState>> bound_pipelines;
  bound_pipelines.reserve(prog.pipelines.size());
  for (const PipelineSpec& spec : prog.pipelines) {
    if (stop.stop_requested()) {
      return internal::fail(stage, ErrorCode::kCancelled,
                            "Metal 4 pipeline binding was cancelled");
    }
    auto desc = detail::make_compute_pipeline_desc(spec, library);
    if (!desc) {
      return std::unexpected(internal::restage(desc.error(), stage));
    }
    ns_err = nullptr;
    auto pso = own_mtl(archive->newComputePipelineState(desc->get(), &ns_err));
    if (!pso) {
      std::string msg = "Metal 4 archive miss or incompatible pipeline '" +
                        spec.entry_point + "'";
      if (ns_err != nullptr && ns_err->localizedDescription() != nullptr) {
        msg += ": ";
        msg += ns_err->localizedDescription()->utf8String();
      }
      return internal::fail(stage, ErrorCode::kIntegrity, std::move(msg),
                            archive_path.string());
    }
    if (auto ok = detail::validate_compiled_pipeline_limits(*pso, spec, device,
                                                            stage);
        !ok) {
      return std::unexpected(ok.error());
    }
    bound_pipelines.push_back(std::move(pso));
  }

  return std::make_shared<PreparedMetalProgramAsset>(
      std::move(asset_key), std::move(prog), std::move(archive),
      std::move(bound_pipelines));
}

bool archive_has_all_pipelines(const std::filesystem::path& archive_path,
                               const std::vector<PipelineSpec>& pipelines,
                               MTL::Device& device, MTL::Library* library) {
  if (!stat_regular_file(archive_path).has_value()) {
    return false;
  }
  MetalDispatchProgram tmp;
  tmp.pipelines = pipelines;
  auto loaded = load_and_verify_archive_asset(
      "verify", std::move(tmp), archive_path, device, library,
      std::stop_token{}, Stage::kPlanning);
  return loaded.has_value();
}

bool manifest_matches_program(const std::filesystem::path& manifest_path,
                              const MetalDispatchProgram& expected) {
  std::error_code ec;
  if (!std::filesystem::is_regular_file(manifest_path, ec) || ec) {
    return false;
  }
  auto text = internal::read_file(manifest_path, 4U << 20U, Stage::kPlanning);
  if (!text) {
    return false;
  }
  auto parsed = detail::parse_dispatch_program(*text, manifest_path.string());
  if (!parsed) {
    return false;
  }
  return parsed->program_key == expected.program_key &&
         parsed->archive_key == expected.archive_key &&
         parsed->archive_relpath == expected.archive_relpath &&
         parsed->shader_library_sha256 == expected.shader_library_sha256 &&
         parsed->binding_abi_version == expected.binding_abi_version &&
         parsed->resolved_mode == expected.resolved_mode &&
         parsed->segment_mode == expected.segment_mode &&
         parsed->hidden_size == expected.hidden_size &&
         parsed->vocab_size == expected.vocab_size &&
         parsed->max_batch_tokens == expected.max_batch_tokens &&
         parsed->max_in_flight_submissions ==
             expected.max_in_flight_submissions &&
         parsed->command_slots == expected.command_slots &&
         std::bit_cast<std::uint32_t>(parsed->epsilon) ==
             std::bit_cast<std::uint32_t>(expected.epsilon) &&
         parsed->embed_binding_index == expected.embed_binding_index &&
         parsed->norm_binding_index == expected.norm_binding_index &&
         parsed->pipelines.size() == expected.pipelines.size() &&
         parsed->dispatches.size() == expected.dispatches.size();
}

struct SelectionCacheKey {
  models::ArtifactId artifact_id;
  models::ModelSelection selection;
  std::uint64_t device_registry_id = 0;
  std::string os_build;
  std::uint32_t os_major = 0;
  std::uint32_t os_minor = 0;
  std::uint32_t max_sequences = 0;
  std::uint32_t max_batch_tokens = 0;
  std::uint64_t max_context_tokens = 0;
  friend bool operator==(const SelectionCacheKey&,
                         const SelectionCacheKey&) = default;
};

class MetalExecutionImplementation final
    : public runtime::ExecutionImplementation {
 public:
  MetalExecutionImplementation(MetalExecutionOptions options,
                               SegmentExecutionMode seg_mode)
      : options_(options),
        segment_mode_(seg_mode),
        id_(build_impl_id(options, seg_mode)) {}

  std::string_view id() const override { return id_; }
  std::uint32_t version() const override { return kImplementationVersion; }

  std::string backend_compatibility_key(
      const runtime::DeviceCapabilities& device) const override {
    int max_apple = 0;
    for (const int fam : device.apple_families) {
      max_apple = std::max(max_apple, fam);
    }
    const std::uint32_t slots =
        options_.command_slots == 0
            ? std::max<std::uint32_t>(2U, options_.max_in_flight_submissions)
            : options_.command_slots;
    std::string key(id_);
    key += "@v";
    key += std::to_string(kImplementationVersion);
    key += ":abi=";
    key += std::to_string(kBindingAbiVersion);
    key += ":mode=";
    key += kernel_selection_mode_name(options_.selection_mode);
    key += ":if=";
    key += std::to_string(options_.max_in_flight_submissions);
    key += ":slots=";
    key += std::to_string(slots);
    key += ":shader=";
    key += detail::embedded_metallib_sha256().substr(0, 16);
    key += ":os=";
    key += device.os_build.empty() ? "unknown-os" : device.os_build;
    key += ":os_version=";
    key += std::to_string(device.os_major_version);
    key += ".";
    key += std::to_string(device.os_minor_version);
    key += ":m4=";
    key += device.supports_metal4 ? "1" : "0";
    key += ":apple=";
    key += std::to_string(max_apple);
    return key;
  }

  Result<runtime::ExecutionRequirements> requirements(
      const models::ResolvedModel& model,
      const runtime::DeviceCapabilities& device) const override {
    // Validate hardware, model facts, logical graph, and coverage gate
    // WITHOUT fabricating a shape envelope. Shape- and concurrency-derived
    // costs are supplied once the real `ShapeEnvelope` is known via
    // `shape_costs()` and `scratch_schedule()`.
    auto facts =
        detail::validate_qwen3_segment_model(model, &device, segment_mode_);
    if (!facts) {
      return std::unexpected(facts.error());
    }

    runtime::ExecutionRequirements req;
    req.weights.reserve(model.bindings.size());
    for (std::uint32_t i = 0; i < model.bindings.size(); ++i) {
      req.weights.push_back(runtime::WeightPlacement{
          .binding = i,
          .auxiliary_name = std::nullopt,
          .kind = runtime::WeightPlacement::Kind::kSourceBytes,
      });
      for (const models::AuxiliaryTensorRef& aux :
           model.bindings[i].auxiliaries) {
        req.weights.push_back(runtime::WeightPlacement{
            .binding = i,
            .auxiliary_name = aux.name,
            .kind = runtime::WeightPlacement::Kind::kSourceBytes,
        });
      }
    }

    req.state.reserve(model.state.size());
    for (const models::StateSpec& st : model.state) {
      runtime::StateRequirement sr;
      sr.state_id = st.id;
      sr.owner_id = st.alias_of_state.value_or(st.id);
      sr.encoding = Encoding::kBF16;
      sr.alignment = 256;
      sr.fixed_metadata_bytes = 64;
      sr.alias_of_state_id = st.alias_of_state;
      if (const auto* kv =
              std::get_if<models::FullHistoryKvState>(&st.geometry)) {
        constexpr std::uint32_t kBlockTokens = 16;
        const std::uint64_t per_tok_elems =
            static_cast<std::uint64_t>(kv->key_value_heads) *
            (static_cast<std::uint64_t>(kv->key_dimension) +
             (kv->distinct_k_and_v
                  ? static_cast<std::uint64_t>(kv->value_dimension)
                  : 0ULL));
        const auto per_block =
            internal::checked_mul(per_tok_elems * 2ULL, kBlockTokens);
        if (!per_block) {
          return internal::fail(Stage::kPlanning, ErrorCode::kLimitExceeded,
                                "KV state block byte calculation overflow");
        }
        sr.retention = runtime::FullHistoryStateAllocation{
            .bytes_per_block = *per_block,
            .block_tokens = kBlockTokens,
        };
      } else {
        return internal::fail(
            Stage::kPlanning, ErrorCode::kUnsupported,
            "Metal 4 backend does not yet cover non-full-history state");
      }
      req.state.push_back(sr);
    }

    // Shape-dependent slot, pipeline, and capture costs are supplied by
    // `shape_costs()` once the real `ShapeEnvelope` is known.
    req.host_overhead_bytes = 0;
    req.transient_preparation_bytes = 0;
    req.costs_complete = true;
    return req;
  }

  Result<std::uint64_t> scratch_bytes(
      const models::ResolvedModel& model,
      const runtime::ShapeEnvelope& shape) const override {
    auto dev = runtime::query_default_device();
    if (!dev) {
      return std::unexpected(internal::restage(dev.error(), Stage::kPlanning));
    }
    auto sched =
        scratch_schedule(model, *dev, shape, runtime::ExecutionTarget::kMetal);
    if (!sched) {
      return std::unexpected(sched.error());
    }
    auto layout = runtime::plan_scratch_layout(*sched, dev->max_buffer_length);
    if (!layout) {
      return std::unexpected(layout.error());
    }
    return layout->total_metal_bytes;
  }

  Result<runtime::ScratchScheduleSpec> scratch_schedule(
      const models::ResolvedModel& model,
      const runtime::DeviceCapabilities& device,
      const runtime::ShapeEnvelope& shape,
      runtime::ExecutionTarget prefill_target) const override {
    if (prefill_target != runtime::ExecutionTarget::kMetal) {
      return internal::fail(Stage::kPlanning, ErrorCode::kUnsupported,
                            "Metal 4 implementation does not support ANE");
    }
    auto prog = select_once(model, device, shape);
    if (!prog) {
      return std::unexpected(prog.error());
    }
    return detail::build_scratch_schedule_from_program(**prog);
  }

  Result<runtime::ExecutionShapeCosts> shape_costs(
      const models::ResolvedModel& model,
      const runtime::DeviceCapabilities& device,
      const runtime::ShapeEnvelope& shape,
      runtime::ExecutionTarget prefill_target) const override {
    if (prefill_target != runtime::ExecutionTarget::kMetal) {
      return internal::fail(Stage::kPlanning, ErrorCode::kUnsupported,
                            "Metal 4 implementation does not support ANE");
    }
    auto prog = select_once(model, device, shape);
    if (!prog) {
      return std::unexpected(prog.error());
    }
    return detail::compute_shape_costs_from_program(**prog);
  }

  Result<bool> verify_program_assets(
      const models::ResolvedModel& model,
      const runtime::DeviceCapabilities& device,
      const runtime::ShapeEnvelope& shape,
      const runtime::ScratchLayoutPlan& scratch_layout,
      runtime::ExecutionTarget prefill_target,
      const std::filesystem::path& derived_root,
      std::span<const std::string> asset_keys) const override {
    if (prefill_target != runtime::ExecutionTarget::kMetal) {
      return false;
    }
    // Locate the persisted dispatch manifest from `asset_keys` WITHOUT
    // re-running kernel selection.
    std::string manifest_key;
    for (const std::string& k : asset_keys) {
      if (k.ends_with("/program.json") && internal::is_safe_relative_path(k)) {
        manifest_key = k;
        break;
      }
    }
    if (manifest_key.empty()) {
      return false;
    }
    const std::filesystem::path manifest_path = derived_root / manifest_key;
    const auto manifest_stat = stat_regular_file(manifest_path);
    if (!manifest_stat.has_value()) {
      return false;
    }
    auto text = internal::read_file(manifest_path, 4U << 20U, Stage::kPlanning);
    if (!text) {
      return false;
    }
    auto prog = detail::parse_dispatch_program(*text, manifest_path.string());
    if (!prog) {
      return false;
    }
    // Validate the persisted manifest directly against the live model,
    // installation, shape envelope, reconciled scratch layout, and options
    // WITHOUT running kernel selection.
    if (!detail::validate_persisted_dispatch_program(*prog, model, device,
                                                     shape, scratch_layout,
                                                     options_, segment_mode_)) {
      return false;
    }
    const std::string expected_manifest_key =
        "metal_programs/" + prog->program_key + "/program.json";
    if (manifest_key != expected_manifest_key ||
        !internal::is_safe_relative_path(prog->archive_relpath)) {
      return false;
    }
    const bool has_archive =
        std::find(asset_keys.begin(), asset_keys.end(),
                  prog->archive_relpath) != asset_keys.end();
    if (!has_archive) {
      return false;
    }
    const std::filesystem::path archive_path =
        derived_root / prog->archive_relpath;
    const auto archive_stat = stat_regular_file(archive_path);
    if (!archive_stat.has_value()) {
      return false;
    }

    const VerifiedAssetCacheKey vkey{
        .asset_key = manifest_key,
        .derived_root = derived_root,
        .manifest_file = *manifest_stat,
        .archive_file = *archive_stat,
        .device_registry_id = device.registry_id,
        .artifact_id = model.artifact.manifest.id,
        .selection = model.selection,
    };
    {
      const std::scoped_lock lock(cache_mutex_);
      if (verified_asset_key_.has_value() && *verified_asset_key_ == vkey &&
          verified_asset_) {
        return true;
      }
    }

    const auto pool = own_mtl(NS::AutoreleasePool::alloc()->init());
    auto mtl_device = own_mtl(MTL::CreateSystemDefaultDevice());
    if (!mtl_device || mtl_device->registryID() != device.registry_id) {
      return false;
    }
    auto library = detail::load_bundled_metallib(*mtl_device);
    if (!library) {
      return false;
    }
    auto bound = load_and_verify_archive_asset(
        manifest_key, std::move(*prog), archive_path, *mtl_device,
        library->get(), std::stop_token{}, Stage::kPlanning);
    if (!bound) {
      return false;
    }
    {
      const std::scoped_lock lock(cache_mutex_);
      verified_asset_key_ = vkey;
      verified_asset_ = std::move(*bound);
    }
    return true;
  }

  Result<std::vector<std::string>> prepare_program_assets(
      const models::ResolvedModel& model,
      const runtime::DeviceCapabilities& device,
      const runtime::ShapeEnvelope& shape,
      const runtime::ScratchLayoutPlan& scratch_layout,
      runtime::ExecutionTarget prefill_target,
      const std::filesystem::path& derived_root,
      const std::stop_token& stop) const override {
    if (stop.stop_requested()) {
      return internal::fail(Stage::kPlanning, ErrorCode::kCancelled,
                            "Metal 4 program preparation was cancelled");
    }
    if (prefill_target != runtime::ExecutionTarget::kMetal) {
      return internal::fail(Stage::kPlanning, ErrorCode::kUnsupported,
                            "Metal 4 implementation does not support ANE");
    }
    // Reuse the single cached kernel selection for `(model, device, shape)` and
    // finalize physical placements & inter-dispatch barriers strictly from the
    // planner's reconciled `scratch_layout` (ZERO second kernel selection!).
    auto selected = select_once(model, device, shape);
    if (!selected) {
      return std::unexpected(selected.error());
    }
    auto prog = detail::finalize_dispatch_program_layout(**selected, device,
                                                         scratch_layout);
    if (!prog) {
      return std::unexpected(prog.error());
    }

    // Invalidate any stale verified-asset cache entry before potentially
    // updating archive/manifest files on disk.
    {
      const std::scoped_lock lock(cache_mutex_);
      verified_asset_key_.reset();
      verified_asset_.reset();
    }

    const auto pool = own_mtl(NS::AutoreleasePool::alloc()->init());
    auto mtl_device = own_mtl(MTL::CreateSystemDefaultDevice());
    if (!mtl_device) {
      return internal::fail(Stage::kPlanning, ErrorCode::kNotFound,
                            "no Metal device available to specialize shaders");
    }
    if (mtl_device->registryID() != device.registry_id) {
      return internal::fail(
          Stage::kPlanning, ErrorCode::kInvalidArgument,
          "target DeviceCapabilities does not match live Metal device");
    }
    auto library = detail::load_bundled_metallib(*mtl_device);
    if (!library) {
      return std::unexpected(
          internal::restage(library.error(), Stage::kPlanning));
    }

    const std::string program_rel = "metal_programs/" + prog->program_key;
    const std::string manifest_key = program_rel + "/program.json";
    const std::filesystem::path program_dir = derived_root / program_rel;
    const std::filesystem::path manifest_path = program_dir / "program.json";
    const std::filesystem::path archive_final =
        derived_root / prog->archive_relpath;
    const std::filesystem::path archive_dir = archive_final.parent_path();

    // 1. Reuse the compiled Metal 4 pipeline archive whenever identical
    // specialized pipelines are already cached and healthy (even if epsilon,
    // batch size, or bindings changed!).
    std::error_code ec;
    if (!archive_has_all_pipelines(archive_final, prog->pipelines, *mtl_device,
                                   library->get())) {
      auto ser_desc =
          own_mtl(MTL4::PipelineDataSetSerializerDescriptor::alloc()->init());
      if (!ser_desc) {
        return internal::fail(
            Stage::kPlanning, ErrorCode::kResourceExhausted,
            "failed to allocate MTL4PipelineDataSetSerializerDescriptor");
      }
      ser_desc->setConfiguration(
          MTL4::PipelineDataSetSerializerConfigurationCaptureBinaries);
      auto serializer =
          own_mtl(mtl_device->newPipelineDataSetSerializer(ser_desc.get()));
      if (!serializer) {
        return internal::fail(Stage::kPlanning, ErrorCode::kResourceExhausted,
                              "failed to create MTL4PipelineDataSetSerializer");
      }

      auto comp_desc = own_mtl(MTL4::CompilerDescriptor::alloc()->init());
      if (!comp_desc) {
        return internal::fail(Stage::kPlanning, ErrorCode::kResourceExhausted,
                              "failed to allocate MTL4CompilerDescriptor");
      }
      comp_desc->setPipelineDataSetSerializer(serializer.get());
      NS::Error* ns_err = nullptr;
      auto compiler =
          own_mtl(mtl_device->newCompiler(comp_desc.get(), &ns_err));
      if (!compiler) {
        return internal::fail(Stage::kPlanning, ErrorCode::kIo,
                              "failed to create MTL4Compiler");
      }

      for (const PipelineSpec& spec : prog->pipelines) {
        if (stop.stop_requested()) {
          return internal::fail(
              Stage::kPlanning, ErrorCode::kCancelled,
              "Metal 4 pipeline specialization was cancelled");
        }
        auto pipe_desc =
            detail::make_compute_pipeline_desc(spec, library->get());
        if (!pipe_desc) {
          return std::unexpected(
              internal::restage(pipe_desc.error(), Stage::kPlanning));
        }
        ns_err = nullptr;
        auto pso = own_mtl(compiler->newComputePipelineState(pipe_desc->get(),
                                                             nullptr, &ns_err));
        if (!pso) {
          std::string msg = "Metal 4 compiler failed to specialize '" +
                            spec.entry_point + "'";
          if (ns_err != nullptr && ns_err->localizedDescription() != nullptr) {
            msg += ": ";
            msg += ns_err->localizedDescription()->utf8String();
          }
          return internal::fail(Stage::kPlanning, ErrorCode::kIntegrity,
                                std::move(msg));
        }
        if (auto ok = detail::validate_compiled_pipeline_limits(
                *pso, spec, *mtl_device, Stage::kPlanning);
            !ok) {
          return std::unexpected(ok.error());
        }
      }

      std::filesystem::create_directories(archive_dir, ec);
      if (ec) {
        return internal::fail(Stage::kPlanning, ErrorCode::kIo,
                              "could not create Metal archive directory",
                              archive_dir.string());
      }

      // Stage to a unique `.mtlarc` file and rename atomically into place so
      // live open inodes remain valid and partial writes are never visible.
      const std::filesystem::path archive_tmp =
          archive_dir /
          ("tmp." + std::to_string(static_cast<std::uint64_t>(::getpid())) +
           ".pipelines.mtlarc");
      std::filesystem::remove(archive_tmp, ec);

      const NS::String* ns_tmp =
          NS::String::string(archive_tmp.c_str(), NS::UTF8StringEncoding);
      const NS::URL* tmp_url = NS::URL::fileURLWithPath(ns_tmp);
      ns_err = nullptr;
      if (!serializer->serializeAsArchiveAndFlushToURL(tmp_url, &ns_err)) {
        std::filesystem::remove(archive_tmp, ec);
        std::string msg = "failed to serialize Metal 4 pipeline archive";
        if (ns_err != nullptr && ns_err->localizedDescription() != nullptr) {
          msg += ": ";
          msg += ns_err->localizedDescription()->utf8String();
        }
        return internal::fail(Stage::kPlanning, ErrorCode::kIo, std::move(msg),
                              archive_final.string());
      }
      if (::rename(archive_tmp.c_str(), archive_final.c_str()) != 0) {
        const int err = errno;
        std::filesystem::remove(archive_tmp, ec);
        return internal::fail(Stage::kPlanning, ErrorCode::kIo,
                              "failed to publish Metal 4 pipeline archive: " +
                                  std::string(std::strerror(err)),
                              archive_final.string());
      }
      if (auto synced = internal::sync_directory(archive_dir, Stage::kPlanning);
          !synced) {
        return std::unexpected(synced.error());
      }
    }

    // 2. Publish the model- and layout-specific dispatch manifest atomically
    // if missing or outdated.
    if (!manifest_matches_program(manifest_path, *prog)) {
      std::filesystem::create_directories(program_dir, ec);
      if (ec) {
        return internal::fail(Stage::kPlanning, ErrorCode::kIo,
                              "could not create Metal program asset directory",
                              program_dir.string());
      }
      if (auto wr = internal::write_file_atomic(
              manifest_path, detail::serialize_dispatch_program(*prog),
              Stage::kPlanning);
          !wr) {
        return std::unexpected(wr.error());
      }
      if (auto synced = internal::sync_directory(program_dir, Stage::kPlanning);
          !synced) {
        return std::unexpected(synced.error());
      }
    }

    return std::vector<std::string>{manifest_key, prog->archive_relpath};
  }

  Result<std::shared_ptr<const runtime::PreparedProgramAsset>>
  bind_program_asset(const models::ResolvedModel& model,
                     const std::filesystem::path& derived_root,
                     std::string_view asset_key,
                     const std::stop_token& stop) const override {
    if (stop.stop_requested()) {
      return internal::fail(Stage::kPreparation, ErrorCode::kCancelled,
                            "Metal 4 program asset binding was cancelled");
    }
    if (!internal::is_safe_relative_path(asset_key)) {
      return internal::fail(Stage::kPreparation, ErrorCode::kInvalidArgument,
                            "invalid Metal program asset key",
                            std::string(asset_key));
    }

    const std::filesystem::path asset_path =
        derived_root / std::string(asset_key);
    if (asset_key.ends_with(".mtlarc")) {
      std::error_code ec;
      if (!std::filesystem::is_regular_file(asset_path, ec) || ec) {
        return internal::fail(Stage::kPreparation, ErrorCode::kNotFound,
                              "persisted Metal 4 pipeline archive is missing",
                              asset_path.string());
      }
      class ArchivePresenceAsset final : public runtime::PreparedProgramAsset {
       public:
        explicit ArchivePresenceAsset(std::string key) : key_(std::move(key)) {}
        std::string_view asset_key() const override { return key_; }

       private:
        std::string key_;
      };
      return std::make_shared<ArchivePresenceAsset>(std::string(asset_key));
    }

    const std::filesystem::path manifest_path =
        asset_key.ends_with("/program.json") ? asset_path
                                             : (asset_path / "program.json");

    // Fast path: reuse verified `PreparedMetalProgramAsset` created during
    // `verify_program_assets()` when the exact manifest/archive files, model,
    // and live device match (zero duplicate archive opens or PSO builds).
    const auto manifest_stat = stat_regular_file(manifest_path);
    if (manifest_stat.has_value()) {
      const auto pool = own_mtl(NS::AutoreleasePool::alloc()->init());
      auto live_dev = own_mtl(MTL::CreateSystemDefaultDevice());
      if (live_dev) {
        const std::scoped_lock lock(cache_mutex_);
        if (verified_asset_key_.has_value() && verified_asset_ &&
            verified_asset_key_->asset_key == asset_key &&
            verified_asset_key_->derived_root == derived_root &&
            verified_asset_key_->manifest_file == *manifest_stat &&
            verified_asset_key_->device_registry_id == live_dev->registryID() &&
            verified_asset_key_->artifact_id == model.artifact.manifest.id &&
            verified_asset_key_->selection == model.selection) {
          const std::filesystem::path cached_arc =
              derived_root / verified_asset_->program().archive_relpath;
          const auto arc_stat = stat_regular_file(cached_arc);
          if (arc_stat.has_value() &&
              *arc_stat == verified_asset_key_->archive_file) {
            return verified_asset_;
          }
        }
      }
    }

    auto text =
        internal::read_file(manifest_path, 4U << 20U, Stage::kPreparation);
    if (!text) {
      return std::unexpected(text.error());
    }
    auto prog = detail::parse_dispatch_program(*text, manifest_path.string());
    if (!prog) {
      return std::unexpected(
          internal::restage(prog.error(), Stage::kPreparation));
    }
    if (prog->shader_library_sha256 != detail::embedded_metallib_sha256()) {
      return internal::fail(
          Stage::kPreparation, ErrorCode::kInconsistent,
          "persisted Metal dispatch program shader digest does not match "
          "bundled kernel library",
          manifest_path.string());
    }
    if (prog->binding_abi_version != kBindingAbiVersion) {
      return internal::fail(
          Stage::kPreparation, ErrorCode::kInconsistent,
          "persisted Metal dispatch program ABI version mismatch",
          manifest_path.string());
    }

    // Re-validate every model-specific fact against the live `ResolvedModel`
    // so an incompatible manifest can never silently run with stale epsilon or
    // binding indices.
    auto model_facts = detail::validate_qwen3_segment_model(model, nullptr,
                                                            prog->segment_mode);
    if (!model_facts) {
      return std::unexpected(
          internal::restage(model_facts.error(), Stage::kPreparation));
    }
    if (prog->hidden_size != model_facts->hidden_size ||
        prog->vocab_size != model_facts->vocab_size ||
        prog->embed_binding_index != model_facts->embed_binding_index ||
        prog->norm_binding_index != model_facts->norm_binding_index ||
        std::bit_cast<std::uint32_t>(prog->epsilon) !=
            std::bit_cast<std::uint32_t>(model_facts->epsilon)) {
      return internal::fail(
          Stage::kPreparation, ErrorCode::kInconsistent,
          "persisted Metal dispatch program model facts (geometry, epsilon, or "
          "weight bindings) do not match resolved model",
          manifest_path.string());
    }
    if (!internal::is_safe_relative_path(prog->archive_relpath)) {
      return internal::fail(Stage::kPreparation, ErrorCode::kIntegrity,
                            "invalid archive path in dispatch program",
                            manifest_path.string());
    }

    const std::filesystem::path archive_path =
        derived_root / prog->archive_relpath;
    const auto archive_stat = stat_regular_file(archive_path);
    if (!archive_stat.has_value()) {
      return internal::fail(Stage::kPreparation, ErrorCode::kNotFound,
                            "persisted Metal 4 pipeline archive is missing",
                            archive_path.string());
    }

    const auto pool = own_mtl(NS::AutoreleasePool::alloc()->init());
    auto mtl_device = own_mtl(MTL::CreateSystemDefaultDevice());
    if (!mtl_device) {
      return internal::fail(
          Stage::kPreparation, ErrorCode::kNotFound,
          "no Metal device available to bind pipeline archive");
    }
    auto library = detail::load_bundled_metallib(*mtl_device);
    if (!library) {
      return std::unexpected(library.error());
    }

    auto bound = load_and_verify_archive_asset(
        std::string(asset_key), std::move(*prog), archive_path, *mtl_device,
        library->get(), stop, Stage::kPreparation);
    if (!bound) {
      return std::unexpected(bound.error());
    }
    if (manifest_stat.has_value()) {
      const std::scoped_lock lock(cache_mutex_);
      verified_asset_key_ = VerifiedAssetCacheKey{
          .asset_key = std::string(asset_key),
          .derived_root = derived_root,
          .manifest_file = *manifest_stat,
          .archive_file = *archive_stat,
          .device_registry_id = mtl_device->registryID(),
          .artifact_id = model.artifact.manifest.id,
          .selection = model.selection,
      };
      verified_asset_ = *bound;
    }
    return *bound;
  }

  Result<void> transform(const models::ResolvedModel& /*model*/,
                         const runtime::TransformOutputSpec& /*output*/,
                         std::span<const runtime::NamedInputView> /*inputs*/,
                         std::span<std::byte> /*destination*/) const override {
    return internal::fail(Stage::kPreparation, ErrorCode::kUnsupported,
                          "Metal 4 BF16 path uses source bytes directly; no "
                          "weight transform is required");
  }

 private:
  // Selects the MetalDispatchProgram ONCE per `(model, device, shape)`
  // candidate and reuses it across `shape_costs()` and `scratch_schedule()`.
  Result<std::shared_ptr<const MetalDispatchProgram>> select_once(
      const models::ResolvedModel& model,
      const runtime::DeviceCapabilities& device,
      const runtime::ShapeEnvelope& shape) const {
    const SelectionCacheKey key{
        .artifact_id = model.artifact.manifest.id,
        .selection = model.selection,
        .device_registry_id = device.registry_id,
        .os_build = device.os_build,
        .os_major = device.os_major_version,
        .os_minor = device.os_minor_version,
        .max_sequences = shape.max_sequences,
        .max_batch_tokens = shape.max_batch_tokens,
        .max_context_tokens = shape.max_context_tokens,
    };
    {
      const std::scoped_lock lock(cache_mutex_);
      if (cached_key_.has_value() && *cached_key_ == key && cached_program_) {
        return cached_program_;
      }
    }
    auto selected = detail::select_metal_dispatch_program(
        model, device, shape, options_, segment_mode_);
    if (!selected) {
      return std::unexpected(selected.error());
    }
    auto ptr =
        std::make_shared<const MetalDispatchProgram>(std::move(*selected));
    {
      const std::scoped_lock lock(cache_mutex_);
      cached_key_ = key;
      cached_program_ = ptr;
    }
    return ptr;
  }

  MetalExecutionOptions options_;
  SegmentExecutionMode segment_mode_ = SegmentExecutionMode::kProduction;
  std::string id_;
  mutable std::mutex cache_mutex_;
  mutable std::optional<SelectionCacheKey> cached_key_;
  mutable std::shared_ptr<const MetalDispatchProgram> cached_program_;
  mutable std::optional<VerifiedAssetCacheKey> verified_asset_key_;
  mutable std::shared_ptr<const PreparedMetalProgramAsset> verified_asset_;
};

}  // namespace

std::shared_ptr<const runtime::ExecutionImplementation> make_metal_execution(
    MetalExecutionOptions options) {
  SegmentExecutionMode mode = SegmentExecutionMode::kProduction;
#ifdef METALLM_DIAGNOSTICS
  if (options.diagnostic_segment ==
      DiagnosticSegment::kQwen3EmbeddingAndLayer0InputNorm) {
    mode = SegmentExecutionMode::kDiagnosticSegment;
  }
#endif
  return std::make_shared<MetalExecutionImplementation>(options, mode);
}

namespace benchmark_internal {

std::shared_ptr<const runtime::ExecutionImplementation>
make_segment_benchmark_execution(MetalExecutionOptions options) {
  return std::make_shared<MetalExecutionImplementation>(
      options, SegmentExecutionMode::kBenchmarkSegment);
}

}  // namespace benchmark_internal

}  // namespace metallm::metal
