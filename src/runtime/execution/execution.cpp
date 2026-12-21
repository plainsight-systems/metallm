#include "metallm/runtime/execution.hpp"

#include <fcntl.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <unistd.h>

#include <Metal/Metal.hpp>
#include <array>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <utility>

#include "core/errors.hpp"
#include "core/files.hpp"

namespace metallm::runtime {

namespace {

// Releases a retained metal-cpp object.
template <class T>
struct Released {
  explicit Released(T* retained) : object(retained) {}
  T* object;
  ~Released() {
    if (object != nullptr) {
      object->release();
    }
  }
  Released(const Released&) = delete;
  Released& operator=(const Released&) = delete;
};

std::uint64_t query_unified_memory_bytes() {
  std::uint64_t memsize = 0;
  std::size_t length = sizeof(memsize);
  if (::sysctlbyname("hw.memsize", &memsize, &length, nullptr, 0) == 0 &&
      length == sizeof(memsize)) {
    return memsize;
  }
  return 0;
}

std::string query_os_build() {
  std::array<char, 128> buffer{};
  std::size_t length = buffer.size();
  if (::sysctlbyname("kern.osversion", buffer.data(), &length, nullptr, 0) ==
          0 &&
      length > 0) {
    if (buffer[length - 1] == '\0') {
      --length;
    }
    return std::string(buffer.data(), length);
  }
  return {};
}

std::uint32_t query_os_major_version() {
  std::array<char, 64> buffer{};
  std::size_t length = buffer.size();
  if (::sysctlbyname("kern.osproductversion", buffer.data(), &length, nullptr,
                     0) != 0 ||
      length == 0) {
    return 0;
  }
  std::uint32_t major = 0;
  for (std::size_t i = 0; i < length; ++i) {
    const char ch = buffer[i];
    if (ch >= '0' && ch <= '9') {
      major = major * 10U + static_cast<std::uint32_t>(ch - '0');
    } else {
      break;
    }
  }
  return major;
}

}  // namespace

Result<DeviceCapabilities> query_default_device() {
  const Released<MTL::Device> device{MTL::CreateSystemDefaultDevice()};
  if (device.object == nullptr) {
    return internal::fail(Stage::kPlanning, ErrorCode::kNotFound,
                          "no Metal device is available");
  }
  DeviceCapabilities capabilities;
  if (const NS::String* name = device.object->name(); name != nullptr) {
    capabilities.name = name->utf8String();
  }
  capabilities.registry_id = device.object->registryID();
  for (int family = 1; family <= 10; ++family) {
    if (device.object->supportsFamily(
            static_cast<MTL::GPUFamily>(MTL::GPUFamilyApple1 + family - 1))) {
      capabilities.apple_families.push_back(family);
    }
  }
  capabilities.unified_memory = device.object->hasUnifiedMemory();
  capabilities.max_buffer_length = device.object->maxBufferLength();
  capabilities.recommended_max_working_set =
      device.object->recommendedMaxWorkingSetSize();
  const auto page = ::sysconf(_SC_PAGESIZE);
  capabilities.page_size = page > 0 ? static_cast<std::uint64_t>(page) : 0;
  capabilities.unified_memory_bytes = query_unified_memory_bytes();
  capabilities.os_build = query_os_build();
  capabilities.os_major_version = query_os_major_version();
  if (capabilities.os_major_version >= 26U) {
    capabilities.supports_metal4 =
        device.object->supportsFamily(MTL::GPUFamilyMetal4);
  }
  capabilities.max_threadgroup_memory_length =
      device.object->maxThreadgroupMemoryLength();
  const MTL::Size max_tg = device.object->maxThreadsPerThreadgroup();
  capabilities.max_threads_per_threadgroup_x =
      static_cast<std::uint32_t>(max_tg.width);
  capabilities.max_threads_per_threadgroup_y =
      static_cast<std::uint32_t>(max_tg.height);
  capabilities.max_threads_per_threadgroup_z =
      static_cast<std::uint32_t>(max_tg.depth);
  return capabilities;
}

std::string_view ane_prefill_policy_name(AnePrefillPolicy policy) noexcept {
  switch (policy) {
    case AnePrefillPolicy::kAuto:
      return "auto";
    case AnePrefillPolicy::kEnabled:
      return "enabled";
    case AnePrefillPolicy::kDisabled:
      return "disabled";
  }
  return "auto";
}

std::optional<AnePrefillPolicy> parse_ane_prefill_policy(
    std::string_view text) noexcept {
  if (text == "auto") {
    return AnePrefillPolicy::kAuto;
  }
  if (text == "enabled") {
    return AnePrefillPolicy::kEnabled;
  }
  if (text == "disabled") {
    return AnePrefillPolicy::kDisabled;
  }
  return std::nullopt;
}

std::string_view execution_target_name(ExecutionTarget target) noexcept {
  switch (target) {
    case ExecutionTarget::kMetal:
      return "metal";
    case ExecutionTarget::kAne:
      return "ane";
  }
  return "metal";
}

std::string_view execution_phase_name(ExecutionPhase phase) noexcept {
  switch (phase) {
    case ExecutionPhase::kPrefill:
      return "prefill";
    case ExecutionPhase::kDecode:
      return "decode";
    case ExecutionPhase::kProjectAndSample:
      return "project_and_sample";
    case ExecutionPhase::kHandoff:
      return "handoff";
  }
  return "prefill";
}

std::string ExecutionImplementation::backend_compatibility_key(
    const DeviceCapabilities& device) const {
  std::string key(id());
  key += "@v";
  key += std::to_string(version());
  key += ':';
  key += device.os_build.empty() ? "unknown-os" : device.os_build;
  return key;
}

Result<ScratchScheduleSpec> ExecutionImplementation::scratch_schedule(
    const models::ResolvedModel& model, const ShapeEnvelope& shape,
    ExecutionTarget /*prefill_target*/) const {
  auto bytes = scratch_bytes(model, shape);
  if (!bytes) {
    return std::unexpected(bytes.error());
  }
  ScratchScheduleSpec schedule;
  if (*bytes > 0) {
    schedule.buffers.push_back(ScratchBufferSpec{
        .id = 0,
        .name = "metal_workspace",
        .phase = ExecutionPhase::kPrefill,
        .target = ExecutionTarget::kMetal,
        .size_bytes = *bytes,
        .alignment = 256,
        .first_step = 0,
        .last_step = 0,
        .whole_buffer_required = false,
        .cpu_visible = false,
        .metal_resident = true,
    });
  }
  return schedule;
}

Result<ScratchScheduleSpec> ExecutionImplementation::scratch_schedule(
    const models::ResolvedModel& model, const DeviceCapabilities& /*device*/,
    const ShapeEnvelope& shape, ExecutionTarget prefill_target) const {
  return scratch_schedule(model, shape, prefill_target);
}

Result<ExecutionShapeCosts> ExecutionImplementation::shape_costs(
    const models::ResolvedModel& /*model*/,
    const DeviceCapabilities& /*device*/, const ShapeEnvelope& /*shape*/,
    ExecutionTarget /*prefill_target*/) const {
  return ExecutionShapeCosts{};
}

std::optional<AnePrefillCapability>
ExecutionImplementation::ane_prefill_capability(
    const models::ResolvedModel& /*model*/,
    const DeviceCapabilities& /*device*/,
    const ShapeEnvelope& /*shape*/) const {
  return std::nullopt;
}

Result<std::vector<std::string>>
ExecutionImplementation::prepare_program_assets(
    const models::ResolvedModel& /*model*/,
    const DeviceCapabilities& /*device*/, const ShapeEnvelope& /*shape*/,
    ExecutionTarget /*prefill_target*/,
    const std::filesystem::path& /*derived_root*/,
    const std::stop_token& /*stop*/) const {
  return std::vector<std::string>{};
}

Result<std::vector<std::string>>
ExecutionImplementation::prepare_program_assets(
    const models::ResolvedModel& model, const DeviceCapabilities& device,
    const ShapeEnvelope& shape, const ScratchLayoutPlan& /*scratch_layout*/,
    ExecutionTarget prefill_target, const std::filesystem::path& derived_root,
    const std::stop_token& stop) const {
  return prepare_program_assets(model, device, shape, prefill_target,
                                derived_root, stop);
}

Result<bool> ExecutionImplementation::verify_program_assets(
    const models::ResolvedModel& /*model*/,
    const DeviceCapabilities& /*device*/, const ShapeEnvelope& /*shape*/,
    const ScratchLayoutPlan& /*scratch_layout*/,
    ExecutionTarget /*prefill_target*/,
    const std::filesystem::path& /*derived_root*/,
    std::span<const std::string> /*asset_keys*/) const {
  return true;
}

namespace {

// Default RAII bound handle retaining an open read-only descriptor to a
// persisted program asset file or directory under `derived_root`.
class BoundProgramAssetHandle final : public PreparedProgramAsset {
 public:
  BoundProgramAssetHandle(std::string key, int fd) noexcept
      : key_(std::move(key)), fd_(fd) {}
  ~BoundProgramAssetHandle() override {
    if (fd_ >= 0) {
      ::close(fd_);
    }
  }
  BoundProgramAssetHandle(const BoundProgramAssetHandle&) = delete;
  BoundProgramAssetHandle& operator=(const BoundProgramAssetHandle&) = delete;

  std::string_view asset_key() const override { return key_; }

 private:
  std::string key_;
  int fd_ = -1;
};

}  // namespace

Result<std::shared_ptr<const PreparedProgramAsset>>
ExecutionImplementation::bind_program_asset(
    const models::ResolvedModel& /*model*/,
    const std::filesystem::path& derived_root, std::string_view asset_key,
    const std::stop_token& stop) const {
  if (stop.stop_requested()) {
    return internal::fail(Stage::kPreparation, ErrorCode::kCancelled,
                          "program asset binding was cancelled");
  }
  if (!internal::is_safe_relative_path(asset_key)) {
    return internal::fail(Stage::kPreparation, ErrorCode::kInvalidArgument,
                          "invalid derived program asset key",
                          std::string(asset_key));
  }
  const std::filesystem::path full = derived_root / std::string(asset_key);
  const int fd = ::open(full.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) {
    const int err = errno;
    const ErrorCode code = (err == ENOENT || err == ENOTDIR)
                               ? ErrorCode::kNotFound
                               : ErrorCode::kIo;
    return internal::fail(Stage::kPreparation, code,
                          "could not open prepared program asset '" +
                              std::string(asset_key) +
                              "': " + std::strerror(err),
                          full.string());
  }
  struct stat st{};
  if (::fstat(fd, &st) != 0) {
    const int err = errno;
    ::close(fd);
    return internal::fail(Stage::kPreparation, ErrorCode::kIo,
                          "could not stat prepared program asset '" +
                              std::string(asset_key) +
                              "': " + std::strerror(err),
                          full.string());
  }
  if (!S_ISREG(st.st_mode) && !S_ISDIR(st.st_mode)) {
    ::close(fd);
    return internal::fail(Stage::kPreparation, ErrorCode::kIntegrity,
                          "prepared program asset is neither file nor "
                          "directory",
                          full.string());
  }
  return std::make_shared<BoundProgramAssetHandle>(std::string(asset_key), fd);
}

ExecutionRegistry ExecutionRegistry::production() {
  // No Metal execution implementation exists yet. Assessments against this
  // registry are incomplete and say so.
  return ExecutionRegistry{};
}

void ExecutionRegistry::add(
    std::shared_ptr<const ExecutionImplementation> implementation) {
  implementations_.push_back(std::move(implementation));
}

std::span<const std::shared_ptr<const ExecutionImplementation>>
ExecutionRegistry::implementations() const {
  return implementations_;
}

}  // namespace metallm::runtime
