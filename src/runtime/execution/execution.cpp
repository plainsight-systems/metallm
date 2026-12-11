#include "metallm/runtime/execution.hpp"

#include <unistd.h>

#include <Metal/Metal.hpp>
#include <utility>

#include "core/errors.hpp"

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
  return capabilities;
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
