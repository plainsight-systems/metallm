#include <Foundation/Foundation.hpp>
#include <Metal/Metal.hpp>
#include <cstdint>
#include <expected>
#include <iostream>
#include <memory>

namespace {
// unique_ptr checks for null before release; this also avoids the analyzer's
// null-this warning inside metal-cpp's deliberately nil-safe SharedPtr
// destructor.
struct Release {
  template <class T>
  void operator()(T* object) const {
    object->release();
  }
};

template <class T>
auto own(T* object) {
  return std::unique_ptr<T, Release>{object};
}

int fail(const char* message, const NS::Error* error = nullptr) {
  std::cerr << message;
  if (error != nullptr) {
    std::cerr << ": " << error->localizedDescription()->utf8String();
  }
  std::cerr << '\n';
  return 1;
}
}  // namespace

int main(int argc, char** argv) {
  // Compile/link probe for the selected C++23 standard library.
  const std::expected<int, int> language_version{23};
  if (argc == 1) {
    std::cout << "C++" << *language_version
              << " and metal-cpp linked successfully\n";
    return 0;
  }
  if (argc != 2) {
    return fail("Usage: metallm_toolchain [smoke.metallib]");
  }

  const auto pool = own(NS::AutoreleasePool::alloc()->init());
  const auto device = own(MTL::CreateSystemDefaultDevice());
  if (!device) {
    return fail("No Metal device available; GPU smoke did not run");
  }
  const auto* path = NS::String::string(argv[1], NS::UTF8StringEncoding);
  const auto* url = NS::URL::fileURLWithPath(path);
  NS::Error* error = nullptr;
  const auto library = own(device->newLibrary(url, &error));
  if (!library) {
    return fail("Cannot load compiled Metal library", error);
  }
  const auto function = own(library->newFunction(MTLSTR("metallm_smoke")));
  if (!function) {
    return fail("Missing smoke kernel");
  }
  const auto pipeline =
      own(device->newComputePipelineState(function.get(), &error));
  if (!pipeline) {
    return fail("Cannot create compute pipeline", error);
  }
  const auto buffer = own(
      device->newBuffer(sizeof(std::uint32_t), MTL::ResourceStorageModeShared));
  const auto queue = own(device->newCommandQueue());
  if (!buffer || !queue) {
    return fail("Cannot create buffer or queue");
  }
  auto* output = static_cast<std::uint32_t*>(buffer->contents());
  *output = 0;
  auto* command = queue->commandBuffer();
  if (command == nullptr) {
    return fail("Cannot create command buffer");
  }
  auto* encoder = command->computeCommandEncoder();
  if (encoder == nullptr) {
    return fail("Cannot create compute encoder");
  }
  encoder->setComputePipelineState(pipeline.get());
  encoder->setBuffer(buffer.get(), 0, 0);
  encoder->dispatchThreads(MTL::Size(1, 1, 1), MTL::Size(1, 1, 1));
  encoder->endEncoding();
  command->commit();
  command->waitUntilCompleted();
  if (command->status() != MTL::CommandBufferStatusCompleted) {
    return fail("GPU command failed", command->error());
  }
  if (*output != 0x4D45544CU) {
    return fail("GPU sentinel readback failed");
  }
  std::cout << "Metal compile/load/dispatch/readback passed on "
            << device->name()->utf8String() << '\n';
  return 0;
}
