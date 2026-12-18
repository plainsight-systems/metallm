#include <malloc/malloc.h>

#include <cstddef>
#include <cstdlib>

// macOS DYLD_INTERPOSE hook library used exclusively by the local
// `metallm_alloc_diag` diagnostic target (excluded from Release and CI).

#define METALLM_DYLD_INTERPOSE(_replacement, _replacee)                       \
  __attribute__((used)) static struct {                                       \
    const void* replacement;                                                  \
    const void* replacee;                                                     \
  } _interpose_##_replacee __attribute__((section("__DATA,__interpose"))) = { \
      reinterpret_cast<const void*>(&(_replacement)),                         \
      reinterpret_cast<const void*>(&(_replacee))};

extern "C" {
__attribute__((weak_import)) void metallm_diag_record_c_alloc(
    std::size_t bytes);
}

namespace {

thread_local bool g_in_interpose = false;

void record(std::size_t bytes) noexcept {
  if (!g_in_interpose && metallm_diag_record_c_alloc != nullptr) {
    g_in_interpose = true;
    metallm_diag_record_c_alloc(bytes);
    g_in_interpose = false;
  }
}

void* my_malloc(std::size_t sz) {
  record(sz);
  return std::malloc(sz);
}

void* my_calloc(std::size_t n, std::size_t sz) {
  record(n * sz);
  return std::calloc(n, sz);
}

void* my_realloc(void* p, std::size_t sz) {
  record(sz);
  return std::realloc(p, sz);
}

void* my_valloc(std::size_t sz) {
  record(sz);
  return ::valloc(sz);
}

int my_posix_memalign(void** memptr, std::size_t alignment, std::size_t sz) {
  record(sz);
  return ::posix_memalign(memptr, alignment, sz);
}

void* my_aligned_alloc(std::size_t alignment, std::size_t sz) {
  record(sz);
  return ::aligned_alloc(alignment, sz);
}

void* my_mz_malloc(malloc_zone_t* z, std::size_t sz) {
  record(sz);
  return ::malloc_zone_malloc(z, sz);
}

void* my_mz_calloc(malloc_zone_t* z, std::size_t n, std::size_t sz) {
  record(n * sz);
  return ::malloc_zone_calloc(z, n, sz);
}

void* my_mz_realloc(malloc_zone_t* z, void* p, std::size_t sz) {
  record(sz);
  return ::malloc_zone_realloc(z, p, sz);
}

void* my_mz_valloc(malloc_zone_t* z, std::size_t sz) {
  record(sz);
  return ::malloc_zone_valloc(z, sz);
}

void* my_mz_memalign(malloc_zone_t* z, std::size_t al, std::size_t sz) {
  record(sz);
  return ::malloc_zone_memalign(z, al, sz);
}

METALLM_DYLD_INTERPOSE(my_malloc, malloc)
METALLM_DYLD_INTERPOSE(my_calloc, calloc)
METALLM_DYLD_INTERPOSE(my_realloc, realloc)
METALLM_DYLD_INTERPOSE(my_valloc, valloc)
METALLM_DYLD_INTERPOSE(my_posix_memalign, posix_memalign)
METALLM_DYLD_INTERPOSE(my_aligned_alloc, aligned_alloc)
METALLM_DYLD_INTERPOSE(my_mz_malloc, malloc_zone_malloc)
METALLM_DYLD_INTERPOSE(my_mz_calloc, malloc_zone_calloc)
METALLM_DYLD_INTERPOSE(my_mz_realloc, malloc_zone_realloc)
METALLM_DYLD_INTERPOSE(my_mz_valloc, malloc_zone_valloc)
METALLM_DYLD_INTERPOSE(my_mz_memalign, malloc_zone_memalign)

}  // namespace
