// GPU check: preparation on the real Metal device. Observes that every bound
// weight is placed with the kind the plan declared, transformed weights are
// reused from derived assets, a corrupt derived asset is reported, failures
// and cancellation release the
// reservation, and destruction returns it. Uses the TEST-ONLY execution
// implementation; no kernels run.

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <set>
#include <stop_token>
#include <thread>
#include <type_traits>

#include "metallm/inference/session.hpp"
#include "metallm/metal/runtime.hpp"
#include "metallm/models/adapter.hpp"
#include "metallm/runtime/execution_plan.hpp"
#include "metallm/runtime/planner.hpp"
#include "metallm/runtime/preparation.hpp"
#include "metallm/tokenizer/tokenizer.hpp"
#include "support/fixtures.hpp"
#include "support/minimal_tokenizer_fixture.hpp"
#include "support/qwen3_fixture.hpp"
#include "support/scripted_batch_executor.hpp"
#include "support/test_execution.hpp"

// Thread-local allocation observer used ONLY inside the load-time cached weight
// copy regression test below (GPU integration executable, never linked into
// library or CI unit tests).
namespace {

struct LoadAllocScopeState {
  bool active = false;
  std::size_t max_single_bytes = 0;
  std::size_t total_bytes = 0;
  std::size_t alloc_calls = 0;
};

struct HostAllocFaultState {
  bool armed = false;
  std::size_t min_bytes = 0;
  bool fired = false;
  std::size_t failed_bytes = 0;
};

thread_local LoadAllocScopeState g_load_alloc_scope{};
thread_local HostAllocFaultState g_host_alloc_fault{};

class ScopedLoadAllocTracker {
 public:
  ScopedLoadAllocTracker() noexcept {
    g_load_alloc_scope = LoadAllocScopeState{.active = true};
  }
  ~ScopedLoadAllocTracker() { g_load_alloc_scope.active = false; }
  ScopedLoadAllocTracker(const ScopedLoadAllocTracker&) = delete;
  ScopedLoadAllocTracker& operator=(const ScopedLoadAllocTracker&) = delete;

  LoadAllocScopeState snapshot() const noexcept { return g_load_alloc_scope; }
};

// Test-local single-shot host allocation fault injector used strictly inside
// initialization rollback tests (never linked into library or CI unit tests).
class ScopedHostAllocFailure {
 public:
  explicit ScopedHostAllocFailure(std::size_t min_bytes) noexcept {
    g_host_alloc_fault =
        HostAllocFaultState{.armed = true, .min_bytes = min_bytes};
  }
  ~ScopedHostAllocFailure() { g_host_alloc_fault.armed = false; }
  ScopedHostAllocFailure(const ScopedHostAllocFailure&) = delete;
  ScopedHostAllocFailure& operator=(const ScopedHostAllocFailure&) = delete;

  bool fired() const noexcept { return g_host_alloc_fault.fired; }
  std::size_t failed_bytes() const noexcept {
    return g_host_alloc_fault.failed_bytes;
  }
};

}  // namespace

void* operator new(std::size_t size) {
  if (g_host_alloc_fault.armed && size >= g_host_alloc_fault.min_bytes) {
    g_host_alloc_fault.armed = false;
    g_host_alloc_fault.fired = true;
    g_host_alloc_fault.failed_bytes = size;
    throw std::bad_alloc();
  }
  if (g_load_alloc_scope.active) {
    ++g_load_alloc_scope.alloc_calls;
    g_load_alloc_scope.total_bytes += size;
    if (size > g_load_alloc_scope.max_single_bytes) {
      g_load_alloc_scope.max_single_bytes = size;
    }
  }
  void* ptr = std::malloc(size == 0 ? 1 : size);
  if (ptr == nullptr) {
    throw std::bad_alloc();
  }
  return ptr;
}

void operator delete(void* ptr) noexcept {
  // NOLINTNEXTLINE(clang-analyzer-unix.MismatchedDeallocator)
  std::free(ptr);
}
void operator delete(void* ptr, std::size_t) noexcept {
  // NOLINTNEXTLINE(clang-analyzer-unix.MismatchedDeallocator)
  std::free(ptr);
}

namespace metallm::runtime {
namespace {

class PreparationGpuTest : public ::testing::Test {
 protected:
  void SetUp() override {
    auto device = query_default_device();
    ASSERT_TRUE(device) << device.error().detail;
    device_ = *device;
    // Loading starts from the model-index description; no lease is held
    // until prepare() takes one.
    const models::ArtifactId id =
        testing::publish_files(store_,
                               {{"qwen3.gguf", testing::qwen3_gguf({})}})
            .manifest()
            .id;
    auto indexed = models::describe(store_, id, models::ParseLimits{});
    ASSERT_TRUE(indexed) << indexed.error().detail;
    ASSERT_TRUE(indexed->inspection) << indexed->inspection.error().detail;
    auto model = models::AdapterRegistry::default_adapters().resolve(
        *indexed->inspection);
    ASSERT_TRUE(model) << model.error().detail;
    model_ = std::make_unique<models::ResolvedModel>(std::move(*model));
  }

  LoadPlan plan_for(const ExecutionImplementation& implementation,
                    WorkloadSettings settings = {.cache_budget_bytes = 1 << 20,
                                                 .worker_limit = 1,
                                                 .max_context_tokens = 64,
                                                 .max_batch_tokens = 16}) {
    ExecutionRegistry registry;
    registry.add(std::shared_ptr<const ExecutionImplementation>(
        &implementation, [](const ExecutionImplementation*) {}));
    const Assessment a = assess(*model_, device_, registry, settings, ledger_);
    EXPECT_EQ(a.status, Assessment::Status::kEligible);
    if (!a.plan.has_value()) {
      ADD_FAILURE() << "eligible assessment returned no plan";
      std::abort();
    }
    return *a.plan;
  }

  DeviceCapabilities device_;
  testing::TempDir dir_;
  models::ModelStore store_ = testing::open_store(dir_.path());
  std::unique_ptr<models::ResolvedModel> model_;
  ReservationLedger ledger_{1ULL << 32};
};

TEST_F(PreparationGpuTest, PlacesEveryBindingAndReusesDerivedAssets) {
  constexpr std::uint64_t kTransientBytes = 64ULL * 1024ULL;
  testing::TestOnlyExecution::Options options;
  options.transformed_roles = {models::TensorRole::kOutputNorm};
  options.transient_bytes = kTransientBytes;
  testing::TestOnlyExecution implementation(options);
  const LoadPlan plan = plan_for(implementation);
  ASSERT_EQ(plan.estimate().preparation_peak_bytes, kTransientBytes);
  {
    auto reservation = ledger_.reserve(plan);
    ASSERT_TRUE(reservation) << reservation.error().detail;
    EXPECT_EQ(ledger_.reserved(), plan.estimate().peak_bytes());
    auto prepared = prepare(*model_, plan, std::move(*reservation),
                            implementation, store_, std::stop_token{});
    ASSERT_TRUE(prepared) << prepared.error().detail;
    EXPECT_EQ(ledger_.reserved(), plan.estimate().steady_bytes());
    const auto& weights = (*prepared)->weights();
    ASSERT_EQ(weights.size(), model_->bindings.size());
    const auto& described = model_->artifact.tensors;
    if (!described) {
      GTEST_FAIL() << "model has no tensor set";
    }
    for (std::uint32_t i = 0; i < weights.size(); ++i) {
      const auto& binding = model_->bindings[weights[i].binding];
      EXPECT_EQ(weights[i].binding, i);
      EXPECT_EQ(weights[i].kind, binding.role == models::TensorRole::kOutputNorm
                                     ? WeightPlacement::Kind::kTransformed
                                     : WeightPlacement::Kind::kSourceBytes);
      EXPECT_EQ(weights[i].length,
                described->tensors[binding.tensor].byte_extent);
      EXPECT_LT(weights[i].buffer, (*prepared)->buffer_count());
    }
  }
  EXPECT_EQ(ledger_.reserved(), 0U);

  // A compatible backend that refuses transform() proves the transformed
  // weight is reused from derived assets without recomputing.
  testing::TestOnlyExecution::Options reuse_options = options;
  reuse_options.refuse_transforms = true;
  const testing::TestOnlyExecution reuse_impl(reuse_options);
  auto again = prepare(*model_, plan, ledger_.reserve(plan).value(), reuse_impl,
                       store_, std::stop_token{});
  ASSERT_TRUE(again) << again.error().detail;
  EXPECT_EQ(ledger_.reserved(), plan.estimate().steady_bytes());
}

// Contract: loading starts from a lease-free description, and the prepared
// model leases the artifact for its lifetime: deletion cannot complete while
// the prepared model exists (an already-stopped wait is kCancelled), and
// completes once it is released. A deleted artifact cannot be prepared.
// Catches preparation that maps weights without holding the lease.
TEST_F(PreparationGpuTest, PreparedModelHoldsTheArtifactLease) {
  testing::TestOnlyExecution implementation;
  const LoadPlan plan = plan_for(implementation);
  const models::ArtifactId id = model_->artifact.manifest.id;
  std::stop_source stopped;
  stopped.request_stop();
  {
    auto prepared = prepare(*model_, plan, ledger_.reserve(plan).value(),
                            implementation, store_, std::stop_token{});
    ASSERT_TRUE(prepared) << prepared.error().detail;
    auto blocked = store_.remove(id, stopped.get_token());
    ASSERT_FALSE(blocked);
    EXPECT_EQ(blocked.error().code, ErrorCode::kCancelled);
  }
  auto removed = store_.remove(id, stopped.get_token());
  ASSERT_TRUE(removed) << removed.error().detail;
  auto gone = prepare(*model_, plan, ledger_.reserve(plan).value(),
                      implementation, store_, std::stop_token{});
  ASSERT_FALSE(gone);
  EXPECT_EQ(gone.error().code, ErrorCode::kNotFound);
  EXPECT_EQ(ledger_.reserved(), 0U);
}

TEST_F(PreparationGpuTest, CorruptDerivedAssetIsReportedNotRecomputed) {
  constexpr std::uint64_t kTransientBytes = 64ULL * 1024ULL;
  testing::TestOnlyExecution::Options options;
  options.transformed_roles = {models::TensorRole::kOutputNorm};
  options.transient_bytes = kTransientBytes;
  testing::TestOnlyExecution implementation(options);
  const LoadPlan plan = plan_for(implementation);
  {
    auto first = prepare(*model_, plan, ledger_.reserve(plan).value(),
                         implementation, store_, std::stop_token{});
    ASSERT_TRUE(first) << first.error().detail;
    EXPECT_EQ(ledger_.reserved(), plan.estimate().steady_bytes());
  }
  EXPECT_EQ(ledger_.reserved(), 0U);
  // Corrupt the public derived-asset directory identified by the plan's public
  // `derived_key` (without assuming any private internal filename).
  ASSERT_EQ(plan.transform_assets().size(), 1U);
  const std::filesystem::path derived_dir =
      dir_.path() / "derived" / plan.transform_assets()[0].derived_key;
  ASSERT_TRUE(std::filesystem::exists(derived_dir));
  int truncated = 0;
  for (const auto& entry :
       std::filesystem::recursive_directory_iterator(derived_dir)) {
    if (entry.is_regular_file()) {
      std::filesystem::resize_file(entry.path(), 1);
      ++truncated;
    }
  }
  ASSERT_GT(truncated, 0);
  // A compatible refusing backend proves corruption is reported as kIntegrity
  // rather than silently recomputed via transform().
  testing::TestOnlyExecution::Options refuse_options = options;
  refuse_options.refuse_transforms = true;
  const testing::TestOnlyExecution refuse_impl(refuse_options);
  auto reservation = ledger_.reserve(plan);
  ASSERT_TRUE(reservation) << reservation.error().detail;
  EXPECT_EQ(ledger_.reserved(), plan.estimate().peak_bytes());
  auto second = prepare(*model_, plan, std::move(*reservation), refuse_impl,
                        store_, std::stop_token{});
  ASSERT_FALSE(second);
  EXPECT_EQ(second.error().code, ErrorCode::kIntegrity);
  EXPECT_EQ(ledger_.reserved(), 0U);
}

TEST_F(PreparationGpuTest, RejectsForeignPlanAndCancellationReleases) {
  constexpr std::uint64_t kTransientBytes = 64ULL * 1024ULL;
  testing::TestOnlyExecution::Options base_options;
  base_options.transient_bytes = kTransientBytes;
  testing::TestOnlyExecution implementation(base_options);
  testing::TestOnlyExecution::Options newer;
  newer.version = 2;
  newer.transient_bytes = kTransientBytes;
  const testing::TestOnlyExecution other(newer);
  const LoadPlan plan = plan_for(implementation);

  auto mismatched_res = ledger_.reserve(plan);
  ASSERT_TRUE(mismatched_res) << mismatched_res.error().detail;
  EXPECT_EQ(ledger_.reserved(), plan.estimate().peak_bytes());
  auto mismatched = prepare(*model_, plan, std::move(*mismatched_res), other,
                            store_, std::stop_token{});
  ASSERT_FALSE(mismatched);
  EXPECT_EQ(mismatched.error().code, ErrorCode::kInvalidArgument);
  EXPECT_EQ(ledger_.reserved(), 0U);

  // Completed and moved-from reservations cannot authorize preparation.
  auto completed_res = ledger_.reserve(plan);
  ASSERT_TRUE(completed_res) << completed_res.error().detail;
  completed_res->complete_preparation();
  EXPECT_EQ(ledger_.reserved(), plan.estimate().steady_bytes());
  auto completed = prepare(*model_, plan, std::move(*completed_res),
                           implementation, store_, std::stop_token{});
  ASSERT_FALSE(completed);
  EXPECT_EQ(completed.error().code, ErrorCode::kInvalidArgument);
  EXPECT_EQ(ledger_.reserved(), 0U);

  {
    auto held_res = ledger_.reserve(plan);
    ASSERT_TRUE(held_res) << held_res.error().detail;
    const Reservation owner(std::move(*held_res));
    // NOLINTNEXTLINE(bugprone-use-after-move,clang-analyzer-cplusplus.Move)
    auto empty = prepare(*model_, plan, std::move(*held_res), implementation,
                         store_, std::stop_token{});
    ASSERT_FALSE(empty);
    EXPECT_EQ(empty.error().code, ErrorCode::kInvalidArgument);
    EXPECT_EQ(ledger_.reserved(), plan.estimate().peak_bytes());
  }
  EXPECT_EQ(ledger_.reserved(), 0U);

  std::stop_source stop;
  stop.request_stop();
  auto cancel_res = ledger_.reserve(plan);
  ASSERT_TRUE(cancel_res) << cancel_res.error().detail;
  EXPECT_EQ(ledger_.reserved(), plan.estimate().peak_bytes());
  auto cancelled = prepare(*model_, plan, std::move(*cancel_res),
                           implementation, store_, stop.get_token());
  ASSERT_FALSE(cancelled);
  EXPECT_EQ(cancelled.error().code, ErrorCode::kCancelled);
  EXPECT_EQ(ledger_.reserved(), 0U);
}

// Contract: derived-asset identity depends on all named inputs (including
// quantization auxiliaries) and effective transform parameters, not just the
// primary weight bytes; changing an auxiliary scale or parameter with the
// primary weight fixed produces observably different prepared bytes; identical
// transforms reuse cached derived assets; multiple bindings can share views of
// one transformed output buffer.
TEST_F(PreparationGpuTest, TransformDependencyIdentityAndSharedOutputViews) {
  const auto publish_with_scale = [&](float scale_value) {
    testing::Qwen3Shape shape;
    shape.layers = 1;
    shape.hidden = 8;
    shape.query_heads = 2;
    shape.key_value_heads = 1;
    shape.head_dimension = 4;
    shape.feed_forward = 8;
    shape.vocabulary = 12;

    std::string header = "{";
    testing::Bytes data;
    bool first = true;
    const auto add_f32 = [&](const std::string& name,
                             const std::vector<std::uint64_t>& dims,
                             float fill) {
      const std::uint64_t begin = data.size();
      const std::uint64_t count = testing::element_count(dims);
      for (std::uint64_t i = 0; i < count; ++i) {
        data.put(fill);
      }
      std::string dims_s;
      for (std::size_t i = 0; i < dims.size(); ++i) {
        if (i > 0) {
          dims_s.push_back(',');
        }
        dims_s.append(std::to_string(dims[i]));
      }
      if (!first) {
        header.push_back(',');
      }
      header.append("\"" + name + "\":{\"dtype\":\"F32\",\"shape\":[" + dims_s +
                    "],\"data_offsets\":[" + std::to_string(begin) + "," +
                    std::to_string(data.size()) + "]}");
      first = false;
    };
    for (const auto& t : testing::qwen3_tensors(shape, false)) {
      add_f32(t.name, t.shape, 1.0F);
      if (t.name == "model.layers.0.self_attn.q_proj.weight") {
        add_f32(t.name + "_scale", {t.shape[0], 1}, scale_value);
      }
    }
    header.push_back('}');
    while (header.size() % 8 != 0) {
      header.push_back(' ');
    }
    testing::Bytes file;
    file.put(static_cast<std::uint64_t>(header.size()))
        .raw(header)
        .raw(data.data());
    auto base_files = testing::qwen3_safetensors(shape);
    base_files[2].bytes = file.take();
    const models::ArtifactId id =
        testing::publish_files(store_, base_files).manifest().id;
    auto indexed = models::describe(store_, id, models::ParseLimits{});
    EXPECT_TRUE(indexed && indexed->inspection);
    auto resolved = models::AdapterRegistry::default_adapters().resolve(
        *indexed->inspection);
    EXPECT_TRUE(resolved);
    return std::move(*resolved);
  };

  const models::ResolvedModel m_scale_a = publish_with_scale(1.0F);
  const models::ResolvedModel m_scale_b = publish_with_scale(2.5F);

  const auto run_prepare =
      [&](const models::ResolvedModel& m,
          const testing::TestOnlyExecution& impl) -> std::vector<std::byte> {
    ExecutionRegistry reg;
    reg.add(std::shared_ptr<const ExecutionImplementation>(
        &impl, [](const ExecutionImplementation*) {}));
    const Assessment a = assess(m, device_, reg,
                                WorkloadSettings{.cache_budget_bytes = 1 << 20,
                                                 .worker_limit = 1,
                                                 .max_context_tokens = 64,
                                                 .max_batch_tokens = 16},
                                ledger_);
    EXPECT_EQ(a.status, Assessment::Status::kEligible);
    auto prepared = prepare(m, *a.plan, ledger_.reserve(*a.plan).value(), impl,
                            store_, std::stop_token{});
    EXPECT_TRUE(prepared) << prepared.error().detail;
    for (const PreparedWeight& w : (*prepared)->weights()) {
      if (m.bindings[w.binding].role == models::TensorRole::kQueryProjection) {
        const auto bytes = (*prepared)->weight_bytes(w);
        return {bytes.begin(), bytes.end()};
      }
    }
    ADD_FAILURE() << "missing query projection weight";
    return {};
  };

  testing::TestOnlyExecution::Options opts_v1;
  opts_v1.transformed_roles = {models::TensorRole::kQueryProjection};
  opts_v1.transform_parameters = "layout=v1";
  const testing::TestOnlyExecution impl_v1(opts_v1);
  testing::TestOnlyExecution::Options opts_v1_reuse = opts_v1;
  opts_v1_reuse.refuse_transforms = true;
  const testing::TestOnlyExecution impl_v1_reuse(opts_v1_reuse);

  const auto bytes_a_v1 = run_prepare(m_scale_a, impl_v1);
  ASSERT_FALSE(bytes_a_v1.empty());

  // Identical transform reuses derived asset under a compatible refusing
  // backend with byte-identical prepared weights.
  const auto bytes_a_v1_cached = run_prepare(m_scale_a, impl_v1_reuse);
  EXPECT_EQ(bytes_a_v1_cached, bytes_a_v1);

  // Varying ONLY the auxiliary scale tensor bytes with primary weight fixed
  // invalidates the derived asset (refused when transforms are disabled) and
  // produces different prepared bytes when transforms run.
  {
    ExecutionRegistry check_reg;
    check_reg.add(std::shared_ptr<const ExecutionImplementation>(
        &impl_v1_reuse, [](const ExecutionImplementation*) {}));
    const Assessment miss =
        assess(m_scale_b, device_, check_reg,
               WorkloadSettings{.cache_budget_bytes = 1 << 20,
                                .worker_limit = 1,
                                .max_context_tokens = 64,
                                .max_batch_tokens = 16},
               ledger_);
    ASSERT_EQ(miss.status, Assessment::Status::kEligible);
    if (!miss.plan.has_value()) {
      GTEST_FAIL() << "missing cache-miss plan";
    }
    const LoadPlan& miss_plan = *miss.plan;
    auto refused =
        prepare(m_scale_b, miss_plan, ledger_.reserve(miss_plan).value(),
                impl_v1_reuse, store_, std::stop_token{});
    ASSERT_FALSE(refused);
    EXPECT_EQ(refused.error().code, ErrorCode::kInconsistent);
  }
  const auto bytes_b_v1 = run_prepare(m_scale_b, impl_v1);
  EXPECT_NE(bytes_b_v1, bytes_a_v1);

  // Varying ONLY transform parameters on the same artifact invalidates the
  // derived asset and produces different prepared bytes.
  testing::TestOnlyExecution::Options opts_v2 = opts_v1;
  opts_v2.transform_parameters = "layout=v2";
  const testing::TestOnlyExecution impl_v2(opts_v2);
  const auto bytes_a_v2 = run_prepare(m_scale_a, impl_v2);
  EXPECT_NE(bytes_a_v2, bytes_a_v1);

  // Shared TransformOutputSpec serving two bindings at disjoint views runs
  // transform once, serves each binding its own slice from one buffer, and
  // reloads under a compatible refusing backend.
  testing::TestOnlyExecution::Options shared_opts;
  shared_opts.transformed_roles = {models::TensorRole::kQueryNorm};
  shared_opts.shared_with_role = models::TensorRole::kKeyNorm;
  const testing::TestOnlyExecution shared_impl(shared_opts);
  ExecutionRegistry shared_reg;
  shared_reg.add(std::shared_ptr<const ExecutionImplementation>(
      &shared_impl, [](const ExecutionImplementation*) {}));
  const Assessment shared_a =
      assess(m_scale_a, device_, shared_reg,
             WorkloadSettings{.cache_budget_bytes = 1 << 20,
                              .worker_limit = 1,
                              .max_context_tokens = 64,
                              .max_batch_tokens = 16},
             ledger_);
  ASSERT_EQ(shared_a.status, Assessment::Status::kEligible);
  if (!shared_a.plan.has_value()) {
    GTEST_FAIL() << "eligible assessment without a plan";
  }
  const LoadPlan& shared_plan = *shared_a.plan;
  auto shared_prepared =
      prepare(m_scale_a, shared_plan, ledger_.reserve(shared_plan).value(),
              shared_impl, store_, std::stop_token{});
  ASSERT_TRUE(shared_prepared) << shared_prepared.error().detail;
  testing::TestOnlyExecution::Options shared_reuse_opts = shared_opts;
  shared_reuse_opts.refuse_transforms = true;
  const testing::TestOnlyExecution shared_reuse_impl(shared_reuse_opts);
  auto shared_reloaded =
      prepare(m_scale_a, shared_plan, ledger_.reserve(shared_plan).value(),
              shared_reuse_impl, store_, std::stop_token{});
  ASSERT_TRUE(shared_reloaded) << shared_reloaded.error().detail;
  const PreparedWeight* q_norm_w = nullptr;
  const PreparedWeight* k_norm_w = nullptr;
  const PreparedWeight* q_scale_aux = nullptr;
  for (const PreparedWeight& w : (*shared_prepared)->weights()) {
    if (m_scale_a.bindings[w.binding].role == models::TensorRole::kQueryNorm &&
        !w.auxiliary_name.has_value()) {
      q_norm_w = &w;
    } else if (m_scale_a.bindings[w.binding].role ==
                   models::TensorRole::kKeyNorm &&
               !w.auxiliary_name.has_value()) {
      k_norm_w = &w;
    } else if (m_scale_a.bindings[w.binding].role ==
                   models::TensorRole::kQueryProjection &&
               w.auxiliary_name == "scale") {
      q_scale_aux = &w;
    }
  }
  ASSERT_NE(q_norm_w, nullptr);
  ASSERT_NE(k_norm_w, nullptr);
  ASSERT_NE(q_scale_aux, nullptr);
  EXPECT_EQ(q_scale_aux->kind, WeightPlacement::Kind::kSourceBytes);
  EXPECT_EQ(q_scale_aux->length, 32U);
  EXPECT_EQ((*shared_prepared)->weight_bytes(*q_scale_aux).size(), 32U);
  EXPECT_EQ(q_norm_w->buffer, k_norm_w->buffer);
  EXPECT_EQ(q_norm_w->offset, 0U);
  EXPECT_EQ(k_norm_w->offset, q_norm_w->length);
  EXPECT_EQ((*shared_prepared)->weight_bytes(*q_norm_w).size(),
            q_norm_w->length);
  EXPECT_EQ((*shared_prepared)->weight_bytes(*k_norm_w).size(),
            k_norm_w->length);
}

// Contract: LoadPlan is immutable (callers cannot alter requirements, state
// costs, transient bytes, estimates or settings before or after reservation),
// and prepare() rejects a reservation issued for a different assessed plan
// (e.g., smaller state cost or omitted transient cost) while releasing its
// charge and allowing the authoritative unchanged plan to prepare cleanly.
TEST_F(PreparationGpuTest, RejectsCrossPlanReservationAndPreservesPlan) {
  static_assert(!std::is_default_constructible_v<LoadPlan>);
  static_assert(
      std::is_same_v<decltype(std::declval<LoadPlan&>().requirements()),
                     const ExecutionRequirements&>);
  static_assert(std::is_same_v<decltype(std::declval<LoadPlan&>().estimate()),
                               const MemoryEstimate&>);
  static_assert(std::is_same_v<decltype(std::declval<LoadPlan&>().settings()),
                               const WorkloadSettings&>);

  constexpr std::uint64_t kTransient = 16384;
  testing::TestOnlyExecution::Options full_opts;
  full_opts.transient_bytes = kTransient;
  full_opts.state_builder = [](const models::ResolvedModel& m) {
    std::vector<StateRequirement> v;
    v.reserve(m.state.size());
    for (const auto& s : m.state) {
      v.push_back(StateRequirement{
          .state_id = s.id,
          .owner_id = s.id,
          .encoding = Encoding::kF16,
          .alignment = 1,
          .fixed_metadata_bytes = 0,
          .retention = FullHistoryStateAllocation{.bytes_per_block = 64,
                                                  .block_tokens = 4},
          .alias_of_state_id = std::nullopt});
    }
    return v;
  };
  const testing::TestOnlyExecution full_impl(full_opts);

  const WorkloadSettings workload{.cache_budget_bytes = 4096,
                                  .worker_limit = 1,
                                  .max_context_tokens = 8,
                                  .max_batch_tokens = 8};
  const LoadPlan authoritative_plan = plan_for(full_impl, workload);
  ASSERT_EQ(authoritative_plan.estimate().state_bytes, 256U);
  ASSERT_EQ(authoritative_plan.estimate().preparation_peak_bytes, kTransient);

  // 1. A reservation issued for a smaller-context plan (smaller state bytes)
  // cannot authorize preparing `authoritative_plan`.
  {
    const WorkloadSettings smaller_context{.cache_budget_bytes = 4096,
                                           .worker_limit = 1,
                                           .max_context_tokens = 4,
                                           .max_batch_tokens = 8};
    const LoadPlan small_state_plan = plan_for(full_impl, smaller_context);
    ASSERT_LT(small_state_plan.estimate().state_bytes,
              authoritative_plan.estimate().state_bytes);
    auto res = ledger_.reserve(small_state_plan);
    ASSERT_TRUE(res) << res.error().detail;
    EXPECT_TRUE(res->matches_plan(small_state_plan));
    EXPECT_FALSE(res->matches_plan(authoritative_plan));
    auto out = prepare(*model_, authoritative_plan, std::move(*res), full_impl,
                       store_, std::stop_token{});
    ASSERT_FALSE(out);
    EXPECT_EQ(out.error().code, ErrorCode::kInvalidArgument);
    EXPECT_EQ(ledger_.reserved(), 0U);
  }

  // 2. A reservation issued for a zero-transient plan cannot authorize
  // preparing `authoritative_plan`.
  {
    testing::TestOnlyExecution::Options no_transient_opts = full_opts;
    no_transient_opts.transient_bytes = 0;
    const testing::TestOnlyExecution no_transient_impl(no_transient_opts);
    const LoadPlan no_transient_plan = plan_for(no_transient_impl, workload);
    ASSERT_EQ(no_transient_plan.estimate().preparation_peak_bytes, 0U);
    auto res = ledger_.reserve(no_transient_plan);
    ASSERT_TRUE(res) << res.error().detail;
    EXPECT_FALSE(res->matches_plan(authoritative_plan));
    auto out = prepare(*model_, authoritative_plan, std::move(*res), full_impl,
                       store_, std::stop_token{});
    ASSERT_FALSE(out);
    EXPECT_EQ(out.error().code, ErrorCode::kInvalidArgument);
    EXPECT_EQ(ledger_.reserved(), 0U);
  }

  // 3. The unchanged authoritative plan prepares cleanly and holds its exact
  // steady charge after releasing transient preparation bytes.
  {
    auto res = ledger_.reserve(authoritative_plan);
    ASSERT_TRUE(res) << res.error().detail;
    EXPECT_EQ(ledger_.reserved(), authoritative_plan.estimate().peak_bytes());
    auto prepared = prepare(*model_, authoritative_plan, std::move(*res),
                            full_impl, store_, std::stop_token{});
    ASSERT_TRUE(prepared) << prepared.error().detail;
    EXPECT_EQ((*prepared)->weights().size(), model_->bindings.size());
    EXPECT_EQ(ledger_.reserved(), authoritative_plan.estimate().steady_bytes());
  }
  EXPECT_EQ(ledger_.reserved(), 0U);
}

// Contract: configuring once computes derived transform weights and program
// assets; reopening a fresh store, loading the persisted ExecutionPlan with
// backend validation, assessing against a dual-budget ReservationLedger, and
// calling prepare() binds exact fixture weight bytes, non-empty bound program
// assets, planned state owner ranges, and Metal scratch arenas with ZERO
// transform() calls. Deleting a referenced program asset between assess() and
// prepare() fails cleanly and releases BOTH unified and Metal ledger charges.
TEST_F(PreparationGpuTest,
       ConfiguredPlanRepeatLoadReusesTransformsBindsSpansAndPrograms) {
  testing::TestOnlyExecution::Options opts;
  opts.transformed_roles = {models::TensorRole::kOutputNorm};
  opts.transient_bytes = 64ULL * 1024ULL;
  opts.scratch_bytes = 32ULL * 1024ULL;
  opts.program_asset_builder =
      [](const models::ResolvedModel&, const DeviceCapabilities&,
         const ShapeEnvelope&, ExecutionTarget target,
         const std::filesystem::path& derived_root,
         const std::stop_token&) -> Result<std::vector<std::string>> {
    const std::string key = "programs/gpu_repeat_" +
                            std::string(execution_target_name(target)) + ".bin";
    const std::filesystem::path out = derived_root / key;
    std::error_code ec;
    std::filesystem::create_directories(out.parent_path(), ec);
    std::ofstream f(out, std::ios::binary | std::ios::trunc);
    f << "compiled-program-payload";
    return std::vector<std::string>{key};
  };
  auto impl = std::make_shared<testing::TestOnlyExecution>(opts);
  ExecutionRegistry reg;
  reg.add(impl);

  const WorkloadSettings cfg{.cache_budget_bytes = 1ULL << 20U,
                             .worker_limit = 2,
                             .max_context_tokens = 64,
                             .max_batch_tokens = 16};
  auto configured =
      configure_model(store_, *model_, device_, reg, cfg, std::stop_token{});
  ASSERT_TRUE(configured) << configured.error().detail;
  if (!configured->plan.has_value()) {
    GTEST_FAIL() << "missing configured plan";
  }
  const ExecutionPlan cfg_plan = *configured->plan;
  EXPECT_EQ(configured->transforms_executed, 1U);
  EXPECT_EQ(configured->transforms_reused, 0U);
  EXPECT_EQ(configured->program_assets_prepared, 1U);
  EXPECT_EQ(configured->program_assets_reused, 0U);
  ASSERT_EQ(cfg_plan.program_assets().size(), 1U);
  const std::string prog_key = cfg_plan.program_assets()[0];

  // Compatible backend that refuses both transforms and program rebuilds on
  // healthy reload.
  testing::TestOnlyExecution::Options reuse_opts = opts;
  reuse_opts.refuse_transforms = true;
  reuse_opts.program_asset_builder =
      [](const models::ResolvedModel&, const DeviceCapabilities&,
         const ShapeEnvelope&, ExecutionTarget, const std::filesystem::path&,
         const std::stop_token&) -> Result<std::vector<std::string>> {
    return std::unexpected(
        Error{.stage = Stage::kPlanning,
              .code = ErrorCode::kInconsistent,
              .retryability = Retryability::kPermanent,
              .artifact = {},
              .file = {},
              .detail = "unexpected program build on healthy reload"});
  };
  auto reuse_impl = std::make_shared<testing::TestOnlyExecution>(reuse_opts);
  ExecutionRegistry reuse_reg;
  reuse_reg.add(reuse_impl);

  // Reopen a fresh store (simulating a new process) and bind the saved plan
  // using the refusing backend.
  models::ModelStore reopened = testing::open_store(dir_.path());
  auto loaded_plan =
      load_active_configuration(reopened, *model_, device_, reuse_reg);
  ASSERT_TRUE(loaded_plan) << loaded_plan.error().detail;
  EXPECT_EQ(loaded_plan->plan_id(), cfg_plan.plan_id());

  const std::uint64_t unified_cap = device_.unified_memory_bytes > 0
                                        ? device_.unified_memory_bytes
                                        : device_.recommended_max_working_set;
  const ReservationLedger dual_ledger(unified_cap,
                                      device_.recommended_max_working_set);
  const Assessment live =
      assess(*loaded_plan, *model_, device_, reuse_reg, dual_ledger);
  ASSERT_EQ(live.status, Assessment::Status::kEligible);
  if (!live.plan.has_value()) {
    GTEST_FAIL() << "missing live load plan";
  }
  const LoadPlan& live_plan = *live.plan;
  EXPECT_EQ(live_plan.execution_plan_id(), loaded_plan->plan_id());

  // Compute expected raw bytes of token embedding and transformed output norm
  // directly from the artifact's mapped source file for byte-level parity.
  auto lease_check = reopened.open_artifact(model_->artifact.manifest.id);
  ASSERT_TRUE(lease_check) << lease_check.error().detail;
  auto src_map = lease_check->map_file(0);
  ASSERT_TRUE(src_map) << src_map.error().detail;

  {
    auto res = dual_ledger.reserve(live_plan);
    ASSERT_TRUE(res) << res.error().detail;
    EXPECT_EQ(dual_ledger.unified_reserved(),
              live_plan.estimate().peak_bytes());
    EXPECT_EQ(dual_ledger.metal_working_set_reserved(),
              live_plan.estimate().metal_peak_bytes);

    auto prepared = prepare(*model_, live_plan, std::move(*res), *reuse_impl,
                            reopened, std::stop_token{});
    ASSERT_TRUE(prepared) << prepared.error().detail;

    // Healthy reload succeeded under the refusing backend: program asset is
    // bound and state owner ranges match by owner_id with alignment,
    // disjointness, coverage, and budget invariants.
    EXPECT_EQ((*prepared)->execution_plan_id(), loaded_plan->plan_id());
    ASSERT_EQ((*prepared)->bound_programs().size(), 1U);
    EXPECT_EQ((*prepared)->bound_programs()[0]->asset_key(), prog_key);
    EXPECT_EQ((*prepared)->state_pool_bytes(),
              live_plan.estimate().state_bytes);
    EXPECT_LE((*prepared)->state_pool_bytes(),
              live_plan.settings().cache_budget_bytes);
    EXPECT_GT((*prepared)->state_pool_buffer_count(), 0U);
    std::map<std::uint32_t, const StateOwnerRange*> planned_by_owner;
    for (const StateOwnerRange& pr : live_plan.state_owner_ranges()) {
      ASSERT_TRUE(planned_by_owner.emplace(pr.owner_id, &pr).second);
    }
    const auto& bound_ranges = (*prepared)->state_owner_ranges();
    ASSERT_EQ(bound_ranges.size(), planned_by_owner.size());
    std::set<std::uint32_t> seen_owners;
    for (const PreparedStateOwnerRange& bound_r : bound_ranges) {
      ASSERT_TRUE(planned_by_owner.contains(bound_r.owner_id));
      ASSERT_TRUE(seen_owners.insert(bound_r.owner_id).second);
      const StateOwnerRange& plan_r = *planned_by_owner.at(bound_r.owner_id);
      EXPECT_EQ(bound_r.offset, plan_r.offset);
      EXPECT_EQ(bound_r.total_bytes, plan_r.total_bytes);
      EXPECT_EQ(bound_r.alignment, plan_r.alignment);
      EXPECT_EQ(bound_r.offset % bound_r.alignment, 0U);
      EXPECT_EQ(bound_r.per_sequence_bytes % bound_r.alignment, 0U);
      EXPECT_LT(bound_r.buffer, (*prepared)->buffer_count());
    }
    for (std::size_t i = 0; i < bound_ranges.size(); ++i) {
      for (std::size_t j = i + 1; j < bound_ranges.size(); ++j) {
        if (bound_ranges[i].buffer != bound_ranges[j].buffer) {
          continue;
        }
        EXPECT_TRUE(bound_ranges[i].offset + bound_ranges[i].total_bytes <=
                        bound_ranges[j].offset ||
                    bound_ranges[j].offset + bound_ranges[j].total_bytes <=
                        bound_ranges[i].offset);
      }
    }
    ASSERT_EQ((*prepared)->scratch_arenas().size(),
              live_plan.scratch_layout().arenas.size());
    EXPECT_EQ((*prepared)->scratch_arenas()[0].size_bytes,
              live_plan.scratch_layout().arenas[0].size_bytes);
    EXPECT_GE((*prepared)->scratch_arenas()[0].size_bytes, 32ULL * 1024ULL);

    // Verify actual bound Metal buffer bytes against fixture bytes.
    if (!model_->artifact.tensors.has_value()) {
      GTEST_FAIL() << "missing artifact tensors";
    }
    const auto& tset = *model_->artifact.tensors;
    bool checked_mapped = false;
    bool checked_transformed = false;
    for (const PreparedWeight& w : (*prepared)->weights()) {
      const auto& binding = model_->bindings[w.binding];
      const auto& td = tset.tensors[binding.tensor];
      const auto& sr = tset.storages[td.storage];
      const auto expected_src =
          src_map->bytes().subspan(sr.offset + td.byte_offset, td.byte_extent);
      const auto actual = (*prepared)->weight_bytes(w);
      ASSERT_EQ(actual.size(), expected_src.size());
      if (w.kind == WeightPlacement::Kind::kSourceBytes &&
          binding.role == models::TensorRole::kTokenEmbedding) {
        EXPECT_EQ(
            std::memcmp(actual.data(), expected_src.data(), actual.size()), 0);
        checked_mapped = true;
      } else if (w.kind == WeightPlacement::Kind::kTransformed &&
                 binding.role == models::TensorRole::kOutputNorm) {
        // TestOnlyExecution copies primary weight bytes verbatim when
        // parameters are empty and no auxiliaries are fused.
        EXPECT_EQ(
            std::memcmp(actual.data(), expected_src.data(), actual.size()), 0);
        checked_transformed = true;
      }
    }
    EXPECT_TRUE(checked_mapped);
    EXPECT_TRUE(checked_transformed);

    // Transient charges released on BOTH unified and Metal budgets.
    EXPECT_EQ(dual_ledger.unified_reserved(),
              live_plan.estimate().steady_bytes());
    EXPECT_EQ(dual_ledger.metal_working_set_reserved(),
              live_plan.estimate().metal_steady_bytes);
  }
  EXPECT_EQ(dual_ledger.unified_reserved(), 0U);
  EXPECT_EQ(dual_ledger.metal_working_set_reserved(), 0U);

  // Deleting the referenced program asset between assess() and prepare() must
  // fail cleanly and release BOTH unified and Metal ledger charges.
  std::filesystem::remove(dir_.path() / "derived" / prog_key);
  auto missing_prog_res = dual_ledger.reserve(live_plan);
  ASSERT_TRUE(missing_prog_res) << missing_prog_res.error().detail;
  auto missing_prog_prep =
      prepare(*model_, live_plan, std::move(*missing_prog_res), *impl, reopened,
              std::stop_token{});
  ASSERT_FALSE(missing_prog_prep);
  EXPECT_EQ(missing_prog_prep.error().code, ErrorCode::kNotFound);
  EXPECT_EQ(dual_ledger.unified_reserved(), 0U);
  EXPECT_EQ(dual_ledger.metal_working_set_reserved(), 0U);
}

// Contract: loading a cached transformed weight during prepare() streams
// directly into the Metal buffer without allocating a full-size temporary host
// copy (measured against a 1 MiB positive control; the local operator new
// observer captures thread-local C++ heap allocations and does not observe
// Metal/IOKit/mmap allocations) and binds bytes matching the independently
// expected fixture transform result without reading private cache files.
TEST_F(PreparationGpuTest, CachedTransformedWeightLoadAvoidsFullSizeHostCopy) {
  constexpr std::size_t kLargeWeightBytes = 1024ULL * 1024ULL;
  // Build a Qwen3 GGUF fixture with compact metadata (vocabulary=32) and a
  // 1 MiB F32 gate projection (feed_forward=1024 * hidden=256 * 4B = 1048576B).
  testing::Qwen3Shape big_shape;
  big_shape.layers = 1;
  big_shape.hidden = 256;
  big_shape.query_heads = 4;
  big_shape.key_value_heads = 2;
  big_shape.head_dimension = 64;
  big_shape.feed_forward = 1024;
  big_shape.vocabulary = 32;
  const models::ArtifactId big_id =
      testing::publish_files(
          store_, {{"qwen3-big.gguf", testing::qwen3_gguf(big_shape)}})
          .manifest()
          .id;
  auto indexed = models::describe(store_, big_id, models::ParseLimits{});
  ASSERT_TRUE(indexed && indexed->inspection);
  auto big_model =
      models::AdapterRegistry::default_adapters().resolve(*indexed->inspection);
  ASSERT_TRUE(big_model) << big_model.error().detail;

  testing::TestOnlyExecution::Options opts;
  opts.transformed_roles = {models::TensorRole::kGateProjection};
  opts.transform_parameters = "direct-load-v1";
  auto impl = std::make_shared<testing::TestOnlyExecution>(opts);
  ExecutionRegistry reg;
  reg.add(impl);

  const WorkloadSettings cfg{.cache_budget_bytes = 2ULL << 20U,
                             .worker_limit = 1,
                             .max_context_tokens = 64,
                             .max_batch_tokens = 16};
  auto configured =
      configure_model(store_, *big_model, device_, reg, cfg, std::stop_token{});
  ASSERT_TRUE(configured) << configured.error().detail;
  if (!configured->plan.has_value()) {
    GTEST_FAIL() << "missing configured plan";
  }
  const ExecutionPlan& big_cfg_plan = *configured->plan;
  ASSERT_EQ(big_cfg_plan.transform_assets().size(), 1U);
  ASSERT_EQ(big_cfg_plan.transform_assets()[0].output_bytes, kLargeWeightBytes);

  // Positive control: prove our local operator new observer detects a 1 MiB
  // host heap allocation.
  {
    const ScopedLoadAllocTracker control_tracker;
    std::vector<std::byte> control_buf(kLargeWeightBytes, std::byte{1});
    EXPECT_EQ(control_buf.size(), kLargeWeightBytes);
    EXPECT_GE(control_tracker.snapshot().max_single_bytes, kLargeWeightBytes);
  }

  // Reopen with a backend that refuses transform() calls to prove cached reuse.
  testing::TestOnlyExecution::Options reuse_opts = opts;
  reuse_opts.refuse_transforms = true;
  auto reuse_impl = std::make_shared<testing::TestOnlyExecution>(reuse_opts);
  ExecutionRegistry reuse_reg;
  reuse_reg.add(reuse_impl);

  models::ModelStore reopened = testing::open_store(dir_.path());
  auto loaded_plan =
      load_active_configuration(reopened, *big_model, device_, reuse_reg);
  ASSERT_TRUE(loaded_plan) << loaded_plan.error().detail;
  const Assessment live =
      assess(*loaded_plan, *big_model, device_, reuse_reg, ledger_);
  ASSERT_EQ(live.status, Assessment::Status::kEligible);
  if (!live.plan.has_value()) {
    GTEST_FAIL() << "missing live load plan";
  }
  const LoadPlan& big_live_plan = *live.plan;
  auto res = ledger_.reserve(big_live_plan);
  ASSERT_TRUE(res) << res.error().detail;

  // Measure thread-local C++ heap allocations during cached prepare().
  LoadAllocScopeState measured{};
  Result<std::shared_ptr<const PreparedModel>> prepared =
      std::unexpected(Error{.stage = Stage::kPreparation,
                            .code = ErrorCode::kInvalidArgument,
                            .retryability = Retryability::kPermanent,
                            .artifact = {},
                            .file = {},
                            .detail = "uninitialized"});
  {
    const ScopedLoadAllocTracker tracker;
    prepared = prepare(*big_model, big_live_plan, std::move(*res), *reuse_impl,
                       reopened, std::stop_token{});
    measured = tracker.snapshot();
  }
  ASSERT_TRUE(prepared) << prepared.error().detail;
  // No full-weight temporary staging buffer relative to the 1 MiB fixture size.
  EXPECT_LT(measured.max_single_bytes, kLargeWeightBytes);

  // Independently compute expected transformed bytes from the public source
  // artifact (no private derived-store filenames) and compare byte-for-byte.
  auto art_lease = reopened.open_artifact(big_id);
  ASSERT_TRUE(art_lease) << art_lease.error().detail;
  auto src_map = art_lease->map_file(0);
  ASSERT_TRUE(src_map) << src_map.error().detail;
  if (!big_model->artifact.tensors.has_value()) {
    GTEST_FAIL() << "missing artifact tensors";
  }
  const auto& tset = *big_model->artifact.tensors;

  std::uint32_t acc = 2166136261U;
  for (const char c : opts.transform_parameters) {
    acc = (acc ^ static_cast<std::uint8_t>(c)) * 16777619U;
  }
  const std::uint8_t expected_mix = static_cast<std::uint8_t>(
      (acc ^ (acc >> 8U) ^ (acc >> 16U) ^ (acc >> 24U)) & 0xFFU);

  bool verified = false;
  for (const PreparedWeight& w : (*prepared)->weights()) {
    if (big_model->bindings[w.binding].role ==
        models::TensorRole::kGateProjection) {
      const auto& td = tset.tensors[big_model->bindings[w.binding].tensor];
      const auto& sr = tset.storages[td.storage];
      const auto src =
          src_map->bytes().subspan(sr.offset + td.byte_offset, td.byte_extent);
      ASSERT_EQ(src.size(), kLargeWeightBytes);
      std::vector<std::byte> expected(kLargeWeightBytes);
      for (std::size_t i = 0; i < kLargeWeightBytes; ++i) {
        expected[i] = static_cast<std::byte>(static_cast<std::uint8_t>(src[i]) ^
                                             expected_mix);
      }
      const auto actual = (*prepared)->weight_bytes(w);
      ASSERT_EQ(actual.size(), kLargeWeightBytes);
      EXPECT_EQ(std::memcmp(actual.data(), expected.data(), kLargeWeightBytes),
                0);
      verified = true;
    }
  }
  EXPECT_TRUE(verified);
}

// Contract: binding a real PreparedModel into InferenceEngine inherits all
// planned bounds without manual mirroring, rejects explicit overrides exceeding
// the reservation, enforces `reserved_sessions` and `session_storage_spec`,
// accounts for closed-but-retained session backing on the ReservationLedger
// under both ample and tight capacity while keeping closed views valid and
// distinct, releases overlapping charges when retained owners drop, and
// prevents a second engine from duplicating pools against one PreparedModel.
TEST_F(PreparationGpuTest,
       BoundPreparedModelEnforcesHostAndSessionReservations) {
  testing::Qwen3Shape st_shape;
  st_shape.vocabulary = 264;
  auto files = testing::qwen3_safetensors(st_shape);
  for (auto& f : files) {
    if (f.path == "tokenizer.json") {
      f.bytes = testing::to_bytes(testing::minimal_qwen3_tokenizer_json());
    }
  }
  const models::ArtifactId st_id =
      testing::publish_files(store_, files).manifest().id;
  auto indexed = models::describe(store_, st_id, models::ParseLimits{});
  ASSERT_TRUE(indexed && indexed->inspection);
  auto resolved =
      models::AdapterRegistry::default_adapters().resolve(*indexed->inspection);
  ASSERT_TRUE(resolved) << resolved.error().detail;
  resolved->tokenizer.eos_tokens = {256, 258};

  auto lease = store_.open_artifact(st_id);
  ASSERT_TRUE(lease) << lease.error().detail;
  auto compiled_tok = tokenizer::compile_tokenizer(
      store_, *lease, *resolved,
      tokenizer::CompileTokenizerOptions{.chat_template_override =
                                             "{% include 'metallm/qwen3' %}"},
      std::stop_token{});
  ASSERT_TRUE(compiled_tok) << compiled_tok.error().detail;
  auto prepared_tok =
      tokenizer::PreparedTokenizer::load_compiled(compiled_tok->path);
  ASSERT_TRUE(prepared_tok) << prepared_tok.error().detail;

  auto impl = std::make_shared<testing::TestOnlyExecution>();
  ExecutionRegistry reg;
  reg.add(impl);

  WorkloadSettings cfg;
  cfg.cache_budget_bytes = 64ULL << 20U;
  cfg.worker_limit = 2;
  cfg.max_context_tokens = 64;
  cfg.max_batch_tokens = 16;
  cfg.max_output_tokens = 32;
  cfg.max_output_text_bytes = 16U << 10U;
  cfg.max_output_queue_bytes = 8U << 10U;
  cfg.max_in_flight_requests = 4;
  cfg.scratch_pool_size = 2;
  cfg.max_cache_entries = 16;
  cfg.max_stop_strings = 4;
  cfg.max_stop_string_bytes = 64;
  cfg.max_stop_tokens = 16;
  cfg.reserved_sessions = 2;
  cfg.session_max_history_messages = 32;
  cfg.session_max_history_text_bytes = 128U << 10U;
  cfg.session_tool_count = 1;
  cfg.session_retained_tool_text_bytes = 43;
  cfg.session_shared_prefix_scope_bytes = 12;

  auto configured =
      configure_model(store_, *resolved, device_, reg, cfg, std::stop_token{},
                      (*prepared_tok)->resources());
  ASSERT_TRUE(configured) << configured.error().detail;
  if (!configured->plan.has_value()) {
    GTEST_FAIL() << "missing configured plan";
  }

  tokenizer::ToolDefinition tool{
      .name = "lookup",
      .description = "Look up value",
      .parameters_json = "{\"type\":\"object\"}",
      .raw_json = "{\"x\":1}",
  };
  const std::string payload_a(120U << 10U, 'a');
  const std::string payload_b(120U << 10U, 'b');
  const std::string payload_c(120U << 10U, 'c');
  const auto make_opts = [&](const std::string& content,
                             tokenizer::PromptMessage& storage) {
    storage.role = tokenizer::MessageRole::kUser;
    storage.content = content;
    inference::SessionOptions o;
    o.shared_prefix_scope = "tenant-alpha";
    o.prompt_options.tools = std::span(&tool, 1);
    o.initial_messages = std::span(&storage, 1);
    return o;
  };

  // --- Part A: Ample capacity (overlapping retained backing is charged and
  // released, second engine on same PreparedModel is refused until teardown).
  const ReservationLedger ample_ledger(
      device_.unified_memory_bytes > 0 ? device_.unified_memory_bytes
                                       : device_.recommended_max_working_set,
      device_.recommended_max_working_set);
  const Assessment live_ample =
      assess(*configured->plan, *resolved, device_, reg, ample_ledger);
  ASSERT_EQ(live_ample.status, Assessment::Status::kEligible);
  if (!live_ample.plan.has_value()) {
    GTEST_FAIL() << "missing live load plan";
  }
  const LoadPlan& ample_plan = *live_ample.plan;

  {
    auto res = ample_ledger.reserve(ample_plan);
    ASSERT_TRUE(res) << res.error().detail;
    auto prepared = prepare(*resolved, ample_plan, std::move(*res), *impl,
                            store_, std::stop_token{});
    ASSERT_TRUE(prepared) << prepared.error().detail;
    const std::uint64_t steady_unified = ample_ledger.unified_reserved();
    const std::uint64_t steady_metal =
        ample_ledger.metal_working_set_reserved();
    EXPECT_EQ(steady_unified, ample_plan.estimate().steady_bytes());
    EXPECT_EQ(steady_metal, ample_plan.estimate().metal_steady_bytes);

    // 1. Ordinary engine creation with NO manual mirroring binds the exact
    // planned host storage.
    inference::EngineConfig eng_cfg;
    eng_cfg.model = *resolved;
    eng_cfg.tokenizer = *prepared_tok;
    eng_cfg.prepared_model = *prepared;
    auto engine = inference::InferenceEngine::create(std::move(eng_cfg));
    ASSERT_TRUE(engine) << engine.error().detail;
    EXPECT_EQ((*engine)->host_storage_requirements(),
              (*prepared)->plan().host_storage_requirements());
    EXPECT_EQ((*engine)->reserved_session_limit(),
              std::optional<std::uint32_t>{2U});

    // 2. Explicit oversized EngineConfig bounds are rejected before allocation.
    {
      inference::EngineConfig over_out;
      over_out.model = *resolved;
      over_out.tokenizer = *prepared_tok;
      over_out.prepared_model = *prepared;
      over_out.max_output_tokens = 64;  // Plan reserved 32.
      auto bad = inference::InferenceEngine::create(std::move(over_out));
      ASSERT_FALSE(bad);
      EXPECT_EQ(bad.error().code, ErrorCode::kLimitExceeded);
    }
    {
      inference::EngineConfig over_queue;
      over_queue.model = *resolved;
      over_queue.tokenizer = *prepared_tok;
      over_queue.prepared_model = *prepared;
      over_queue.max_output_queue_bytes = 32U << 10U;  // Plan reserved 8 KiB.
      auto bad = inference::InferenceEngine::create(std::move(over_queue));
      ASSERT_FALSE(bad);
      EXPECT_EQ(bad.error().code, ErrorCode::kLimitExceeded);
    }

    // 3. A second InferenceEngine bound to the SAME PreparedModel must be
    // refused so it cannot duplicate host pools or double-spend capacity.
    {
      inference::EngineConfig dup_eng;
      dup_eng.model = *resolved;
      dup_eng.tokenizer = *prepared_tok;
      dup_eng.prepared_model = *prepared;
      auto second_engine =
          inference::InferenceEngine::create(std::move(dup_eng));
      ASSERT_FALSE(second_engine);
      EXPECT_EQ(second_engine.error().code, ErrorCode::kBusy);
      EXPECT_EQ(second_engine.error().retryability, Retryability::kTransient);
      EXPECT_EQ(ample_ledger.unified_reserved(), steady_unified);
      EXPECT_EQ(ample_ledger.metal_working_set_reserved(), steady_metal);
    }

    // 4. Open 2 reserved sessions filled with 120 KiB of distinct content.
    tokenizer::PromptMessage msg_a;
    tokenizer::PromptMessage msg_b;
    tokenizer::PromptMessage msg_c;
    const auto opts_a = make_opts(payload_a, msg_a);
    const auto opts_b = make_opts(payload_b, msg_b);
    const auto opts_c = make_opts(payload_c, msg_c);

    auto s1 = (*engine)->open_session(opts_a);
    ASSERT_TRUE(s1) << s1.error().detail;
    EXPECT_EQ((*s1)->storage_requirements(),
              (*prepared)->plan().session_storage_requirements());
    auto s2 = (*engine)->open_session(opts_b);
    ASSERT_TRUE(s2) << s2.error().detail;
    EXPECT_EQ((*engine)->open_session_count(), 2U);

    // 3rd open while 2 are open is refused without altering sessions or ledger.
    auto s3_excess = (*engine)->open_session(opts_c);
    ASSERT_FALSE(s3_excess);
    EXPECT_EQ(s3_excess.error().code, ErrorCode::kResourceExhausted);
    EXPECT_EQ(s3_excess.error().retryability, Retryability::kTransient);
    EXPECT_EQ((*engine)->open_session_count(), 2U);
    EXPECT_EQ(ample_ledger.unified_reserved(), steady_unified);
    EXPECT_EQ(ample_ledger.metal_working_set_reserved(), steady_metal);

    // Retain views into s1, close s1 while keeping s1 alive, and check
    // oversized rejection first.
    std::array<tokenizer::PromptMessage, 1> view_a{};
    ASSERT_TRUE((*s1)->messages(view_a));
    EXPECT_EQ(view_a[0].content, payload_a);

    (*s1)->close();
    EXPECT_EQ((*engine)->open_session_count(), 1U);

    inference::SessionOptions oversized_sess = opts_c;
    oversized_sess.max_history_text_bytes = 256U << 10U;  // Plan reserved 128K.
    auto bad_sess = (*engine)->open_session(oversized_sess);
    ASSERT_FALSE(bad_sess);
    EXPECT_EQ(bad_sess.error().code, ErrorCode::kLimitExceeded);
    EXPECT_EQ((*engine)->open_session_count(), 1U);

    // Under ample capacity, opening replacement s3 while closed s1 is retained
    // charges the exact overlapping session bytes on the unified ledger,
    // keeping s1's old 120 KiB bytes readable, distinct, and unchanged.
    auto s3 = (*engine)->open_session(opts_c);
    ASSERT_TRUE(s3) << s3.error().detail;
    EXPECT_EQ((*engine)->open_session_count(), 2U);
    EXPECT_EQ(ample_ledger.unified_reserved(),
              steady_unified + (*prepared)
                                   ->plan()
                                   .session_storage_requirements()
                                   .total_session_bytes);
    EXPECT_EQ(ample_ledger.metal_working_set_reserved(), steady_metal);

    std::array<tokenizer::PromptMessage, 1> view_b{};
    std::array<tokenizer::PromptMessage, 1> view_c{};
    ASSERT_TRUE((*s2)->messages(view_b));
    ASSERT_TRUE((*s3)->messages(view_c));
    EXPECT_EQ(view_a[0].content, payload_a);
    EXPECT_EQ(view_b[0].content, payload_b);
    EXPECT_EQ(view_c[0].content, payload_c);
    EXPECT_NE(view_a[0].content.data(), view_b[0].content.data());
    EXPECT_NE(view_b[0].content.data(), view_c[0].content.data());
    EXPECT_NE(view_a[0].content.data(), view_c[0].content.data());

    // Releasing the retained closed owner s1 immediately releases the
    // overlapping ledger charge back to steady.
    s1->reset();
    EXPECT_EQ(ample_ledger.unified_reserved(), steady_unified);
    EXPECT_EQ(ample_ledger.metal_working_set_reserved(), steady_metal);

    // Closing AND releasing s2 frees physical backing for zero-extra-charge
    // reuse.
    (*s2)->close();
    s2->reset();
    auto s4 = (*engine)->open_session(opts_a);
    ASSERT_TRUE(s4) << s4.error().detail;
    EXPECT_EQ((*engine)->open_session_count(), 2U);
    EXPECT_EQ(ample_ledger.unified_reserved(), steady_unified);

    // Destroy all sessions and the first engine, then verify rebinding a new
    // engine to the same PreparedModel succeeds.
    s3->reset();
    s4->reset();
    engine->reset();

    inference::EngineConfig rebind_cfg;
    rebind_cfg.model = *resolved;
    rebind_cfg.tokenizer = *prepared_tok;
    rebind_cfg.prepared_model = *prepared;
    auto rebound = inference::InferenceEngine::create(std::move(rebind_cfg));
    ASSERT_TRUE(rebound) << rebound.error().detail;
  }
  EXPECT_EQ(ample_ledger.unified_reserved(), 0U);
  EXPECT_EQ(ample_ledger.metal_working_set_reserved(), 0U);

  // --- Part B: Tight capacity (cannot fund a 3rd overlapping session arena
  // while closed s1 is retained; refuses cleanly, then succeeds once s1 drops).
  const std::uint64_t tight_unified_cap = ample_plan.estimate().peak_bytes();
  const ReservationLedger tight_ledger(tight_unified_cap,
                                       device_.recommended_max_working_set);
  const Assessment live_tight =
      assess(*configured->plan, *resolved, device_, reg, tight_ledger);
  ASSERT_EQ(live_tight.status, Assessment::Status::kEligible);
  if (!live_tight.plan.has_value()) {
    GTEST_FAIL() << "missing tight live plan";
  }
  {
    auto res = tight_ledger.reserve(*live_tight.plan);
    ASSERT_TRUE(res) << res.error().detail;
    auto prepared = prepare(*resolved, *live_tight.plan, std::move(*res), *impl,
                            store_, std::stop_token{});
    ASSERT_TRUE(prepared) << prepared.error().detail;
    const std::uint64_t steady_u = tight_ledger.unified_reserved();
    const std::uint64_t steady_m = tight_ledger.metal_working_set_reserved();

    inference::EngineConfig eng_cfg;
    eng_cfg.model = *resolved;
    eng_cfg.tokenizer = *prepared_tok;
    eng_cfg.prepared_model = *prepared;
    auto engine = inference::InferenceEngine::create(std::move(eng_cfg));
    ASSERT_TRUE(engine) << engine.error().detail;

    tokenizer::PromptMessage msg_a;
    tokenizer::PromptMessage msg_b;
    tokenizer::PromptMessage msg_c;
    auto s1 = (*engine)->open_session(make_opts(payload_a, msg_a));
    auto s2 = (*engine)->open_session(make_opts(payload_b, msg_b));
    ASSERT_TRUE(s1 && s2);
    std::array<tokenizer::PromptMessage, 1> view_a{};
    ASSERT_TRUE((*s1)->messages(view_a));

    (*s1)->close();
    EXPECT_EQ((*engine)->open_session_count(), 1U);

    // Replacement must fail cleanly under tight capacity while s1 retains its
    // backing, leaving s1's views, s2, open count, and ledger balances intact.
    auto blocked = (*engine)->open_session(make_opts(payload_c, msg_c));
    ASSERT_FALSE(blocked);
    EXPECT_EQ(blocked.error().code, ErrorCode::kResourceExhausted);
    EXPECT_EQ(blocked.error().retryability, Retryability::kTransient);
    EXPECT_EQ((*engine)->open_session_count(), 1U);
    EXPECT_EQ(view_a[0].content, payload_a);
    EXPECT_FALSE((*s2)->is_closed());
    EXPECT_EQ(tight_ledger.unified_reserved(), steady_u);
    EXPECT_EQ(tight_ledger.metal_working_set_reserved(), steady_m);

    // Releasing retained closed s1 frees physical backing so replacement now
    // succeeds with zero extra charge.
    s1->reset();
    auto s3 = (*engine)->open_session(make_opts(payload_c, msg_c));
    ASSERT_TRUE(s3) << s3.error().detail;
    EXPECT_EQ((*engine)->open_session_count(), 2U);
    EXPECT_EQ(tight_ledger.unified_reserved(), steady_u);
  }
  EXPECT_EQ(tight_ledger.unified_reserved(), 0U);
  EXPECT_EQ(tight_ledger.metal_working_set_reserved(), 0U);
}

// Contract: `drain_active_uses()` blocks until outstanding ActiveUse tokens
// release, and an outstanding asynchronous ActiveUse token keeps the
// PreparedModel (buffers, mappings, artifact lease, and steady dual-budget
// reservation) alive even after the last caller `shared_ptr<const
// PreparedModel>` is dropped and after reconfiguration; releasing the token
// returns both unified and Metal ledger charges to 0 and unblocks deletion.
TEST_F(PreparationGpuTest,
       DelayedAsyncActiveUseAndReconfigurationLeaveActiveUsersSafe) {
  auto impl = std::make_shared<testing::TestOnlyExecution>();
  ExecutionRegistry reg;
  reg.add(impl);

  const WorkloadSettings w1{.cache_budget_bytes = 1ULL << 20U,
                            .worker_limit = 1,
                            .max_context_tokens = 64,
                            .max_batch_tokens = 16};
  auto cfg1 =
      configure_model(store_, *model_, device_, reg, w1, std::stop_token{});
  ASSERT_TRUE(cfg1) << cfg1.error().detail;
  if (!cfg1->plan.has_value()) {
    GTEST_FAIL() << "missing initial configured plan";
  }
  const ExecutionPlan plan1 = *cfg1->plan;

  const ReservationLedger dual_ledger(1ULL << 32U, 1ULL << 32U);
  const Assessment a1 = assess(plan1, *model_, device_, reg, dual_ledger);
  ASSERT_EQ(a1.status, Assessment::Status::kEligible);
  if (!a1.plan.has_value()) {
    GTEST_FAIL() << "missing initial live plan";
  }
  const LoadPlan& load1 = *a1.plan;
  auto prep1_res = prepare(*model_, load1, dual_ledger.reserve(load1).value(),
                           *impl, store_, std::stop_token{});
  ASSERT_TRUE(prep1_res) << prep1_res.error().detail;
  std::shared_ptr<const PreparedModel> prep1 = std::move(*prep1_res);

  // 1. Verify `drain_active_uses()` stays pending while an ActiveUse token is
  // retained and completes after release. RAII guard releases the token and
  // joins the drainer thread even if an ASSERT_* fails.
  {
    std::mutex drain_mu;
    std::condition_variable drain_cv;
    bool drain_entered = false;
    bool drain_finished = false;
    struct DrainGuard {
      PreparedModel::ActiveUse token;
      std::thread drainer;
      ~DrainGuard() {
        token.release();
        if (drainer.joinable()) {
          drainer.join();
        }
      }
    } drain_guard{prep1->acquire_active_use(), {}};
    EXPECT_EQ(prep1->active_use_count(), 1U);
    drain_guard.drainer = std::thread([&] {
      {
        const std::scoped_lock lock(drain_mu);
        drain_entered = true;
      }
      drain_cv.notify_all();
      prep1->drain_active_uses();
      {
        const std::scoped_lock lock(drain_mu);
        drain_finished = true;
      }
      drain_cv.notify_all();
    });
    {
      std::unique_lock lock(drain_mu);
      ASSERT_TRUE(drain_cv.wait_for(lock, std::chrono::seconds(5),
                                    [&] { return drain_entered; }));
      // Give the drainer thread a bounded window to enter drain_active_uses()
      // and confirm it stays blocked while `token` is retained.
      EXPECT_FALSE(drain_cv.wait_for(lock, std::chrono::milliseconds(50),
                                     [&] { return drain_finished; }));
      EXPECT_EQ(prep1->active_use_count(), 1U);
    }
    drain_guard.token.release();
    {
      std::unique_lock lock(drain_mu);
      ASSERT_TRUE(drain_cv.wait_for(lock, std::chrono::seconds(5),
                                    [&] { return drain_finished; }));
    }
    drain_guard.drainer.join();
    EXPECT_EQ(prep1->active_use_count(), 0U);
  }

  // 2. Acquire an async ActiveUse simulating an in-flight GPU/ANE command
  // buffer, reconfigure while active, then drop the last external caller
  // handle while ActiveUse is held.
  PreparedModel::ActiveUse async_token = prep1->acquire_active_use();
  EXPECT_EQ(prep1->active_use_count(), 1U);

  // Reconfigure the model to a new plan while prep1 has an active user.
  const WorkloadSettings w2{.cache_budget_bytes = 2ULL << 20U,
                            .worker_limit = 2,
                            .max_context_tokens = 64,
                            .max_batch_tokens = 16};
  auto cfg2 =
      configure_model(store_, *model_, device_, reg, w2, std::stop_token{});
  ASSERT_TRUE(cfg2) << cfg2.error().detail;
  if (!cfg2->plan.has_value()) {
    GTEST_FAIL() << "missing reconfigured plan";
  }
  EXPECT_NE(cfg2->plan->plan_id(), plan1.plan_id());
  EXPECT_EQ(prep1->execution_plan_id(), plan1.plan_id());

  // Deterministic CV gate (zero sleeps): move ActiveUse to a background thread
  // owned by an RAII guard that opens the gate and joins even on ASSERT_* fail.
  std::mutex gate_mu;
  std::condition_variable gate_cv;
  bool worker_started = false;
  bool allow_release = false;
  bool token_released = false;

  struct WorkerGuard {
    std::mutex* mu = nullptr;
    std::condition_variable* cv = nullptr;
    bool* allow = nullptr;
    std::thread worker;
    ~WorkerGuard() {
      if (mu != nullptr && allow != nullptr) {
        {
          const std::scoped_lock lock(*mu);
          *allow = true;
        }
        cv->notify_all();
      }
      if (worker.joinable()) {
        worker.join();
      }
    }
  } worker_guard{&gate_mu, &gate_cv, &allow_release, {}};

  worker_guard.worker =
      std::thread([token = std::move(async_token), &gate_mu, &gate_cv,
                   &worker_started, &allow_release, &token_released]() mutable {
        {
          std::unique_lock lock(gate_mu);
          worker_started = true;
          gate_cv.notify_all();
          gate_cv.wait_for(lock, std::chrono::seconds(5),
                           [&] { return allow_release; });
        }
        token.release();
        {
          const std::scoped_lock lock(gate_mu);
          token_released = true;
        }
        gate_cv.notify_all();
      });

  {
    std::unique_lock lock(gate_mu);
    ASSERT_TRUE(gate_cv.wait_for(lock, std::chrono::seconds(5),
                                 [&] { return worker_started; }));
  }

  // Drop the last external caller reference while ActiveUse is still held!
  prep1.reset();
  EXPECT_EQ(dual_ledger.unified_reserved(), load1.estimate().steady_bytes());
  EXPECT_EQ(dual_ledger.metal_working_set_reserved(),
            load1.estimate().metal_steady_bytes);

  // Artifact lease is still pinned by ActiveUse, blocking immediate deletion.
  std::stop_source stopped;
  stopped.request_stop();
  auto blocked_remove =
      store_.remove(model_->artifact.manifest.id, stopped.get_token());
  ASSERT_FALSE(blocked_remove);
  EXPECT_EQ(blocked_remove.error().code, ErrorCode::kCancelled);

  // Release the ActiveUse token and verify deterministic teardown.
  {
    const std::scoped_lock lock(gate_mu);
    allow_release = true;
  }
  gate_cv.notify_all();
  {
    std::unique_lock lock(gate_mu);
    ASSERT_TRUE(gate_cv.wait_for(lock, std::chrono::seconds(5),
                                 [&] { return token_released; }));
  }
  worker_guard.worker.join();

  EXPECT_EQ(dual_ledger.unified_reserved(), 0U);
  EXPECT_EQ(dual_ledger.metal_working_set_reserved(), 0U);
  auto removed =
      store_.remove(model_->artifact.manifest.id, stopped.get_token());
  ASSERT_TRUE(removed) << removed.error().detail;
}

// Contract: configuring, reopening, assessing, and preparing an overlap-capable
// ANE-prefill / Metal-decode plan on the real Metal device gives both explicit
// handoff and automatic staging valid consumer lifetimes and disjoint prepared
// Metal buffer ranges from equal-storage decode scratch (binding check only;
// no device inference is executed).
TEST_F(PreparationGpuTest,
       OverlapHandoffAndAutomaticStagingBindDisjointMetalRanges) {
  constexpr std::uint64_t kKiB = 1ULL << 10U;
  auto graph = compile_logical_graph(*model_);
  ASSERT_TRUE(graph) << graph.error().detail;
  std::optional<std::int32_t> proj_step_opt;
  for (std::size_t i = 0; i < graph->ops.size(); ++i) {
    if (graph->ops[i].kind == GraphOpKind::kOutputProjection) {
      proj_step_opt = static_cast<std::int32_t>(i);
    }
  }
  if (!proj_step_opt.has_value()) {
    GTEST_FAIL() << "missing kOutputProjection op";
  }
  const std::int32_t proj_step = *proj_step_opt;
  ASSERT_GT(proj_step, 1);

  for (const bool explicit_staging : {true, false}) {
    SCOPED_TRACE(explicit_staging ? "explicit_handoff" : "automatic_staging");
    const testing::TempDir tmp;
    models::ModelStore tmp_store = testing::open_store(tmp.path());
    const models::ArtifactId id =
        testing::publish_files(tmp_store,
                               {{"qwen3.gguf", testing::qwen3_gguf({})}})
            .manifest()
            .id;
    auto idx = models::describe(tmp_store, id, models::ParseLimits{});
    ASSERT_TRUE(idx && idx->inspection);
    auto resolved =
        models::AdapterRegistry::default_adapters().resolve(*idx->inspection);
    ASSERT_TRUE(resolved) << resolved.error().detail;

    testing::TestOnlyExecution::Options opts;
    AnePrefillCapability cap;
    cap.full_graph_coverage = true;
    cap.exports_all_state_to_metal = true;
    cap.exports_final_normalized_row = true;
    cap.masks_last_chunk_padding = true;
    cap.max_chunk_tokens = 32;
    cap.ane_scratch_bytes = 8 * kKiB;
    cap.handoff_staging_bytes = explicit_staging ? 0 : (8 * kKiB);
    cap.supports_overlap_with_decode = true;
    MeasuredPlacementEvidence ev;
    ev.prefers_ane_fresh = true;
    ev.prefers_ane_resumed = false;
    cap.measured_evidence = std::move(ev);
    opts.ane_capability = cap;
    opts.scratch_schedule_builder =
        [=](const models::ResolvedModel&, const ShapeEnvelope&,
            ExecutionTarget t) -> Result<ScratchScheduleSpec> {
      ScratchScheduleSpec sc;
      sc.allow_prefill_decode_overlap = true;
      if (t == ExecutionTarget::kMetal) {
        ScratchBufferSpec dec;
        dec.id = 1;
        dec.name = "decode_ws";
        dec.phase = ExecutionPhase::kDecode;
        dec.size_bytes = 8 * kKiB;
        dec.first_step = 0;
        dec.last_step = 0;
        dec.cpu_visible = true;
        dec.metal_resident = true;
        sc.buffers.push_back(std::move(dec));
      } else {
        ScratchBufferSpec ane;
        ane.id = 2;
        ane.name = "ane_prediction";
        ane.phase = ExecutionPhase::kPrefill;
        ane.target = ExecutionTarget::kAne;
        ane.size_bytes = 8 * kKiB;
        ane.first_step = 0;
        ane.last_step = proj_step - 1;
        ane.metal_resident = false;
        ane.role = ScratchBufferRole::kPrediction;
        sc.buffers.push_back(std::move(ane));
        if (explicit_staging) {
          ScratchBufferSpec handoff;
          handoff.id = 3;
          handoff.name = "hidden_row";
          handoff.phase = ExecutionPhase::kHandoff;
          handoff.target = ExecutionTarget::kMetal;
          handoff.size_bytes = 8 * kKiB;
          handoff.first_step = proj_step - 1;
          handoff.last_step = proj_step;
          handoff.cpu_visible = true;
          handoff.metal_resident = true;
          handoff.role = ScratchBufferRole::kOutputHandoff;
          sc.buffers.push_back(std::move(handoff));
        }
      }
      return sc;
    };
    auto exec = std::make_shared<testing::TestOnlyExecution>(opts);
    ExecutionRegistry reg;
    reg.add(exec);

    const WorkloadSettings ws{.cache_budget_bytes = 1ULL << 20U,
                              .worker_limit = 2,
                              .max_context_tokens = 64,
                              .max_batch_tokens = 16};
    auto cfg = configure_model(tmp_store, *resolved, device_, reg, ws, {});
    ASSERT_TRUE(cfg) << cfg.error().detail;

    models::ModelStore reopened = testing::open_store(tmp.path());
    auto saved = load_active_configuration(reopened, *resolved, device_, reg);
    ASSERT_TRUE(saved) << saved.error().detail;
    const ReservationLedger ledger(1ULL << 32U, 1ULL << 32U);
    const Assessment live = assess(*saved, *resolved, device_, reg, ledger);
    ASSERT_EQ(live.status, Assessment::Status::kEligible);
    if (!live.plan.has_value()) {
      GTEST_FAIL() << "missing live Metal overlap plan";
    }
    const LoadPlan& live_plan = *live.plan;

    auto prep = prepare(*resolved, live_plan, ledger.reserve(live_plan).value(),
                        *exec, reopened, {});
    ASSERT_TRUE(prep) << prep.error().detail;

    const LoadPlan& plan = (*prep)->plan();
    ASSERT_TRUE(plan.scratch_layout().prefill_decode_overlap);
    const auto locate = [&](const PhaseSchedule& sched, ExecutionPhase phase,
                            ScratchBufferRole role) -> const ScratchPlacement* {
      for (const ScheduledStep& step : sched.steps) {
        for (const std::uint32_t bid : step.scratch_buffer_ids) {
          for (const ScratchPlacement& p : plan.scratch_layout().placements) {
            if (p.buffer_id == bid && p.phase == phase &&
                p.target == ExecutionTarget::kMetal && p.role == role) {
              EXPECT_GE(static_cast<std::int32_t>(step.step_index),
                        p.first_step);
              EXPECT_LE(static_cast<std::int32_t>(step.step_index),
                        p.last_step);
              return &p;
            }
          }
        }
      }
      return nullptr;
    };
    const ScratchPlacement* handoff =
        locate(plan.select_prefill_schedule(0), ExecutionPhase::kHandoff,
               explicit_staging ? ScratchBufferRole::kOutputHandoff
                                : ScratchBufferRole::kStaging);
    const ScratchPlacement* decode =
        locate(plan.decode_schedule(), ExecutionPhase::kDecode,
               ScratchBufferRole::kGeneral);
    ASSERT_NE(handoff, nullptr);
    ASSERT_NE(decode, nullptr);
    EXPECT_TRUE(handoff->arena_id != decode->arena_id ||
                handoff->offset + handoff->size_bytes <= decode->offset ||
                decode->offset + decode->size_bytes <= handoff->offset);

    // Verify prepared Metal scratch arenas physically back both placements.
    std::map<std::uint32_t, const PreparedScratchArena*> prepared_arenas;
    for (const PreparedScratchArena& a : (*prep)->scratch_arenas()) {
      prepared_arenas.emplace(a.arena_id, &a);
      EXPECT_LT(a.buffer, (*prep)->buffer_count());
    }
    ASSERT_TRUE(prepared_arenas.contains(handoff->arena_id));
    ASSERT_TRUE(prepared_arenas.contains(decode->arena_id));
    EXPECT_LE(handoff->offset + handoff->size_bytes,
              prepared_arenas.at(handoff->arena_id)->size_bytes);
    EXPECT_LE(decode->offset + decode->size_bytes,
              prepared_arenas.at(decode->arena_id)->size_bytes);
    EXPECT_EQ(plan.estimate().scratch_bytes,
              plan.scratch_layout().total_metal_bytes);
    EXPECT_GE(plan.estimate().scratch_bytes,
              handoff->size_bytes + decode->size_bytes);
  }
}

// Contract: configuring, reopening, assessing, reserving, and preparing a
// two-worker Metal overlap plan with prefill activations (0..proj-1), decode
// workspace (0..proj-1), and projection scratch (proj) binds disjoint,
// in-bounds prepared Metal ranges for concurrent prefill and decode projection
// with peak and reservation coverage >= 16 KiB, while an exclusive-use control
// preserves ordered reuse (binding check only; no device inference runs).
TEST_F(PreparationGpuTest,
       ConcurrentMetalPrefillAndDecodeProjectionBindDisjointMetalRanges) {
  constexpr std::uint64_t kKiB = 1ULL << 10U;
  auto graph = compile_logical_graph(*model_);
  ASSERT_TRUE(graph) << graph.error().detail;
  std::optional<std::int32_t> proj_step_opt;
  for (std::size_t i = 0; i < graph->ops.size(); ++i) {
    if (graph->ops[i].kind == GraphOpKind::kOutputProjection) {
      proj_step_opt = static_cast<std::int32_t>(i);
    }
  }
  if (!proj_step_opt.has_value()) {
    GTEST_FAIL() << "missing kOutputProjection op";
  }
  const std::int32_t proj_step = *proj_step_opt;
  ASSERT_GT(proj_step, 1);

  for (const bool allow_overlap : {true, false}) {
    SCOPED_TRACE(allow_overlap ? "concurrent_overlap" : "exclusive_control");
    const testing::TempDir tmp;
    models::ModelStore tmp_store = testing::open_store(tmp.path());
    const models::ArtifactId id =
        testing::publish_files(tmp_store,
                               {{"qwen3.gguf", testing::qwen3_gguf({})}})
            .manifest()
            .id;
    auto idx = models::describe(tmp_store, id, models::ParseLimits{});
    ASSERT_TRUE(idx && idx->inspection);
    auto resolved =
        models::AdapterRegistry::default_adapters().resolve(*idx->inspection);
    ASSERT_TRUE(resolved) << resolved.error().detail;

    testing::TestOnlyExecution::Options opts;
    opts.scratch_schedule_builder =
        [=](const models::ResolvedModel&, const ShapeEnvelope&,
            ExecutionTarget) -> Result<ScratchScheduleSpec> {
      ScratchScheduleSpec sc;
      sc.allow_prefill_decode_overlap = allow_overlap;
      ScratchBufferSpec pre;
      pre.id = 1;
      pre.name = "prefill_activations";
      pre.phase = ExecutionPhase::kPrefill;
      pre.size_bytes = 8 * kKiB;
      pre.first_step = 0;
      pre.last_step = proj_step - 1;
      ScratchBufferSpec dec;
      dec.id = 2;
      dec.name = "decode_workspace";
      dec.phase = ExecutionPhase::kDecode;
      dec.size_bytes = 4 * kKiB;
      dec.first_step = 0;
      dec.last_step = proj_step - 1;
      ScratchBufferSpec lg;
      lg.id = 3;
      lg.name = "logits";
      lg.phase = ExecutionPhase::kProjectAndSample;
      lg.size_bytes = 8 * kKiB;
      lg.first_step = proj_step;
      lg.last_step = proj_step;
      sc.buffers = {std::move(pre), std::move(dec), std::move(lg)};
      return sc;
    };
    auto exec = std::make_shared<testing::TestOnlyExecution>(opts);
    ExecutionRegistry reg;
    reg.add(exec);

    const WorkloadSettings ws{.cache_budget_bytes = 1ULL << 20U,
                              .worker_limit = 2,
                              .max_context_tokens = 64,
                              .max_batch_tokens = 32};
    auto cfg = configure_model(tmp_store, *resolved, device_, reg, ws, {});
    ASSERT_TRUE(cfg) << cfg.error().detail;

    models::ModelStore reopened = testing::open_store(tmp.path());
    auto saved = load_active_configuration(reopened, *resolved, device_, reg);
    ASSERT_TRUE(saved) << saved.error().detail;

    const ReservationLedger dual_ledger(1ULL << 32U, 1ULL << 32U);
    const Assessment live =
        assess(*saved, *resolved, device_, reg, dual_ledger);
    ASSERT_EQ(live.status, Assessment::Status::kEligible);
    if (!live.plan.has_value()) {
      GTEST_FAIL() << "missing live Metal projection plan";
    }
    const LoadPlan& live_plan = *live.plan;
    auto prep =
        prepare(*resolved, live_plan, dual_ledger.reserve(live_plan).value(),
                *exec, reopened, {});
    ASSERT_TRUE(prep) << prep.error().detail;

    const LoadPlan& plan = (*prep)->plan();
    EXPECT_EQ(plan.max_sequences(), 2U);
    EXPECT_EQ(plan.scratch_layout().prefill_decode_overlap, allow_overlap);
    EXPECT_EQ(plan.estimate().scratch_bytes,
              plan.scratch_layout().total_metal_bytes);
    EXPECT_EQ(dual_ledger.metal_working_set_reserved(),
              plan.estimate().metal_steady_bytes);

    const auto locate = [&](const PhaseSchedule& sched,
                            ExecutionPhase phase) -> const ScratchPlacement* {
      for (const ScheduledStep& step : sched.steps) {
        for (const std::uint32_t bid : step.scratch_buffer_ids) {
          for (const ScratchPlacement& p : plan.scratch_layout().placements) {
            if (p.buffer_id == bid && p.phase == phase) {
              EXPECT_GE(static_cast<std::int32_t>(step.step_index),
                        p.first_step);
              EXPECT_LE(static_cast<std::int32_t>(step.step_index),
                        p.last_step);
              return &p;
            }
          }
        }
      }
      return nullptr;
    };
    const ScratchPlacement* prefill =
        locate(plan.select_prefill_schedule(0), ExecutionPhase::kPrefill);
    const ScratchPlacement* handoff =
        locate(plan.select_prefill_schedule(0), ExecutionPhase::kHandoff);
    const ScratchPlacement* decode_proj =
        locate(plan.decode_schedule(), ExecutionPhase::kProjectAndSample);
    const ScratchPlacement* decode_ws =
        locate(plan.decode_schedule(), ExecutionPhase::kDecode);
    ASSERT_NE(prefill, nullptr);
    ASSERT_NE(handoff, nullptr);
    ASSERT_NE(decode_proj, nullptr);
    ASSERT_NE(decode_ws, nullptr);

    std::map<std::uint32_t, const PreparedScratchArena*> prepared_arenas;
    for (const PreparedScratchArena& a : (*prep)->scratch_arenas()) {
      prepared_arenas.emplace(a.arena_id, &a);
      EXPECT_LT(a.buffer, (*prep)->buffer_count());
    }
    for (const ScratchPlacement* p :
         {prefill, handoff, decode_proj, decode_ws}) {
      ASSERT_TRUE(prepared_arenas.contains(p->arena_id));
      EXPECT_LE(p->offset + p->size_bytes,
                prepared_arenas.at(p->arena_id)->size_bytes);
    }

    const auto ranges_disjoint = [&](const ScratchPlacement* a,
                                     const ScratchPlacement* b) {
      const auto* arena_a = prepared_arenas.at(a->arena_id);
      const auto* arena_b = prepared_arenas.at(b->arena_id);
      return arena_a->buffer != arena_b->buffer ||
             a->offset + a->size_bytes <= b->offset ||
             b->offset + b->size_bytes <= a->offset;
    };
    EXPECT_TRUE(ranges_disjoint(prefill, decode_ws));
    // Final-row handoff stays disjoint from projection writes in both modes.
    EXPECT_TRUE(ranges_disjoint(handoff, decode_proj));
    if (allow_overlap) {
      EXPECT_TRUE(ranges_disjoint(prefill, decode_proj));
      EXPECT_TRUE(ranges_disjoint(decode_ws, decode_proj));
      EXPECT_GE(plan.scratch_layout().peak_live_metal_bytes, 16 * kKiB);
      EXPECT_GE(plan.estimate().scratch_bytes, 16 * kKiB);
    } else {
      // Ordinary prefill (8 KiB) and logits (8 KiB) temporally reuse memory
      // while the designated final-row handoff stays disjoint.
      EXPECT_EQ(plan.scratch_layout().peak_live_metal_bytes,
                12 * kKiB + handoff->size_bytes);
      EXPECT_LE(plan.estimate().scratch_bytes, 12 * kKiB + handoff->size_bytes);
      EXPECT_LT(plan.estimate().scratch_bytes, 16 * kKiB);
    }
  }
}

// Contract: host allocation failure during InferenceEngine::create() or
// InferenceEngine::open_session() rolls back provisional exclusive binding,
// open session count, and overlapping ledger charges cleanly so existing and
// retained histories stay readable and subsequent retries succeed.
TEST_F(PreparationGpuTest,
       ConstructionFailureRollsBackEngineBindingAndSessionReservation) {
  testing::Qwen3Shape st_shape;
  st_shape.vocabulary = 264;
  auto files = testing::qwen3_safetensors(st_shape);
  for (auto& f : files) {
    if (f.path == "tokenizer.json") {
      f.bytes = testing::to_bytes(testing::minimal_qwen3_tokenizer_json());
    }
  }
  const models::ArtifactId st_id =
      testing::publish_files(store_, files).manifest().id;
  auto idx = models::describe(store_, st_id, models::ParseLimits{});
  ASSERT_TRUE(idx && idx->inspection);
  auto resolved =
      models::AdapterRegistry::default_adapters().resolve(*idx->inspection);
  ASSERT_TRUE(resolved) << resolved.error().detail;
  resolved->tokenizer.eos_tokens = {256, 258};

  auto lease = store_.open_artifact(st_id);
  ASSERT_TRUE(lease) << lease.error().detail;
  auto compiled_tok = tokenizer::compile_tokenizer(
      store_, *lease, *resolved,
      tokenizer::CompileTokenizerOptions{.chat_template_override =
                                             "{% include 'metallm/qwen3' %}"},
      std::stop_token{});
  ASSERT_TRUE(compiled_tok) << compiled_tok.error().detail;
  auto prepared_tok =
      tokenizer::PreparedTokenizer::load_compiled(compiled_tok->path);
  ASSERT_TRUE(prepared_tok) << prepared_tok.error().detail;

  auto impl = std::make_shared<testing::TestOnlyExecution>();
  ExecutionRegistry reg;
  reg.add(impl);

  WorkloadSettings ws;
  ws.cache_budget_bytes = 1ULL << 20U;
  ws.worker_limit = 1;
  ws.max_context_tokens = 64;
  ws.max_batch_tokens = 16;
  ws.max_output_tokens = 64;
  ws.reserved_sessions = 2;
  ws.session_max_history_messages = 16;
  ws.session_max_history_text_bytes = 128U << 10U;

  auto cfg = configure_model(store_, *resolved, device_, reg, ws,
                             std::stop_token{}, (*prepared_tok)->resources());
  ASSERT_TRUE(cfg) << cfg.error().detail;
  auto saved = load_active_configuration(store_, *resolved, device_, reg);
  ASSERT_TRUE(saved) << saved.error().detail;

  const ReservationLedger dual_ledger(1ULL << 32U, 1ULL << 32U);
  const Assessment live = assess(*saved, *resolved, device_, reg, dual_ledger);
  ASSERT_EQ(live.status, Assessment::Status::kEligible);
  if (!live.plan.has_value()) {
    GTEST_FAIL() << "missing live rollback plan";
  }
  const LoadPlan& live_plan = *live.plan;

  auto prep_res =
      prepare(*resolved, live_plan, dual_ledger.reserve(live_plan).value(),
              *impl, store_, std::stop_token{});
  ASSERT_TRUE(prep_res) << prep_res.error().detail;
  std::shared_ptr<const PreparedModel> prepared = std::move(*prep_res);

  // 1. Inject one allocation failure during InferenceEngine::create().
  {
    bool threw = false;
    bool injected = false;
    {
      const ScopedHostAllocFailure fault(1ULL << 20U);
      inference::EngineConfig eng_cfg;
      eng_cfg.model = *resolved;
      eng_cfg.tokenizer = *prepared_tok;
      eng_cfg.prepared_model = prepared;
      try {
        auto failed = inference::InferenceEngine::create(std::move(eng_cfg));
        EXPECT_FALSE(failed);
      } catch (const std::bad_alloc&) {
        threw = true;
      }
      injected = fault.fired();
    }
    ASSERT_TRUE(injected);
    ASSERT_TRUE(threw);
  }

  // Retrying InferenceEngine::create() on the same PreparedModel must succeed
  // (not fail with kBusy).
  inference::EngineConfig retry_cfg;
  retry_cfg.model = *resolved;
  retry_cfg.tokenizer = *prepared_tok;
  retry_cfg.prepared_model = prepared;
  auto engine = inference::InferenceEngine::create(std::move(retry_cfg));
  ASSERT_TRUE(engine) << engine.error().detail;

  // 2. Open two reserved sessions with retained history, close s1 while
  // retaining it, then inject one allocation failure when opening a
  // replacement session (which charges overlapping host bytes).
  const std::string hist_a(32U << 10U, 'A');
  const std::string hist_b(32U << 10U, 'B');
  tokenizer::PromptMessage msg_a;
  msg_a.role = tokenizer::MessageRole::kUser;
  msg_a.content = hist_a;
  const std::array<tokenizer::PromptMessage, 1> s1_init{msg_a};
  inference::SessionOptions s1_opts;
  s1_opts.initial_messages = s1_init;
  auto s1 = (*engine)->open_session(s1_opts);
  ASSERT_TRUE(s1) << s1.error().detail;

  tokenizer::PromptMessage msg_b;
  msg_b.role = tokenizer::MessageRole::kUser;
  msg_b.content = hist_b;
  const std::array<tokenizer::PromptMessage, 1> s2_init{msg_b};
  inference::SessionOptions s2_opts;
  s2_opts.initial_messages = s2_init;
  auto s2 = (*engine)->open_session(s2_opts);
  ASSERT_TRUE(s2) << s2.error().detail;
  ASSERT_EQ((*engine)->open_session_count(), 2U);

  (*s1)->close();
  ASSERT_EQ((*engine)->open_session_count(), 1U);

  const std::uint64_t unified_before = dual_ledger.unified_reserved();
  const std::uint64_t metal_before = dual_ledger.metal_working_set_reserved();
  const std::size_t open_before = (*engine)->open_session_count();

  {
    bool threw = false;
    bool injected = false;
    {
      const ScopedHostAllocFailure fault(64U << 10U);
      try {
        auto failed = (*engine)->open_session({});
        EXPECT_FALSE(failed);
      } catch (const std::bad_alloc&) {
        threw = true;
      }
      injected = fault.fired();
    }
    ASSERT_TRUE(injected);
    ASSERT_TRUE(threw);
  }

  // Open count and BOTH ledgers must match their exact pre-attempt values.
  EXPECT_EQ((*engine)->open_session_count(), open_before);
  EXPECT_EQ(dual_ledger.unified_reserved(), unified_before);
  EXPECT_EQ(dual_ledger.metal_working_set_reserved(), metal_before);

  // Retained closed session s1 and live open session s2 remain readable.
  std::array<tokenizer::PromptMessage, 4> msg_buf{};
  auto s1_msgs = (*s1)->messages(msg_buf);
  ASSERT_TRUE(s1_msgs);
  ASSERT_EQ(*s1_msgs, 1U);
  EXPECT_EQ(msg_buf[0].content, hist_a);

  auto s2_msgs = (*s2)->messages(msg_buf);
  ASSERT_TRUE(s2_msgs);
  ASSERT_EQ(*s2_msgs, 1U);
  EXPECT_EQ(msg_buf[0].content, hist_b);

  // Retry opening the replacement session succeeds, charges overlapping host
  // bytes, and releases cleanly as retained/live handles drop.
  auto s3 = (*engine)->open_session({});
  ASSERT_TRUE(s3) << s3.error().detail;
  EXPECT_EQ((*engine)->open_session_count(), 2U);
  EXPECT_GT(dual_ledger.unified_reserved(), unified_before);
  EXPECT_EQ(dual_ledger.metal_working_set_reserved(), metal_before);

  s1->reset();
  EXPECT_EQ(dual_ledger.unified_reserved(), unified_before);
  EXPECT_EQ(dual_ledger.metal_working_set_reserved(), metal_before);

  s2->reset();
  s3->reset();
  engine->reset();
  prepared.reset();
  EXPECT_EQ(dual_ledger.unified_reserved(), 0U);
  EXPECT_EQ(dual_ledger.metal_working_set_reserved(), 0U);
}

TEST_F(PreparationGpuTest,
       BatchSchedulerPinsPreparedModelActiveUseThroughCompletionAndRebinds) {
  testing::Qwen3Shape shape;
  shape.context = 128;
  shape.vocabulary = 262;
  shape.include_tokenizer = false;
  auto files = testing::qwen3_safetensors(shape);
  files.push_back(testing::InMemoryFile{
      "tokenizer.json",
      testing::to_bytes(testing::minimal_qwen3_tokenizer_json())});
  files.push_back(testing::InMemoryFile{
      "tokenizer_config.json",
      testing::to_bytes(testing::minimal_qwen3_tokenizer_config_json())});

  const models::ArtifactId id =
      testing::publish_files(store_, files).manifest().id;
  auto indexed = models::describe(store_, id, models::ParseLimits{});
  ASSERT_TRUE(indexed && indexed->inspection);
  auto resolved =
      models::AdapterRegistry::default_adapters().resolve(*indexed->inspection);
  ASSERT_TRUE(resolved) << resolved.error().detail;
  resolved->tokenizer.eos_tokens = {258, 256};

  auto prepared_tok = tokenizer::PreparedTokenizer::load(store_, *resolved);
  ASSERT_TRUE(prepared_tok) << prepared_tok.error().detail;

  auto impl = std::make_shared<testing::TestOnlyExecution>();
  ExecutionRegistry reg;
  reg.add(impl);

  WorkloadSettings ws;
  ws.cache_budget_bytes = 64ULL << 20U;
  ws.worker_limit = 2;
  ws.max_context_tokens = shape.context;
  ws.max_batch_tokens = 16;

  auto configured = configure_model(store_, *resolved, device_, reg, ws, {},
                                    (*prepared_tok)->resources());
  ASSERT_TRUE(configured) << configured.error().detail;
  if (!configured->plan.has_value()) {
    GTEST_FAIL() << "expected configured plan";
  }
  const auto& cfg_plan = *configured->plan;
  EXPECT_GT(cfg_plan.host_storage_requirements().scheduler_bytes, 0U);

  const ReservationLedger dual_ledger(1ULL << 32U, 1ULL << 32U);
  const Assessment live =
      assess(cfg_plan, *resolved, device_, reg, dual_ledger);
  ASSERT_EQ(live.status, Assessment::Status::kEligible);
  if (!live.plan.has_value()) {
    GTEST_FAIL() << "expected assessed LoadPlan";
  }
  const LoadPlan& plan = *live.plan;

  auto prep_res = prepare(*resolved, plan, dual_ledger.reserve(plan).value(),
                          *impl, store_, std::stop_token{});
  ASSERT_TRUE(prep_res) << prep_res.error().detail;
  std::shared_ptr<const PreparedModel> prepared = std::move(*prep_res);

  auto exec = std::make_shared<testing::ScriptedBatchExecutor>(
      testing::ScriptedBatchExecutor::Config{
          .capabilities = {.max_in_flight_submissions = 2},
          .default_tokens = {79, 75, 258}});

  {
    inference::EngineConfig eng_cfg;
    eng_cfg.model = *resolved;
    eng_cfg.tokenizer = *prepared_tok;
    eng_cfg.prepared_model = prepared;
    eng_cfg.batch_executor = exec;
    auto engine = inference::InferenceEngine::create(std::move(eng_cfg));
    ASSERT_TRUE(engine) << engine.error().detail;

    exec->set_hold_predicate([](const testing::ObservedSubmission& s) {
      return s.phase == ExecutionPhase::kProjectAndSample;
    });

    tokenizer::PromptMessage msg;
    msg.role = tokenizer::MessageRole::kUser;
    msg.content = "gpu-batch";
    inference::GenerationOptions gopts;
    gopts.max_output_tokens = 4;

    auto req = (*engine)->generate(std::span(&msg, 1), {}, gopts);
    testing::ScriptedBatchExecutor::ReleaseGuard release_guard(*exec);
    ASSERT_TRUE(req) << req.error().detail;

    ASSERT_TRUE(exec->wait_for_held_count(1));
    // PreparedModel::ActiveUse stays pinned while the async submission is in
    // flight, and BatchRow carries real PreparedStateOwnerRange bindings.
    EXPECT_GE(prepared->active_use_count(), 1U);
    const auto obs = exec->observed_submissions();
    ASSERT_FALSE(obs.empty());
    ASSERT_FALSE(obs.back().rows.empty());
    const auto& row = obs.back().rows.front();
    EXPECT_NE(row.private_backing_id, 0U);
    EXPECT_NE(row.private_storage_generation, 0U);
    // Match every bound private state owner by owner_id (independent of
    // enumeration order) and verify complete coverage, Metal buffer bounds, and
    // pairwise physical disjointness.
    ASSERT_EQ(row.private_owners.size(), prepared->state_owner_ranges().size());
    std::map<std::uint32_t, const PreparedStateOwnerRange*> prep_by_owner;
    for (const auto& pr : prepared->state_owner_ranges()) {
      ASSERT_TRUE(prep_by_owner.emplace(pr.owner_id, &pr).second);
    }
    std::set<std::uint32_t> seen_owners;
    for (const auto& bound : row.private_owners) {
      ASSERT_TRUE(seen_owners.insert(bound.owner_id).second)
          << "duplicate owner_id in private_owners";
      const auto it = prep_by_owner.find(bound.owner_id);
      ASSERT_NE(it, prep_by_owner.end())
          << "unknown owner_id " << bound.owner_id;
      const PreparedStateOwnerRange& prep_range = *it->second;
      EXPECT_EQ(bound.primary_state_id, prep_range.primary_state_id);
      EXPECT_EQ(bound.buffer_index, prep_range.buffer);
      EXPECT_EQ(bound.size_bytes, prep_range.per_sequence_bytes);
      EXPECT_GE(bound.offset, prep_range.offset);
      EXPECT_LE(bound.offset + bound.size_bytes,
                prep_range.offset + prep_range.total_bytes);
      ASSERT_LT(bound.buffer_index, prepared->buffer_count());
      EXPECT_LE(bound.offset + bound.size_bytes, prepared->state_pool_bytes());
    }
    EXPECT_EQ(seen_owners.size(), prep_by_owner.size());
    for (std::size_t a = 0; a < row.private_owners.size(); ++a) {
      for (std::size_t b = a + 1; b < row.private_owners.size(); ++b) {
        const auto& x = row.private_owners[a];
        const auto& y = row.private_owners[b];
        EXPECT_TRUE(x.buffer_index != y.buffer_index ||
                    x.offset + x.size_bytes <= y.offset ||
                    y.offset + y.size_bytes <= x.offset)
            << "distinct state owners must occupy physically disjoint ranges";
      }
    }

    exec->release_all_holds();
    const auto& res = req->wait();
    EXPECT_EQ(res.finish_reason, inference::FinishReason::kEosToken);
    EXPECT_EQ(res.assistant_text, "OK");

    // Verify cancellation while held keeps ActiveUse and in-flight execution
    // protected until completion drains, then releases cleanly for reuse and
    // PreparedModel rebinding after engine teardown.
    exec->set_hold_all(true);
    auto cancelled_req = (*engine)->generate(std::span(&msg, 1), {}, gopts);
    testing::ScriptedBatchExecutor::ReleaseGuard cancel_release_guard(*exec);
    ASSERT_TRUE(cancelled_req) << cancelled_req.error().detail;
    ASSERT_TRUE(exec->wait_for_held_count(1));
    cancelled_req->cancel();
    EXPECT_EQ(exec->current_in_flight(), 1U);
    EXPECT_GE(prepared->active_use_count(), 1U);
    exec->release_all_holds();
    const auto& cancel_res = cancelled_req->wait();
    EXPECT_EQ(cancel_res.finish_reason, inference::FinishReason::kCancelled);
    ASSERT_TRUE(exec->wait_for_in_flight_zero());
  }

  // After engine teardown, ActiveUse is 0 and rebinding a fresh engine to the
  // same PreparedModel succeeds cleanly!
  EXPECT_EQ(prepared->active_use_count(), 0U);
  {
    inference::EngineConfig rebind_cfg;
    rebind_cfg.model = *resolved;
    rebind_cfg.tokenizer = *prepared_tok;
    rebind_cfg.prepared_model = prepared;
    rebind_cfg.batch_executor = exec;
    auto rebound = inference::InferenceEngine::create(std::move(rebind_cfg));
    ASSERT_TRUE(rebound) << rebound.error().detail;
  }

  prepared.reset();
  EXPECT_EQ(dual_ledger.unified_reserved(), 0U);
  EXPECT_EQ(dual_ledger.metal_working_set_reserved(), 0U);
}

// Contract: On a live Metal host, query_default_device() distinguishes macOS
// version, Metal 4 API support, Apple9+ GPU family, and compute limits;
// unsupported hosts stop at capability rejection, while supported hosts verify
// executor input validation and missing-asset rejection.
TEST_F(PreparationGpuTest,
       LiveMetal4CapabilitiesProductionHonestyAndExecutorValidation) {
  auto live_dev = query_default_device();
  ASSERT_TRUE(live_dev) << live_dev.error().detail;

  int max_apple = 0;
  for (const int fam : live_dev->apple_families) {
    max_apple = std::max(max_apple, fam);
  }
  const bool host_meets_metal4_contract =
      (live_dev->os_major_version > 26U ||
       (live_dev->os_major_version == 26U &&
        live_dev->os_minor_version >= 1U)) &&
      live_dev->supports_metal4 && max_apple >= 9 &&
      live_dev->max_threadgroup_memory_length >= 256U &&
      live_dev->max_threads_per_threadgroup_x >= 64U;

  const auto support = metal::check_metal4_device_support(*live_dev);
  if (!host_meets_metal4_contract) {
    ASSERT_FALSE(support);
    EXPECT_EQ(support.error().code, ErrorCode::kUnsupported);
    return;
  }
  ASSERT_TRUE(support) << support.error().detail;

  // Executor factory validates inputs and refuses PreparedModel without bound
  // Metal 4 program assets.
  {
    const auto bad_null = metal::create_metal_batch_executor(nullptr);
    ASSERT_FALSE(bad_null);
    EXPECT_EQ(bad_null.error().code, ErrorCode::kInvalidArgument);
  }

  testing::TestOnlyExecution test_impl;
  ExecutionRegistry test_reg;
  test_reg.add(std::shared_ptr<const ExecutionImplementation>(
      &test_impl, [](const ExecutionImplementation*) {}));
  const Assessment test_a =
      assess(*model_, *live_dev, test_reg,
             WorkloadSettings{.cache_budget_bytes = 64 << 20,
                              .worker_limit = 1,
                              .max_context_tokens = 64,
                              .max_batch_tokens = 16},
             ledger_);
  ASSERT_EQ(test_a.status, Assessment::Status::kEligible);
  if (!test_a.plan.has_value()) {
    GTEST_FAIL() << "eligible assessment without a plan";
  }
  const LoadPlan& test_plan = *test_a.plan;
  auto res = ledger_.reserve(test_plan);
  ASSERT_TRUE(res) << res.error().detail;
  auto prepared = prepare(*model_, test_plan, std::move(*res), test_impl,
                          store_, std::stop_token{});
  ASSERT_TRUE(prepared) << prepared.error().detail;

  {
    const auto no_program = metal::create_metal_batch_executor(*prepared);
    ASSERT_FALSE(no_program);
    EXPECT_EQ(no_program.error().code, ErrorCode::kNotFound);
  }
}

// Contract: On a live Metal device, a backend-declared persistent retained
// logits pool allocates a real private Metal buffer inside PreparedModel
// disjoint from all reusable scratch arenas, charges its physical allocation
// once in steady/Metal reservations, binds real non-overlapping GPU offsets
// through HostScheduler, and releases cleanly after the final ActiveUse drains.
TEST_F(PreparationGpuTest,
       RetainedLogitsPoolAllocatesDisjointMetalBufferBindsAndReleasesOnDrain) {
  auto live_dev = query_default_device();
  ASSERT_TRUE(live_dev) << live_dev.error().detail;

  const testing::TempDir tmp;
  models::ModelStore tmp_store = testing::open_store(tmp.path());
  testing::Qwen3Shape shape;
  shape.context = 256;
  shape.vocabulary = 262;
  shape.include_tokenizer = false;
  auto files = testing::qwen3_safetensors(shape);
  files.push_back(testing::InMemoryFile{
      "tokenizer.json",
      testing::to_bytes(testing::minimal_qwen3_tokenizer_json())});
  files.push_back(testing::InMemoryFile{
      "tokenizer_config.json",
      testing::to_bytes(testing::minimal_qwen3_tokenizer_config_json())});
  const models::ArtifactId id =
      testing::publish_files(tmp_store, files).manifest().id;
  auto idx = models::describe(tmp_store, id, models::ParseLimits{});
  ASSERT_TRUE(idx && idx->inspection);
  auto resolved =
      models::AdapterRegistry::default_adapters().resolve(*idx->inspection);
  ASSERT_TRUE(resolved) << resolved.error().detail;
  resolved->tokenizer.eos_tokens = {258, 256};
  auto prepared_tok = tokenizer::PreparedTokenizer::load(tmp_store, *resolved);
  ASSERT_TRUE(prepared_tok) << prepared_tok.error().detail;

  testing::TestOnlyExecution::Options opts;
  opts.retained_logits = RetainedLogitsRequirement{
      .encoding = Encoding::kF16, .alignment = 256, .max_slots = 4};
  auto impl = std::make_shared<testing::TestOnlyExecution>(opts);
  ExecutionRegistry reg;
  reg.add(impl);

  const WorkloadSettings ws{.cache_budget_bytes = 64ULL << 20U,
                            .worker_limit = 2,
                            .max_context_tokens = 256,
                            .max_batch_tokens = 64};
  auto cfg = configure_model(tmp_store, *resolved, *live_dev, reg, ws,
                             std::stop_token{}, (*prepared_tok)->resources());
  ASSERT_TRUE(cfg) << cfg.error().detail;
  ASSERT_TRUE(cfg->plan.has_value());

  ReservationLedger dual_ledger(16ULL << 30U, 8ULL << 30U);
  auto assessed = assess(*cfg->plan, *resolved, *live_dev, reg, dual_ledger);
  ASSERT_EQ(assessed.status, Assessment::Status::kEligible);
  ASSERT_TRUE(assessed.plan.has_value());
  const LoadPlan& plan = *assessed.plan;

  const std::uint64_t expected_stride =
      ((resolved->vocabulary_size * 2ULL) + 255ULL) & ~255ULL;
  EXPECT_EQ(plan.retained_logits_pool().slot_count, 4U);
  EXPECT_EQ(plan.retained_logits_pool().row_stride_bytes, expected_stride);
  EXPECT_EQ(plan.retained_logits_pool().total_bytes, expected_stride * 4ULL);

  auto res = dual_ledger.reserve(plan);
  ASSERT_TRUE(res) << res.error().detail;
  auto prep_res = prepare(*resolved, plan, std::move(*res), *impl, tmp_store,
                          std::stop_token{});
  ASSERT_TRUE(prep_res) << prep_res.error().detail;
  std::shared_ptr<const PreparedModel> prepared = std::move(*prep_res);

  // Real Metal buffer allocated for retained logits, disjoint from every
  // scratch arena, and charged once in state_pool_bytes and steady ledger.
  const PreparedRetainedLogitsPool& rlp = prepared->retained_logits_pool();
  EXPECT_EQ(rlp.slot_count, 4U);
  EXPECT_EQ(rlp.row_stride_bytes, expected_stride);
  EXPECT_EQ(rlp.total_bytes, expected_stride * 4ULL);
  EXPECT_LT(rlp.buffer, prepared->buffer_count());
  for (const PreparedScratchArena& arena : prepared->scratch_arenas()) {
    if (arena.metal_resident) {
      EXPECT_NE(arena.buffer, rlp.buffer)
          << "retained logits pool must not share a buffer with scratch arena";
    }
  }
  std::uint64_t owner_bytes = 0;
  for (const PreparedStateOwnerRange& r : prepared->state_owner_ranges()) {
    owner_bytes += r.total_bytes;
    EXPECT_GT(r.block_tokens, 0U);
    EXPECT_GT(r.block_stride_bytes, 0U);
    EXPECT_GT(r.block_count, 0U);
  }
  EXPECT_EQ(prepared->state_pool_bytes(), owner_bytes + rlp.total_bytes);
  EXPECT_EQ(dual_ledger.unified_reserved(), plan.estimate().steady_bytes());
  EXPECT_EQ(dual_ledger.metal_working_set_reserved(),
            plan.estimate().metal_steady_bytes);

  // Bind through HostScheduler using a controlled executor and verify both
  // base and private physical GPU retained-logits bindings map to disjoint
  // aligned slots in the real prepared buffer.
  {
    auto exec = std::make_shared<testing::ScriptedBatchExecutor>(
        testing::ScriptedBatchExecutor::Config{
            .default_tokens = {79, 75, 258}});
    auto pool = std::make_shared<inference::SequenceCachePool>(8);
    inference::EngineConfig ecfg;
    ecfg.model = *resolved;
    ecfg.tokenizer = *prepared_tok;
    ecfg.prepared_model = prepared;
    ecfg.cache_pool = pool;
    ecfg.batch_executor = exec;
    auto engine = inference::InferenceEngine::create(std::move(ecfg));
    ASSERT_TRUE(engine) << engine.error().detail;

    tokenizer::EncodingScratch enc_scratch;
    tokenizer::PromptMessage pm;
    pm.role = tokenizer::MessageRole::kUser;
    pm.content = "gpu-retained-logits-binding-check";
    std::vector<std::uint32_t> pbuf(256);
    auto enc = (*prepared_tok)
                   ->encode_prompt(std::span(&pm, 1), {}, enc_scratch, pbuf);
    ASSERT_TRUE(enc);
    std::vector<inference::StateOwnerCheckpoint> owners;
    for (const auto& st : resolved->state) {
      if (!st.alias_of_state.has_value()) {
        owners.push_back(inference::StateOwnerCheckpoint{
            .state_id = st.id, .processed_position = enc->token_ids.size()});
      }
    }
    const std::uint32_t kv_block_tokens =
        std::max<std::uint32_t>(1U, plan.host_storage_spec().kv_block_tokens);
    const std::size_t source_block_count =
        (enc->token_ids.size() + kv_block_tokens - 1U) / kv_block_tokens;
    std::vector<std::uint32_t> source_blocks;
    source_blocks.reserve(source_block_count);
    for (std::size_t b = 0; b < source_block_count; ++b) {
      source_blocks.push_back(static_cast<std::uint32_t>(b));
    }
    ASSERT_TRUE(pool->publish_shared_prefix(
        "gpu-logits", (*engine)->execution_identity(),
        inference::SequenceCacheUpdate{
            .cached_tokens = enc->token_ids,
            .processed_tokens = enc->token_ids.size(),
            .has_next_token_logits = true,
            .retained_logits_slot = 0U,
            .state_owners = owners,
            .storage_generation = 1,
            .retained_block_ids = source_blocks}));

    inference::GenerationOptions gopts;
    gopts.max_output_tokens = 4;
    auto req = (*engine)->generate(std::span(&pm, 1), {}, gopts, "gpu-logits");
    ASSERT_TRUE(req) << req.error().detail;
    const auto& res_turn = req->wait();
    EXPECT_EQ(res_turn.finish_reason, inference::FinishReason::kEosToken);
    EXPECT_TRUE(res_turn.resume_plan.uses_retained_logits);
    EXPECT_EQ(res_turn.resume_plan.replay_tokens, 0U);

    bool saw_disjoint_gpu_bindings = false;
    for (const auto& s : exec->observed_submissions()) {
      for (const auto& r : s.rows) {
        if (r.phase == inference::BatchRowPhase::kProjectAndSample) {
          ASSERT_TRUE(r.base_retained_logits_binding.has_value());
          ASSERT_TRUE(r.private_retained_logits_binding.has_value());
          const auto& b_base = *r.base_retained_logits_binding;
          const auto& b_priv = *r.private_retained_logits_binding;
          EXPECT_EQ(b_base.buffer_index, rlp.buffer);
          EXPECT_EQ(b_priv.buffer_index, rlp.buffer);
          EXPECT_EQ(b_base.slot_id, 0U);
          EXPECT_NE(b_priv.slot_id, 0U);
          EXPECT_EQ(b_base.offset, rlp.offset);
          EXPECT_EQ(b_priv.offset,
                    rlp.offset + b_priv.slot_id * expected_stride);
          EXPECT_GE(b_priv.offset, b_base.offset + b_base.size_bytes);
          EXPECT_LE(b_priv.offset + b_priv.size_bytes,
                    rlp.offset + rlp.total_bytes);
          saw_disjoint_gpu_bindings = true;
        }
      }
    }
    EXPECT_TRUE(saw_disjoint_gpu_bindings);
  }

  // Last-consumer ActiveUse retains the Metal retained-logits buffer and
  // reservation until released, then returns both unified and Metal budgets to
  // 0.
  PreparedModel::ActiveUse token = prepared->acquire_active_use();
  prepared.reset();
  EXPECT_EQ(dual_ledger.unified_reserved(), plan.estimate().steady_bytes());
  EXPECT_EQ(dual_ledger.metal_working_set_reserved(),
            plan.estimate().metal_steady_bytes);
  token.release();
  EXPECT_EQ(dual_ledger.unified_reserved(), 0U);
  EXPECT_EQ(dual_ledger.metal_working_set_reserved(), 0U);
}

}  // namespace
}  // namespace metallm::runtime
