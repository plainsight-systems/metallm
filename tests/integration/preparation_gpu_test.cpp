// GPU check: preparation on the real Metal device. Observes that every bound
// weight is placed with the kind the plan declared, transformed weights are
// reused from derived assets, a corrupt derived asset is reported, failures
// and cancellation release the
// reservation, and destruction returns it. Uses the TEST-ONLY execution
// implementation; no kernels run.

#include <gtest/gtest.h>

#include <cstdlib>
#include <filesystem>
#include <memory>
#include <optional>
#include <stop_token>
#include <type_traits>

#include "metallm/models/adapter.hpp"
#include "metallm/runtime/planner.hpp"
#include "metallm/runtime/preparation.hpp"
#include "support/fixtures.hpp"
#include "support/qwen3_fixture.hpp"
#include "support/test_execution.hpp"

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
    EXPECT_EQ(implementation.transform_calls(), 1);
  }
  EXPECT_EQ(ledger_.reserved(), 0U);

  // The transformed weight now comes from derived assets.
  auto again = prepare(*model_, plan, ledger_.reserve(plan).value(),
                       implementation, store_, std::stop_token{});
  ASSERT_TRUE(again) << again.error().detail;
  EXPECT_EQ(ledger_.reserved(), plan.estimate().steady_bytes());
  EXPECT_EQ(implementation.transform_calls(), 1);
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
  int truncated = 0;
  for (const auto& entry :
       std::filesystem::recursive_directory_iterator(dir_.path() / "derived")) {
    if (entry.path().filename() == "weight.bin") {
      std::filesystem::resize_file(entry.path(), 1);
      ++truncated;
    }
  }
  ASSERT_EQ(truncated, 1);
  auto reservation = ledger_.reserve(plan);
  ASSERT_TRUE(reservation) << reservation.error().detail;
  EXPECT_EQ(ledger_.reserved(), plan.estimate().peak_bytes());
  auto second = prepare(*model_, plan, std::move(*reservation), implementation,
                        store_, std::stop_token{});
  ASSERT_FALSE(second);
  EXPECT_EQ(second.error().code, ErrorCode::kIntegrity);
  EXPECT_EQ(implementation.transform_calls(), 1);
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

  const auto bytes_a_v1 = run_prepare(m_scale_a, impl_v1);
  ASSERT_FALSE(bytes_a_v1.empty());
  EXPECT_EQ(impl_v1.transform_calls(), 1);

  // Identical transform reuses derived asset without calling transform again.
  const auto bytes_a_v1_cached = run_prepare(m_scale_a, impl_v1);
  EXPECT_EQ(impl_v1.transform_calls(), 1);
  EXPECT_EQ(bytes_a_v1_cached, bytes_a_v1);

  // Varying ONLY the auxiliary scale tensor bytes with primary weight fixed
  // invalidates the derived asset and produces different prepared bytes.
  const auto bytes_b_v1 = run_prepare(m_scale_b, impl_v1);
  EXPECT_EQ(impl_v1.transform_calls(), 2);
  EXPECT_NE(bytes_b_v1, bytes_a_v1);

  // Varying ONLY transform parameters on the same artifact invalidates the
  // derived asset and produces different prepared bytes.
  testing::TestOnlyExecution::Options opts_v2 = opts_v1;
  opts_v2.transform_parameters = "layout=v2";
  const testing::TestOnlyExecution impl_v2(opts_v2);
  const auto bytes_a_v2 = run_prepare(m_scale_a, impl_v2);
  EXPECT_EQ(impl_v2.transform_calls(), 1);
  EXPECT_NE(bytes_a_v2, bytes_a_v1);

  // Shared TransformOutputSpec serving two bindings at disjoint views runs
  // transform once and serves each binding its own slice from one buffer.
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
  EXPECT_EQ(shared_impl.transform_calls(), 1);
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

}  // namespace
}  // namespace metallm::runtime
