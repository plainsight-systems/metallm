// GPU check: preparation on the real Metal device. Observes that every bound
// weight is placed with the kind the plan declared, transformed weights are
// reused from derived assets, a corrupt derived asset is reported, failures
// and cancellation release the
// reservation, and destruction returns it. Uses the TEST-ONLY execution
// implementation; no kernels run.

#include <gtest/gtest.h>

#include <filesystem>
#include <memory>
#include <optional>
#include <stop_token>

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

  LoadPlan plan_for(const ExecutionImplementation& implementation) {
    ExecutionRegistry registry;
    registry.add(std::shared_ptr<const ExecutionImplementation>(
        &implementation, [](const ExecutionImplementation*) {}));
    const Assessment a = assess(*model_, device_, registry,
                                WorkloadSettings{.cache_budget_bytes = 1 << 20,
                                                 .worker_limit = 1,
                                                 .max_context_tokens = 64,
                                                 .max_batch_tokens = 16},
                                ledger_);
    EXPECT_EQ(a.status, Assessment::Status::kEligible);
    if (!a.plan) {
      ADD_FAILURE() << "no plan";
      return {};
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
  testing::TestOnlyExecution implementation(
      {.transformed_roles = {models::TensorRole::kOutputNorm}});
  const LoadPlan plan = plan_for(implementation);
  {
    auto prepared = prepare(*model_, plan, ledger_.reserve(plan).value(),
                            implementation, store_, std::stop_token{});
    ASSERT_TRUE(prepared) << prepared.error().detail;
    EXPECT_EQ(ledger_.reserved(), plan.estimate.steady_bytes());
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
  testing::TestOnlyExecution implementation(
      {.transformed_roles = {models::TensorRole::kOutputNorm}});
  const LoadPlan plan = plan_for(implementation);
  {
    auto first = prepare(*model_, plan, ledger_.reserve(plan).value(),
                         implementation, store_, std::stop_token{});
    ASSERT_TRUE(first) << first.error().detail;
  }
  int truncated = 0;
  for (const auto& entry :
       std::filesystem::recursive_directory_iterator(dir_.path() / "derived")) {
    if (entry.path().filename() == "weight.bin") {
      std::filesystem::resize_file(entry.path(), 1);
      ++truncated;
    }
  }
  ASSERT_EQ(truncated, 1);
  auto second = prepare(*model_, plan, ledger_.reserve(plan).value(),
                        implementation, store_, std::stop_token{});
  ASSERT_FALSE(second);
  EXPECT_EQ(second.error().code, ErrorCode::kIntegrity);
  EXPECT_EQ(implementation.transform_calls(), 1);
  EXPECT_EQ(ledger_.reserved(), 0U);
}

TEST_F(PreparationGpuTest, RejectsForeignPlanAndCancellationReleases) {
  testing::TestOnlyExecution implementation;
  testing::TestOnlyExecution::Options newer;
  newer.version = 2;
  const testing::TestOnlyExecution other(newer);
  const LoadPlan plan = plan_for(implementation);

  auto mismatched = prepare(*model_, plan, ledger_.reserve(plan).value(), other,
                            store_, std::stop_token{});
  ASSERT_FALSE(mismatched);
  EXPECT_EQ(mismatched.error().code, ErrorCode::kInvalidArgument);
  EXPECT_EQ(ledger_.reserved(), 0U);

  std::stop_source stop;
  stop.request_stop();
  auto cancelled = prepare(*model_, plan, ledger_.reserve(plan).value(),
                           implementation, store_, stop.get_token());
  ASSERT_FALSE(cancelled);
  EXPECT_EQ(cancelled.error().code, ErrorCode::kCancelled);
  EXPECT_EQ(ledger_.reserved(), 0U);
}

}  // namespace
}  // namespace metallm::runtime
