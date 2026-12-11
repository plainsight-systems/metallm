// Contracts of planning: assessments are deterministic and separate eligible,
// ineligible and incomplete outcomes; byte accounting follows the execution
// implementation's declared requirements; reservations revalidate against
// current capacity and return their budget on destruction.

#include "metallm/runtime/planner.hpp"

#include <gtest/gtest.h>

#include <memory>
#include <optional>

#include "metallm/models/adapter.hpp"
#include "support/fixtures.hpp"
#include "support/qwen3_fixture.hpp"
#include "support/test_execution.hpp"

namespace metallm::runtime {
namespace {

constexpr std::uint64_t kGiB = 1ULL << 30;

class PlannerTest : public ::testing::Test {
 protected:
  void SetUp() override {
    // The loading entry point: the artifact's model-index description.
    const models::ArtifactId id =
        testing::publish_files(store_,
                               {{"qwen3.gguf", testing::qwen3_gguf(shape_)}})
            .manifest()
            .id;
    auto indexed = models::describe(store_, id, models::ParseLimits{});
    ASSERT_TRUE(indexed) << indexed.error().detail;
    ASSERT_TRUE(indexed->inspection) << indexed->inspection.error().detail;
    auto model = models::AdapterRegistry::default_adapters().resolve(
        *indexed->inspection);
    ASSERT_TRUE(model) << model.error().detail;
    model_ = std::make_unique<models::ResolvedModel>(std::move(*model));
    registry_.add(std::make_shared<testing::TestOnlyExecution>());
  }

  std::uint64_t weight_bytes() const {
    std::uint64_t total = 0;
    if (!model_->artifact.tensors) {
      ADD_FAILURE() << "model has no tensor set";
      return total;
    }
    for (const auto& binding : model_->bindings) {
      if (binding.role == models::TensorRole::kOutputHead &&
          model_->tied_output_head) {
        continue;
      }
      total += model_->artifact.tensors->tensors[binding.tensor].byte_extent;
    }
    return total;
  }

  // Bytes per sequence at `context` for the test-only F16 cache, 16-token
  // blocks.
  std::uint64_t per_sequence(std::uint64_t context) const {
    const std::uint64_t tokens = (context + 15) / 16 * 16;
    return shape_.layers * tokens * 2ULL * shape_.key_value_heads * 2ULL *
           shape_.head_dimension;
  }

  static WorkloadSettings settings(std::uint64_t cache, std::uint32_t workers,
                                   std::uint64_t context) {
    return WorkloadSettings{.cache_budget_bytes = cache,
                            .worker_limit = workers,
                            .max_context_tokens = context,
                            .max_batch_tokens = 32};
  }

  DeviceCapabilities device_{.name = "synthetic",
                             .registry_id = 7,
                             .apple_families = {7, 8, 9},
                             .unified_memory = true,
                             .max_buffer_length = kGiB,
                             .recommended_max_working_set = 8 * kGiB,
                             .page_size = 16384};
  testing::TempDir dir_;
  models::ModelStore store_ = testing::open_store(dir_.path());
  testing::Qwen3Shape shape_;
  std::unique_ptr<models::ResolvedModel> model_;
  ExecutionRegistry registry_;
};

TEST_F(PlannerTest, ProductionRegistryIsIncomplete) {
  const Assessment a =
      assess(*model_, device_, ExecutionRegistry::production(),
             settings(kGiB, 4, 64), ReservationLedger(8 * kGiB));
  EXPECT_EQ(a.status, Assessment::Status::kIncomplete);
  ASSERT_EQ(a.reasons.size(), 1U);
  EXPECT_EQ(a.reasons[0].code, ErrorCode::kIncompleteAssessment);
  EXPECT_FALSE(a.plan);
  EXPECT_FALSE(a.estimate);
}

TEST_F(PlannerTest, EligiblePlanAccountsDeclaredRequirements) {
  const ReservationLedger ledger(8 * kGiB);
  const std::uint64_t budget = 3 * per_sequence(64) + 1;
  const Assessment a =
      assess(*model_, device_, registry_, settings(budget, 8, 64), ledger);
  ASSERT_EQ(a.status, Assessment::Status::kEligible);
  if (!a.plan) {
    GTEST_FAIL() << "eligible assessment without a plan";
  }
  const LoadPlan& plan = *a.plan;
  EXPECT_EQ(plan.artifact, model_->artifact.manifest.id);
  EXPECT_EQ(plan.implementation_id, "test-only");
  EXPECT_EQ(plan.device_registry_id, 7U);
  EXPECT_EQ(plan.max_sequences, 3U);  // Budget, not workers, binds.
  EXPECT_EQ(plan.estimate.source_weight_bytes, weight_bytes());
  EXPECT_EQ(plan.estimate.state_bytes, 3 * per_sequence(64));
  EXPECT_EQ(plan.estimate.scratch_bytes, 4096U);
  EXPECT_EQ(plan.estimate.steady_bytes(),
            weight_bytes() + 3 * per_sequence(64) + 4096);

  // Deterministic for identical inputs.
  const Assessment again =
      assess(*model_, device_, registry_, settings(budget, 8, 64), ledger);
  if (!again.plan) {
    GTEST_FAIL() << "repeated assessment lost its plan";
  }
  EXPECT_EQ(again.plan->estimate.steady_bytes(), plan.estimate.steady_bytes());
}

struct Rejection {
  const char* name;
  WorkloadSettings settings;
  std::uint64_t working_set;
  ErrorCode code;
};

class PlannerRejectTest : public PlannerTest,
                          public ::testing::WithParamInterface<Rejection> {};

TEST_P(PlannerRejectTest, IsIneligibleWithReason) {
  device_.recommended_max_working_set = GetParam().working_set;
  const Assessment a = assess(*model_, device_, registry_, GetParam().settings,
                              ReservationLedger(8 * kGiB));
  EXPECT_EQ(a.status, Assessment::Status::kIneligible);
  EXPECT_FALSE(a.plan);
  ASSERT_FALSE(a.reasons.empty());
  EXPECT_EQ(a.reasons[0].code, GetParam().code);
}

INSTANTIATE_TEST_SUITE_P(
    Cases, PlannerRejectTest,
    ::testing::Values(Rejection{"ContextAboveModel",
                                {kGiB, 1, 65, 32},
                                8 * kGiB,
                                ErrorCode::kInvalidArgument},
                      Rejection{"NoWorkers",
                                {kGiB, 0, 64, 32},
                                8 * kGiB,
                                ErrorCode::kInvalidArgument},
                      Rejection{"CacheBelowOneSequence",
                                {16, 1, 64, 32},
                                8 * kGiB,
                                ErrorCode::kResourceExhausted},
                      Rejection{"WorkingSetTooSmall",
                                {kGiB, 1, 64, 32},
                                1024,
                                ErrorCode::kResourceExhausted}),
    [](const auto& info) { return std::string(info.param.name); });

TEST_F(PlannerTest, ReservationsRevalidateAndRelease) {
  const ReservationLedger ledger(8 * kGiB);
  const Assessment a = assess(*model_, device_, registry_,
                              settings(per_sequence(64), 1, 64), ledger);
  if (!a.plan) {
    GTEST_FAIL() << "eligible assessment without a plan";
  }
  const LoadPlan& plan = *a.plan;
  const std::uint64_t steady = plan.estimate.steady_bytes();

  const ReservationLedger small(steady + steady / 2);
  std::optional<Reservation> first = small.reserve(plan).value();
  EXPECT_EQ(small.reserved(), steady);
  auto second = small.reserve(plan);
  ASSERT_FALSE(second);
  EXPECT_EQ(second.error().code, ErrorCode::kResourceExhausted);
  EXPECT_EQ(second.error().retryability, Retryability::kTransient);

  // A reservation returns its budget even after its ledger handle is gone.
  std::optional<ReservationLedger> handle(std::in_place, 8 * kGiB);
  const ReservationLedger observer = *handle;
  std::optional<Reservation> held = handle->reserve(plan).value();
  handle.reset();
  EXPECT_EQ(observer.reserved(), steady);
  held.reset();
  EXPECT_EQ(observer.reserved(), 0U);

  first.reset();
  EXPECT_EQ(small.reserved(), 0U);
  EXPECT_TRUE(small.reserve(plan));
}

}  // namespace
}  // namespace metallm::runtime
