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

// Contract: admission charges steady + transient preparation capacity under
// the shared ledger until preparation completes, then releases transient bytes
// once while retaining steady capacity; abandonment before completion releases
// the full charge. Catches overlapping preparation peaks exceeding capacity.
TEST_F(PlannerTest, ReservationHoldsPreparationPeakUntilComplete) {
  const ReservationLedger ledger(100);
  LoadPlan plan{};
  plan.estimate.source_weight_bytes = 30;
  plan.estimate.preparation_peak_bytes = 40;

  // Capacity 100, S=30, T=40: reserve A (holds 70), B must fail while A
  // prepares.
  auto first_result = ledger.reserve(plan);
  ASSERT_TRUE(first_result) << first_result.error().detail;
  std::optional<Reservation> a(std::move(*first_result));
  EXPECT_EQ(a->phase(), Reservation::Phase::kPreparing);
  EXPECT_EQ(a->steady_bytes(), 30U);
  EXPECT_EQ(a->held_bytes(), 70U);
  EXPECT_EQ(ledger.reserved(), 70U);

  auto blocked = ledger.reserve(plan);
  ASSERT_FALSE(blocked);
  EXPECT_EQ(blocked.error().code, ErrorCode::kResourceExhausted);
  EXPECT_EQ(blocked.error().retryability, Retryability::kTransient);
  EXPECT_EQ(ledger.reserved(), 70U);

  // Completing A drops its charge to S=30 so B (peak 70) now fits (total 100).
  a->complete_preparation();
  EXPECT_EQ(a->phase(), Reservation::Phase::kSteady);
  EXPECT_EQ(a->steady_bytes(), 30U);
  EXPECT_EQ(a->held_bytes(), 30U);
  EXPECT_EQ(ledger.reserved(), 30U);

  auto second_result = ledger.reserve(plan);
  ASSERT_TRUE(second_result) << second_result.error().detail;
  std::optional<Reservation> b(std::move(*second_result));
  EXPECT_EQ(b->phase(), Reservation::Phase::kPreparing);
  EXPECT_EQ(b->held_bytes(), 70U);
  EXPECT_EQ(ledger.reserved(), 100U);

  // Repeating completion on A releases no additional capacity.
  a->complete_preparation();
  EXPECT_EQ(a->phase(), Reservation::Phase::kSteady);
  EXPECT_EQ(a->held_bytes(), 30U);
  EXPECT_EQ(ledger.reserved(), 100U);

  // Abandoning B before completion releases its full 70; destroying A
  // releases 30.
  b.reset();
  EXPECT_EQ(ledger.reserved(), 30U);
  a.reset();
  EXPECT_EQ(ledger.reserved(), 0U);

  // T == 0 follows the same phase transition without changing the charge.
  LoadPlan zero_transient{};
  zero_transient.estimate.source_weight_bytes = 25;
  auto zero = ledger.reserve(zero_transient);
  ASSERT_TRUE(zero) << zero.error().detail;
  EXPECT_EQ(zero->phase(), Reservation::Phase::kPreparing);
  EXPECT_EQ(zero->held_bytes(), 25U);
  EXPECT_EQ(ledger.reserved(), 25U);
  zero->complete_preparation();
  EXPECT_EQ(zero->phase(), Reservation::Phase::kSteady);
  EXPECT_EQ(zero->held_bytes(), 25U);
  EXPECT_EQ(ledger.reserved(), 25U);
  zero->complete_preparation();
  EXPECT_EQ(ledger.reserved(), 25U);
}

// Contract: assessments observe full in-flight preparation peaks from the
// ledger and become eligible once transient capacity is released.
TEST_F(PlannerTest, AssessmentObservesInFlightPreparationPeak) {
  ExecutionRegistry transient_registry;
  constexpr std::uint64_t kTransient = 64ULL * 1024ULL;
  testing::TestOnlyExecution::Options options;
  options.transient_bytes = kTransient;
  transient_registry.add(std::make_shared<testing::TestOnlyExecution>(options));

  const WorkloadSettings cfg = settings(per_sequence(64), 1, 64);
  const Assessment probe = assess(*model_, device_, transient_registry, cfg,
                                  ReservationLedger(kGiB));
  ASSERT_EQ(probe.status, Assessment::Status::kEligible);
  if (!probe.plan.has_value()) {
    GTEST_FAIL() << "eligible assessment without a plan";
  }
  const LoadPlan& plan = *probe.plan;
  EXPECT_EQ(plan.estimate.preparation_peak_bytes, kTransient);
  const std::uint64_t steady = plan.estimate.steady_bytes();
  const std::uint64_t peak = plan.estimate.peak_bytes();
  EXPECT_EQ(peak, steady + kTransient);

  // Capacity fits one steady model plus one preparing model, not two peaks.
  const ReservationLedger ledger(steady + peak);
  auto first = ledger.reserve(plan);
  ASSERT_TRUE(first) << first.error().detail;
  EXPECT_EQ(ledger.reserved(), peak);

  const Assessment during =
      assess(*model_, device_, transient_registry, cfg, ledger);
  EXPECT_EQ(during.status, Assessment::Status::kIneligible);
  ASSERT_FALSE(during.reasons.empty());
  EXPECT_EQ(during.reasons[0].code, ErrorCode::kResourceExhausted);

  first->complete_preparation();
  EXPECT_EQ(ledger.reserved(), steady);
  const Assessment after =
      assess(*model_, device_, transient_registry, cfg, ledger);
  EXPECT_EQ(after.status, Assessment::Status::kEligible);
}

// Contract: moves and move-assignments across both phases conserve capacity,
// clear moved-from owners, and keep ledger accounting valid after the
// originating ledger handle is destroyed.
TEST_F(PlannerTest, ReservationMovesAndLedgerLifetimeConserveCapacity) {
  struct MoveCase {
    const char* name;
    bool complete_target;
    bool complete_source;
  };
  const MoveCase cases[] = {
      {"PrepOverwritesPrep", false, false},
      {"SteadyOverwritesPrep", false, true},
      {"PrepOverwritesSteady", true, false},
      {"SteadyOverwritesSteady", true, true},
  };
  LoadPlan plan_a{};
  plan_a.estimate.source_weight_bytes = 20;
  plan_a.estimate.preparation_peak_bytes = 15;  // Peak 35.
  LoadPlan plan_b{};
  plan_b.estimate.source_weight_bytes = 10;
  plan_b.estimate.preparation_peak_bytes = 30;  // Peak 40.

  for (const MoveCase& row : cases) {
    SCOPED_TRACE(row.name);
    std::optional<ReservationLedger> ledger(std::in_place, 200);
    const ReservationLedger observer = *ledger;

    auto res_a = ledger->reserve(plan_a);
    auto res_b = ledger->reserve(plan_b);
    ASSERT_TRUE(res_a && res_b);
    if (row.complete_target) {
      res_a->complete_preparation();
    }
    if (row.complete_source) {
      res_b->complete_preparation();
    }
    // Destroy the originating handle; reservations must keep accounting alive.
    ledger.reset();

    const std::uint64_t expected_a = row.complete_target ? 20U : 35U;
    const std::uint64_t expected_b = row.complete_source ? 10U : 40U;
    EXPECT_EQ(observer.reserved(), expected_a + expected_b);

    // Move-construct leaves source empty without changing reserved total.
    Reservation target(std::move(*res_a));
    EXPECT_EQ(res_a->phase(), Reservation::Phase::kEmpty);
    EXPECT_EQ(res_a->held_bytes(), 0U);
    EXPECT_EQ(res_a->steady_bytes(), 0U);
    res_a->complete_preparation();  // No-op on moved-from reservation.
    EXPECT_EQ(observer.reserved(), expected_a + expected_b);

    // Move-assign releases overwritten target charge exactly once.
    target = std::move(*res_b);
    EXPECT_EQ(res_b->phase(), Reservation::Phase::kEmpty);
    EXPECT_EQ(res_b->held_bytes(), 0U);
    EXPECT_EQ(target.held_bytes(), expected_b);
    EXPECT_EQ(observer.reserved(), expected_b);

    // Transitioning or destroying the remaining owner releases everything.
    target.complete_preparation();
    EXPECT_EQ(observer.reserved(), 10U);
    {
      const Reservation consumed(std::move(target));
      // NOLINTNEXTLINE(bugprone-use-after-move,clang-analyzer-cplusplus.Move)
      EXPECT_EQ(target.phase(), Reservation::Phase::kEmpty);
      EXPECT_EQ(observer.reserved(), 10U);
    }
    EXPECT_EQ(observer.reserved(), 0U);
  }
}

}  // namespace
}  // namespace metallm::runtime
