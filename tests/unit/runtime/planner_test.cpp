// Contracts of planning: assessments are deterministic and separate eligible,
// ineligible and incomplete outcomes; byte accounting follows the execution
// implementation's declared requirements; reservations revalidate against
// current capacity and return their budget on destruction.

#include "metallm/runtime/planner.hpp"

#include <gtest/gtest.h>

#include <memory>
#include <optional>
#include <type_traits>

#include "metallm/models/adapter.hpp"
#include "support/fixtures.hpp"
#include "support/gemma4_fixture.hpp"
#include "support/qwen3_fixture.hpp"
#include "support/qwen4_fixture.hpp"
#include "support/test_execution.hpp"

namespace metallm::runtime {
namespace {

constexpr std::uint64_t kGiB = 1ULL << 30;

// Compile-time immutability contract: LoadPlan cannot be default-constructed or
// mutated through its public interface; invariants are established solely at
// assessment time.
static_assert(!std::is_default_constructible_v<LoadPlan>);
static_assert(std::is_copy_constructible_v<LoadPlan>);
static_assert(std::is_same_v<decltype(std::declval<LoadPlan&>().requirements()),
                             const ExecutionRequirements&>);
static_assert(std::is_same_v<decltype(std::declval<LoadPlan&>().estimate()),
                             const MemoryEstimate&>);
static_assert(std::is_same_v<decltype(std::declval<LoadPlan&>().settings()),
                             const WorkloadSettings&>);
static_assert(!std::is_assignable_v<
              decltype(std::declval<LoadPlan&>().estimate()), MemoryEstimate>);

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
          model_->output.tied_embedding) {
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
  EXPECT_EQ(plan.artifact(), model_->artifact.manifest.id);
  EXPECT_EQ(plan.implementation_id(), "test-only");
  EXPECT_EQ(plan.device_registry_id(), 7U);
  EXPECT_EQ(plan.max_sequences(), 3U);  // Budget, not workers, binds.
  EXPECT_EQ(plan.estimate().source_weight_bytes, weight_bytes());
  EXPECT_EQ(plan.estimate().state_bytes, 3 * per_sequence(64));
  EXPECT_EQ(plan.estimate().scratch_bytes, 4096U);
  EXPECT_EQ(plan.estimate().steady_bytes(),
            weight_bytes() + 3 * per_sequence(64) + 4096);

  // Deterministic for identical inputs.
  const Assessment again =
      assess(*model_, device_, registry_, settings(budget, 8, 64), ledger);
  if (!again.plan) {
    GTEST_FAIL() << "repeated assessment lost its plan";
  }
  EXPECT_EQ(again.plan->estimate().steady_bytes(),
            plan.estimate().steady_bytes());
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
  const std::uint64_t steady = plan.estimate().steady_bytes();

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
// the full charge. Reservations bind to their assessed LoadPlan (including O(1)
// copies) and reject mismatches against other plans.
TEST_F(PlannerTest, ReservationHoldsPreparationPeakUntilComplete) {
  constexpr std::uint64_t kTransient = 64ULL * 1024ULL;
  testing::TestOnlyExecution::Options opts;
  opts.transient_bytes = kTransient;
  ExecutionRegistry transient_reg;
  transient_reg.add(std::make_shared<testing::TestOnlyExecution>(opts));
  const Assessment assessed =
      assess(*model_, device_, transient_reg, settings(per_sequence(64), 1, 64),
             ReservationLedger(8 * kGiB));
  ASSERT_EQ(assessed.status, Assessment::Status::kEligible);
  if (!assessed.plan.has_value()) {
    GTEST_FAIL() << "eligible assessment without a plan";
  }
  const LoadPlan plan = *assessed.plan;
  const std::uint64_t steady = plan.estimate().steady_bytes();
  const std::uint64_t peak = plan.estimate().peak_bytes();
  ASSERT_EQ(peak, steady + kTransient);

  // Capacity fits one steady model plus one preparing peak, not two peaks.
  const ReservationLedger ledger(steady + peak);
  auto first_result = ledger.reserve(plan);
  ASSERT_TRUE(first_result) << first_result.error().detail;
  std::optional<Reservation> a(std::move(*first_result));
  EXPECT_EQ(a->phase(), Reservation::Phase::kPreparing);
  EXPECT_EQ(a->steady_bytes(), steady);
  EXPECT_EQ(a->held_bytes(), peak);
  EXPECT_TRUE(a->matches_plan(plan));
  EXPECT_TRUE(a->matches_plan(LoadPlan(plan)));
  EXPECT_EQ(ledger.reserved(), peak);

  auto blocked = ledger.reserve(plan);
  ASSERT_FALSE(blocked);
  EXPECT_EQ(blocked.error().code, ErrorCode::kResourceExhausted);
  EXPECT_EQ(blocked.error().retryability, Retryability::kTransient);
  EXPECT_EQ(ledger.reserved(), peak);

  // Completing A drops its charge to steady so B (peak) now fits exactly.
  a->complete_preparation();
  EXPECT_EQ(a->phase(), Reservation::Phase::kSteady);
  EXPECT_EQ(a->steady_bytes(), steady);
  EXPECT_EQ(a->held_bytes(), steady);
  EXPECT_EQ(ledger.reserved(), steady);

  auto second_result = ledger.reserve(plan);
  ASSERT_TRUE(second_result) << second_result.error().detail;
  std::optional<Reservation> b(std::move(*second_result));
  EXPECT_EQ(b->phase(), Reservation::Phase::kPreparing);
  EXPECT_EQ(b->held_bytes(), peak);
  EXPECT_EQ(ledger.reserved(), steady + peak);

  // Repeating completion on A releases no additional capacity.
  a->complete_preparation();
  EXPECT_EQ(a->phase(), Reservation::Phase::kSteady);
  EXPECT_EQ(a->held_bytes(), steady);
  EXPECT_EQ(ledger.reserved(), steady + peak);

  // Abandoning B before completion releases its full peak; destroying A
  // releases steady.
  b.reset();
  EXPECT_EQ(ledger.reserved(), steady);
  a.reset();
  EXPECT_EQ(ledger.reserved(), 0U);

  // T == 0 follows the same phase transition without changing the charge, and
  // its reservation does not match `plan`.
  const Assessment zero_assessed =
      assess(*model_, device_, registry_, settings(per_sequence(64), 1, 64),
             ReservationLedger(8 * kGiB));
  ASSERT_EQ(zero_assessed.status, Assessment::Status::kEligible);
  if (!zero_assessed.plan.has_value()) {
    GTEST_FAIL() << "eligible zero-transient assessment without a plan";
  }
  const LoadPlan& zero_plan = *zero_assessed.plan;
  EXPECT_EQ(zero_plan.estimate().preparation_peak_bytes, 0U);
  auto zero = ledger.reserve(zero_plan);
  ASSERT_TRUE(zero) << zero.error().detail;
  EXPECT_TRUE(zero->matches_plan(zero_plan));
  EXPECT_FALSE(zero->matches_plan(plan));
  EXPECT_EQ(zero->phase(), Reservation::Phase::kPreparing);
  EXPECT_EQ(zero->held_bytes(), zero_plan.estimate().steady_bytes());
  EXPECT_EQ(ledger.reserved(), zero_plan.estimate().steady_bytes());
  zero->complete_preparation();
  EXPECT_EQ(zero->phase(), Reservation::Phase::kSteady);
  EXPECT_EQ(zero->held_bytes(), zero_plan.estimate().steady_bytes());
  EXPECT_EQ(ledger.reserved(), zero_plan.estimate().steady_bytes());
  zero->complete_preparation();
  EXPECT_EQ(ledger.reserved(), zero_plan.estimate().steady_bytes());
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
  EXPECT_EQ(plan.estimate().preparation_peak_bytes, kTransient);
  const std::uint64_t steady = plan.estimate().steady_bytes();
  const std::uint64_t peak = plan.estimate().peak_bytes();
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
  testing::TestOnlyExecution::Options opts_a;
  opts_a.host_overhead_bytes = 2048;
  opts_a.transient_bytes = 16384;
  ExecutionRegistry reg_a;
  reg_a.add(std::make_shared<testing::TestOnlyExecution>(opts_a));

  testing::TestOnlyExecution::Options opts_b;
  opts_b.host_overhead_bytes = 512;
  opts_b.transient_bytes = 32768;
  ExecutionRegistry reg_b;
  reg_b.add(std::make_shared<testing::TestOnlyExecution>(opts_b));

  const Assessment eval_a =
      assess(*model_, device_, reg_a, settings(per_sequence(64), 1, 64),
             ReservationLedger(8 * kGiB));
  const Assessment eval_b =
      assess(*model_, device_, reg_b, settings(per_sequence(64), 1, 64),
             ReservationLedger(8 * kGiB));
  ASSERT_EQ(eval_a.status, Assessment::Status::kEligible);
  ASSERT_EQ(eval_b.status, Assessment::Status::kEligible);
  if (!eval_a.plan.has_value() || !eval_b.plan.has_value()) {
    GTEST_FAIL() << "eligible assessment without a plan";
  }
  const LoadPlan& plan_a = *eval_a.plan;
  const LoadPlan& plan_b = *eval_b.plan;
  const std::uint64_t steady_a = plan_a.estimate().steady_bytes();
  const std::uint64_t peak_a = plan_a.estimate().peak_bytes();
  const std::uint64_t steady_b = plan_b.estimate().steady_bytes();
  const std::uint64_t peak_b = plan_b.estimate().peak_bytes();

  for (const MoveCase& row : cases) {
    SCOPED_TRACE(row.name);
    std::optional<ReservationLedger> ledger(std::in_place,
                                            peak_a + peak_b + 4096);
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

    const std::uint64_t expected_a = row.complete_target ? steady_a : peak_a;
    const std::uint64_t expected_b = row.complete_source ? steady_b : peak_b;
    EXPECT_EQ(observer.reserved(), expected_a + expected_b);

    // Move-construct leaves source empty without changing reserved total.
    Reservation target(std::move(*res_a));
    EXPECT_EQ(res_a->phase(), Reservation::Phase::kEmpty);
    EXPECT_EQ(res_a->held_bytes(), 0U);
    EXPECT_EQ(res_a->steady_bytes(), 0U);
    EXPECT_FALSE(res_a->matches_plan(plan_a));
    EXPECT_TRUE(target.matches_plan(plan_a));
    res_a->complete_preparation();  // No-op on moved-from reservation.
    EXPECT_EQ(observer.reserved(), expected_a + expected_b);

    // Move-assign releases overwritten target charge exactly once.
    target = std::move(*res_b);
    EXPECT_EQ(res_b->phase(), Reservation::Phase::kEmpty);
    EXPECT_EQ(res_b->held_bytes(), 0U);
    EXPECT_EQ(target.held_bytes(), expected_b);
    EXPECT_TRUE(target.matches_plan(plan_b));
    EXPECT_FALSE(target.matches_plan(plan_a));
    EXPECT_EQ(observer.reserved(), expected_b);

    // Transitioning or destroying the remaining owner releases everything.
    target.complete_preparation();
    EXPECT_EQ(observer.reserved(), steady_b);
    {
      const Reservation consumed(std::move(target));
      // NOLINTNEXTLINE(bugprone-use-after-move,clang-analyzer-cplusplus.Move)
      EXPECT_EQ(target.phase(), Reservation::Phase::kEmpty);
      EXPECT_EQ(observer.reserved(), steady_b);
    }
    EXPECT_EQ(observer.reserved(), 0U);
  }
}

// Contract: full-history, window-bounded and fixed states grow independently
// across block and window boundaries; aliases share one physical owner without
// increasing capacity, whereas distinct states of equal geometry add their own
// cost. Uses small independent arithmetic:
//  - full-history: 64 bytes / 4 tokens
//  - window: 32 bytes / 4 tokens, window 8
//  - fixed: 96 bytes
// Expected per-sequence totals: 288 at T=5, 352 at T=9; at T=9 with budget
// 1000, at most 2 sequences fit. Alias of fixed keeps 288/352; distinct second
// fixed adds 96 (384/448).
TEST_F(PlannerTest, IndependentStateGrowthAliasingAndCapacity) {
  // Build a minimal synthetic ResolvedModel carrying 3 or 4 states across
  // mixed retention rules (including multiple states on one layer).
  models::ResolvedModel mixed = *model_;
  mixed.max_context = 64;
  mixed.state = {
      models::StateSpec{
          .id = 0,
          .component = models::ComponentKind::kTextDecoder,
          .layer = 0,
          .role = models::StateRole::kKeyValueCache,
          .reset = models::StateResetPolicy::kZeroFill,
          .reset_token_id = std::nullopt,
          .geometry = models::FullHistoryKvState{.key_value_heads = 1,
                                                 .key_dimension = 4,
                                                 .value_dimension = 4,
                                                 .distinct_k_and_v = true},
          .alias_of_state = std::nullopt},
      models::StateSpec{
          .id = 1,
          .component = models::ComponentKind::kTextDecoder,
          .layer = 0,
          .role = models::StateRole::kKeyValueCache,
          .reset = models::StateResetPolicy::kZeroFill,
          .reset_token_id = std::nullopt,
          .geometry = models::SlidingWindowKvState{.key_value_heads = 1,
                                                   .key_dimension = 4,
                                                   .value_dimension = 4,
                                                   .window_tokens = 8,
                                                   .distinct_k_and_v = true},
          .alias_of_state = std::nullopt},
      models::StateSpec{
          .id = 2,
          .component = models::ComponentKind::kTextDecoder,
          .layer = 1,
          .role = models::StateRole::kRecurrentMatrix,
          .reset = models::StateResetPolicy::kZeroFill,
          .reset_token_id = std::nullopt,
          .geometry =
              models::FixedTensorState{.shape = {4, 4},
                                       .preferred_encoding = Encoding::kF32},
          .alias_of_state = std::nullopt},
  };

  auto base_states = [](const models::ResolvedModel&) {
    return std::vector<StateRequirement>{
        StateRequirement{
            .state_id = 0,
            .owner_id = 10,
            .encoding = Encoding::kF16,
            .alignment = 1,
            .fixed_metadata_bytes = 0,
            .retention = FullHistoryStateAllocation{.bytes_per_block = 64,
                                                    .block_tokens = 4},
            .alias_of_state_id = std::nullopt},
        StateRequirement{
            .state_id = 1,
            .owner_id = 11,
            .encoding = Encoding::kF16,
            .alignment = 1,
            .fixed_metadata_bytes = 0,
            .retention = WindowBoundedStateAllocation{.bytes_per_block = 32,
                                                      .block_tokens = 4,
                                                      .window_tokens = 8,
                                                      .overlap_tokens = 0},
            .alias_of_state_id = std::nullopt},
        StateRequirement{.state_id = 2,
                         .owner_id = 12,
                         .encoding = Encoding::kF32,
                         .alignment = 1,
                         .fixed_metadata_bytes = 0,
                         .retention = FixedSizeStateAllocation{.bytes = 96},
                         .alias_of_state_id = std::nullopt},
    };
  };

  testing::TestOnlyExecution::Options opts;
  opts.state_builder = base_states;
  ExecutionRegistry reg;
  reg.add(std::make_shared<testing::TestOnlyExecution>(opts));
  const ReservationLedger ledger(8 * kGiB);

  const Assessment at5 =
      assess(mixed, device_, reg, settings(1000, 1, 5), ledger);
  ASSERT_EQ(at5.status, Assessment::Status::kEligible);
  if (!at5.plan.has_value()) {
    GTEST_FAIL() << "missing plan";
  }
  EXPECT_EQ(at5.plan->estimate().state_bytes, 288U);

  const Assessment at9 =
      assess(mixed, device_, reg, settings(1000, 8, 9), ledger);
  ASSERT_EQ(at9.status, Assessment::Status::kEligible);
  if (!at9.plan.has_value()) {
    GTEST_FAIL() << "missing plan";
  }
  EXPECT_EQ(at9.plan->max_sequences(), 2U);  // 2 * 352 = 704 <= 1000 < 3 * 352.
  EXPECT_EQ(at9.plan->estimate().state_bytes, 704U);

  // Add a 4th fixed state that semantically declares alias_of_state = 2:
  // when aliased to state 2 (sharing owner_id 12), totals stay 288 / 352;
  // when allocated distinctly (owner_id 13), adds 96 -> 384 / 448.
  mixed.state.push_back(models::StateSpec{
      .id = 3,
      .component = models::ComponentKind::kTextDecoder,
      .layer = 1,
      .role = models::StateRole::kRecurrentMatrix,
      .reset = models::StateResetPolicy::kZeroFill,
      .reset_token_id = std::nullopt,
      .geometry =
          models::FixedTensorState{.shape = {4, 4},
                                   .preferred_encoding = Encoding::kF32},
      .alias_of_state = 2U});

  testing::TestOnlyExecution::Options alias_opts;
  alias_opts.state_builder = [base_states](const models::ResolvedModel& m) {
    auto v = base_states(m);
    v.push_back(
        StateRequirement{.state_id = 3,
                         .owner_id = 12,
                         .encoding = Encoding::kF32,
                         .alignment = 1,
                         .fixed_metadata_bytes = 0,
                         .retention = FixedSizeStateAllocation{.bytes = 96},
                         .alias_of_state_id = 2U});
    return v;
  };
  ExecutionRegistry alias_reg;
  alias_reg.add(std::make_shared<testing::TestOnlyExecution>(alias_opts));
  const Assessment aliased5 =
      assess(mixed, device_, alias_reg, settings(1000, 1, 5), ledger);
  ASSERT_EQ(aliased5.status, Assessment::Status::kEligible);
  if (!aliased5.plan.has_value()) {
    GTEST_FAIL() << "missing plan";
  }
  EXPECT_EQ(aliased5.plan->estimate().state_bytes, 288U);
  const Assessment aliased9 =
      assess(mixed, device_, alias_reg, settings(1000, 8, 9), ledger);
  ASSERT_EQ(aliased9.status, Assessment::Status::kEligible);
  if (!aliased9.plan.has_value()) {
    GTEST_FAIL() << "missing plan";
  }
  EXPECT_EQ(aliased9.plan->max_sequences(), 2U);
  EXPECT_EQ(aliased9.plan->estimate().state_bytes, 704U);

  testing::TestOnlyExecution::Options distinct_opts;
  distinct_opts.state_builder = [base_states](const models::ResolvedModel& m) {
    auto v = base_states(m);
    v.push_back(
        StateRequirement{.state_id = 3,
                         .owner_id = 13,
                         .encoding = Encoding::kF32,
                         .alignment = 1,
                         .fixed_metadata_bytes = 0,
                         .retention = FixedSizeStateAllocation{.bytes = 96},
                         .alias_of_state_id = std::nullopt});
    return v;
  };
  ExecutionRegistry distinct_reg;
  distinct_reg.add(std::make_shared<testing::TestOnlyExecution>(distinct_opts));
  const Assessment dist5 =
      assess(mixed, device_, distinct_reg, settings(1000, 1, 5), ledger);
  ASSERT_EQ(dist5.status, Assessment::Status::kEligible);
  if (!dist5.plan.has_value()) {
    GTEST_FAIL() << "missing plan";
  }
  EXPECT_EQ(dist5.plan->estimate().state_bytes, 384U);
  const Assessment dist9 =
      assess(mixed, device_, distinct_reg, settings(1000, 8, 9), ledger);
  ASSERT_EQ(dist9.status, Assessment::Status::kEligible);
  if (!dist9.plan.has_value()) {
    GTEST_FAIL() << "missing plan";
  }
  EXPECT_EQ(dist9.plan->max_sequences(), 2U);
  EXPECT_EQ(dist9.plan->estimate().state_bytes, 896U);

  // Non-alias states illegally sharing an owner_id must be rejected.
  testing::TestOnlyExecution::Options illegal_share;
  illegal_share.state_builder = [base_states](const models::ResolvedModel& m) {
    auto v = base_states(m);
    v.push_back(StateRequirement{
        .state_id = 3,
        .owner_id = 12,  // Collides with state 2 without alias_of_state_id!
        .encoding = Encoding::kF32,
        .alignment = 1,
        .fixed_metadata_bytes = 0,
        .retention = FixedSizeStateAllocation{.bytes = 96},
        .alias_of_state_id = std::nullopt});
    return v;
  };
  ExecutionRegistry illegal_reg;
  illegal_reg.add(std::make_shared<testing::TestOnlyExecution>(illegal_share));
  const Assessment illegal =
      assess(mixed, device_, illegal_reg, settings(1000, 1, 9), ledger);
  EXPECT_EQ(illegal.status, Assessment::Status::kIneligible);
  ASSERT_FALSE(illegal.reasons.empty());
  EXPECT_EQ(illegal.reasons[0].code, ErrorCode::kInvalidArgument);

  // Removing semantic alias_of_state from state 3 must cause the execution's
  // alias requirement to be rejected (execution cannot invent state aliases).
  mixed.state[3].alias_of_state = std::nullopt;
  const Assessment unbacked_alias =
      assess(mixed, device_, alias_reg, settings(1000, 1, 9), ledger);
  EXPECT_EQ(unbacked_alias.status, Assessment::Status::kIneligible);
  ASSERT_FALSE(unbacked_alias.reasons.empty());
  EXPECT_EQ(unbacked_alias.reasons[0].code, ErrorCode::kInvalidArgument);
}

// Contract: planner rejects execution-invented aliases between independent
// mutable states, rejects alias physical metadata mismatches (alignment or
// fixed_metadata_bytes), and rejects zero-byte state payloads for non-empty
// states.
TEST_F(PlannerTest, RejectsUnbackedAliasMismatchedAliasAndZeroStateBytes) {
  const ReservationLedger ledger(8 * kGiB);

  // 1. Execution inventing an alias between two independent Qwen3 KV layers.
  testing::TestOnlyExecution::Options invent_alias;
  invent_alias.state_builder = [](const models::ResolvedModel& m) {
    std::vector<StateRequirement> v;
    v.reserve(m.state.size());
    for (const auto& s : m.state) {
      v.push_back(StateRequirement{
          .state_id = s.id,
          .owner_id = 0,
          .encoding = Encoding::kF16,
          .alignment = 1,
          .fixed_metadata_bytes = 0,
          .retention = FullHistoryStateAllocation{.bytes_per_block = 512,
                                                  .block_tokens = 16},
          .alias_of_state_id =
              s.id == 0 ? std::nullopt : std::optional<std::uint32_t>{0U}});
    }
    return v;
  };
  ExecutionRegistry invent_reg;
  invent_reg.add(std::make_shared<testing::TestOnlyExecution>(invent_alias));
  const Assessment invent_a =
      assess(*model_, device_, invent_reg, settings(kGiB, 1, 64), ledger);
  EXPECT_EQ(invent_a.status, Assessment::Status::kIneligible);
  ASSERT_FALSE(invent_a.reasons.empty());
  EXPECT_EQ(invent_a.reasons[0].code, ErrorCode::kInvalidArgument);

  // 2. Zero bytes_per_block with positive block_tokens must be rejected.
  testing::TestOnlyExecution::Options zero_bytes;
  zero_bytes.state_builder = [](const models::ResolvedModel& m) {
    std::vector<StateRequirement> v;
    v.reserve(m.state.size());
    for (const auto& s : m.state) {
      v.push_back(StateRequirement{
          .state_id = s.id,
          .owner_id = s.id,
          .encoding = Encoding::kF16,
          .alignment = 1,
          .fixed_metadata_bytes = 0,
          .retention = FullHistoryStateAllocation{.bytes_per_block = 0,
                                                  .block_tokens = 16},
          .alias_of_state_id = std::nullopt});
    }
    return v;
  };
  ExecutionRegistry zero_reg;
  zero_reg.add(std::make_shared<testing::TestOnlyExecution>(zero_bytes));
  const Assessment zero_a =
      assess(*model_, device_, zero_reg, settings(kGiB, 1, 64), ledger);
  EXPECT_EQ(zero_a.status, Assessment::Status::kIneligible);
  ASSERT_FALSE(zero_a.reasons.empty());
  EXPECT_EQ(zero_a.reasons[0].code, ErrorCode::kInvalidArgument);

  // 3. Semantic alias with mismatched alignment or fixed_metadata_bytes and
  // zero-byte non-empty FixedTensorState must be rejected.
  models::ResolvedModel fixed_model = *model_;
  fixed_model.state = {
      models::StateSpec{
          .id = 0,
          .component = models::ComponentKind::kTextDecoder,
          .layer = 0,
          .role = models::StateRole::kRecurrentMatrix,
          .reset = models::StateResetPolicy::kZeroFill,
          .reset_token_id = std::nullopt,
          .geometry =
              models::FixedTensorState{.shape = {4, 4},
                                       .preferred_encoding = Encoding::kF32},
          .alias_of_state = std::nullopt},
      models::StateSpec{
          .id = 1,
          .component = models::ComponentKind::kTextDecoder,
          .layer = 1,
          .role = models::StateRole::kRecurrentMatrix,
          .reset = models::StateResetPolicy::kZeroFill,
          .reset_token_id = std::nullopt,
          .geometry =
              models::FixedTensorState{.shape = {4, 4},
                                       .preferred_encoding = Encoding::kF32},
          .alias_of_state = 0U},
  };
  testing::TestOnlyExecution::Options bad_meta;
  bad_meta.state_builder = [](const models::ResolvedModel&) {
    return std::vector<StateRequirement>{
        StateRequirement{.state_id = 0,
                         .owner_id = 0,
                         .encoding = Encoding::kF32,
                         .alignment = 16,
                         .fixed_metadata_bytes = 64,
                         .retention = FixedSizeStateAllocation{.bytes = 64},
                         .alias_of_state_id = std::nullopt},
        StateRequirement{.state_id = 1,
                         .owner_id = 0,
                         .encoding = Encoding::kF32,
                         .alignment = 1,
                         .fixed_metadata_bytes = 0,
                         .retention = FixedSizeStateAllocation{.bytes = 64},
                         .alias_of_state_id = 0U},
    };
  };
  ExecutionRegistry bad_meta_reg;
  bad_meta_reg.add(std::make_shared<testing::TestOnlyExecution>(bad_meta));
  const Assessment bad_meta_a =
      assess(fixed_model, device_, bad_meta_reg, settings(kGiB, 1, 64), ledger);
  EXPECT_EQ(bad_meta_a.status, Assessment::Status::kIneligible);
  ASSERT_FALSE(bad_meta_a.reasons.empty());
  EXPECT_EQ(bad_meta_a.reasons[0].code, ErrorCode::kInvalidArgument);

  testing::TestOnlyExecution::Options zero_fixed;
  zero_fixed.state_builder = [](const models::ResolvedModel&) {
    return std::vector<StateRequirement>{
        StateRequirement{.state_id = 0,
                         .owner_id = 0,
                         .encoding = Encoding::kF32,
                         .alignment = 1,
                         .fixed_metadata_bytes = 0,
                         .retention = FixedSizeStateAllocation{.bytes = 0},
                         .alias_of_state_id = std::nullopt},
        StateRequirement{.state_id = 1,
                         .owner_id = 0,
                         .encoding = Encoding::kF32,
                         .alignment = 1,
                         .fixed_metadata_bytes = 0,
                         .retention = FixedSizeStateAllocation{.bytes = 0},
                         .alias_of_state_id = 0U},
    };
  };
  ExecutionRegistry zero_fixed_reg;
  zero_fixed_reg.add(std::make_shared<testing::TestOnlyExecution>(zero_fixed));
  const Assessment zero_fixed_a = assess(fixed_model, device_, zero_fixed_reg,
                                         settings(kGiB, 1, 64), ledger);
  EXPECT_EQ(zero_fixed_a.status, Assessment::Status::kIneligible);
  ASSERT_FALSE(zero_fixed_a.reasons.empty());
  EXPECT_EQ(zero_fixed_a.reasons[0].code, ErrorCode::kInvalidArgument);
}

// Contract: resident packed weights must account for auxiliary scale and
// zero-point tensor bytes (via explicit placements or transform consumption);
// dropping auxiliaries from kSourceBytes placements is rejected.
TEST_F(PlannerTest, PackedWeightAuxiliaryAccountingAndCompleteness) {
  testing::Qwen3Shape shape;
  shape.layers = 1;
  shape.hidden = 16;
  shape.query_heads = 2;
  shape.key_value_heads = 1;
  shape.head_dimension = 8;
  shape.feed_forward = 16;
  shape.vocabulary = 16;

  std::string header = "{";
  testing::Bytes data;
  bool first = true;
  const auto append_tensor = [&](const std::string& name,
                                 std::string_view dtype,
                                 const std::vector<std::uint64_t>& dims) {
    const std::uint64_t begin = data.size();
    const std::uint64_t count = testing::element_count(dims);
    for (std::uint64_t i = 0; i < count; ++i) {
      data.put(static_cast<std::uint32_t>(i + 1));
    }
    std::string shape_str;
    for (std::size_t i = 0; i < dims.size(); ++i) {
      if (i > 0) {
        shape_str.push_back(',');
      }
      shape_str.append(std::to_string(dims[i]));
    }
    if (!first) {
      header.push_back(',');
    }
    header.append("\"" + name + "\":{\"dtype\":\"" + std::string(dtype) +
                  "\",\"shape\":[" + shape_str + "],\"data_offsets\":[" +
                  std::to_string(begin) + "," + std::to_string(data.size()) +
                  "]}");
    first = false;
  };

  for (const auto& t : testing::qwen3_tensors(shape, false)) {
    if (t.name == "model.layers.0.self_attn.q_proj.weight") {
      append_tensor(t.name, "U32", {16, 2});
      append_tensor(t.name + "_scale", "F32", {16, 2});
      append_tensor(t.name + "_zero_point", "F32", {16, 2});
    } else {
      append_tensor(t.name, "F32", t.shape);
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

  const std::string config =
      "{\"architectures\":[\"Qwen3ForCausalLM\"],\"model_type\":\"qwen3\","
      "\"hidden_size\":16,\"num_hidden_layers\":1,\"num_attention_heads\":2,"
      "\"num_key_value_heads\":1,\"head_dim\":8,\"intermediate_size\":16,"
      "\"vocab_size\":16,\"max_position_embeddings\":64,\"rms_norm_eps\":1e-6,"
      "\"rope_theta\":1000000,\"attention_bias\":false,"
      "\"tie_word_embeddings\":false,"
      "\"quantization_config\":{\"bits\":4,\"group_size\":8}}";

  const models::ArtifactId id =
      testing::publish_files(store_,
                             {{"config.json", testing::to_bytes(config)},
                              {"tokenizer.json", testing::to_bytes("{}")},
                              {"model.safetensors", file.take()}})
          .manifest()
          .id;
  auto indexed = models::describe(store_, id, models::ParseLimits{});
  ASSERT_TRUE(indexed && indexed->inspection);
  auto resolved =
      models::AdapterRegistry::default_adapters().resolve(*indexed->inspection);
  ASSERT_TRUE(resolved) << resolved.error().detail;

  std::uint64_t expected_total = 0;
  if (!resolved->artifact.tensors.has_value()) {
    GTEST_FAIL() << "missing tensors";
  }
  for (const auto& t : resolved->artifact.tensors->tensors) {
    expected_total += t.byte_extent;
  }

  const ReservationLedger ledger(8 * kGiB);
  const Assessment ok =
      assess(*resolved, device_, registry_, settings(kGiB, 1, 64), ledger);
  ASSERT_EQ(ok.status, Assessment::Status::kEligible);
  if (!ok.plan.has_value()) {
    GTEST_FAIL() << "missing plan";
  }
  EXPECT_EQ(ok.plan->estimate().source_weight_bytes, expected_total);

  // Omitting auxiliary placements on kSourceBytes bindings must be rejected.
  testing::TestOnlyExecution::Options drop_aux;
  drop_aux.omit_auxiliaries_on_source = true;
  ExecutionRegistry drop_reg;
  drop_reg.add(std::make_shared<testing::TestOnlyExecution>(drop_aux));
  const Assessment dropped =
      assess(*resolved, device_, drop_reg, settings(kGiB, 1, 64), ledger);
  EXPECT_EQ(dropped.status, Assessment::Status::kIneligible);
  ASSERT_FALSE(dropped.reasons.empty());
  EXPECT_EQ(dropped.reasons[0].code, ErrorCode::kInvalidArgument);
}

// Contract: resident MoE and PLE weights include ALL placed experts and
// auxiliary shards while deduplicating aliased storage; Qwen4 and Gemma 4 stay
// kIncomplete under ExecutionRegistry::production(); invalid or overflowing
// requirements fail before admission.
TEST_F(PlannerTest, ResidentMoePleAccountingAndInvalidRequirements) {
  const auto q4_desc = testing::qwen4_full_schedule_description();
  auto q4 = models::AdapterRegistry::default_adapters().resolve(q4_desc);
  ASSERT_TRUE(q4) << q4.error().detail;

  const auto g4_desc = testing::gemma4_full_schedule_description();
  auto g4 = models::AdapterRegistry::default_adapters().resolve(g4_desc);
  ASSERT_TRUE(g4) << g4.error().detail;

  // Production registry stays incomplete for both new families.
  const ReservationLedger ledger(8 * kGiB);
  for (const models::ResolvedModel* m : {&*q4, &*g4}) {
    const Assessment prod = assess(*m, device_, ExecutionRegistry::production(),
                                   settings(kGiB, 1, 64), ledger);
    EXPECT_EQ(prod.status, Assessment::Status::kIncomplete);
    EXPECT_FALSE(prod.plan.has_value());
  }

  // Qwen4 resident bytes count every expert and every PLE shard, deduplicating
  // fused q_proj (bound twice) and excluding unselected visual/mtp tensors.
  testing::TestOnlyExecution::Options opts;
  opts.host_overhead_bytes = 256;
  ExecutionRegistry reg;
  reg.add(std::make_shared<testing::TestOnlyExecution>(opts));
  const Assessment q4_eval =
      assess(*q4, device_, reg, settings(kGiB, 1, 64), ledger);
  ASSERT_EQ(q4_eval.status, Assessment::Status::kEligible);
  if (!q4_eval.plan.has_value() || !q4->artifact.tensors.has_value()) {
    GTEST_FAIL() << "missing Qwen4 plan or tensors";
  }

  std::set<std::uint32_t> q4_unique_tensors;
  std::uint64_t expected_q4_bytes = 0;
  std::uint64_t ple_shard_bytes = 0;
  for (const auto& b : q4->bindings) {
    if (q4_unique_tensors.insert(b.tensor).second) {
      const std::uint64_t ext =
          q4->artifact.tensors->tensors[b.tensor].byte_extent;
      expected_q4_bytes += ext;
      if (b.role == models::TensorRole::kPleNgramEmbeddingShard) {
        ple_shard_bytes += ext;
      }
    }
  }
  EXPECT_GT(ple_shard_bytes, 0U);
  EXPECT_EQ(q4_eval.plan->estimate().source_weight_bytes, expected_q4_bytes);
  EXPECT_EQ(q4_eval.plan->estimate().host_overhead_bytes, 256U);

  // Gemma 4 deduplicates tied lm_head and full-attention k_eq_v aliases.
  const Assessment g4_eval =
      assess(*g4, device_, reg, settings(kGiB, 1, 64), ledger);
  ASSERT_EQ(g4_eval.status, Assessment::Status::kEligible);
  if (!g4_eval.plan.has_value() || !g4->artifact.tensors.has_value()) {
    GTEST_FAIL() << "missing Gemma 4 plan or tensors";
  }
  std::set<std::uint32_t> g4_unique_tensors;
  std::uint64_t expected_g4_bytes = 0;
  for (const auto& b : g4->bindings) {
    if (g4_unique_tensors.insert(b.tensor).second) {
      expected_g4_bytes += g4->artifact.tensors->tensors[b.tensor].byte_extent;
    }
  }
  EXPECT_EQ(g4_eval.plan->estimate().source_weight_bytes, expected_g4_bytes);

  // Zero block_tokens and overflowing bytes_per_block fail cleanly.
  testing::TestOnlyExecution::Options zero_block;
  zero_block.state_builder = [](const models::ResolvedModel& m) {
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
                                                  .block_tokens = 0},
          .alias_of_state_id = std::nullopt});
    }
    return v;
  };
  ExecutionRegistry zero_reg;
  zero_reg.add(std::make_shared<testing::TestOnlyExecution>(zero_block));
  const Assessment zero_a =
      assess(*model_, device_, zero_reg, settings(kGiB, 1, 64), ledger);
  EXPECT_EQ(zero_a.status, Assessment::Status::kIneligible);
  EXPECT_EQ(zero_a.reasons[0].code, ErrorCode::kInvalidArgument);

  testing::TestOnlyExecution::Options overflow_opts;
  overflow_opts.state_builder = [](const models::ResolvedModel& m) {
    std::vector<StateRequirement> v;
    v.reserve(m.state.size());
    for (const auto& s : m.state) {
      v.push_back(StateRequirement{
          .state_id = s.id,
          .owner_id = s.id,
          .encoding = Encoding::kF16,
          .alignment = 1,
          .fixed_metadata_bytes = 0,
          .retention = FullHistoryStateAllocation{.bytes_per_block = UINT64_MAX,
                                                  .block_tokens = 1},
          .alias_of_state_id = std::nullopt});
    }
    return v;
  };
  ExecutionRegistry overflow_reg;
  overflow_reg.add(std::make_shared<testing::TestOnlyExecution>(overflow_opts));
  const Assessment overflow_a =
      assess(*model_, device_, overflow_reg, settings(kGiB, 1, 64), ledger);
  EXPECT_EQ(overflow_a.status, Assessment::Status::kIneligible);
  EXPECT_EQ(overflow_a.reasons[0].code, ErrorCode::kLimitExceeded);
}

}  // namespace
}  // namespace metallm::runtime
