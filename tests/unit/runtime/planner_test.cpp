// Contracts of planning: assessments are deterministic and separate eligible,
// ineligible and incomplete outcomes; byte accounting follows the execution
// implementation's declared requirements; reservations revalidate against
// current capacity and return their budget on destruction.

#include "metallm/runtime/planner.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <thread>
#include <type_traits>

#include "metallm/inference/session.hpp"
#include "metallm/metal/runtime.hpp"
#include "metallm/models/adapter.hpp"
#include "metallm/models/catalog.hpp"
#include "metallm/runtime/execution_plan.hpp"
#include "metallm/tokenizer/tokenizer.hpp"
#include "support/fixtures.hpp"
#include "support/gemma4_fixture.hpp"
#include "support/minimal_tokenizer_fixture.hpp"
#include "support/qwen3_fixture.hpp"
#include "support/qwen4_fixture.hpp"
#include "support/test_execution.hpp"

namespace metallm::runtime {
namespace {

constexpr std::uint64_t kGiB = 1ULL << 30;

// Compile-time immutability contracts: neither ExecutionPlan nor LoadPlan can
// be default-constructed or mutated through its public interface; invariants
// are established exclusively at configuration / assessment time.
static_assert(!std::is_default_constructible_v<ExecutionPlan>);
static_assert(std::is_copy_constructible_v<ExecutionPlan>);
static_assert(
    std::is_same_v<decltype(std::declval<ExecutionPlan&>().settings()),
                   const WorkloadSettings&>);
static_assert(
    std::is_same_v<decltype(std::declval<ExecutionPlan&>().requirements()),
                   const ExecutionRequirements&>);
static_assert(
    std::is_same_v<decltype(std::declval<ExecutionPlan&>().estimate()),
                   const MemoryEstimate&>);
static_assert(
    !std::is_assignable_v<decltype(std::declval<ExecutionPlan&>().settings()),
                          WorkloadSettings>);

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

// Independently computes the exact page-aligned mapped source weight union
// directly from the model's tensor descriptors and manifest files (without
// consulting the planner's `mapped_source_weights()` output) assuming
// `max_buffer_length` wraps each file's tensors in one contiguous span.
std::uint64_t expected_mapped_page_union_bytes(
    const models::ResolvedModel& model, std::uint64_t page_size) {
  if (!model.artifact.tensors) {
    return 0;
  }
  const models::TensorSet& set = *model.artifact.tensors;
  std::map<std::uint32_t, std::pair<std::uint64_t, std::uint64_t>> file_bounds;
  auto record_tensor = [&](std::uint32_t tensor_idx) {
    const TensorDescriptor& td = set.tensors[tensor_idx];
    const StorageRange& st = set.storages[td.storage];
    const std::uint64_t start = st.offset + td.byte_offset;
    const std::uint64_t end = start + td.byte_extent;
    const std::uint64_t page_lo = (start / page_size) * page_size;
    const std::uint64_t page_hi =
        ((end + page_size - 1) / page_size) * page_size;
    auto it = file_bounds.find(st.file_index);
    if (it == file_bounds.end()) {
      file_bounds[st.file_index] = {page_lo, page_hi};
    } else {
      it->second.first = std::min(it->second.first, page_lo);
      it->second.second = std::max(it->second.second, page_hi);
    }
  };
  for (const models::TensorBinding& b : model.bindings) {
    record_tensor(b.tensor);
    for (const models::AuxiliaryTensorRef& aux : b.auxiliaries) {
      record_tensor(aux.tensor);
    }
  }
  std::uint64_t total = 0;
  for (const auto& [file_idx, lo_hi] : file_bounds) {
    const std::uint64_t file_len =
        model.artifact.manifest.files[file_idx].length;
    const std::uint64_t max_end =
        ((file_len + page_size - 1) / page_size) * page_size;
    total += std::min(lo_hi.second, max_end) - lo_hi.first;
  }
  return total;
}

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
                             .page_size = 16384,
                             .unified_memory_bytes = 0,
                             .os_build = {}};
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
  // Source weight bytes equal the independently computed page-aligned span
  // union for the fixture's weight file.
  const std::uint64_t expected_source_bytes =
      expected_mapped_page_union_bytes(*model_, device_.page_size);
  EXPECT_EQ(plan.estimate().source_weight_bytes, expected_source_bytes);
  EXPECT_EQ(plan.mapped_source_weights().total_mapped_bytes,
            expected_source_bytes);
  EXPECT_GE(plan.estimate().source_weight_bytes, weight_bytes());
  EXPECT_EQ(plan.estimate().source_weight_bytes % device_.page_size, 0U);
  EXPECT_EQ(plan.estimate().state_bytes, 3 * per_sequence(64));
  // Cross-check published scratch estimate against the actual distinct planned
  // arenas and verify both the declared 4 KiB workspace and a disjoint
  // final-row handoff destination are backed.
  std::uint64_t metal_arena_sum = 0;
  for (const ScratchArenaSpec& arena : plan.scratch_layout().arenas) {
    if (arena.metal_resident) {
      metal_arena_sum += arena.size_bytes;
    }
  }
  EXPECT_EQ(plan.estimate().scratch_bytes, metal_arena_sum);
  EXPECT_EQ(plan.estimate().scratch_bytes,
            plan.scratch_layout().total_metal_bytes);
  const ScratchPlacement* body_pl = nullptr;
  const ScratchPlacement* handoff_pl = nullptr;
  for (const ScratchPlacement& pl : plan.scratch_layout().placements) {
    if (pl.phase == ExecutionPhase::kPrefill && pl.size_bytes == 4096U) {
      body_pl = &pl;
    }
    if (pl.phase == ExecutionPhase::kHandoff &&
        pl.role == ScratchBufferRole::kOutputHandoff) {
      handoff_pl = &pl;
    }
  }
  ASSERT_NE(body_pl, nullptr);
  ASSERT_NE(handoff_pl, nullptr);
  EXPECT_GE(handoff_pl->size_bytes, std::uint64_t{model_->hidden_size} * 4ULL);
  EXPECT_TRUE(body_pl->arena_id != handoff_pl->arena_id ||
              body_pl->offset + body_pl->size_bytes <= handoff_pl->offset ||
              handoff_pl->offset + handoff_pl->size_bytes <= body_pl->offset);
  EXPECT_EQ(plan.estimate().host_overhead_bytes,
            plan.host_storage_requirements().total_host_bytes);
  EXPECT_EQ(plan.estimate().cache_transfer_bytes,
            plan.cache_geometry().transfer_resources.dedicated_buffer_bytes);
  EXPECT_EQ(plan.estimate().steady_bytes(),
            plan.estimate().source_weight_bytes + 3 * per_sequence(64) +
                plan.estimate().scratch_bytes +
                plan.estimate().cache_transfer_bytes +
                plan.estimate().host_overhead_bytes);
  EXPECT_EQ(plan.estimate().metal_steady_bytes,
            plan.estimate().source_weight_bytes + 3 * per_sequence(64) +
                plan.estimate().scratch_bytes +
                plan.estimate().cache_transfer_bytes);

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
  EXPECT_EQ(at9.plan->max_sequences(), 2U);  // 2 * 384 = 768 <= 1000 < 3 * 384.
  EXPECT_EQ(at9.plan->estimate().state_bytes, 768U);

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
  EXPECT_EQ(aliased9.plan->estimate().state_bytes, 768U);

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
  EXPECT_EQ(dist9.plan->estimate().state_bytes, 960U);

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
  const std::uint64_t expected_mapped =
      expected_mapped_page_union_bytes(*resolved, device_.page_size);
  EXPECT_EQ(ok.plan->estimate().source_weight_bytes, expected_mapped);
  EXPECT_EQ(ok.plan->mapped_source_weights().total_mapped_bytes,
            expected_mapped);
  EXPECT_GE(ok.plan->estimate().source_weight_bytes, expected_total);
  EXPECT_EQ(ok.plan->estimate().source_weight_bytes % device_.page_size, 0U);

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
  const std::uint64_t expected_q4_mapped =
      expected_mapped_page_union_bytes(*q4, device_.page_size);
  EXPECT_EQ(q4_eval.plan->estimate().source_weight_bytes, expected_q4_mapped);
  EXPECT_EQ(q4_eval.plan->mapped_source_weights().total_mapped_bytes,
            expected_q4_mapped);
  EXPECT_GE(q4_eval.plan->estimate().source_weight_bytes, expected_q4_bytes);
  EXPECT_EQ(q4_eval.plan->estimate().source_weight_bytes % device_.page_size,
            0U);
  EXPECT_EQ(q4_eval.plan->estimate().host_overhead_bytes,
            256U + q4_eval.plan->host_storage_requirements().total_host_bytes);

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
  const std::uint64_t expected_g4_mapped =
      expected_mapped_page_union_bytes(*g4, device_.page_size);
  EXPECT_EQ(g4_eval.plan->estimate().source_weight_bytes, expected_g4_mapped);
  EXPECT_EQ(g4_eval.plan->mapped_source_weights().total_mapped_bytes,
            expected_g4_mapped);
  EXPECT_GE(g4_eval.plan->estimate().source_weight_bytes, expected_g4_bytes);
  EXPECT_EQ(g4_eval.plan->estimate().source_weight_bytes % device_.page_size,
            0U);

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

// Contract: configuring once persists the installation profile, logical graph,
// Contract: configuration persists the installation profile, logical graph,
// immutable execution plan, derived transform weights, and program assets.
// Healthy reload reuses cached assets (proven by a backend that refuses
// unexpected transforms or builds). Live admission validates the installed
// backend, scopes `plan_id` to effective host/session/stop/cache/diagnostic
// dependencies while reusing identical Metal layouts across Auto -> Disabled,
// keeps old live plan handles usable after reconfiguration, and recovers each
// independently missing asset when local rebuild is enabled.
TEST_F(PlannerTest, ConfigureReopenReuseImmutabilityAndBackendValidation) {
  device_.os_build = "25A100";
  device_.unified_memory_bytes = 16 * kGiB;

  testing::TestOnlyExecution::Options opts;
  opts.transformed_roles = {models::TensorRole::kOutputNorm};
  opts.program_asset_builder =
      [](const models::ResolvedModel& m, const DeviceCapabilities& dev,
         const ShapeEnvelope& shape, ExecutionTarget target,
         const std::filesystem::path& derived_root,
         const std::stop_token&) -> Result<std::vector<std::string>> {
    const std::string key =
        "programs/" + m.artifact.manifest.id.hex.substr(0, 12) + "_" +
        dev.os_build + "_" + std::to_string(shape.max_sequences) + "_" +
        std::string(execution_target_name(target)) + ".prog";
    const std::filesystem::path out = derived_root / key;
    std::error_code ec;
    std::filesystem::create_directories(out.parent_path(), ec);
    std::ofstream f(out, std::ios::binary | std::ios::trunc);
    f << "prog-v1";
    return std::vector<std::string>{key};
  };
  auto exec = std::make_shared<testing::TestOnlyExecution>(opts);
  ExecutionRegistry reg;
  reg.add(exec);

  const models::ModelCatalog catalog1(
      store_, models::AdapterRegistry::default_adapters(),
      models::ParseLimits{});
  const models::ArtifactId id = model_->artifact.manifest.id;

  // Before configuration, catalog reports readiness as kMissing (lease-free).
  auto before = catalog1.entry(id, models::ModelSelection{}, device_);
  if (!before || !before->configuration.has_value()) {
    GTEST_FAIL() << "missing before configuration readiness";
  }
  EXPECT_EQ(before->configuration->status,
            ConfigurationReadiness::Status::kMissing);

  // Configure once.
  WorkloadSettings w1 = settings(2 * per_sequence(64), 4, 64);
  w1.session_max_history_messages = 32;
  w1.session_max_history_text_bytes = 128U << 10U;
  w1.max_stop_strings = 16;
  w1.max_stop_string_bytes = 256;
  w1.max_stop_tokens = 64;
  auto cfg1 = catalog1.configure(id, models::ModelSelection{}, device_, reg, w1,
                                 std::stop_token{});
  ASSERT_TRUE(cfg1) << cfg1.error().detail;
  ASSERT_EQ(cfg1->readiness.status, ConfigurationReadiness::Status::kReady);
  if (!cfg1->plan.has_value()) {
    GTEST_FAIL() << "cfg1 missing plan";
  }
  const ExecutionPlan plan1 = *cfg1->plan;
  EXPECT_EQ(plan1.effective_max_sequences(), 2U);
  EXPECT_EQ(cfg1->transforms_executed, 1U);
  EXPECT_EQ(cfg1->transforms_reused, 0U);
  EXPECT_EQ(cfg1->program_assets_prepared, 1U);
  EXPECT_EQ(cfg1->program_assets_reused, 0U);
  const std::string plan1_id(plan1.plan_id());

  // Installation profile was recorded.
  auto prof = load_installation_profile(store_);
  if (!prof || !prof->has_value()) {
    GTEST_FAIL() << "installation profile not recorded";
  }
  EXPECT_EQ((**prof).device, device_);

  // Reopen a fresh store/catalog (simulating a new process).
  models::ModelStore reopened_store = testing::open_store(dir_.path());
  const models::ModelCatalog reopened_catalog(
      reopened_store, models::AdapterRegistry::default_adapters(),
      models::ParseLimits{});
  const ReservationLedger ledger(16 * kGiB, 8 * kGiB);

  // 1. Empty production registry must report kIncomplete with no LoadPlan.
  const ExecutionRegistry prod_reg = ExecutionRegistry::production();
  auto prod_load = reopened_catalog.load_configuration(
      id, models::ModelSelection{}, device_, prod_reg);
  ASSERT_FALSE(prod_load);
  EXPECT_EQ(prod_load.error().code, ErrorCode::kIncompleteAssessment);
  auto prod_assess = reopened_catalog.assess_configured(
      id, models::ModelSelection{}, device_, prod_reg, ledger);
  ASSERT_TRUE(prod_assess) << prod_assess.error().detail;
  EXPECT_EQ(prod_assess->status, Assessment::Status::kIncomplete);
  EXPECT_FALSE(prod_assess->plan.has_value());
  const Assessment direct_prod =
      assess(plan1, *model_, device_, prod_reg, ledger);
  EXPECT_EQ(direct_prod.status, Assessment::Status::kIncomplete);
  EXPECT_FALSE(direct_prod.plan.has_value());

  // 2. Healthy reload & reconfiguration reuse: a compatible backend that
  // refuses ANY transform or program build proves zero rebuilds occur without
  // asserting internal callback counts.
  testing::TestOnlyExecution::Options reuse_only_opts = opts;
  reuse_only_opts.refuse_transforms = true;
  reuse_only_opts.program_asset_builder =
      [](const models::ResolvedModel&, const DeviceCapabilities&,
         const ShapeEnvelope&, ExecutionTarget, const std::filesystem::path&,
         const std::stop_token&) -> Result<std::vector<std::string>> {
    return std::unexpected(Error{.stage = Stage::kPlanning,
                                 .code = ErrorCode::kInconsistent,
                                 .retryability = Retryability::kPermanent,
                                 .artifact = {},
                                 .file = {},
                                 .detail = "unexpected program rebuild"});
  };
  ExecutionRegistry reuse_only_reg;
  reuse_only_reg.add(
      std::make_shared<testing::TestOnlyExecution>(reuse_only_opts));

  auto repeat_assess = reopened_catalog.assess_configured(
      id, models::ModelSelection{}, device_, reuse_only_reg, ledger);
  ASSERT_TRUE(repeat_assess) << repeat_assess.error().detail;
  ASSERT_EQ(repeat_assess->status, Assessment::Status::kEligible);
  if (!repeat_assess->plan.has_value()) {
    GTEST_FAIL() << "repeat_assess missing plan";
  }
  EXPECT_EQ(repeat_assess->plan->execution_plan_id(), plan1_id);
  EXPECT_EQ(repeat_assess->plan->max_sequences(), 2U);

  auto repeat_cfg =
      reopened_catalog.configure(id, models::ModelSelection{}, device_,
                                 reuse_only_reg, w1, std::stop_token{});
  ASSERT_TRUE(repeat_cfg) << repeat_cfg.error().detail;
  EXPECT_TRUE(repeat_cfg->reused_plan);
  EXPECT_EQ(repeat_cfg->transforms_executed, 0U);
  EXPECT_EQ(repeat_cfg->transforms_reused, 1U);
  EXPECT_EQ(repeat_cfg->program_assets_prepared, 0U);
  EXPECT_EQ(repeat_cfg->program_assets_reused, 1U);

  // 3. Mismatched v2-only registry rejects v1 without local rebuild, and
  // refreshes locally to v2 when allow_local_rebuild is true, leaving the old
  // in-memory v1 plan usable against v1.
  testing::TestOnlyExecution::Options v2_opts = opts;
  v2_opts.version = 2;
  ExecutionRegistry v2_reg;
  v2_reg.add(std::make_shared<testing::TestOnlyExecution>(v2_opts));
  auto v2_no_rebuild = reopened_catalog.load_configuration(
      id, models::ModelSelection{}, device_, v2_reg,
      /*allow_local_rebuild=*/false);
  ASSERT_FALSE(v2_no_rebuild);
  EXPECT_EQ(v2_no_rebuild.error().code, ErrorCode::kInconsistent);
  const Assessment direct_v2 = assess(plan1, *model_, device_, v2_reg, ledger);
  EXPECT_EQ(direct_v2.status, Assessment::Status::kIneligible);
  EXPECT_FALSE(direct_v2.plan.has_value());

  auto v2_refreshed = reopened_catalog.load_configuration(
      id, models::ModelSelection{}, device_, v2_reg,
      /*allow_local_rebuild=*/true);
  ASSERT_TRUE(v2_refreshed) << v2_refreshed.error().detail;
  EXPECT_EQ(v2_refreshed->implementation_version(), 2U);
  EXPECT_NE(v2_refreshed->plan_id(), plan1_id);
  const Assessment old_live =
      assess(plan1, *model_, device_, reuse_only_reg, ledger);
  EXPECT_EQ(old_live.status, Assessment::Status::kEligible);

  // Restore v1 active configuration (reusing persisted plan1 with zero builds).
  auto restore_v1 =
      reopened_catalog.configure(id, models::ModelSelection{}, device_,
                                 reuse_only_reg, w1, std::stop_token{});
  ASSERT_TRUE(restore_v1) << restore_v1.error().detail;
  if (!restore_v1->plan.has_value()) {
    GTEST_FAIL() << "missing restored plan";
  }
  EXPECT_EQ(restore_v1->plan->plan_id(), plan1_id);

  // 4. Same Metal path Auto -> Disabled reuses identical plan_id with
  // reload_required == false while persisting Disabled in active pointer.
  WorkloadSettings w_disabled = w1;
  w_disabled.ane_prefill = AnePrefillPolicy::kDisabled;
  auto dis_preview = reopened_catalog.preview_configuration(
      id, models::ModelSelection{}, device_, reuse_only_reg, w_disabled);
  ASSERT_TRUE(dis_preview) << dis_preview.error().detail;
  EXPECT_FALSE(dis_preview->reload_required);
  auto dis_cfg =
      reopened_catalog.configure(id, models::ModelSelection{}, device_,
                                 reuse_only_reg, w_disabled, std::stop_token{});
  ASSERT_TRUE(dis_cfg) << dis_cfg.error().detail;
  if (!dis_cfg->plan.has_value()) {
    GTEST_FAIL() << "missing disabled-policy plan";
  }
  EXPECT_TRUE(dis_cfg->reused_plan);
  EXPECT_EQ(dis_cfg->plan->plan_id(), plan1_id);
  EXPECT_EQ(dis_cfg->readiness.ane_prefill_policy, AnePrefillPolicy::kDisabled);
  auto reloaded_dis = reopened_catalog.load_configuration(
      id, models::ModelSelection{}, device_, reuse_only_reg);
  ASSERT_TRUE(reloaded_dis) << reloaded_dis.error().detail;
  EXPECT_EQ(reloaded_dis->plan_id(), plan1_id);
  EXPECT_EQ(reloaded_dis->requested_ane_prefill_policy(),
            AnePrefillPolicy::kDisabled);

  // 5. Diagnostic mode gets a distinct plan_id without aliasing production, and
  // cache-limit reconfiguration updates sequence capacity while preserving old
  // live plan usability.
  WorkloadSettings w_diag = w1;
  w_diag.diagnostic_mode = true;
  auto diag_cfg = reopened_catalog.configure(
      id, models::ModelSelection{}, device_, reg, w_diag, std::stop_token{});
  ASSERT_TRUE(diag_cfg) << diag_cfg.error().detail;
  if (!diag_cfg->plan.has_value()) {
    GTEST_FAIL() << "missing diagnostic plan";
  }
  EXPECT_TRUE(diag_cfg->plan->diagnostic_mode());
  EXPECT_NE(diag_cfg->plan->plan_id(), plan1_id);

  WorkloadSettings w_larger_cache = w1;
  w_larger_cache.cache_budget_bytes = 3 * per_sequence(64);
  auto cache_cfg =
      reopened_catalog.configure(id, models::ModelSelection{}, device_, reg,
                                 w_larger_cache, std::stop_token{});
  ASSERT_TRUE(cache_cfg) << cache_cfg.error().detail;
  if (!cache_cfg->plan.has_value()) {
    GTEST_FAIL() << "missing larger-cache plan";
  }
  EXPECT_EQ(cache_cfg->plan->effective_max_sequences(), 3U);
  EXPECT_NE(cache_cfg->plan->plan_id(), plan1_id);
  EXPECT_EQ(assess(plan1, *model_, device_, reuse_only_reg, ledger).status,
            Assessment::Status::kEligible);

  // Restore baseline w1 before single-field checks.
  auto restore_again =
      reopened_catalog.configure(id, models::ModelSelection{}, device_,
                                 reuse_only_reg, w1, std::stop_token{});
  ASSERT_TRUE(restore_again) << restore_again.error().detail;

  // 6. Varying any single effective host/session/stop field produces a new
  // plan_id and persists the updated value across reopen.
  const auto verify_single_field_change = [&](const WorkloadSettings& mutated,
                                              auto check_loaded) {
    auto prev = reopened_catalog.preview_configuration(
        id, models::ModelSelection{}, device_, reg, mutated);
    ASSERT_TRUE(prev) << prev.error().detail;
    EXPECT_TRUE(prev->reload_required);
    auto updated = reopened_catalog.configure(
        id, models::ModelSelection{}, device_, reg, mutated, std::stop_token{});
    ASSERT_TRUE(updated) << updated.error().detail;
    if (!updated->plan.has_value()) {
      GTEST_FAIL() << "missing updated plan";
    }
    EXPECT_FALSE(updated->reused_plan);
    EXPECT_NE(updated->plan->plan_id(), plan1_id);
    models::ModelStore fresh_store = testing::open_store(dir_.path());
    const models::ModelCatalog fresh_cat(
        fresh_store, models::AdapterRegistry::default_adapters(),
        models::ParseLimits{});
    auto reloaded = fresh_cat.load_configuration(id, models::ModelSelection{},
                                                 device_, reuse_only_reg);
    ASSERT_TRUE(reloaded) << reloaded.error().detail;
    EXPECT_EQ(reloaded->plan_id(), updated->plan->plan_id());
    check_loaded(*reloaded);
  };

  {
    WorkloadSettings s = w1;
    s.session_max_history_text_bytes = 512U << 10U;
    verify_single_field_change(s, [](const ExecutionPlan& p) {
      EXPECT_EQ(p.session_storage_spec().max_history_text_bytes, 512U << 10U);
    });
  }
  {
    WorkloadSettings s = w1;
    s.session_max_history_messages = 64;
    verify_single_field_change(s, [](const ExecutionPlan& p) {
      EXPECT_EQ(p.session_storage_spec().max_history_messages, 64U);
    });
  }
  {
    WorkloadSettings s = w1;
    s.max_stop_strings = 32;
    verify_single_field_change(s, [](const ExecutionPlan& p) {
      EXPECT_EQ(p.host_storage_spec().max_stop_strings, 32U);
    });
  }
  {
    WorkloadSettings s = w1;
    s.max_stop_string_bytes = 512;
    verify_single_field_change(s, [](const ExecutionPlan& p) {
      EXPECT_EQ(p.host_storage_spec().max_stop_string_bytes, 512U);
    });
  }
  {
    WorkloadSettings s = w1;
    s.max_stop_tokens = 128;
    verify_single_field_change(s, [](const ExecutionPlan& p) {
      EXPECT_EQ(p.host_storage_spec().max_stop_tokens, 128U);
    });
  }

  // 7. Invalid policy override and failing program build preserve active plan.
  auto cur_active = reopened_catalog.load_configuration(
      id, models::ModelSelection{}, device_, reuse_only_reg);
  ASSERT_TRUE(cur_active) << cur_active.error().detail;
  const std::string stable_plan_id(cur_active->plan_id());

  WorkloadSettings bad_ane = cur_active->settings();
  bad_ane.ane_prefill = AnePrefillPolicy::kEnabled;
  auto failed_override = reopened_catalog.configure(
      id, models::ModelSelection{}, device_, reg, bad_ane, std::stop_token{});
  ASSERT_FALSE(failed_override);
  EXPECT_EQ(failed_override.error().code, ErrorCode::kUnsupported);

  const WorkloadSettings w_new = settings(4 * per_sequence(64), 4, 64);
  auto failed_build =
      reopened_catalog.configure(id, models::ModelSelection{}, device_,
                                 reuse_only_reg, w_new, std::stop_token{});
  ASSERT_FALSE(failed_build);
  EXPECT_EQ(failed_build.error().code, ErrorCode::kInconsistent);

  auto still_active = reopened_catalog.load_configuration(
      id, models::ModelSelection{}, device_, reuse_only_reg);
  ASSERT_TRUE(still_active) << still_active.error().detail;
  EXPECT_EQ(still_active->plan_id(), stable_plan_id);

  // 8. Independent asset recovery: remove each derived dependency by its public
  // identity (fixture program key, public transform derived_key directory, and
  // public graph_id directory) one at a time so one failure cannot mask
  // another, verifying refusal, recovery, and subsequent reuse.
  ASSERT_EQ(still_active->program_assets().size(), 1U);
  const std::string prog_key = still_active->program_assets()[0];
  std::filesystem::remove(dir_.path() / "derived" / prog_key);
  auto missing_prog = reopened_catalog.load_configuration(
      id, models::ModelSelection{}, device_, reg,
      /*allow_local_rebuild=*/false);
  ASSERT_FALSE(missing_prog);
  EXPECT_EQ(missing_prog.error().code, ErrorCode::kMalformed);
  auto rebuilt_prog_cfg =
      reopened_catalog.configure(id, models::ModelSelection{}, device_, reg,
                                 still_active->settings(), std::stop_token{});
  ASSERT_TRUE(rebuilt_prog_cfg) << rebuilt_prog_cfg.error().detail;
  EXPECT_EQ(rebuilt_prog_cfg->program_assets_prepared, 1U);
  EXPECT_EQ(rebuilt_prog_cfg->program_assets_reused, 0U);
  EXPECT_TRUE(reopened_catalog.load_configuration(id, models::ModelSelection{},
                                                  device_, reuse_only_reg));

  ASSERT_EQ(still_active->transform_assets().size(), 1U);
  std::filesystem::remove_all(dir_.path() / "derived" /
                              still_active->transform_assets()[0].derived_key);
  auto missing_tx = reopened_catalog.load_configuration(
      id, models::ModelSelection{}, device_, reg,
      /*allow_local_rebuild=*/false);
  ASSERT_FALSE(missing_tx);
  EXPECT_EQ(missing_tx.error().code, ErrorCode::kMalformed);
  auto repaired_tx = reopened_catalog.load_configuration(
      id, models::ModelSelection{}, device_, reg,
      /*allow_local_rebuild=*/true);
  ASSERT_TRUE(repaired_tx) << repaired_tx.error().detail;
  EXPECT_EQ(repaired_tx->plan_id(), stable_plan_id);
  EXPECT_TRUE(reopened_catalog.load_configuration(id, models::ModelSelection{},
                                                  device_, reuse_only_reg));

  std::filesystem::remove_all(dir_.path() / "derived" / "graphs" /
                              std::string(still_active->graph_id()));
  auto missing_graph = reopened_catalog.load_configuration(
      id, models::ModelSelection{}, device_, reg,
      /*allow_local_rebuild=*/false);
  ASSERT_FALSE(missing_graph);
  EXPECT_EQ(missing_graph.error().code, ErrorCode::kMalformed);
  auto repaired_graph = reopened_catalog.load_configuration(
      id, models::ModelSelection{}, device_, reg,
      /*allow_local_rebuild=*/true);
  ASSERT_TRUE(repaired_graph) << repaired_graph.error().detail;
  EXPECT_EQ(repaired_graph->plan_id(), stable_plan_id);
  auto final_assess = reopened_catalog.assess_configured(
      id, models::ModelSelection{}, device_, reuse_only_reg, ledger);
  ASSERT_TRUE(final_assess) << final_assess.error().detail;
  EXPECT_EQ(final_assess->status, Assessment::Status::kEligible);
}

// Contract: capacity selection, persisted state owner ranges, and live
// assessment all share one aligned physical layout rule covering per-sequence
// payload alignment, fixed metadata, and inter-owner padding; charged state
// bytes never exceed `cache_budget_bytes` and every sequence payload is
// aligned.
TEST_F(PlannerTest, AlignedStateLayoutGovernsCapacityAdmissionAndStrides) {
  const ReservationLedger ledger(16 * kGiB, 8 * kGiB);

  // 1. Qwen3 at context 64: 2 KV owners, each 1,024 payload bytes (64 tokens *
  // 16 B/token = 1,024 B), 16 metadata bytes, 256-byte alignment.
  // Independent fixture arithmetic:
  //   aligned per-sequence stride = ceil((1024 + 16) / 256) * 256 = 1,280 B
  //   1-sequence total (2 owners) = 2 * 1,280 = 2,560 B
  //   2-sequence total (2 owners) = 2 * 2,560 = 5,120 B
  //   naive unaligned 2-seq sum   = 2 * 2 * (1024 + 16) = 4,160 B (must admit
  //   1)
  auto base_state =
      registry_.implementations()[0]->requirements(*model_, device_);
  ASSERT_TRUE(base_state) << base_state.error().detail;
  ASSERT_EQ(base_state->state.size(), 2U);
  std::vector<StateRequirement> aligned_state = base_state->state;
  for (StateRequirement& st : aligned_state) {
    st.alignment = 256;
    st.fixed_metadata_bytes = 16;
  }
  testing::TestOnlyExecution::Options align_opts;
  align_opts.state_builder = [aligned_state](const models::ResolvedModel&) {
    return aligned_state;
  };
  ExecutionRegistry align_reg;
  align_reg.add(std::make_shared<testing::TestOnlyExecution>(align_opts));

  struct BoundaryCase {
    const char* name;
    std::uint64_t budget;
    bool expect_eligible;
    std::uint32_t expected_sequences;
    std::uint64_t expected_state_bytes;
  };
  const std::vector<BoundaryCase> stride_cases = {
      {.name = "one_byte_below_one_seq",
       .budget = 2559,
       .expect_eligible = false,
       .expected_sequences = 0,
       .expected_state_bytes = 0},
      {.name = "exact_one_seq",
       .budget = 2560,
       .expect_eligible = true,
       .expected_sequences = 1,
       .expected_state_bytes = 2560},
      {.name = "unaligned_two_seq_repro_budget",
       .budget = 4160,
       .expect_eligible = true,
       .expected_sequences = 1,
       .expected_state_bytes = 2560},
      {.name = "one_byte_below_two_seqs",
       .budget = 5119,
       .expect_eligible = true,
       .expected_sequences = 1,
       .expected_state_bytes = 2560},
      {.name = "exact_two_seqs",
       .budget = 5120,
       .expect_eligible = true,
       .expected_sequences = 2,
       .expected_state_bytes = 5120},
  };

  // Order-independent state range invariant checker: matches every primary
  // owner by `owner_id`, verifies alias coverage, per-sequence alignment,
  // pairwise disjointness within each buffer, and adherence to `budget`.
  struct StateRangeCheck {
    std::uint32_t seqs = 0;
    std::uint64_t budget = 0;
    std::uint64_t charged_bytes = 0;
  };
  const auto assert_state_ranges_valid =
      [](const std::vector<StateOwnerRange>& ranges,
         const std::vector<StateRequirement>& reqs, StateRangeCheck check) {
        EXPECT_LE(check.charged_bytes, check.budget);
        std::map<std::uint32_t, const StateOwnerRange*> by_owner;
        for (const StateOwnerRange& r : ranges) {
          ASSERT_TRUE(by_owner.emplace(r.owner_id, &r).second)
              << "duplicate StateOwnerRange for owner " << r.owner_id;
          EXPECT_GT(r.alignment, 0U);
          EXPECT_EQ(r.offset % r.alignment, 0U);
          EXPECT_EQ(r.per_sequence_bytes % r.alignment, 0U);
          EXPECT_EQ(r.total_bytes, r.per_sequence_bytes * check.seqs);
          for (std::uint32_t s = 0; s < check.seqs; ++s) {
            EXPECT_EQ((r.offset + s * r.per_sequence_bytes) % r.alignment, 0U);
          }
          EXPECT_LE(r.offset + r.total_bytes, check.charged_bytes);
        }
        std::set<std::uint32_t> expected_owners;
        for (const StateRequirement& req : reqs) {
          ASSERT_TRUE(by_owner.contains(req.owner_id))
              << "missing StateOwnerRange for owner " << req.owner_id;
          const StateOwnerRange& r = *by_owner.at(req.owner_id);
          EXPECT_EQ(r.alignment, req.alignment);
          if (!req.alias_of_state_id.has_value()) {
            expected_owners.insert(req.owner_id);
          }
        }
        EXPECT_EQ(by_owner.size(), expected_owners.size());
        for (std::size_t i = 0; i < ranges.size(); ++i) {
          for (std::size_t j = i + 1; j < ranges.size(); ++j) {
            if (ranges[i].buffer_index != ranges[j].buffer_index) {
              continue;
            }
            const bool disjoint =
                ranges[i].offset + ranges[i].total_bytes <= ranges[j].offset ||
                ranges[j].offset + ranges[j].total_bytes <= ranges[i].offset;
            EXPECT_TRUE(disjoint)
                << "overlapping state owners " << ranges[i].owner_id << " and "
                << ranges[j].owner_id;
          }
        }
      };

  for (const BoundaryCase& tc : stride_cases) {
    SCOPED_TRACE(tc.name);
    const WorkloadSettings ws = settings(tc.budget, 2, 64);
    const Assessment assessed = assess(*model_, device_, align_reg, ws, ledger);
    if (!tc.expect_eligible) {
      EXPECT_EQ(assessed.status, Assessment::Status::kIneligible);
      EXPECT_FALSE(assessed.plan.has_value());
      continue;
    }
    ASSERT_EQ(assessed.status, Assessment::Status::kEligible);
    if (!assessed.plan.has_value()) {
      GTEST_FAIL() << "missing eligible aligned plan";
    }
    const LoadPlan& lp = *assessed.plan;
    EXPECT_EQ(lp.max_sequences(), tc.expected_sequences);
    EXPECT_EQ(lp.estimate().state_bytes, tc.expected_state_bytes);
    assert_state_ranges_valid(
        lp.state_owner_ranges(), aligned_state,
        StateRangeCheck{.seqs = tc.expected_sequences,
                        .budget = tc.budget,
                        .charged_bytes = lp.estimate().state_bytes});
    for (const StateOwnerRange& r : lp.state_owner_ranges()) {
      EXPECT_GE(r.per_sequence_bytes, 1024U + 16U);
    }
  }

  // Verify persisted, reopened, and live-assessed ranges agree by owner_id.
  auto cfg = configure_model(store_, *model_, device_, align_reg,
                             settings(4160, 2, 64), std::stop_token{});
  ASSERT_TRUE(cfg) << cfg.error().detail;
  models::ModelStore reopened = testing::open_store(dir_.path());
  auto loaded =
      load_active_configuration(reopened, *model_, device_, align_reg);
  ASSERT_TRUE(loaded) << loaded.error().detail;
  const Assessment live = assess(*loaded, *model_, device_, align_reg, ledger);
  ASSERT_EQ(live.status, Assessment::Status::kEligible);
  if (!live.plan.has_value()) {
    GTEST_FAIL() << "missing live aligned plan";
  }
  EXPECT_EQ(loaded->effective_max_sequences(), 1U);
  EXPECT_EQ(live.plan->max_sequences(), 1U);
  EXPECT_EQ(loaded->estimate().state_bytes, 2560U);
  assert_state_ranges_valid(
      live.plan->state_owner_ranges(), aligned_state,
      StateRangeCheck{.seqs = 1U,
                      .budget = 4160U,
                      .charged_bytes = live.plan->estimate().state_bytes});
  std::map<std::uint32_t, StateOwnerRange> loaded_by_owner;
  for (const StateOwnerRange& r : loaded->state_owner_ranges()) {
    loaded_by_owner.emplace(r.owner_id, r);
  }
  ASSERT_EQ(loaded_by_owner.size(), live.plan->state_owner_ranges().size());
  for (const StateOwnerRange& r : live.plan->state_owner_ranges()) {
    ASSERT_TRUE(loaded_by_owner.contains(r.owner_id));
    EXPECT_EQ(loaded_by_owner.at(r.owner_id), r);
  }

  // 2. Mixed alignments (64 B aligned to 64 and 256 B aligned to 256) with
  // order-independent assertions: 319 B is below the 320 B minimum in any
  // packing order; 512 B fits at least 1 sequence and 768 B fits 2 sequences
  // regardless of owner placement order, with every owner matched by owner_id
  // and respecting alignment, disjointness, and budget.
  std::vector<StateRequirement> mixed_align = base_state->state;
  mixed_align[0].alignment = 64;
  mixed_align[0].fixed_metadata_bytes = 0;
  mixed_align[0].retention =
      FullHistoryStateAllocation{.bytes_per_block = 16, .block_tokens = 16};
  mixed_align[1].alignment = 256;
  mixed_align[1].fixed_metadata_bytes = 0;
  mixed_align[1].retention =
      FullHistoryStateAllocation{.bytes_per_block = 64, .block_tokens = 16};
  testing::TestOnlyExecution::Options pad_opts;
  pad_opts.state_builder = [mixed_align](const models::ResolvedModel&) {
    return mixed_align;
  };
  ExecutionRegistry pad_reg;
  pad_reg.add(std::make_shared<testing::TestOnlyExecution>(pad_opts));

  // Below the order-independent sum (64 + 256 = 320 B) cannot fit 1 sequence.
  const Assessment impossible =
      assess(*model_, device_, pad_reg, settings(319, 2, 64), ledger);
  EXPECT_EQ(impossible.status, Assessment::Status::kIneligible);
  EXPECT_FALSE(impossible.plan.has_value());

  for (const std::pair<std::uint64_t, std::uint32_t> bc :
       std::vector<std::pair<std::uint64_t, std::uint32_t>>{{512, 1},
                                                            {768, 2}}) {
    SCOPED_TRACE(bc.first);
    const Assessment assessed =
        assess(*model_, device_, pad_reg, settings(bc.first, 2, 64), ledger);
    ASSERT_EQ(assessed.status, Assessment::Status::kEligible);
    if (!assessed.plan.has_value()) {
      GTEST_FAIL() << "missing eligible mixed-alignment plan";
    }
    const LoadPlan& lp = *assessed.plan;
    EXPECT_GE(lp.max_sequences(), bc.second);
    EXPECT_LE(lp.max_sequences(), 2U);
    assert_state_ranges_valid(
        lp.state_owner_ranges(), mixed_align,
        StateRangeCheck{.seqs = lp.max_sequences(),
                        .budget = bc.first,
                        .charged_bytes = lp.estimate().state_bytes});
  }
}

// Contract: table-driven (fresh, resumed) Metal/ANE prefill placement persists
// separate compiled variants when fresh and resumed targets differ (and shares
// identical variants), attaches bindable program assets to each schedule,
// keeps output projection and decode on Metal, reconciles backed workspaces
// with charged bytes, reports signed steady and peak deltas against Metal-only
// baselines, and honors chunk/padding/position/overlap handoff contracts.
TEST_F(PlannerTest, AnePrefillPlacementMatrixReopenedSchedulesAndCosts) {
  constexpr std::uint64_t kMiB = 1ULL << 20U;
  constexpr std::uint64_t kKiB = 1ULL << 10U;
  const ReservationLedger ledger(16 * kGiB, 8 * kGiB);

  // 1. Ineligible ANE (missing final normalized row export) rejects Enabled.
  {
    testing::TestOnlyExecution::Options inelig_opts;
    AnePrefillCapability inelig_cap;
    inelig_cap.full_graph_coverage = true;
    inelig_cap.exports_all_state_to_metal = true;
    inelig_cap.exports_final_normalized_row = false;
    inelig_cap.masks_last_chunk_padding = true;
    inelig_cap.max_chunk_tokens = 256;
    inelig_opts.ane_capability = inelig_cap;
    ExecutionRegistry inelig_reg;
    inelig_reg.add(std::make_shared<testing::TestOnlyExecution>(inelig_opts));

    WorkloadSettings s_en = settings(kGiB, 2, 64);
    s_en.ane_prefill = AnePrefillPolicy::kEnabled;
    auto prev =
        preview_configuration(store_, *model_, device_, inelig_reg, s_en);
    ASSERT_TRUE(prev) << prev.error().detail;
    EXPECT_TRUE(prev->ane_available);
    EXPECT_FALSE(prev->ane_fresh_eligible);
    EXPECT_FALSE(prev->policy_accepted);
    const Assessment a = assess(*model_, device_, inelig_reg, s_en, ledger);
    EXPECT_EQ(a.status, Assessment::Status::kIneligible);
  }

  // 2. Table-driven 4-way (fresh, resumed) placement combinations, inspected
  // after store reopen and live assessment (no builder invocation counters).
  struct PlacementCase {
    const char* name;
    AnePrefillPolicy policy;
    bool imports_prefix;
    bool prefers_fresh;
    bool prefers_resumed;
    bool shares_weights;
    bool direct_shared;
    bool supports_overlap;
    std::uint64_t ane_ws_bytes;
    std::uint64_t metal_ws_bytes;
    std::uint64_t staging_bytes;
    std::uint64_t fallback_bytes;
    std::uint64_t ane_prep_peak;
    ExecutionTarget expected_fresh;
    ExecutionTarget expected_resumed;
    std::uint64_t expected_ane_scratch;
    std::uint64_t expected_ane_weight;
    int expected_steady_delta_sign;  // -1 negative, 0 zero, +1 positive
    int expected_peak_delta_sign;
  };
  const std::vector<PlacementCase> cases = {
      {.name = "Metal_Metal_Disabled",
       .policy = AnePrefillPolicy::kDisabled,
       .imports_prefix = true,
       .prefers_fresh = true,
       .prefers_resumed = true,
       .shares_weights = false,
       .direct_shared = false,
       .supports_overlap = true,
       .ane_ws_bytes = 8 * kKiB,
       .metal_ws_bytes = 4 * kKiB,
       .staging_bytes = 32 * kKiB,
       .fallback_bytes = 2 * kKiB,
       .ane_prep_peak = 8 * kMiB,
       .expected_fresh = ExecutionTarget::kMetal,
       .expected_resumed = ExecutionTarget::kMetal,
       .expected_ane_scratch = 0,
       .expected_ane_weight = 0,
       .expected_steady_delta_sign = 0,
       .expected_peak_delta_sign = 0},
      {.name = "ANE_Metal_FreshOnly",
       .policy = AnePrefillPolicy::kEnabled,
       .imports_prefix = false,
       .prefers_fresh = false,
       .prefers_resumed = false,
       .shares_weights = false,
       .direct_shared = false,
       .supports_overlap = false,
       .ane_ws_bytes = 8 * kKiB,
       .metal_ws_bytes = 4 * kKiB,
       .staging_bytes = 32 * kKiB,
       .fallback_bytes = 2 * kKiB,
       .ane_prep_peak = 8 * kMiB,
       .expected_fresh = ExecutionTarget::kAne,
       .expected_resumed = ExecutionTarget::kMetal,
       .expected_ane_scratch = 8 * kKiB,
       .expected_ane_weight = 64 * kMiB,
       .expected_steady_delta_sign = +1,
       .expected_peak_delta_sign = +1},
      {.name = "Auto_RetainsResumedOnMetal_EvenWhenPrefersResumed",
       .policy = AnePrefillPolicy::kAuto,
       .imports_prefix = true,
       .prefers_fresh = false,
       .prefers_resumed = true,
       .shares_weights = false,
       .direct_shared = false,
       .supports_overlap = false,
       .ane_ws_bytes = 8 * kKiB,
       .metal_ws_bytes = 4 * kKiB,
       .staging_bytes = 32 * kKiB,
       .fallback_bytes = 2 * kKiB,
       .ane_prep_peak = 8 * kMiB,
       .expected_fresh = ExecutionTarget::kMetal,
       .expected_resumed = ExecutionTarget::kMetal,
       .expected_ane_scratch = 0,
       .expected_ane_weight = 0,
       .expected_steady_delta_sign = 0,
       .expected_peak_delta_sign = 0},
      {.name = "Enabled_ANE_ANE_SharedWeights_NegativeSteadyDelta",
       .policy = AnePrefillPolicy::kEnabled,
       .imports_prefix = true,
       .prefers_fresh = true,
       .prefers_resumed = true,
       .shares_weights = true,
       .direct_shared = true,
       .supports_overlap = true,
       .ane_ws_bytes = 8 * kKiB,
       .metal_ws_bytes = 64 * kKiB,
       .staging_bytes = 0,
       .fallback_bytes = 2 * kKiB,
       .ane_prep_peak = 4 * kKiB,
       .expected_fresh = ExecutionTarget::kAne,
       .expected_resumed = ExecutionTarget::kAne,
       .expected_ane_scratch = 8 * kKiB,
       .expected_ane_weight = 0,
       .expected_steady_delta_sign = -1,
       .expected_peak_delta_sign = -1},
  };

  models::ResolvedModel long_ctx_model = *model_;
  long_ctx_model.max_context = 2048;
  auto base_graph = compile_logical_graph(long_ctx_model);
  ASSERT_TRUE(base_graph) << base_graph.error().detail;
  std::optional<std::int32_t> proj_step_opt;
  for (std::size_t i = 0; i < base_graph->ops.size(); ++i) {
    if (base_graph->ops[i].kind == GraphOpKind::kOutputProjection) {
      proj_step_opt = static_cast<std::int32_t>(i);
    }
  }
  if (!proj_step_opt.has_value()) {
    GTEST_FAIL() << "graph missing kOutputProjection op";
  }
  const std::int32_t proj_step = *proj_step_opt;
  ASSERT_GT(proj_step, 1);

  for (const PlacementCase& tc : cases) {
    SCOPED_TRACE(tc.name);
    testing::TestOnlyExecution::Options opts;
    AnePrefillCapability cap;
    cap.full_graph_coverage = true;
    cap.exports_all_state_to_metal = true;
    cap.exports_final_normalized_row = true;
    cap.masks_last_chunk_padding = true;
    cap.imports_prefix_from_metal = tc.imports_prefix;
    cap.direct_shared_backing = tc.direct_shared;
    cap.max_chunk_tokens = 256;
    cap.ane_weight_bytes = 64 * kMiB;
    cap.shares_resident_weights_with_metal = tc.shares_weights;
    cap.ane_scratch_bytes = tc.ane_ws_bytes;
    cap.handoff_staging_bytes = tc.staging_bytes;
    cap.retained_metal_fallback_bytes = tc.fallback_bytes;
    cap.ane_preparation_peak_bytes = tc.ane_prep_peak;
    cap.supports_overlap_with_decode = tc.supports_overlap;
    if (tc.prefers_fresh || tc.prefers_resumed) {
      MeasuredPlacementEvidence ev;
      ev.prefers_ane_fresh = tc.prefers_fresh;
      ev.prefers_ane_resumed = tc.prefers_resumed;
      ev.rationale = tc.name;
      cap.measured_evidence = std::move(ev);
    }
    opts.ane_capability = cap;
    opts.scratch_schedule_builder =
        [&](const models::ResolvedModel&, const ShapeEnvelope&,
            ExecutionTarget target) -> Result<ScratchScheduleSpec> {
      ScratchScheduleSpec s;
      if (target == ExecutionTarget::kMetal) {
        ScratchBufferSpec pre;
        pre.id = 1;
        pre.name = "metal_prefill_ws";
        pre.phase = ExecutionPhase::kPrefill;
        pre.target = ExecutionTarget::kMetal;
        pre.size_bytes = tc.metal_ws_bytes;
        pre.alignment = 256;
        pre.first_step = 0;
        pre.last_step = proj_step - 1;
        pre.metal_resident = true;
        s.buffers.push_back(std::move(pre));

        ScratchBufferSpec dec;
        dec.id = 2;
        dec.name = "metal_decode_ws";
        dec.phase = ExecutionPhase::kDecode;
        dec.target = ExecutionTarget::kMetal;
        dec.size_bytes = kKiB;
        dec.alignment = 256;
        dec.first_step = 0;
        dec.last_step = proj_step - 1;
        dec.metal_resident = true;
        s.buffers.push_back(std::move(dec));

        ScratchBufferSpec proj;
        proj.id = 3;
        proj.name = "metal_projection_ws";
        proj.phase = ExecutionPhase::kProjectAndSample;
        proj.target = ExecutionTarget::kMetal;
        proj.size_bytes = kKiB;
        proj.alignment = 256;
        proj.first_step = 0;
        proj.last_step = 0;
        proj.metal_resident = true;
        s.buffers.push_back(std::move(proj));
      } else {
        ScratchBufferSpec ane;
        ane.id = 4;
        ane.name = "ane_prefill_ws";
        ane.phase = ExecutionPhase::kPrefill;
        ane.target = ExecutionTarget::kAne;
        ane.size_bytes = tc.ane_ws_bytes;
        ane.alignment = 256;
        ane.first_step = 0;
        ane.last_step = proj_step - 1;
        ane.metal_resident = false;
        ane.role = ScratchBufferRole::kPrediction;
        ane.slot_index = 0;
        s.buffers.push_back(std::move(ane));
      }
      return s;
    };
    opts.program_asset_builder =
        [&](const models::ResolvedModel&, const DeviceCapabilities&,
            const ShapeEnvelope&, ExecutionTarget target,
            const std::filesystem::path& derived_root,
            const std::stop_token&) -> Result<std::vector<std::string>> {
      const std::string key = std::string("programs/") + tc.name + "_" +
                              std::string(execution_target_name(target)) +
                              ".bin";
      const std::filesystem::path out = derived_root / key;
      std::error_code ec;
      std::filesystem::create_directories(out.parent_path(), ec);
      std::ofstream f(out, std::ios::binary | std::ios::trunc);
      f << "prog-" << execution_target_name(target);
      return std::vector<std::string>{key};
    };

    auto impl = std::make_shared<testing::TestOnlyExecution>(opts);
    ExecutionRegistry reg;
    reg.add(impl);
    WorkloadSettings ws = settings(kGiB, 2, 2048);
    ws.ane_prefill = tc.policy;

    const testing::TempDir case_dir;
    models::ModelStore case_store = testing::open_store(case_dir.path());
    auto cfg = configure_model(case_store, long_ctx_model, device_, reg, ws,
                               std::stop_token{});
    ASSERT_TRUE(cfg) << cfg.error().detail;

    // Reopen fresh store and assess into live LoadPlan.
    models::ModelStore reopened = testing::open_store(case_dir.path());
    auto loaded =
        load_active_configuration(reopened, long_ctx_model, device_, reg);
    ASSERT_TRUE(loaded) << loaded.error().detail;
    const Assessment live =
        assess(*loaded, long_ctx_model, device_, reg, ledger);
    ASSERT_EQ(live.status, Assessment::Status::kEligible);
    if (!live.plan.has_value()) {
      GTEST_FAIL() << "missing live LoadPlan";
    }
    const LoadPlan& live_plan = *live.plan;

    // Inspect reopened fresh, resumed, fallback, and decode schedules by
    // behavior, operations, required workspaces, and fixture program keys (no
    // pointer identity assumptions).
    const PhaseSchedule& fresh_sched = live_plan.select_prefill_schedule(0);
    const PhaseSchedule& resumed_sched = live_plan.select_prefill_schedule(128);
    const PhaseSchedule* fallback_sched = live_plan.fallback_prefill_schedule();
    const PhaseSchedule& decode_sched = live_plan.decode_schedule();
    EXPECT_EQ(fresh_sched.default_target, tc.expected_fresh);
    EXPECT_EQ(resumed_sched.default_target, tc.expected_resumed);
    ASSERT_NE(fallback_sched, nullptr);
    EXPECT_EQ(fallback_sched->default_target, ExecutionTarget::kMetal);
    EXPECT_EQ(decode_sched.default_target, ExecutionTarget::kMetal);

    const std::string metal_prog_key =
        std::string("programs/") + tc.name + "_metal.bin";
    const std::string ane_prog_key =
        std::string("programs/") + tc.name + "_ane.bin";

    const auto verify_schedule_bindings = [&](const PhaseSchedule& sched,
                                              ExecutionTarget expected_body,
                                              bool expect_handoff_staging) {
      ASSERT_FALSE(sched.steps.empty());
      bool saw_embed = false;
      bool saw_attn = false;
      bool saw_ffn = false;
      bool saw_metal_projection = false;
      int body_with_scratch = 0;
      int proj_with_metal_scratch = 0;
      int proj_with_handoff_scratch = 0;

      for (const ScheduledStep& step : sched.steps) {
        if (step.op_kind == GraphOpKind::kTokenEmbedding) saw_embed = true;
        if (step.op_kind == GraphOpKind::kAttention) saw_attn = true;
        if (step.op_kind == GraphOpKind::kFeedForward) saw_ffn = true;
        if (step.op_kind == GraphOpKind::kOutputProjection) {
          EXPECT_EQ(step.target, ExecutionTarget::kMetal);
          saw_metal_projection = true;
        } else {
          EXPECT_EQ(step.target, expected_body);
        }
        // Required scratch bindings must be non-empty on every step and
        // must obey target and declared [first_step, last_step] lifetimes.
        ASSERT_FALSE(step.scratch_buffer_ids.empty())
            << "missing scratch binding at step " << step.step_index << " ("
            << step.name << ")";
        for (const std::uint32_t bid : step.scratch_buffer_ids) {
          const auto it = std::find_if(
              live_plan.scratch_layout().placements.begin(),
              live_plan.scratch_layout().placements.end(),
              [bid](const ScratchPlacement& p) { return p.buffer_id == bid; });
          ASSERT_NE(it, live_plan.scratch_layout().placements.end());
          EXPECT_EQ(it->target, step.target);
          EXPECT_GE(static_cast<std::int32_t>(step.step_index), it->first_step);
          EXPECT_LE(static_cast<std::int32_t>(step.step_index), it->last_step);
          if (step.op_kind == GraphOpKind::kOutputProjection) {
            if (it->target == ExecutionTarget::kMetal) {
              ++proj_with_metal_scratch;
            }
            if (it->phase == ExecutionPhase::kHandoff) {
              ++proj_with_handoff_scratch;
            }
          } else if (it->target == expected_body) {
            ++body_with_scratch;
          }
        }
      }
      EXPECT_TRUE(saw_embed);
      EXPECT_TRUE(saw_attn);
      EXPECT_TRUE(saw_ffn);
      EXPECT_TRUE(saw_metal_projection);
      EXPECT_GT(body_with_scratch, 0);
      EXPECT_GT(proj_with_metal_scratch, 0);
      if (expect_handoff_staging) {
        EXPECT_GT(proj_with_handoff_scratch, 0);
      }

      // Required fixture program keys for the selected path must be present
      // and bindable (never trivially passing on an empty list).
      ASSERT_FALSE(sched.program_assets.empty());
      EXPECT_NE(std::find(sched.program_assets.begin(),
                          sched.program_assets.end(), metal_prog_key),
                sched.program_assets.end());
      if (expected_body == ExecutionTarget::kAne) {
        EXPECT_NE(std::find(sched.program_assets.begin(),
                            sched.program_assets.end(), ane_prog_key),
                  sched.program_assets.end());
      } else {
        EXPECT_EQ(std::find(sched.program_assets.begin(),
                            sched.program_assets.end(), ane_prog_key),
                  sched.program_assets.end());
      }
      for (const std::string& key : sched.program_assets) {
        auto bound = impl->bind_program_asset(long_ctx_model,
                                              case_dir.path() / "derived", key,
                                              std::stop_token{});
        ASSERT_TRUE(bound) << bound.error().detail;
        EXPECT_EQ((*bound)->asset_key(), key);
      }
    };
    verify_schedule_bindings(
        fresh_sched, tc.expected_fresh,
        tc.expected_fresh == ExecutionTarget::kAne && tc.staging_bytes > 0);
    verify_schedule_bindings(
        resumed_sched, tc.expected_resumed,
        tc.expected_resumed == ExecutionTarget::kAne && tc.staging_bytes > 0);
    verify_schedule_bindings(*fallback_sched, ExecutionTarget::kMetal, false);
    verify_schedule_bindings(decode_sched, ExecutionTarget::kMetal, false);

    // Verify independent cost reconciliation against actual distinct planned
    // arenas and signed Metal-relative deltas without hardcoding internal
    // packing granularity.
    std::uint64_t planned_metal_arenas = 0;
    std::uint64_t planned_ane_arenas = 0;
    for (const ScratchArenaSpec& arena : live_plan.scratch_layout().arenas) {
      if (arena.metal_resident) {
        planned_metal_arenas += arena.size_bytes;
      } else {
        planned_ane_arenas += arena.size_bytes;
      }
    }
    std::uint64_t metal_placements_sum = 0;
    for (const ScratchPlacement& pl : live_plan.scratch_layout().placements) {
      if (pl.target == ExecutionTarget::kMetal) {
        metal_placements_sum += pl.size_bytes;
      }
    }
    EXPECT_EQ(live_plan.estimate().scratch_bytes, planned_metal_arenas);
    EXPECT_EQ(live_plan.estimate().scratch_bytes,
              live_plan.scratch_layout().total_metal_bytes);
    EXPECT_EQ(live_plan.estimate().ane_scratch_bytes, planned_ane_arenas);
    EXPECT_EQ(live_plan.estimate().ane_scratch_bytes,
              live_plan.scratch_layout().total_ane_bytes);
    EXPECT_EQ(live_plan.estimate().ane_scratch_bytes, tc.expected_ane_scratch);
    EXPECT_EQ(live_plan.estimate().ane_weight_bytes, tc.expected_ane_weight);
    // Non-overlap Metal schedules legally reuse projection scratch over prefill
    // scratch so total Metal arena bytes stay strictly below placement sum.
    if (!tc.supports_overlap || tc.policy == AnePrefillPolicy::kDisabled) {
      EXPECT_LT(live_plan.scratch_layout().total_metal_bytes,
                metal_placements_sum);
    }
    EXPECT_EQ(live_plan.prefill_preview().selected_steady_bytes,
              live_plan.estimate().steady_bytes());
    EXPECT_EQ(live_plan.prefill_preview().selected_peak_bytes,
              live_plan.estimate().peak_bytes());
    const std::int64_t computed_steady_delta =
        static_cast<std::int64_t>(
            live_plan.prefill_preview().selected_steady_bytes) -
        static_cast<std::int64_t>(
            live_plan.prefill_preview().metal_only_steady_bytes);
    const std::int64_t computed_peak_delta =
        static_cast<std::int64_t>(
            live_plan.prefill_preview().selected_peak_bytes) -
        static_cast<std::int64_t>(
            live_plan.prefill_preview().metal_only_peak_bytes);
    EXPECT_EQ(live_plan.prefill_preview().steady_delta_bytes,
              computed_steady_delta);
    EXPECT_EQ(live_plan.prefill_preview().peak_delta_bytes,
              computed_peak_delta);
    if (tc.expected_steady_delta_sign == 0) {
      EXPECT_EQ(live_plan.prefill_preview().steady_delta_bytes, 0);
    } else if (tc.expected_steady_delta_sign > 0) {
      EXPECT_GT(live_plan.prefill_preview().steady_delta_bytes, 0);
    } else {
      EXPECT_LT(live_plan.prefill_preview().steady_delta_bytes, 0);
    }
    if (tc.expected_peak_delta_sign == 0) {
      EXPECT_EQ(live_plan.prefill_preview().peak_delta_bytes, 0);
    } else if (tc.expected_peak_delta_sign > 0) {
      EXPECT_GT(live_plan.prefill_preview().peak_delta_bytes, 0);
    } else {
      EXPECT_LT(live_plan.prefill_preview().peak_delta_bytes, 0);
    }

    // Check fresh and resumed handoff contracts, including chunk/padding math
    // and honest overlap declaration.
    auto h_fresh = plan_prefill_handoff(*loaded, 0, 600);
    ASSERT_TRUE(h_fresh) << h_fresh.error().detail;
    EXPECT_EQ(h_fresh->prefill_target, tc.expected_fresh);
    EXPECT_EQ(h_fresh->projection_and_decode_target, ExecutionTarget::kMetal);
    EXPECT_FALSE(h_fresh->imports_retained_prefix);
    EXPECT_EQ(h_fresh->state_position_after, 600U);
    EXPECT_EQ(h_fresh->final_normalized_row_position, 599U);

    auto h_resumed = plan_prefill_handoff(*loaded, 128, 600);
    ASSERT_TRUE(h_resumed) << h_resumed.error().detail;
    EXPECT_EQ(h_resumed->prefill_target, tc.expected_resumed);
    EXPECT_EQ(h_resumed->imports_retained_prefix,
              tc.expected_resumed == ExecutionTarget::kAne);
    EXPECT_EQ(h_resumed->state_position_after, 728U);
    EXPECT_EQ(h_resumed->final_normalized_row_position, 727U);
    if (tc.expected_resumed == ExecutionTarget::kAne) {
      EXPECT_EQ(h_resumed->chunk_tokens, 256U);
      EXPECT_EQ(h_resumed->chunk_count, 3U);
      EXPECT_EQ(h_resumed->last_chunk_valid_tokens, 88U);
      EXPECT_EQ(h_resumed->last_chunk_padding_tokens, 168U);
      EXPECT_EQ(h_resumed->independent_decode_runnable_during_handoff,
                tc.supports_overlap);
    }
  }
}

// Contract: a configured overlap-capable ANE-prefill / Metal-decode plan
// assigns disjoint backed scratch ranges (with accurate declared lifetimes) to
// both explicit handoff and automatic staging alongside equal-storage Metal
// decode at different local step indices; mapping public placements into shared
// fixture arena storage lets a held handoff row survive concurrent decode
// writes and deterministic cancellation without device inference claims.
TEST_F(PlannerTest,
       ConfiguredOverlapPathAllowsConcurrentDecodeDuringHeldHandoff) {
  constexpr std::uint64_t kKiB = 1ULL << 10U;
  testing::Qwen3Shape st_shape = shape_;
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

  auto graph = compile_logical_graph(*resolved);
  ASSERT_TRUE(graph) << graph.error().detail;
  std::optional<std::int32_t> proj_step_opt;
  for (std::size_t i = 0; i < graph->ops.size(); ++i) {
    if (graph->ops[i].kind == GraphOpKind::kOutputProjection) {
      proj_step_opt = static_cast<std::int32_t>(i);
    }
  }
  if (!proj_step_opt.has_value()) {
    GTEST_FAIL() << "graph missing kOutputProjection op";
  }
  const std::int32_t proj_step = *proj_step_opt;
  ASSERT_GT(proj_step, 1);

  // Fixture-only TurnExecutor that maps every public ScratchPlacement into
  // shared per-arena host byte buffers to verify concurrent handoff-vs-decode
  // non-aliasing without claiming device execution.
  class SharedArenaOverlapExecutor final : public inference::TurnExecutor {
   public:
    struct Config {
      ScratchPlacement handoff;
      ScratchPlacement decode;
      std::size_t hold_prompt_min_tokens = 0;
    };
    SharedArenaOverlapExecutor(const ExecutionPlan& plan, Config cfg)
        : plan_(plan),
          handoff_(std::move(cfg.handoff)),
          decode_(std::move(cfg.decode)),
          hold_prompt_min_tokens_(cfg.hold_prompt_min_tokens) {
      for (const ScratchArenaSpec& arena : plan.scratch_layout().arenas) {
        arenas_.emplace(arena.arena_id,
                        std::vector<std::byte>(arena.size_bytes, std::byte{0}));
      }
    }

    Result<void> run_turn(
        const inference::TurnExecutionInput& input,
        inference::TurnExecutionSink& sink,
        const inference::TurnCancellation& cancel) const override {
      auto handoff =
          plan_prefill_handoff(plan_, input.resume_plan.resume_position,
                               input.resume_plan.replay_tokens);
      if (!handoff) {
        return std::unexpected(handoff.error());
      }
      if (handoff->prefill_target == ExecutionTarget::kAne &&
          handoff->independent_decode_runnable_during_handoff &&
          input.prompt_tokens.size() >= hold_prompt_min_tokens_) {
        std::span<std::byte> row_slice = slice_for(handoff_);
        std::fill(row_slice.begin(), row_slice.end(), std::byte{0xA5});
        bool released = false;
        {
          std::unique_lock lock(mu);
          handoff_entered = true;
          cv.notify_all();
          released = cancel.wait(cv, lock, [&] { return release_handoff; });
        }
        const bool intact =
            std::all_of(row_slice.begin(), row_slice.end(),
                        [](std::byte b) { return b == std::byte{0xA5}; });
        {
          const std::scoped_lock lock(mu);
          handoff_row_intact = intact;
          handoff_checked = true;
        }
        cv.notify_all();
        if (!intact) {
          return std::unexpected(
              Error{.stage = Stage::kInference,
                    .code = ErrorCode::kIntegrity,
                    .retryability = Retryability::kPermanent,
                    .artifact = {},
                    .file = {},
                    .detail = "held handoff row was clobbered by decode"});
        }
        if (!released || cancel.stop_requested()) {
          return std::unexpected(Error{.stage = Stage::kInference,
                                       .code = ErrorCode::kCancelled,
                                       .retryability = Retryability::kTransient,
                                       .artifact = {},
                                       .file = {},
                                       .detail = "handoff cancelled"});
        }
        sink.on_prefill_complete(input.prompt_tokens.size());
        (void)sink.on_token('o', false);
        (void)sink.on_token('k', false);
        (void)sink.on_token(258, false);
        return {};
      }

      // Independent decode writes a distinct pattern across its assigned decode
      // placement inside the shared fixture arena storage while handoff holds
      // its row.
      std::span<std::byte> dec_slice = slice_for(decode_);
      std::fill(dec_slice.begin(), dec_slice.end(), std::byte{0x5A});
      sink.on_prefill_complete(input.prompt_tokens.size());
      (void)sink.on_token('o', false);
      (void)sink.on_token('k', false);
      (void)sink.on_token(258, false);
      return {};
    }

    ExecutionPlan plan_;
    ScratchPlacement handoff_;
    ScratchPlacement decode_;
    std::size_t hold_prompt_min_tokens_ = 0;
    mutable std::map<std::uint32_t, std::vector<std::byte>> arenas_;
    mutable std::mutex mu;
    mutable std::condition_variable cv;
    mutable bool handoff_entered = false;
    mutable bool handoff_checked = false;
    mutable bool handoff_row_intact = false;
    bool release_handoff = false;

   private:
    std::span<std::byte> slice_for(const ScratchPlacement& p) const {
      auto& buf = arenas_.at(p.arena_id);
      return std::span<std::byte>(buf.data() + p.offset, p.size_bytes);
    }
  };

  for (const bool explicit_staging : {true, false}) {
    SCOPED_TRACE(explicit_staging ? "explicit_handoff" : "automatic_staging");
    const testing::TempDir case_dir;
    models::ModelStore case_store = testing::open_store(case_dir.path());
    const models::ArtifactId case_id =
        testing::publish_files(case_store, files).manifest().id;
    auto case_idx =
        models::describe(case_store, case_id, models::ParseLimits{});
    ASSERT_TRUE(case_idx && case_idx->inspection);
    auto case_res = models::AdapterRegistry::default_adapters().resolve(
        *case_idx->inspection);
    ASSERT_TRUE(case_res) << case_res.error().detail;
    case_res->tokenizer.eos_tokens = {256, 258};

    // Equal CPU-visible Metal storage (8 KiB each) at different local step
    // intervals ([proj_step-1, proj_step] vs [0, 0]) so aliasing or truncated
    // staging lifetimes fail immediately.
    testing::TestOnlyExecution::Options opts;
    AnePrefillCapability cap;
    cap.full_graph_coverage = true;
    cap.exports_all_state_to_metal = true;
    cap.exports_final_normalized_row = true;
    cap.masks_last_chunk_padding = true;
    cap.imports_prefix_from_metal = false;
    cap.direct_shared_backing = false;
    cap.max_chunk_tokens = 32;
    cap.ane_weight_bytes = 64 * kKiB;
    cap.ane_scratch_bytes = 8 * kKiB;
    cap.handoff_staging_bytes = explicit_staging ? 0 : (8 * kKiB);
    cap.supports_overlap_with_decode = true;
    MeasuredPlacementEvidence ev;
    ev.prefers_ane_fresh = true;
    ev.prefers_ane_resumed = false;
    ev.rationale = "overlap-test";
    cap.measured_evidence = std::move(ev);
    opts.ane_capability = cap;
    opts.scratch_schedule_builder =
        [&](const models::ResolvedModel&, const ShapeEnvelope&,
            ExecutionTarget target) -> Result<ScratchScheduleSpec> {
      ScratchScheduleSpec s;
      s.allow_prefill_decode_overlap = true;
      if (target == ExecutionTarget::kMetal) {
        ScratchBufferSpec dec;
        dec.id = 1;
        dec.name = "metal_decode_ws";
        dec.phase = ExecutionPhase::kDecode;
        dec.target = ExecutionTarget::kMetal;
        dec.size_bytes = 8 * kKiB;
        dec.alignment = 256;
        dec.first_step = 0;
        dec.last_step = 0;
        dec.cpu_visible = true;
        dec.metal_resident = true;
        s.buffers.push_back(std::move(dec));
      } else {
        ScratchBufferSpec ane;
        ane.id = 2;
        ane.name = "ane_prefill_ws";
        ane.phase = ExecutionPhase::kPrefill;
        ane.target = ExecutionTarget::kAne;
        ane.size_bytes = 8 * kKiB;
        ane.alignment = 256;
        ane.first_step = 0;
        ane.last_step = proj_step - 1;
        ane.metal_resident = false;
        ane.role = ScratchBufferRole::kPrediction;
        ane.slot_index = 0;
        s.buffers.push_back(std::move(ane));
        if (explicit_staging) {
          ScratchBufferSpec handoff;
          handoff.id = 3;
          handoff.name = "ane_handoff_row";
          handoff.phase = ExecutionPhase::kHandoff;
          handoff.target = ExecutionTarget::kMetal;
          handoff.size_bytes = 8 * kKiB;
          handoff.alignment = 256;
          handoff.first_step = proj_step - 1;
          handoff.last_step = proj_step;
          handoff.cpu_visible = true;
          handoff.metal_resident = true;
          handoff.role = ScratchBufferRole::kOutputHandoff;
          handoff.slot_index = 0;
          s.buffers.push_back(std::move(handoff));
        }
      }
      return s;
    };

    ExecutionRegistry reg;
    reg.add(std::make_shared<testing::TestOnlyExecution>(opts));
    WorkloadSettings ws = settings(kGiB, 2, 64);
    ws.ane_prefill = AnePrefillPolicy::kAuto;
    auto cfg = configure_model(case_store, *case_res, device_, reg, ws,
                               std::stop_token{}, (*prepared_tok)->resources());
    ASSERT_TRUE(cfg) << cfg.error().detail;

    models::ModelStore reopened = testing::open_store(case_dir.path());
    auto saved = load_active_configuration(reopened, *case_res, device_, reg);
    ASSERT_TRUE(saved) << saved.error().detail;
    const Assessment live =
        assess(*saved, *case_res, device_, reg, ReservationLedger(8 * kGiB));
    ASSERT_EQ(live.status, Assessment::Status::kEligible);
    if (!live.plan.has_value()) {
      GTEST_FAIL() << "missing live overlap LoadPlan";
    }
    const LoadPlan& live_plan = *live.plan;
    ASSERT_TRUE(live_plan.scratch_layout().prefill_decode_overlap);

    // Locate handoff and decode placements semantically by operation, phase,
    // target, and role (never by vector front/back assumptions).
    const PhaseSchedule& prefill_sched = live_plan.select_prefill_schedule(0);
    const PhaseSchedule& decode_sched = live_plan.decode_schedule();
    ASSERT_EQ(prefill_sched.default_target, ExecutionTarget::kAne);
    ASSERT_EQ(decode_sched.default_target, ExecutionTarget::kMetal);

    const auto locate_by_phase =
        [&](const PhaseSchedule& sched, ExecutionPhase phase,
            std::optional<GraphOpKind> op_filter,
            ScratchBufferRole expected_role) -> const ScratchPlacement* {
      for (const ScheduledStep& step : sched.steps) {
        if (op_filter.has_value() && step.op_kind != *op_filter) {
          continue;
        }
        for (const std::uint32_t bid : step.scratch_buffer_ids) {
          for (const ScratchPlacement& p :
               live_plan.scratch_layout().placements) {
            if (p.buffer_id == bid && p.phase == phase &&
                p.target == ExecutionTarget::kMetal &&
                p.role == expected_role) {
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

    const ScratchPlacement* handoff_place = locate_by_phase(
        prefill_sched, ExecutionPhase::kHandoff, GraphOpKind::kOutputProjection,
        explicit_staging ? ScratchBufferRole::kOutputHandoff
                         : ScratchBufferRole::kStaging);
    const ScratchPlacement* decode_place =
        locate_by_phase(decode_sched, ExecutionPhase::kDecode, std::nullopt,
                        ScratchBufferRole::kGeneral);
    ASSERT_NE(handoff_place, nullptr);
    ASSERT_NE(decode_place, nullptr);
    EXPECT_TRUE(handoff_place->cpu_visible);
    EXPECT_TRUE(decode_place->cpu_visible);
    EXPECT_EQ(handoff_place->size_bytes, 8 * kKiB);
    EXPECT_EQ(decode_place->size_bytes, 8 * kKiB);
    EXPECT_TRUE(handoff_place->arena_id != decode_place->arena_id ||
                handoff_place->offset + handoff_place->size_bytes <=
                    decode_place->offset ||
                decode_place->offset + decode_place->size_bytes <=
                    handoff_place->offset);
    EXPECT_EQ(live_plan.estimate().scratch_bytes,
              live_plan.scratch_layout().total_metal_bytes);
    EXPECT_GE(live_plan.estimate().scratch_bytes,
              handoff_place->size_bytes + decode_place->size_bytes);

    tokenizer::PromptMessage long_msg;
    long_msg.role = tokenizer::MessageRole::kUser;
    long_msg.content = "handoff-prompt-1234";
    tokenizer::PromptMessage short_msg;
    short_msg.role = tokenizer::MessageRole::kUser;
    short_msg.content = "hi";
    const std::array<tokenizer::PromptMessage, 1> long_prompt{long_msg};
    const std::array<tokenizer::PromptMessage, 1> short_prompt{short_msg};

    auto overlap_exec = std::make_shared<SharedArenaOverlapExecutor>(
        *saved,
        SharedArenaOverlapExecutor::Config{.handoff = *handoff_place,
                                           .decode = *decode_place,
                                           .hold_prompt_min_tokens = 25});
    inference::EngineConfig eng_cfg;
    eng_cfg.model = *case_res;
    eng_cfg.tokenizer = *prepared_tok;
    eng_cfg.worker_limit = live_plan.max_sequences();
    eng_cfg.max_context_tokens = live_plan.max_context_tokens();
    eng_cfg.max_output_tokens = live_plan.host_storage_spec().max_output_tokens;
    eng_cfg.executor = overlap_exec;
    auto engine = inference::InferenceEngine::create(std::move(eng_cfg));
    ASSERT_TRUE(engine) << engine.error().detail;

    inference::GenerationOptions gen_opts;
    gen_opts.max_output_tokens = 16;
    auto held_req = (*engine)->generate(long_prompt, {}, gen_opts);
    ASSERT_TRUE(held_req) << held_req.error().detail;

    // Declare every object touched by waiter threads or cleanup BEFORE `guard`
    // so `~ThreadAndGateGuard()` always cancels, wakes, and joins threads while
    // all referenced state and requests are still alive.
    std::optional<inference::GenerationRequest> decode_req_holder;
    std::mutex done_mu;
    std::condition_variable done_cv;
    bool decode_done = false;
    inference::FinishReason decode_reason = inference::FinishReason::kError;
    std::string decode_text;
    bool held_done = false;
    inference::FinishReason held_reason = inference::FinishReason::kError;

    struct ThreadAndGateGuard {
      std::shared_ptr<SharedArenaOverlapExecutor> exec;
      inference::GenerationRequest* held = nullptr;
      std::optional<inference::GenerationRequest>* dec = nullptr;
      std::thread decode_waiter;
      std::thread held_waiter;
      ~ThreadAndGateGuard() {
        if (exec) {
          {
            const std::scoped_lock lock(exec->mu);
            exec->release_handoff = true;
          }
          exec->cv.notify_all();
        }
        if (held != nullptr && *held) {
          held->cancel();
        }
        if (dec != nullptr && dec->has_value() && **dec) {
          (*dec)->cancel();
        }
        if (decode_waiter.joinable()) {
          decode_waiter.join();
        }
        if (held_waiter.joinable()) {
          held_waiter.join();
        }
      }
    } guard{overlap_exec, &*held_req, &decode_req_holder, {}, {}};

    {
      std::unique_lock lock(overlap_exec->mu);
      ASSERT_TRUE(overlap_exec->cv.wait_for(lock, std::chrono::seconds(5), [&] {
        return overlap_exec->handoff_entered;
      }));
    }

    auto decode_req = (*engine)->generate(short_prompt, {}, gen_opts);
    ASSERT_TRUE(decode_req) << decode_req.error().detail;
    decode_req_holder.emplace(std::move(*decode_req));

    guard.decode_waiter = std::thread([&] {
      const inference::GenerationResult& r = decode_req_holder->wait();
      decode_reason = r.finish_reason;
      decode_text = std::string(r.assistant_text);
      {
        const std::scoped_lock lock(done_mu);
        decode_done = true;
      }
      done_cv.notify_all();
    });
    {
      std::unique_lock lock(done_mu);
      ASSERT_TRUE(done_cv.wait_for(lock, std::chrono::seconds(5),
                                   [&] { return decode_done; }));
    }
    guard.decode_waiter.join();
    EXPECT_EQ(decode_reason, inference::FinishReason::kEosToken);
    EXPECT_EQ(decode_text, "ok");

    // Exercise clean handoff completion on the explicit case and cancellation
    // on the automatic-staging case; in both, the retained handoff row must
    // survive concurrent decode writes intact.
    if (explicit_staging) {
      {
        const std::scoped_lock lock(overlap_exec->mu);
        overlap_exec->release_handoff = true;
      }
      overlap_exec->cv.notify_all();
    } else {
      held_req->cancel();
    }
    guard.held_waiter = std::thread([&] {
      const inference::GenerationResult& r = held_req->wait();
      held_reason = r.finish_reason;
      {
        const std::scoped_lock lock(done_mu);
        held_done = true;
      }
      done_cv.notify_all();
    });
    {
      std::unique_lock lock(done_mu);
      ASSERT_TRUE(done_cv.wait_for(lock, std::chrono::seconds(5),
                                   [&] { return held_done; }));
    }
    guard.held_waiter.join();
    EXPECT_EQ(held_reason, explicit_staging
                               ? inference::FinishReason::kEosToken
                               : inference::FinishReason::kCancelled);
    {
      const std::scoped_lock lock(overlap_exec->mu);
      EXPECT_TRUE(overlap_exec->handoff_checked);
      EXPECT_TRUE(overlap_exec->handoff_row_intact);
    }
  }
}

// Contract: scratch packing preserves alignment, arena bounds, dedicated
// whole-buffer slots, and backed concurrent slot ranges (rejecting unbacked
// slot counts); independently identified simultaneous consumers (including
// concurrent prefill activations vs decode projection and held handoff vs
// decode) survive writes through shared per-arena fixture storage while ordered
// exclusive work legally reuses space; per-operation schedule binding attaches
// each declared workspace only to its active steps and binds projection scratch
// to output projection in both prefill and decode.
TEST_F(PlannerTest, ScratchLayoutPackingBackedSlotsAndPerOperationBindings) {
  constexpr std::uint64_t kMiB = 1ULL << 20U;
  constexpr std::uint64_t kKiB = 1ULL << 10U;

  // Structural bounds/alignment/whole-buffer checks only — never duplicate
  // production conflict rules in tests.
  const auto assert_bounds_and_alignment = [](const ScratchLayoutPlan& layout) {
    std::map<std::uint32_t, const ScratchArenaSpec*> arenas_by_id;
    std::map<std::uint32_t, int> arena_occupancy;
    for (const auto& a : layout.arenas) {
      ASSERT_TRUE(arenas_by_id.emplace(a.arena_id, &a).second);
    }
    for (const auto& p : layout.placements) {
      ASSERT_TRUE(arenas_by_id.contains(p.arena_id));
      const ScratchArenaSpec& arena = *arenas_by_id.at(p.arena_id);
      EXPECT_EQ(p.offset % p.alignment, 0U);
      EXPECT_LE(p.offset + p.size_bytes, arena.size_bytes);
      ++arena_occupancy[p.arena_id];
      if (p.whole_buffer) {
        EXPECT_TRUE(arena.whole_buffer);
        EXPECT_EQ(p.offset, 0U);
      }
    }
    for (const auto& p : layout.placements) {
      if (p.whole_buffer) {
        EXPECT_EQ(arena_occupancy[p.arena_id], 1);
      }
    }
    EXPECT_GE(layout.total_metal_bytes, layout.peak_live_metal_bytes);
    EXPECT_GE(layout.total_ane_bytes, layout.peak_live_ane_bytes);
  };

  // Maps every arena in `layout` to host fixture bytes, writes distinct
  // patterns through two independently identified simultaneous consumers, and
  // proves the first consumer's retained bytes survive the second write intact.
  struct SimultaneousPair {
    std::uint32_t first_buffer_id = 0;
    std::uint32_t second_buffer_id = 0;
  };
  const auto assert_simultaneous_pair_survives =
      [](const ScratchLayoutPlan& layout, SimultaneousPair pair) {
        const ScratchPlacement* first = nullptr;
        const ScratchPlacement* second = nullptr;
        for (const auto& p : layout.placements) {
          if (p.buffer_id == pair.first_buffer_id) first = &p;
          if (p.buffer_id == pair.second_buffer_id) second = &p;
        }
        ASSERT_NE(first, nullptr);
        ASSERT_NE(second, nullptr);
        std::map<std::uint32_t, std::vector<std::byte>> arenas;
        for (const auto& a : layout.arenas) {
          arenas.emplace(a.arena_id,
                         std::vector<std::byte>(a.size_bytes, std::byte{0}));
        }
        auto slice = [&](const ScratchPlacement& p) {
          auto& buf = arenas.at(p.arena_id);
          return std::span<std::byte>(buf.data() + p.offset, p.size_bytes);
        };
        const auto s1 = slice(*first);
        const auto s2 = slice(*second);
        std::fill(s1.begin(), s1.end(), std::byte{0xA5});
        std::fill(s2.begin(), s2.end(), std::byte{0x5A});
        const bool intact = std::all_of(s1.begin(), s1.end(), [](std::byte b) {
          return b == std::byte{0xA5};
        });
        EXPECT_TRUE(intact) << "simultaneous consumers aliased: " << first->name
                            << " vs " << second->name;
      };

  struct ScratchBufArgs {
    std::uint32_t id = 0;
    std::string name;
    ExecutionPhase phase = ExecutionPhase::kPrefill;
    std::uint64_t size_bytes = 0;
    std::uint64_t alignment = 256;
    std::int32_t first_step = 0;
    std::int32_t last_step = 0;
    bool whole = false;
    bool cpu_visible = false;
    ScratchBufferRole role = ScratchBufferRole::kGeneral;
    std::uint32_t slot_index = 0;
  };
  const auto make_buf = [](ScratchBufArgs args) {
    ScratchBufferSpec b;
    b.id = args.id;
    b.name = std::move(args.name);
    b.phase = args.phase;
    b.target = ExecutionTarget::kMetal;
    b.size_bytes = args.size_bytes;
    b.alignment = args.alignment;
    b.first_step = args.first_step;
    b.last_step = args.last_step;
    b.whole_buffer_required = args.whole;
    b.cpu_visible = args.cpu_visible;
    b.metal_resident = true;
    b.role = args.role;
    b.slot_index = args.slot_index;
    return b;
  };

  // 1. Declaring concurrent slot counts without backing buffers is rejected.
  ScratchScheduleSpec unbacked;
  unbacked.prediction_slots = 2;
  unbacked.buffers = {
      make_buf(
          {1, "general_ws", ExecutionPhase::kPrefill, 64 * kMiB, 256, 0, 0}),
  };
  auto bad_slots = plan_scratch_layout(unbacked, kGiB);
  ASSERT_FALSE(bad_slots);
  EXPECT_EQ(bad_slots.error().code, ErrorCode::kInvalidArgument);

  // 2. Table-driven concurrent vs ordered workloads with independently known
  // simultaneous consumers (never derived from production conflict logic).
  struct LayoutWorkloadCase {
    const char* name;
    ScratchScheduleSpec schedule;
    std::vector<SimultaneousPair> simultaneous_pairs;
    std::uint64_t min_peak_metal_bytes = 0;
    std::uint64_t min_total_metal_bytes = 0;
    std::optional<std::uint64_t> max_total_metal_bytes;
  };

  std::vector<LayoutWorkloadCase> workload_cases;
  {
    // Concurrent Metal prefill activations (0-9), decode workspace (0-9), and
    // projection scratch (10): Request A prefill and Request B decode
    // projection can run together, requiring >= 16 KiB simultaneous live bytes.
    ScratchScheduleSpec sc;
    sc.allow_prefill_decode_overlap = true;
    sc.buffers = {
        make_buf(
            {1, "prefill_act", ExecutionPhase::kPrefill, 8 * kKiB, 256, 0, 9}),
        make_buf(
            {2, "decode_ws", ExecutionPhase::kDecode, 4 * kKiB, 256, 0, 9}),
        make_buf({3, "proj_logits", ExecutionPhase::kProjectAndSample, 8 * kKiB,
                  256, 10, 10}),
    };
    workload_cases.push_back(LayoutWorkloadCase{
        .name = "overlap_prefill_vs_decode_projection",
        .schedule = std::move(sc),
        .simultaneous_pairs = {{1, 3}, {1, 2}, {2, 3}},
        .min_peak_metal_bytes = 16 * kKiB,
        .min_total_metal_bytes = 16 * kKiB,
        .max_total_metal_bytes = std::nullopt,
    });
  }
  {
    // Exclusive control on identical buffers: ordered projection at step 10 may
    // legally reuse step 0-9 space, fitting within 12 KiB.
    ScratchScheduleSpec sc;
    sc.allow_prefill_decode_overlap = false;
    sc.buffers = {
        make_buf(
            {1, "prefill_act", ExecutionPhase::kPrefill, 8 * kKiB, 256, 0, 9}),
        make_buf(
            {2, "decode_ws", ExecutionPhase::kDecode, 4 * kKiB, 256, 0, 9}),
        make_buf({3, "proj_logits", ExecutionPhase::kProjectAndSample, 8 * kKiB,
                  256, 10, 10}),
    };
    workload_cases.push_back(LayoutWorkloadCase{
        .name = "exclusive_ordered_projection_reuse_control",
        .schedule = std::move(sc),
        .simultaneous_pairs = {{1, 2}},
        .min_peak_metal_bytes = 12 * kKiB,
        .min_total_metal_bytes = 12 * kKiB,
        .max_total_metal_bytes = 12 * kKiB,
    });
  }
  {
    // Equal-storage held handoff ([9, 10]) vs independent decode ([0, 0]) under
    // overlap: simultaneous consumers must survive independent writes.
    ScratchScheduleSpec sc;
    sc.allow_prefill_decode_overlap = true;
    sc.buffers = {
        make_buf({20, "handoff_row", ExecutionPhase::kHandoff, 8 * kKiB, 256, 9,
                  10, false, true, ScratchBufferRole::kOutputHandoff, 0}),
        make_buf({21, "decode_ws", ExecutionPhase::kDecode, 8 * kKiB, 256, 0, 0,
                  false, true}),
    };
    workload_cases.push_back(LayoutWorkloadCase{
        .name = "overlap_held_handoff_vs_decode",
        .schedule = std::move(sc),
        .simultaneous_pairs = {{20, 21}},
        .min_peak_metal_bytes = 16 * kKiB,
        .min_total_metal_bytes = 16 * kKiB,
        .max_total_metal_bytes = std::nullopt,
    });
  }
  {
    // Exclusive control on equal-storage handoff ([9, 10]) vs decode ([0, 0]):
    // ordered reuse keeps total within 8 KiB.
    ScratchScheduleSpec sc;
    sc.allow_prefill_decode_overlap = false;
    sc.buffers = {
        make_buf({20, "handoff_row", ExecutionPhase::kHandoff, 8 * kKiB, 256, 9,
                  10, false, true, ScratchBufferRole::kOutputHandoff, 0}),
        make_buf({21, "decode_ws", ExecutionPhase::kDecode, 8 * kKiB, 256, 0, 0,
                  false, true}),
    };
    workload_cases.push_back(LayoutWorkloadCase{
        .name = "exclusive_handoff_decode_reuse_control",
        .schedule = std::move(sc),
        .simultaneous_pairs = {},
        .min_peak_metal_bytes = 8 * kKiB,
        .min_total_metal_bytes = 8 * kKiB,
        .max_total_metal_bytes = 8 * kKiB,
    });
  }
  {
    // Backed concurrent staging slots (2 slots) + exclusive vs overlap packing.
    ScratchScheduleSpec sc;
    sc.allow_prefill_decode_overlap = false;
    sc.staging_slots = 2;
    sc.buffers = {
        make_buf(
            {1, "prefill_ws", ExecutionPhase::kPrefill, 64 * kKiB, 256, 0, 0}),
        make_buf(
            {2, "decode_ws", ExecutionPhase::kDecode, 16 * kKiB, 256, 1, 1}),
        make_buf({3, "stage_0", ExecutionPhase::kHandoff, 4 * kKiB, 4096, 0, 1,
                  false, true, ScratchBufferRole::kStaging, 0}),
        make_buf({4, "stage_1", ExecutionPhase::kHandoff, 4 * kKiB, 4096, 0, 1,
                  false, true, ScratchBufferRole::kStaging, 1}),
    };
    workload_cases.push_back(LayoutWorkloadCase{
        .name = "exclusive_with_two_staging_slots",
        .schedule = sc,
        .simultaneous_pairs = {{3, 4}},
        .min_peak_metal_bytes = 72 * kKiB,
        .min_total_metal_bytes = 72 * kKiB,
        .max_total_metal_bytes = 72 * kKiB,
    });

    sc.allow_prefill_decode_overlap = true;
    workload_cases.push_back(LayoutWorkloadCase{
        .name = "overlap_with_two_staging_slots",
        .schedule = std::move(sc),
        .simultaneous_pairs = {{1, 2}, {3, 4}},
        .min_peak_metal_bytes = 88 * kKiB,
        .min_total_metal_bytes = 88 * kKiB,
        .max_total_metal_bytes = std::nullopt,
    });
  }
  {
    // Extended async reader lifetime [0, 2] stays disjoint from [1, 2], while
    // ordered [3, 3] reuses space after the reader finishes; dedicated
    // whole-buffer handoff keeps its own arena.
    ScratchScheduleSpec sc;
    sc.allow_prefill_decode_overlap = false;
    sc.buffers = {
        make_buf({10, "prefill_async_view", ExecutionPhase::kPrefill, 64 * kKiB,
                  256, 0, 2}),
        make_buf({11, "decode_during_reader", ExecutionPhase::kDecode,
                  16 * kKiB, 256, 1, 2}),
        make_buf({12, "after_reader_reuses", ExecutionPhase::kDecode, 16 * kKiB,
                  256, 3, 3}),
        make_buf({13, "dedicated_whole_handoff", ExecutionPhase::kHandoff,
                  4 * kKiB, 4096, 0, 3, true, true}),
    };
    workload_cases.push_back(LayoutWorkloadCase{
        .name = "extended_reader_and_whole_buffer_slot",
        .schedule = std::move(sc),
        .simultaneous_pairs = {{10, 11}, {10, 13}, {11, 13}, {12, 13}},
        .min_peak_metal_bytes = 84 * kKiB,
        .min_total_metal_bytes = 84 * kKiB,
        .max_total_metal_bytes = 84 * kKiB,
    });
  }

  for (const LayoutWorkloadCase& tc : workload_cases) {
    SCOPED_TRACE(tc.name);
    auto layout = plan_scratch_layout(tc.schedule, kGiB);
    ASSERT_TRUE(layout) << layout.error().detail;
    assert_bounds_and_alignment(*layout);
    EXPECT_EQ(layout->staging_slots, tc.schedule.staging_slots);
    EXPECT_GE(layout->peak_live_metal_bytes, tc.min_peak_metal_bytes);
    EXPECT_GE(layout->total_metal_bytes, tc.min_total_metal_bytes);
    if (tc.max_total_metal_bytes.has_value()) {
      EXPECT_LE(layout->total_metal_bytes, *tc.max_total_metal_bytes);
    }
    for (const SimultaneousPair& pair : tc.simultaneous_pairs) {
      assert_simultaneous_pair_survives(*layout, pair);
    }
  }

  // 3. Per-operation binding after reopen: ordered prefill steps 0 and 1 plus
  // projection step, and concurrent prefill-vs-decode-projection schedules.
  auto graph = compile_logical_graph(*model_);
  ASSERT_TRUE(graph) << graph.error().detail;
  std::optional<std::int32_t> proj_step_idx;
  for (std::size_t i = 0; i < graph->ops.size(); ++i) {
    if (graph->ops[i].kind == GraphOpKind::kOutputProjection) {
      proj_step_idx = static_cast<std::int32_t>(i);
    }
  }
  if (!proj_step_idx.has_value()) {
    GTEST_FAIL() << "graph missing kOutputProjection op";
  }
  const std::int32_t proj_idx = *proj_step_idx;

  testing::TestOnlyExecution::Options bind_opts;
  bind_opts.scratch_schedule_builder =
      [&, proj_idx](const models::ResolvedModel&, const ShapeEnvelope&,
                    ExecutionTarget) -> Result<ScratchScheduleSpec> {
    ScratchScheduleSpec sc;
    sc.buffers = {
        make_buf(
            {1, "step0_ws", ExecutionPhase::kPrefill, 8 * kKiB, 256, 0, 0}),
        make_buf(
            {2, "step1_ws", ExecutionPhase::kPrefill, 8 * kKiB, 256, 1, 1}),
        make_buf({3, "proj_logits_ws", ExecutionPhase::kProjectAndSample,
                  8 * kKiB, 256, proj_idx, proj_idx}),
    };
    return sc;
  };
  ExecutionRegistry bind_reg;
  bind_reg.add(std::make_shared<testing::TestOnlyExecution>(bind_opts));

  const testing::TempDir bind_dir;
  models::ModelStore bind_store = testing::open_store(bind_dir.path());
  auto bind_cfg = configure_model(bind_store, *model_, device_, bind_reg,
                                  settings(kGiB, 2, 64), std::stop_token{});
  ASSERT_TRUE(bind_cfg) << bind_cfg.error().detail;

  models::ModelStore reopened = testing::open_store(bind_dir.path());
  auto saved = load_active_configuration(reopened, *model_, device_, bind_reg);
  ASSERT_TRUE(saved) << saved.error().detail;
  assert_bounds_and_alignment(saved->scratch_layout());
  // Disjoint 8 KiB intervals legally reuse arena space (strictly below the
  // 24 KiB sum of the three 8 KiB buffers, plus only the planned final-row
  // handoff destination).
  std::uint64_t planned_handoff_bytes = 0;
  for (const ScratchPlacement& pl : saved->scratch_layout().placements) {
    if (pl.phase == ExecutionPhase::kHandoff) {
      planned_handoff_bytes += pl.size_bytes;
    }
  }
  EXPECT_GT(planned_handoff_bytes, 0U);
  EXPECT_LE(saved->scratch_layout().total_metal_bytes,
            8 * kKiB + planned_handoff_bytes);
  EXPECT_LT(saved->scratch_layout().total_metal_bytes, 24 * kKiB);

  const PhaseSchedule& prefill = saved->prefill_schedule();
  const PhaseSchedule& decode = saved->decode_schedule();
  ASSERT_GT(prefill.steps.size(), static_cast<std::size_t>(proj_idx));
  ASSERT_GT(decode.steps.size(), static_cast<std::size_t>(proj_idx));

  EXPECT_EQ(prefill.steps[0].scratch_buffer_ids,
            (std::vector<std::uint32_t>{1U}));
  EXPECT_EQ(prefill.steps[1].scratch_buffer_ids,
            (std::vector<std::uint32_t>{2U}));
  EXPECT_TRUE(decode.steps[0].scratch_buffer_ids.empty());
  EXPECT_TRUE(decode.steps[1].scratch_buffer_ids.empty());

  for (const PhaseSchedule* sched : {&prefill, &decode}) {
    int proj_refs = 0;
    for (const ScheduledStep& step : sched->steps) {
      const bool has_proj_buf = std::find(step.scratch_buffer_ids.begin(),
                                          step.scratch_buffer_ids.end(),
                                          3U) != step.scratch_buffer_ids.end();
      if (step.op_kind == GraphOpKind::kOutputProjection) {
        EXPECT_TRUE(has_proj_buf);
        ++proj_refs;
      } else {
        EXPECT_FALSE(has_proj_buf);
      }
    }
    EXPECT_EQ(proj_refs, 1);
  }

  // 4. Reopened overlap plan with concurrent Metal prefill activations (0..p-1)
  // and decode projection (p): locate both semantically through the public
  // schedules and prove retained bytes survive an independent write.
  testing::TestOnlyExecution::Options overlap_proj_opts;
  overlap_proj_opts.scratch_schedule_builder =
      [&, proj_idx](const models::ResolvedModel&, const ShapeEnvelope&,
                    ExecutionTarget) -> Result<ScratchScheduleSpec> {
    ScratchScheduleSpec sc;
    sc.allow_prefill_decode_overlap = true;
    sc.buffers = {
        make_buf({1, "prefill_activations", ExecutionPhase::kPrefill, 8 * kKiB,
                  256, 0, proj_idx - 1}),
        make_buf({2, "decode_workspace", ExecutionPhase::kDecode, 4 * kKiB, 256,
                  0, proj_idx - 1}),
        make_buf({3, "logits", ExecutionPhase::kProjectAndSample, 8 * kKiB, 256,
                  proj_idx, proj_idx}),
    };
    return sc;
  };
  ExecutionRegistry overlap_proj_reg;
  overlap_proj_reg.add(
      std::make_shared<testing::TestOnlyExecution>(overlap_proj_opts));

  const testing::TempDir proj_dir;
  models::ModelStore proj_store = testing::open_store(proj_dir.path());
  auto proj_cfg =
      configure_model(proj_store, *model_, device_, overlap_proj_reg,
                      settings(kGiB, 2, 64), std::stop_token{});
  ASSERT_TRUE(proj_cfg) << proj_cfg.error().detail;

  models::ModelStore proj_reopened = testing::open_store(proj_dir.path());
  auto proj_saved = load_active_configuration(proj_reopened, *model_, device_,
                                              overlap_proj_reg);
  ASSERT_TRUE(proj_saved) << proj_saved.error().detail;
  const ReservationLedger proj_ledger(8 * kGiB);
  const Assessment proj_live =
      assess(*proj_saved, *model_, device_, overlap_proj_reg, proj_ledger);
  ASSERT_EQ(proj_live.status, Assessment::Status::kEligible);
  if (!proj_live.plan.has_value()) {
    GTEST_FAIL() << "missing live projection overlap plan";
  }
  const LoadPlan& proj_lp = *proj_live.plan;
  assert_bounds_and_alignment(proj_lp.scratch_layout());
  EXPECT_GE(proj_lp.scratch_layout().peak_live_metal_bytes, 16 * kKiB);
  EXPECT_EQ(proj_lp.estimate().scratch_bytes,
            proj_lp.scratch_layout().total_metal_bytes);
  EXPECT_GE(proj_lp.estimate().scratch_bytes, 16 * kKiB);

  const auto locate_id =
      [&](const PhaseSchedule& sched,
          ExecutionPhase target_phase) -> std::optional<std::uint32_t> {
    for (const ScheduledStep& step : sched.steps) {
      for (const std::uint32_t bid : step.scratch_buffer_ids) {
        for (const ScratchPlacement& p : proj_lp.scratch_layout().placements) {
          if (p.buffer_id == bid && p.phase == target_phase) {
            EXPECT_GE(static_cast<std::int32_t>(step.step_index), p.first_step);
            EXPECT_LE(static_cast<std::int32_t>(step.step_index), p.last_step);
            return bid;
          }
        }
      }
    }
    return std::nullopt;
  };
  const auto prefill_id =
      locate_id(proj_lp.select_prefill_schedule(0), ExecutionPhase::kPrefill);
  const auto decode_proj_id =
      locate_id(proj_lp.decode_schedule(), ExecutionPhase::kProjectAndSample);
  const auto decode_ws_id =
      locate_id(proj_lp.decode_schedule(), ExecutionPhase::kDecode);
  if (!prefill_id.has_value() || !decode_proj_id.has_value() ||
      !decode_ws_id.has_value()) {
    GTEST_FAIL() << "missing expected semantic scratch bindings";
  }
  assert_simultaneous_pair_survives(
      proj_lp.scratch_layout(),
      {.first_buffer_id = *prefill_id, .second_buffer_id = *decode_proj_id});
  assert_simultaneous_pair_survives(
      proj_lp.scratch_layout(),
      {.first_buffer_id = *prefill_id, .second_buffer_id = *decode_ws_id});
}

// Contract: mapped weight spans charge page unions once (including wrapped
// gaps) and split cleanly at device `max_buffer_length` while still charging
// any shared boundary page once.
TEST_F(PlannerTest,
       MappedWeightSpansChargePageUnionsOnceAndSplitAtDeviceLimit) {
  models::ResolvedModel gap_model = *model_;
  gap_model.bindings.clear();
  models::ManifestFile mf;
  mf.path = "weights.bin";
  mf.role = models::FileRole::kWeights;
  mf.length = 64ULL * 1024ULL;
  gap_model.artifact.manifest.files = {mf};
  models::TensorSet set;
  StorageRange sr;
  sr.file_index = 0;
  sr.offset = 0;
  sr.length = 64ULL * 1024ULL;
  sr.form = StorageRange::Form::kRaw;
  set.storages.push_back(sr);
  struct TdSpec {
    std::string name;
    std::uint64_t dim0;
    std::uint64_t off;
    std::uint64_t ext;
  };
  const auto make_td = [](TdSpec spec) {
    TensorDescriptor td;
    td.name = std::move(spec.name);
    td.encoding = Encoding::kF16;
    td.dims = {spec.dim0};
    td.storage = 0;
    td.byte_offset = spec.off;
    td.byte_extent = spec.ext;
    return td;
  };
  set.tensors = {
      make_td({"t0", 100, 100, 200}),
      make_td({"t1", 200, 500, 400}),
      make_td({"t2", 1000, 24000, 2000}),
      make_td({"t3", 9000, 30000, 18000}),
  };
  gap_model.artifact.tensors = std::move(set);
  ExecutionRequirements gap_req;
  for (std::uint32_t i = 0; i < 4; ++i) {
    models::TensorBinding tb;
    tb.role = models::TensorRole::kTokenEmbedding;
    tb.tensor = i;
    gap_model.bindings.push_back(tb);
    WeightPlacement wp;
    wp.binding = i;
    wp.kind = WeightPlacement::Kind::kSourceBytes;
    gap_req.weights.push_back(wp);
  }

  struct MappedPlanExpectation {
    std::uint64_t page_size = 0;
    std::uint64_t max_buf_len = 0;
    std::uint64_t expected_union_bytes = 0;
  };
  const auto verify_mapped_plan = [&](const MappedWeightPlan& plan,
                                      MappedPlanExpectation expect) {
    ASSERT_FALSE(plan.spans.empty());
    EXPECT_EQ(plan.total_mapped_bytes, expect.expected_union_bytes);
    std::set<std::uint32_t> covered_bindings;
    for (const auto& span : plan.spans) {
      EXPECT_EQ(span.map_offset % expect.page_size, 0U);
      EXPECT_EQ(span.map_length % expect.page_size, 0U);
      EXPECT_GT(span.map_length, 0U);
      EXPECT_LE(span.map_length, expect.max_buf_len);
      for (const MappedWeightView& view : span.views) {
        ASSERT_LT(view.binding, gap_model.bindings.size());
        const auto& td = gap_model.artifact.tensors
                             ->tensors[gap_model.bindings[view.binding].tensor];
        const auto& sr = gap_model.artifact.tensors->storages[td.storage];
        const std::uint64_t expected_file_off = sr.offset + td.byte_offset;
        EXPECT_EQ(span.map_offset + view.offset_in_span, expected_file_off);
        EXPECT_EQ(view.byte_length, td.byte_extent);
        EXPECT_LE(view.offset_in_span + view.byte_length, span.map_length);
        EXPECT_TRUE(covered_bindings.insert(view.binding).second)
            << "duplicate mapping for binding " << view.binding;
      }
    }
    EXPECT_EQ(covered_bindings.size(), gap_req.weights.size());
  };

  // Independent expected page union: the 4 tensors touch 3 distinct 16 KiB
  // pages (pages 0, 1, and 2) = 49,152 bytes regardless of span ordering or
  // valid splitting at the device buffer limit.
  auto single_span =
      derive_mapped_weight_spans(gap_model, gap_req, 16384, kGiB);
  ASSERT_TRUE(single_span) << single_span.error().detail;
  verify_mapped_plan(*single_span,
                     MappedPlanExpectation{.page_size = 16384,
                                           .max_buf_len = kGiB,
                                           .expected_union_bytes = 49152U});

  auto split_span =
      derive_mapped_weight_spans(gap_model, gap_req, 16384, 32768);
  ASSERT_TRUE(split_span) << split_span.error().detail;
  EXPECT_GE(split_span->spans.size(), 2U);
  verify_mapped_plan(*split_span,
                     MappedPlanExpectation{.page_size = 16384,
                                           .max_buf_len = 32768,
                                           .expected_union_bytes = 49152U});
}

// Contract: missing backend cost data surfaces as
// Assessment::Status::kIncomplete with no LoadPlan rather than guessing.
TEST_F(PlannerTest, IncompleteBackendCostsReportIncompleteAssessment) {
  testing::TestOnlyExecution::Options incomplete_opts;
  incomplete_opts.costs_complete = false;
  incomplete_opts.missing_cost_reason = "scratch profile missing for Qwen3";
  ExecutionRegistry incomplete_reg;
  incomplete_reg.add(
      std::make_shared<testing::TestOnlyExecution>(incomplete_opts));
  const Assessment inc =
      assess(*model_, device_, incomplete_reg, settings(kGiB, 1, 64),
             ReservationLedger(8 * kGiB));
  EXPECT_EQ(inc.status, Assessment::Status::kIncomplete);
  EXPECT_FALSE(inc.plan.has_value());
  ASSERT_FALSE(inc.reasons.empty());
  EXPECT_EQ(inc.reasons[0].code, ErrorCode::kIncompleteAssessment);
}

// Contract: unified capacity and combined live Metal working set are checked
// independently at assessment and atomically at reservation; shared Metal
// buffers participate in both checks as one allocation; zero-state models use
// worker_limit.
TEST_F(PlannerTest, DualBudgetAdmissionAndZeroStateWorkerLimit) {
  constexpr std::uint64_t kMiB = 1ULL << 20U;

  testing::TestOnlyExecution::Options opts;
  opts.scratch_bytes = 64 * kMiB;
  opts.host_overhead_bytes = 64 * kMiB;
  opts.transient_bytes = 8 * kMiB;
  ExecutionRegistry reg;
  reg.add(std::make_shared<testing::TestOnlyExecution>(opts));

  const WorkloadSettings cfg = settings(per_sequence(64), 1, 64);
  const Assessment probe = assess(*model_, device_, reg, cfg,
                                  ReservationLedger(16 * kGiB, 8 * kGiB));
  if (probe.status != Assessment::Status::kEligible ||
      !probe.plan.has_value()) {
    GTEST_FAIL() << "probe assessment failed";
  }
  const LoadPlan& probe_plan = *probe.plan;
  const MemoryEstimate& est = probe_plan.estimate();
  EXPECT_GT(est.peak_bytes(), est.metal_peak_bytes);
  EXPECT_EQ(est.steady_bytes() - est.metal_steady_bytes,
            est.host_overhead_bytes);

  const ReservationLedger metal_tight(est.peak_bytes() + 64 * kMiB,
                                      est.metal_peak_bytes - 1);
  EXPECT_EQ(assess(*model_, device_, reg, cfg, metal_tight).status,
            Assessment::Status::kIneligible);
  auto metal_res = metal_tight.reserve(probe_plan);
  ASSERT_FALSE(metal_res);
  EXPECT_EQ(metal_res.error().code, ErrorCode::kResourceExhausted);
  EXPECT_EQ(metal_tight.unified_reserved(), 0U);
  EXPECT_EQ(metal_tight.metal_working_set_reserved(), 0U);

  const ReservationLedger unified_tight(est.peak_bytes() - 1,
                                        est.metal_peak_bytes + 64 * kMiB);
  EXPECT_EQ(assess(*model_, device_, reg, cfg, unified_tight).status,
            Assessment::Status::kIneligible);
  auto unified_res = unified_tight.reserve(probe_plan);
  ASSERT_FALSE(unified_res);
  EXPECT_EQ(unified_res.error().code, ErrorCode::kResourceExhausted);
  EXPECT_EQ(unified_tight.unified_reserved(), 0U);
  EXPECT_EQ(unified_tight.metal_working_set_reserved(), 0U);

  const ReservationLedger dual(est.peak_bytes() + est.steady_bytes(),
                               est.metal_peak_bytes + est.metal_steady_bytes);
  {
    auto r1 = dual.reserve(probe_plan);
    ASSERT_TRUE(r1) << r1.error().detail;
    EXPECT_EQ(dual.unified_reserved(), est.peak_bytes());
    EXPECT_EQ(dual.metal_working_set_reserved(), est.metal_peak_bytes);
    EXPECT_FALSE(dual.reserve(probe_plan));

    r1->complete_preparation();
    EXPECT_EQ(dual.unified_reserved(), est.steady_bytes());
    EXPECT_EQ(dual.metal_working_set_reserved(), est.metal_steady_bytes);

    auto r2 = dual.reserve(probe_plan);
    ASSERT_TRUE(r2) << r2.error().detail;
    EXPECT_EQ(dual.unified_reserved(), est.steady_bytes() + est.peak_bytes());
    EXPECT_EQ(dual.metal_working_set_reserved(),
              est.metal_steady_bytes + est.metal_peak_bytes);
  }
  EXPECT_EQ(dual.unified_reserved(), 0U);
  EXPECT_EQ(dual.metal_working_set_reserved(), 0U);

  models::ResolvedModel stateless = *model_;
  stateless.state.clear();
  const Assessment zero_state =
      assess(stateless, device_, registry_, settings(0, 5, 64),
             ReservationLedger(16 * kGiB, 8 * kGiB));
  if (zero_state.status != Assessment::Status::kEligible ||
      !zero_state.plan.has_value()) {
    GTEST_FAIL() << "zero_state assessment failed";
  }
  EXPECT_EQ(zero_state.plan->max_sequences(), 5U);
  EXPECT_EQ(zero_state.plan->estimate().state_bytes, 0U);
}

// Contract: Qwen3, Gemma 4 (global/windowed/aliased KV + pre/post norms), and
// Qwen4 (heterogeneous DeltaNet + QSA + PLE) preserve true causal execution
// order across sublayer norms, persist state owner ranges and phase schedules
// surviving store reopen, reuse cached graphs without recompilation, budget
// whole sequences, and keep backend-free acquisition intact.
TEST_F(PlannerTest,
       ThreeFamiliesCausalGraphSchedulesAndStateOwnersAfterReopen) {
  // 1. Acquisition with production (empty) registry succeeds and records
  // configuration readiness as kIncomplete without failing publication.
  const models::ModelCatalog catalog(
      store_, models::AdapterRegistry::default_adapters(),
      models::ParseLimits{});
  auto lease = store_.open_artifact(model_->artifact.manifest.id);
  ASSERT_TRUE(lease) << lease.error().detail;
  const ExecutionRegistry prod = ExecutionRegistry::production();
  models::PostAcquisitionConfigOptions cfg_opts{
      .device = device_,
      .registry = &prod,
      .settings = settings(kGiB, 2, 64),
  };
  auto post = models::prepare_acquired_artifact(
      store_, catalog, *lease, std::stop_token{}, models::ModelSelection{},
      cfg_opts);
  ASSERT_TRUE(post) << post.error().detail;
  if (!post->configuration.has_value()) {
    GTEST_FAIL() << "missing post-acquisition configuration";
  }
  const auto& post_cfg = *post->configuration;
  ASSERT_TRUE(post_cfg) << post_cfg.error().detail;
  EXPECT_EQ(post_cfg->readiness.status,
            ConfigurationReadiness::Status::kIncomplete);

  // Helper: check transitive causal dependency `before_step` -> `after_step`.
  struct DepPair {
    std::uint32_t after_idx = 0;
    std::uint32_t before_idx = 0;
  };
  const auto transitively_depends_on = [](const PhaseSchedule& sched,
                                          DepPair pair) -> bool {
    std::vector<std::uint32_t> stack{pair.after_idx};
    std::set<std::uint32_t> visited;
    while (!stack.empty()) {
      const std::uint32_t cur = stack.back();
      stack.pop_back();
      if (!visited.insert(cur).second) {
        continue;
      }
      for (const std::uint32_t dep : sched.steps[cur].dependencies) {
        if (dep == pair.before_idx) {
          return true;
        }
        stack.push_back(dep);
      }
    }
    return false;
  };

  // Helper: find step containing a specific TensorRole on a given layer.
  const auto find_step_with_role =
      [](const models::ResolvedModel& m, const PhaseSchedule& sched,
         std::uint32_t layer,
         models::TensorRole role) -> std::optional<std::uint32_t> {
    for (const ScheduledStep& st : sched.steps) {
      if (st.layer != layer) {
        continue;
      }
      for (const std::uint32_t b : st.weight_bindings) {
        if (m.bindings[b].role == role) {
          return st.step_index;
        }
      }
    }
    return std::nullopt;
  };

  // 2. Qwen3: configure (reusing the graph already persisted by step 1's
  // post-acquisition run), reopen fresh store, verify disk-first graph reuse
  // and causal norm separation (`attn_norm` -> `attention` -> `ffn_norm` ->
  // `ffn`).
  auto q3_cfg = configure_model(store_, *model_, device_, registry_,
                                settings(kGiB, 2, 64), std::stop_token{});
  ASSERT_TRUE(q3_cfg) << q3_cfg.error().detail;
  EXPECT_TRUE(q3_cfg->reused_graph);

  models::ModelStore reopened = testing::open_store(dir_.path());
  bool reused_graph = false;
  auto q3_reloaded_graph =
      load_or_compile_logical_graph(reopened, *model_, &reused_graph);
  ASSERT_TRUE(q3_reloaded_graph) << q3_reloaded_graph.error().detail;
  EXPECT_TRUE(reused_graph);

  auto q3_reloaded =
      load_active_configuration(reopened, *model_, device_, registry_);
  ASSERT_TRUE(q3_reloaded) << q3_reloaded.error().detail;
  const PhaseSchedule& q3_prefill = q3_reloaded->prefill_schedule();
  const auto q3_attn_norm = find_step_with_role(
      *model_, q3_prefill, 0, models::TensorRole::kAttentionNorm);
  const auto q3_attn = find_step_with_role(
      *model_, q3_prefill, 0, models::TensorRole::kQueryProjection);
  const auto q3_ffn_norm = find_step_with_role(
      *model_, q3_prefill, 0, models::TensorRole::kFeedForwardNorm);
  const auto q3_ffn = find_step_with_role(*model_, q3_prefill, 0,
                                          models::TensorRole::kGateProjection);
  if (!q3_attn_norm.has_value() || !q3_attn.has_value() ||
      !q3_ffn_norm.has_value() || !q3_ffn.has_value()) {
    GTEST_FAIL() << "missing expected Qwen3 schedule step";
  }
  const std::uint32_t q3_an = *q3_attn_norm;
  const std::uint32_t q3_a = *q3_attn;
  const std::uint32_t q3_fn = *q3_ffn_norm;
  const std::uint32_t q3_f = *q3_ffn;
  EXPECT_NE(q3_an, q3_fn);
  EXPECT_LT(q3_an, q3_a);
  EXPECT_LT(q3_a, q3_fn);
  EXPECT_LT(q3_fn, q3_f);
  EXPECT_TRUE(transitively_depends_on(
      q3_prefill, {.after_idx = q3_a, .before_idx = q3_an}));
  EXPECT_TRUE(transitively_depends_on(
      q3_prefill, {.after_idx = q3_fn, .before_idx = q3_a}));
  EXPECT_TRUE(transitively_depends_on(
      q3_prefill, {.after_idx = q3_f, .before_idx = q3_fn}));
  EXPECT_EQ(q3_reloaded->state_owner_ranges().size(), model_->state.size());

  // 3. Gemma 4: configure, reopen, verify distinct pre/post norms AND global +
  // windowed KV owners, plus semantic KV aliasing (read-only alias step &
  // `alias_state_ids` on target owner surviving reopen).
  const auto g4_desc = testing::gemma4_full_schedule_description();
  auto g4 = models::AdapterRegistry::default_adapters().resolve(g4_desc);
  ASSERT_TRUE(g4) << g4.error().detail;
  // Mark one compatible sliding-window layer as semantically aliasing the
  // earliest sliding-window layer (Gemma 4 KV-sharing topology).
  std::optional<std::uint32_t> first_sliding_id;
  for (auto& st : g4->state) {
    if (std::holds_alternative<models::SlidingWindowKvState>(st.geometry)) {
      if (!first_sliding_id.has_value()) {
        first_sliding_id = st.id;
      } else {
        st.alias_of_state = first_sliding_id;
        break;
      }
    }
  }
  ASSERT_TRUE(first_sliding_id.has_value());

  auto g4_cfg = configure_model(store_, *g4, device_, registry_,
                                settings(kGiB, 2, 64), std::stop_token{});
  ASSERT_TRUE(g4_cfg) << g4_cfg.error().detail;
  EXPECT_FALSE(g4_cfg->reused_graph);
  auto g4_reloaded =
      load_active_configuration(reopened, *g4, device_, registry_);
  ASSERT_TRUE(g4_reloaded) << g4_reloaded.error().detail;

  const PhaseSchedule& g4_prefill = g4_reloaded->prefill_schedule();
  const auto g4_pre_attn = find_step_with_role(
      *g4, g4_prefill, 0, models::TensorRole::kAttentionNorm);
  const auto g4_attn = find_step_with_role(
      *g4, g4_prefill, 0, models::TensorRole::kQueryProjection);
  const auto g4_post_attn = find_step_with_role(
      *g4, g4_prefill, 0, models::TensorRole::kPostAttentionNorm);
  const auto g4_pre_ffn = find_step_with_role(
      *g4, g4_prefill, 0, models::TensorRole::kFeedForwardNorm);
  const auto g4_post_ffn = find_step_with_role(
      *g4, g4_prefill, 0, models::TensorRole::kPostFeedForwardNorm);
  if (!g4_pre_attn.has_value() || !g4_attn.has_value() ||
      !g4_post_attn.has_value() || !g4_pre_ffn.has_value() ||
      !g4_post_ffn.has_value()) {
    GTEST_FAIL() << "missing expected Gemma 4 schedule step";
  }
  const std::uint32_t g4_pa = *g4_pre_attn;
  const std::uint32_t g4_a = *g4_attn;
  const std::uint32_t g4_poa = *g4_post_attn;
  const std::uint32_t g4_pf = *g4_pre_ffn;
  const std::uint32_t g4_pof = *g4_post_ffn;
  EXPECT_LT(g4_pa, g4_a);
  EXPECT_LT(g4_a, g4_poa);
  EXPECT_LT(g4_poa, g4_pf);
  EXPECT_LT(g4_pf, g4_pof);
  EXPECT_TRUE(transitively_depends_on(
      g4_prefill, {.after_idx = g4_poa, .before_idx = g4_a}));
  EXPECT_TRUE(transitively_depends_on(
      g4_prefill, {.after_idx = g4_pf, .before_idx = g4_poa}));

  bool saw_aliased_kv_owner = false;
  for (const StateOwnerRange& r : g4_reloaded->state_owner_ranges()) {
    if (!r.alias_state_ids.empty()) {
      saw_aliased_kv_owner = true;
    }
  }
  EXPECT_TRUE(saw_aliased_kv_owner);
  EXPECT_EQ(g4_reloaded->state_owner_ranges().size(), g4->state.size() - 1U);
  bool saw_read_only_alias_step = false;
  for (const ScheduledStep& st : g4_prefill.steps) {
    if (!st.state_owner_reads.empty() && st.state_owner_writes.empty()) {
      saw_read_only_alias_step = true;
    }
  }
  EXPECT_TRUE(saw_read_only_alias_step);

  // 4. Qwen4: configure, reopen, verify heterogeneous DeltaNet / QSA / PLE
  // steps and physical state owners.
  const auto q4_desc = testing::qwen4_full_schedule_description();
  auto q4 = models::AdapterRegistry::default_adapters().resolve(q4_desc);
  ASSERT_TRUE(q4) << q4.error().detail;
  auto q4_cfg = configure_model(store_, *q4, device_, registry_,
                                settings(kGiB, 2, 64), std::stop_token{});
  ASSERT_TRUE(q4_cfg) << q4_cfg.error().detail;
  auto q4_reloaded =
      load_active_configuration(reopened, *q4, device_, registry_);
  ASSERT_TRUE(q4_reloaded) << q4_reloaded.error().detail;

  bool saw_deltanet_step = false;
  bool saw_qsa_step = false;
  bool saw_ple_step = false;
  for (const ScheduledStep& st : q4_reloaded->prefill_schedule().steps) {
    if (st.op_kind == GraphOpKind::kLinearAttention &&
        !st.state_owner_writes.empty()) {
      saw_deltanet_step = true;
    }
    if (st.op_kind == GraphOpKind::kAttention &&
        !st.state_owner_writes.empty()) {
      saw_qsa_step = true;
    }
    if (st.op_kind == GraphOpKind::kPerLayerEmbedding) {
      saw_ple_step = true;
    }
  }
  EXPECT_TRUE(saw_deltanet_step);
  EXPECT_TRUE(saw_qsa_step);
  EXPECT_TRUE(saw_ple_step);
  EXPECT_EQ(q4_reloaded->state_owner_ranges().size(), q4->state.size());
}

// Contract: Metal 4 runtime capability gating enforces macOS 26.1+, Metal 4
// support, Apple9+ GPU family, and valid compute threadgroup limits, and
// InstallationProfile persists those device capability fields faithfully.
TEST_F(PlannerTest, Metal4DeviceCapabilityGatingAndProfilePersistence) {
  DeviceCapabilities valid = device_;
  valid.os_major_version = 26;
  valid.os_minor_version = 1;
  valid.supports_metal4 = true;
  valid.apple_families = {7, 8, 9};
  valid.max_threadgroup_memory_length = 32768;
  valid.max_threads_per_threadgroup_x = 1024;
  valid.max_threads_per_threadgroup_y = 1024;
  valid.max_threads_per_threadgroup_z = 1024;

  EXPECT_TRUE(metal::check_metal4_device_support(valid));
  DeviceCapabilities next_major = valid;
  next_major.os_major_version = 27;
  next_major.os_minor_version = 0;
  EXPECT_TRUE(metal::check_metal4_device_support(next_major));

  struct RejectCase {
    const char* name;
    void (*mutate)(DeviceCapabilities&);
  };
  const RejectCase cases[] = {
      {"macos_26_0", [](DeviceCapabilities& d) { d.os_minor_version = 0; }},
      {"os_below_26", [](DeviceCapabilities& d) { d.os_major_version = 15; }},
      {"no_metal4", [](DeviceCapabilities& d) { d.supports_metal4 = false; }},
      {"pre_apple9", [](DeviceCapabilities& d) { d.apple_families = {7, 8}; }},
      {"small_threadgroup_x",
       [](DeviceCapabilities& d) { d.max_threads_per_threadgroup_x = 32; }},
      {"small_threadgroup_memory",
       [](DeviceCapabilities& d) { d.max_threadgroup_memory_length = 128; }},
  };
  for (const RejectCase& tc : cases) {
    SCOPED_TRACE(tc.name);
    DeviceCapabilities bad = valid;
    tc.mutate(bad);
    const auto r = metal::check_metal4_device_support(bad);
    ASSERT_FALSE(r);
    EXPECT_EQ(r.error().code, ErrorCode::kUnsupported);
  }

  // InstallationProfile persists and restores Metal 4 capability fields.
  const InstallationProfile expected_profile{.device = valid, .abi_version = 1};
  ASSERT_TRUE(record_installation_profile(store_, expected_profile));
  auto loaded = load_installation_profile(store_);
  ASSERT_TRUE(loaded);
  if (!loaded->has_value()) {
    GTEST_FAIL() << "installation profile not found";
  }
  const InstallationProfile& got = loaded->value();
  EXPECT_EQ(got, expected_profile);
}

// Contract: Production Metal 4 execution rejects a compatible BF16 Qwen3 model
// because later operations (such as layer 0 attention) are uncovered, and
// withholds any runnable LoadPlan or published active configuration.
TEST_F(PlannerTest, Metal4ProductionExecutionWithholdsIncompletePlan) {
  DeviceCapabilities m4_dev = device_;
  m4_dev.os_major_version = 26;
  m4_dev.os_minor_version = 1;
  m4_dev.supports_metal4 = true;
  m4_dev.apple_families = {9};
  m4_dev.max_threadgroup_memory_length = 32768;
  m4_dev.max_threads_per_threadgroup_x = 1024;
  m4_dev.max_threads_per_threadgroup_y = 1024;
  m4_dev.max_threads_per_threadgroup_z = 1024;

  testing::Qwen3Shape bf16_shape = shape_;
  bf16_shape.dtype = "BF16";
  const auto files = testing::qwen3_safetensors(bf16_shape);
  const models::ArtifactId bf16_id =
      testing::publish_files(store_, files).manifest().id;
  auto indexed = models::describe(store_, bf16_id, models::ParseLimits{});
  ASSERT_TRUE(indexed && indexed->inspection);
  auto bf16_model =
      models::AdapterRegistry::default_adapters().resolve(*indexed->inspection);
  ASSERT_TRUE(bf16_model) << bf16_model.error().detail;

  const auto metal_impl = metal::make_metal_execution();
  ASSERT_NE(metal_impl, nullptr);

  // Full-model Metal 4 execution covers a valid dense BF16 model and budgets
  // its FP32 retained-logits pool, handoff slots, and projection/sampling
  // scratch.
  const auto valid_req = metal_impl->requirements(*bf16_model, m4_dev);
  ASSERT_TRUE(valid_req) << valid_req.error().detail;
  if (!valid_req->retained_logits.has_value()) {
    FAIL() << "expected retained_logits requirement";
  }
  EXPECT_EQ(valid_req->retained_logits.value().encoding, Encoding::kF32);

  ReservationLedger ledger(8 * kGiB, 8 * kGiB);
  ExecutionRegistry metal_reg;
  metal_reg.add(metal_impl);
  const Assessment valid_a =
      assess(*bf16_model, m4_dev, metal_reg, settings(kGiB, 1, 64), ledger);
  ASSERT_EQ(valid_a.status, Assessment::Status::kEligible)
      << (valid_a.reasons.empty() ? "" : valid_a.reasons.front().message);
  if (!valid_a.plan.has_value()) {
    FAIL() << "expected eligible full-model plan";
  }
  EXPECT_GT(valid_a.plan.value().retained_logits_pool().slot_count, 0U);
  EXPECT_EQ(valid_a.plan.value().retained_logits_pool().encoding,
            Encoding::kF32);

  // Models requiring uncovered output-head operations (such as logit
  // soft-capping) remain honestly refused with kUnsupported and never publish
  // an incomplete plan.
  models::ResolvedModel unsupported_model = *bf16_model;
  unsupported_model.output.logit_softcapping = 30.0;
  const auto bad_req = metal_impl->requirements(unsupported_model, m4_dev);
  ASSERT_FALSE(bad_req);
  EXPECT_EQ(bad_req.error().code, ErrorCode::kUnsupported);

  const Assessment a = assess(unsupported_model, m4_dev, metal_reg,
                              settings(kGiB, 1, 64), ledger);
  EXPECT_EQ(a.status, Assessment::Status::kIneligible);
  EXPECT_FALSE(a.plan.has_value());
  ASSERT_FALSE(a.reasons.empty());
  EXPECT_EQ(a.reasons.front().code, ErrorCode::kUnsupported);

  // Configuration refuses to publish an incomplete production plan.
  const auto cfg = configure_model(store_, unsupported_model, m4_dev, metal_reg,
                                   settings(kGiB, 1, 64), std::stop_token{});
  EXPECT_FALSE(cfg);
  const auto readiness = inspect_configuration_readiness(
      store_, unsupported_model.artifact.manifest.id,
      unsupported_model.selection, m4_dev, &metal_reg);
  ASSERT_TRUE(readiness);
  EXPECT_EQ(readiness->status, ConfigurationReadiness::Status::kMissing);
}

#ifdef METALLM_DIAGNOSTICS
// Contract:
//  1. Tied vocabulary weights lower observable resident weight cost and allow
//     admission under a tight budget that rejects an untied model of the same
//     dimensions.
//  2. Fused SwiGLU reduces public scratch cost relative to separate gate/up
//     plus SwiGLU when both assessments succeed with real plans.
//  3. Scheduler-shaped vocabulary projection handoffs plan disjoint per-turn
//     `kHandoff` slots alongside `kProjectAndSample` projection storage and
//     refuse invalid option combinations.
TEST_F(PlannerTest, Metal4LinearSegmentPublicCostAndHandoffContracts) {
  DeviceCapabilities m4_dev = device_;
  m4_dev.os_major_version = 26;
  m4_dev.os_minor_version = 1;
  m4_dev.supports_metal4 = true;
  m4_dev.apple_families = {9};
  m4_dev.max_threadgroup_memory_length = 32768;
  m4_dev.max_threads_per_threadgroup_x = 1024;
  m4_dev.max_threads_per_threadgroup_y = 1024;
  m4_dev.max_threads_per_threadgroup_z = 1024;

  auto publish_qwen3 = [&](bool tied) -> models::ResolvedModel {
    testing::Qwen3Shape s;
    s.layers = 1;
    s.hidden = 128;
    s.query_heads = 2;
    s.key_value_heads = 2;
    s.head_dimension = 64;
    s.feed_forward = 256;
    s.vocabulary = 256;
    s.tied = tied;
    s.dtype = "BF16";
    const auto files = testing::qwen3_safetensors(s);
    const models::ArtifactId id =
        testing::publish_files(store_, files).manifest().id;
    auto indexed = models::describe(store_, id, models::ParseLimits{});
    EXPECT_TRUE(indexed && indexed->inspection);
    auto model = models::AdapterRegistry::default_adapters().resolve(
        *indexed->inspection);
    EXPECT_TRUE(model) << model.error().detail;
    return std::move(*model);
  };

  const models::ResolvedModel tied_model = publish_qwen3(/*tied=*/true);
  const models::ResolvedModel untied_model = publish_qwen3(/*tied=*/false);

  // 1. Tied vocabulary head lowers observable resident weight cost and fits
  // under a tight memory budget that rejects the untied equivalent.
  {
    metal::MetalExecutionOptions eo;
    eo.diagnostic_segment = metal::DiagnosticSegment::kQwen3TiedVocabulary;
    eo.external_input_rows = 32;
    eo.use_row_indices = true;
    ExecutionRegistry reg;
    reg.add(metal::make_metal_execution(eo));
    WorkloadSettings ws = settings(64ULL << 20U, 1, 64);
    ws.max_batch_tokens = 32;
    ws.ane_prefill = AnePrefillPolicy::kDisabled;
    ws.diagnostic_mode = true;

    const ReservationLedger generous(8 * kGiB, 8 * kGiB);
    const Assessment a_tied = assess(tied_model, m4_dev, reg, ws, generous);
    const Assessment a_untied = assess(untied_model, m4_dev, reg, ws, generous);
    ASSERT_EQ(a_tied.status, Assessment::Status::kEligible)
        << (a_tied.reasons.empty() ? "" : a_tied.reasons.front().message);
    ASSERT_TRUE(a_tied.plan.has_value());
    ASSERT_EQ(a_untied.status, Assessment::Status::kEligible)
        << (a_untied.reasons.empty() ? "" : a_untied.reasons.front().message);
    ASSERT_TRUE(a_untied.plan.has_value());
    if (!a_tied.plan.has_value() || !a_untied.plan.has_value()) {
      return;
    }

    const LoadPlan& tied_plan = *a_tied.plan;
    const LoadPlan& untied_plan = *a_untied.plan;
    const std::uint64_t tied_weights =
        tied_plan.estimate().source_weight_bytes +
        tied_plan.estimate().derived_weight_bytes;
    const std::uint64_t untied_weights =
        untied_plan.estimate().source_weight_bytes +
        untied_plan.estimate().derived_weight_bytes;
    EXPECT_LT(tied_weights, untied_weights);

    const std::uint64_t tight_unified = tied_plan.estimate().peak_bytes();
    const std::uint64_t tight_metal = tied_plan.estimate().metal_peak_bytes;
    const ReservationLedger tight(tight_unified, tight_metal);
    const Assessment a_tied_tight = assess(tied_model, m4_dev, reg, ws, tight);
    const Assessment a_untied_tight =
        assess(untied_model, m4_dev, reg, ws, tight);
    EXPECT_EQ(a_tied_tight.status, Assessment::Status::kEligible);
    EXPECT_EQ(a_untied_tight.status, Assessment::Status::kIneligible);
    EXPECT_FALSE(a_untied_tight.plan.has_value());
  }

  // 2. Fused SwiGLU reduces public scratch cost relative to separate
  // gate/up + SwiGLU after requiring successful plans for both paths.
  {
    const ReservationLedger ledger(8 * kGiB, 8 * kGiB);
    auto assess_segment = [&](metal::DiagnosticSegment seg) -> Assessment {
      metal::MetalExecutionOptions eo;
      eo.diagnostic_segment = seg;
      ExecutionRegistry reg;
      reg.add(metal::make_metal_execution(eo));
      WorkloadSettings ws = settings(64ULL << 20U, 1, 64);
      ws.max_batch_tokens = 64;
      ws.ane_prefill = AnePrefillPolicy::kDisabled;
      ws.diagnostic_mode = true;
      return assess(tied_model, m4_dev, reg, ws, ledger);
    };
    const Assessment a_sep = assess_segment(
        metal::DiagnosticSegment::kQwen3Layer0GateUpSeparateSwiGlu);
    const Assessment a_fused =
        assess_segment(metal::DiagnosticSegment::kQwen3Layer0GateUpFusedSwiGlu);
    ASSERT_EQ(a_sep.status, Assessment::Status::kEligible)
        << (a_sep.reasons.empty() ? "" : a_sep.reasons.front().message);
    ASSERT_TRUE(a_sep.plan.has_value());
    ASSERT_EQ(a_fused.status, Assessment::Status::kEligible)
        << (a_fused.reasons.empty() ? "" : a_fused.reasons.front().message);
    ASSERT_TRUE(a_fused.plan.has_value());
    if (!a_sep.plan.has_value() || !a_fused.plan.has_value()) {
      return;
    }
    EXPECT_GT(a_sep.plan->estimate().scratch_bytes,
              a_fused.plan->estimate().scratch_bytes);
  }

  // 3. Scheduler-shaped vocabulary handoff planning reserves disjoint per-turn
  // `kHandoff` slots and `kProjectAndSample` workspace, and rejects invalid
  // option combinations.
  {
    const ReservationLedger ledger(8 * kGiB, 8 * kGiB);
    metal::MetalExecutionOptions eo;
    eo.diagnostic_segment = metal::DiagnosticSegment::kQwen3TiedVocabulary;
    eo.use_handoff_leases = true;
    ExecutionRegistry reg;
    reg.add(metal::make_metal_execution(eo));
    WorkloadSettings ws = settings(64ULL << 20U, 2, 64);
    ws.max_batch_tokens = 8;
    ws.ane_prefill = AnePrefillPolicy::kDisabled;
    ws.diagnostic_mode = true;

    const Assessment a = assess(tied_model, m4_dev, reg, ws, ledger);
    ASSERT_EQ(a.status, Assessment::Status::kEligible)
        << (a.reasons.empty() ? "" : a.reasons.front().message);
    ASSERT_TRUE(a.plan.has_value());
    if (!a.plan.has_value()) {
      return;
    }

    std::vector<ScratchPlacement> handoffs;
    std::vector<ScratchPlacement> proj_outputs;
    for (const ScratchPlacement& p : a.plan->scratch_layout().placements) {
      if (p.target != ExecutionTarget::kMetal) {
        continue;
      }
      if (p.phase == ExecutionPhase::kHandoff &&
          p.role == ScratchBufferRole::kOutputHandoff) {
        handoffs.push_back(p);
      } else if (p.phase == ExecutionPhase::kProjectAndSample &&
                 p.role == ScratchBufferRole::kOutputHandoff) {
        proj_outputs.push_back(p);
      }
    }
    EXPECT_GE(handoffs.size(), 8U);
    EXPECT_GE(proj_outputs.size(), 1U);
    for (const ScratchPlacement& h : handoffs) {
      for (const ScratchPlacement& o : proj_outputs) {
        if (h.arena_id == o.arena_id) {
          const bool disjoint = (h.offset + h.size_bytes <= o.offset) ||
                                (o.offset + o.size_bytes <= h.offset);
          EXPECT_TRUE(disjoint)
              << "handoff slot must remain disjoint from projection output";
        }
      }
    }

    // Mutually exclusive `use_handoff_leases` + `use_row_indices` is refused.
    metal::MetalExecutionOptions bad_eo = eo;
    bad_eo.use_row_indices = true;
    ExecutionRegistry bad_reg;
    bad_reg.add(metal::make_metal_execution(bad_eo));
    const Assessment bad_a = assess(tied_model, m4_dev, bad_reg, ws, ledger);
    EXPECT_EQ(bad_a.status, Assessment::Status::kIneligible);
    EXPECT_FALSE(bad_a.plan.has_value());
  }
}
#endif  // METALLM_DIAGNOSTICS

// Contract: compiled PreparedStateLayout (aliases, restore rules, progress
// groups, digest) and block/retained-logits host sizing persist across reopen,
// reject incompatible model state layouts without supplying stale bindings,
// and recompute cleanly on capacity changes.
TEST_F(PlannerTest,
       PreparedStateLayoutPersistsAcrossReopenAndRejectsStateLayoutMismatch) {
  const models::ArtifactId id = model_->artifact.manifest.id;
  models::ModelCatalog catalog(store_,
                               models::AdapterRegistry::default_adapters(),
                               models::ParseLimits{});
  const ReservationLedger ledger(16 * kGiB, 8 * kGiB);

  const WorkloadSettings w1 = settings(2 * per_sequence(64), 2, 64);
  auto cfg1 = catalog.configure(id, models::ModelSelection{}, device_,
                                registry_, w1, std::stop_token{});
  ASSERT_TRUE(cfg1) << cfg1.error().detail;
  if (!cfg1->plan.has_value()) {
    GTEST_FAIL() << "missing configured ExecutionPlan";
  }
  const ExecutionPlan& p1 = *cfg1->plan;
  ASSERT_FALSE(p1.state_layout().owners.empty());
  EXPECT_NE(p1.state_layout().layout_digest, 0ULL);
  EXPECT_GT(p1.host_storage_spec().kv_block_tokens, 0U);

  // Reopen catalog on a fresh ModelStore and verify state_layout survives
  // identically through both ExecutionPlan and LoadPlan.
  {
    models::ModelStore fresh_store = testing::open_store(dir_.path());
    const models::ModelCatalog fresh_cat(
        fresh_store, models::AdapterRegistry::default_adapters(),
        models::ParseLimits{});
    auto loaded = fresh_cat.load_configuration(id, models::ModelSelection{},
                                               device_, registry_,
                                               /*allow_local_rebuild=*/false);
    ASSERT_TRUE(loaded) << loaded.error().detail;
    EXPECT_EQ(loaded->state_layout(), p1.state_layout());
    EXPECT_EQ(loaded->host_storage_spec().kv_block_tokens,
              p1.host_storage_spec().kv_block_tokens);

    auto assessed = fresh_cat.assess_configured(id, models::ModelSelection{},
                                                device_, registry_, ledger);
    ASSERT_TRUE(assessed) << assessed.error().detail;
    ASSERT_EQ(assessed->status, Assessment::Status::kEligible);
    if (!assessed->plan.has_value()) {
      GTEST_FAIL() << "missing assessed LoadPlan";
    }
    EXPECT_EQ(assessed->plan->state_layout(), p1.state_layout());
  }

  // Changing capacity produces a distinct plan_id with updated capacity and
  // retains valid prepared state layout.
  WorkloadSettings w2 = settings(3 * per_sequence(64), 3, 64);
  auto cfg2 = catalog.configure(id, models::ModelSelection{}, device_,
                                registry_, w2, std::stop_token{});
  ASSERT_TRUE(cfg2) << cfg2.error().detail;
  if (!cfg2->plan.has_value()) {
    GTEST_FAIL() << "missing reconfigured ExecutionPlan";
  }
  EXPECT_NE(cfg2->plan->plan_id(), p1.plan_id());
  EXPECT_EQ(cfg2->plan->effective_max_sequences(), 3U);
  EXPECT_EQ(cfg2->plan->state_layout(), p1.state_layout());

  // Verify Gemma 4 (sliding window + global KV + KV alias) and Qwen4 (sparse
  // fixed state + KV) produce distinct layouts with accurate restore rules and
  // alias binding.
  auto g4 = models::AdapterRegistry::default_adapters().resolve(
      testing::gemma4_full_schedule_description());
  ASSERT_TRUE(g4);
  models::ResolvedModel g4_aliased = *g4;
  ASSERT_FALSE(g4_aliased.state.empty());
  g4_aliased.state.push_back(models::StateSpec{
      .id = static_cast<std::uint32_t>(g4_aliased.state.size() + 10U),
      .component = models::ComponentKind::kTextDecoder,
      .layer = 99,
      .role = models::StateRole::kKeyValueCache,
      .reset = models::StateResetPolicy::kZeroFill,
      .reset_token_id = std::nullopt,
      .geometry = g4_aliased.state[0].geometry,
      .alias_of_state = g4_aliased.state[0].id});
  const PreparedStateLayout g4_layout =
      compile_prepared_state_layout(g4_aliased);
  EXPECT_NE(g4_layout.layout_digest, 0ULL);
  EXPECT_EQ(g4_layout.owners.size(), g4->state.size());
  bool g4_has_sliding = false;
  bool g4_has_alias = false;
  for (const auto& o : g4_layout.owners) {
    if (o.restore_rule == StateRestoreRule::kSlidingWindow) {
      g4_has_sliding = true;
      EXPECT_GT(o.window_tokens, 0U);
    }
    if (!o.alias_state_ids.empty()) {
      g4_has_alias = true;
    }
  }
  EXPECT_TRUE(g4_has_sliding);
  EXPECT_TRUE(g4_has_alias);

  auto q4 = models::AdapterRegistry::default_adapters().resolve(
      testing::qwen4_full_schedule_description());
  ASSERT_TRUE(q4);
  const PreparedStateLayout q4_layout = compile_prepared_state_layout(*q4);
  EXPECT_NE(q4_layout.layout_digest, g4_layout.layout_digest);
  bool q4_has_sparse = false;
  for (const auto& o : q4_layout.owners) {
    if (o.restore_rule == StateRestoreRule::kSparseCheckpoint) {
      q4_has_sparse = true;
    }
  }
  EXPECT_TRUE(q4_has_sparse);

  // Verify assessing a saved plan against a model with a different state
  // layout is rejected as ineligible (incompatible saved decision cannot
  // supply stale bindings).
  models::ResolvedModel mutated = *model_;
  mutated.state.push_back(
      models::StateSpec{.id = 999,
                        .component = models::ComponentKind::kTextDecoder,
                        .layer = 99,
                        .role = models::StateRole::kRecurrentMatrix,
                        .reset = models::StateResetPolicy::kZeroFill,
                        .reset_token_id = std::nullopt,
                        .geometry = models::FixedTensorState{{8, 8}, {}},
                        .alias_of_state = std::nullopt});
  const Assessment stale_assess =
      assess(p1, mutated, device_, registry_, ledger);
  EXPECT_EQ(stale_assess.status, Assessment::Status::kIneligible);
  EXPECT_FALSE(stale_assess.plan.has_value());
}

// The de23db3 writer configured this synthetic Qwen3 store using the same
// device and settings. A fixed URL served in memory keeps the artifact ID
// independent of the temporary directory. No network access is needed.
TEST_F(PlannerTest,
       StalePersistedPlanFormatVersionRejectedWithoutRunnableBindings) {
  const testing::TempDir stale_dir;
  std::filesystem::copy(std::filesystem::path(METALLM_FIXTURE_DIR) / "plan-v6",
                        stale_dir.path(),
                        std::filesystem::copy_options::recursive);

  models::ModelStore stale_store = testing::open_store(stale_dir.path());
  auto artifacts = stale_store.list();
  ASSERT_TRUE(artifacts) << artifacts.error().detail;
  ASSERT_EQ(artifacts->size(), 1U);
  const models::ArtifactId id = artifacts->front();

  models::ModelCatalog stale_cat(stale_store,
                                 models::AdapterRegistry::default_adapters(),
                                 models::ParseLimits{});
  const ReservationLedger ledger(16 * kGiB, 8 * kGiB);
  const WorkloadSettings ws = settings(2 * per_sequence(64), 2, 64);

  auto readiness = inspect_configuration_readiness(
      stale_store, id, models::ModelSelection{}, device_, &registry_);
  ASSERT_TRUE(readiness) << readiness.error().detail;
  EXPECT_EQ(readiness->status, ConfigurationReadiness::Status::kIncompatible);

  auto loaded_stale = stale_cat.load_configuration(id, models::ModelSelection{},
                                                   device_, registry_, false);
  ASSERT_FALSE(loaded_stale.has_value());
  EXPECT_EQ(loaded_stale.error().code, ErrorCode::kInconsistent);

  auto assessed_stale = stale_cat.assess_configured(
      id, models::ModelSelection{}, device_, registry_, ledger);
  ASSERT_FALSE(assessed_stale.has_value());
  EXPECT_EQ(assessed_stale.error().code, ErrorCode::kInconsistent);

  auto rebuilt = stale_cat.configure(id, models::ModelSelection{}, device_,
                                     registry_, ws, std::stop_token{});
  ASSERT_TRUE(rebuilt) << rebuilt.error().detail;
  EXPECT_TRUE(rebuilt->plan.has_value());

  models::ModelStore reopened_store = testing::open_store(stale_dir.path());
  const models::ModelCatalog reopened_cat(
      reopened_store, models::AdapterRegistry::default_adapters(),
      models::ParseLimits{});
  auto loaded_cur = reopened_cat.load_configuration(
      id, models::ModelSelection{}, device_, registry_, false);
  ASSERT_TRUE(loaded_cur) << loaded_cur.error().detail;

  auto assessed_cur = reopened_cat.assess_configured(
      id, models::ModelSelection{}, device_, registry_, ledger);
  ASSERT_TRUE(assessed_cur) << assessed_cur.error().detail;
  EXPECT_EQ(assessed_cur->status, Assessment::Status::kEligible);
  EXPECT_TRUE(assessed_cur->plan.has_value());
}

// Contract: backend-declared persistent retained-logits pools are sized from
// prepared vocabulary, encoding, alignment, and remaining cache budget,
// charged once in state/steady estimates, persisted cleanly across reopen,
// omitted safely when budget leaves no room, and rejected on invalid alignment.
TEST_F(PlannerTest,
       RetainedLogitsPoolBudgetsOncePersistsAndGatesTightCapacity) {
  const models::ArtifactId id = model_->artifact.manifest.id;
  const ReservationLedger ledger(16 * kGiB, 8 * kGiB);

  testing::TestOnlyExecution::Options opts;
  opts.retained_logits = RetainedLogitsRequirement{
      .encoding = Encoding::kF16, .alignment = 256, .max_slots = 4};
  ExecutionRegistry logits_reg;
  logits_reg.add(std::make_shared<testing::TestOnlyExecution>(opts));

  const std::uint64_t expected_stride =
      ((model_->vocabulary_size * 2ULL) + 255ULL) & ~255ULL;
  const std::uint64_t expected_pool_bytes = expected_stride * 4ULL;
  ASSERT_GT(expected_pool_bytes, 0ULL);

  // Generous cache budget fits both 2 sequences of KV state AND all 4 retained
  // logits slots, charged exactly once.
  const WorkloadSettings ws_room =
      settings(2 * per_sequence(64) + expected_pool_bytes + 4096ULL, 2, 64);
  models::ModelCatalog catalog(store_,
                               models::AdapterRegistry::default_adapters(),
                               models::ParseLimits{});
  auto cfg = catalog.configure(id, models::ModelSelection{}, device_,
                               logits_reg, ws_room, std::stop_token{});
  ASSERT_TRUE(cfg) << cfg.error().detail;
  if (!cfg->plan.has_value()) {
    GTEST_FAIL() << "missing retained-logits ExecutionPlan";
  }
  const ExecutionPlan& ep = *cfg->plan;
  EXPECT_EQ(ep.retained_logits_pool().slot_count, 4U);
  EXPECT_EQ(ep.retained_logits_pool().vocab_size, model_->vocabulary_size);
  EXPECT_EQ(ep.retained_logits_pool().row_stride_bytes, expected_stride);
  EXPECT_EQ(ep.retained_logits_pool().total_bytes, expected_pool_bytes);
  EXPECT_EQ(ep.retained_logits_pool().alignment, 256U);
  EXPECT_EQ(ep.retained_logits_pool().encoding, Encoding::kF16);
  EXPECT_EQ(ep.host_storage_spec().max_retained_logits_slots, 4U);

  std::uint64_t owners_bytes = 0;
  for (const StateOwnerRange& r : ep.state_owner_ranges()) {
    owners_bytes += r.total_bytes;
    EXPECT_GT(r.block_tokens, 0U);
    EXPECT_GT(r.block_stride_bytes, 0U);
    EXPECT_GT(r.block_count, 0U);
  }

  // Reopen on fresh store and verify pool spec, block geometry, and single
  // byte charge survive identically.
  {
    models::ModelStore fresh_store = testing::open_store(dir_.path());
    const models::ModelCatalog fresh_cat(
        fresh_store, models::AdapterRegistry::default_adapters(),
        models::ParseLimits{});
    auto loaded = fresh_cat.load_configuration(id, models::ModelSelection{},
                                               device_, logits_reg,
                                               /*allow_local_rebuild=*/false);
    ASSERT_TRUE(loaded) << loaded.error().detail;
    EXPECT_EQ(loaded->retained_logits_pool(), ep.retained_logits_pool());
    EXPECT_EQ(loaded->state_owner_ranges(), ep.state_owner_ranges());

    auto assessed = fresh_cat.assess_configured(id, models::ModelSelection{},
                                                device_, logits_reg, ledger);
    ASSERT_TRUE(assessed) << assessed.error().detail;
    ASSERT_EQ(assessed->status, Assessment::Status::kEligible);
    if (!assessed->plan.has_value() || !assessed->estimate.has_value()) {
      GTEST_FAIL() << "missing assessed LoadPlan or estimate";
    }
    EXPECT_EQ(assessed->plan->retained_logits_pool(),
              ep.retained_logits_pool());
    EXPECT_EQ(assessed->estimate->state_bytes,
              owners_bytes + expected_pool_bytes);
    EXPECT_LE(assessed->estimate->state_bytes, ws_room.cache_budget_bytes);
  }

  // Tight cache budget fits 1 sequence of KV state with zero remaining room
  // for retained logits -> pool gracefully sizes to 0 slots while staying
  // eligible.
  const WorkloadSettings ws_tight = settings(per_sequence(64), 1, 64);
  const Assessment tight_a =
      assess(*model_, device_, logits_reg, ws_tight, ledger);
  ASSERT_EQ(tight_a.status, Assessment::Status::kEligible);
  if (!tight_a.plan.has_value()) {
    GTEST_FAIL() << "missing tight-budget LoadPlan";
  }
  EXPECT_EQ(tight_a.plan->retained_logits_pool().slot_count, 0U);
  EXPECT_EQ(tight_a.plan->retained_logits_pool().total_bytes, 0U);
  EXPECT_EQ(tight_a.plan->host_storage_spec().max_retained_logits_slots, 0U);

  // Invalid non-power-of-two alignment is rejected cleanly.
  testing::TestOnlyExecution::Options bad_opts;
  bad_opts.retained_logits = RetainedLogitsRequirement{
      .encoding = Encoding::kF16, .alignment = 192, .max_slots = 2};
  ExecutionRegistry bad_reg;
  bad_reg.add(std::make_shared<testing::TestOnlyExecution>(bad_opts));
  const Assessment bad_a = assess(*model_, device_, bad_reg, ws_room, ledger);
  EXPECT_EQ(bad_a.status, Assessment::Status::kIneligible);
}

// Contract: unified CachePoolGeometry across Qwen3-0.6B geometry, Gemma 4
// hybrid global + sliding window + shared-KV alias, and Qwen4 MoE full KV +
// 4:1 compressed index + explicit GPU checkpoint slots independent of
// max_cache_entries.
TEST_F(PlannerTest,
       CommonCacheGeometryAllThreeModelFamiliesWrapMathAndExplicitCheckpoints) {
  constexpr std::uint64_t kMiB = 1ULL << 20;
  const ReservationLedger ledger(64 * kGiB, 32 * kGiB);

  // Checked sliding-window peak wrap capacity helper.
  EXPECT_EQ(checked_peak_window_pages(1024, 1024, 0, 16), 64ULL);
  EXPECT_EQ(checked_peak_window_pages(1025, 1024, 0, 16), 65ULL);
  EXPECT_EQ(checked_peak_window_pages(1281, 1024, 256, 16), 81ULL);
  EXPECT_EQ(checked_peak_window_pages(9, 8, 0, 4), 3ULL);

  // 1. Qwen3-0.6B geometry: 28 layers, 8 KV heads, 128 head dim, FP16, B=16.
  //    56 separate token-major FP16 K/V planes; 4-row tail = 448 KiB.
  {
    models::ResolvedModel q3_06b = *model_;
    q3_06b.max_context = 4096;
    q3_06b.state.clear();
    for (std::uint32_t layer = 0; layer < 28U; ++layer) {
      models::StateSpec st{};
      st.id = layer;
      st.layer = layer;
      st.role = model_->state.front().role;
      models::FullHistoryKvState kv{};
      kv.key_value_heads = 8;
      kv.key_dimension = 128;
      kv.value_dimension = 128;
      st.geometry = kv;
      q3_06b.state.push_back(std::move(st));
    }
    WorkloadSettings ws = settings(512 * kMiB, 2, 1024);
    ws.extra_paged_cache_pages = 32;
    const Assessment metal_a = assess(q3_06b, device_, registry_, ws, ledger);
    ASSERT_EQ(metal_a.status, Assessment::Status::kEligible);
    ASSERT_TRUE(metal_a.plan.has_value());
    const CachePoolGeometry& cg = metal_a.plan->cache_geometry();
    EXPECT_EQ(cg.logical_page_tokens, 16U);
    EXPECT_EQ(cg.vm_page_size, device_.page_size);
    EXPECT_EQ(cg.physical_groups.size(), 1U);
    EXPECT_EQ(cg.planes.size(), 56U);
    EXPECT_FALSE(cg.supports_direct_ane_kv);

    std::uint64_t tail4_bytes = 0;
    for (const CachePlaneSpec& pl : cg.planes) {
      EXPECT_EQ(pl.order, CachePlaneOrder::kPageTokenHeadChannel);
      EXPECT_EQ(pl.access, CacheStorageAccess::kPrivateGpu);
      EXPECT_EQ(pl.encoding, Encoding::kF16);
      EXPECT_EQ(pl.logical_page_tokens, 16U);
      EXPECT_EQ(pl.rows_per_page, 16U);
      EXPECT_EQ(pl.token_to_row_divisor, 1U);
      EXPECT_EQ(pl.row_stride_bytes, 2048ULL);
      EXPECT_EQ(pl.page_or_slot_stride_bytes, 32768ULL);
      EXPECT_FALSE(pl.direct_ane_compatible);
      tail4_bytes += 4ULL * pl.row_stride_bytes;
    }
    EXPECT_EQ(tail4_bytes, 448ULL * 1024ULL);

    // With ANE direct FP16 capability enabled, planes switch to kSharedCpuGpu
    // and direct_ane_compatible == true without changing logical page length.
    testing::TestOnlyExecution::Options ane_opt;
    AnePrefillCapability ane_cap{};
    ane_cap.full_graph_coverage = true;
    ane_cap.exports_all_state_to_metal = true;
    ane_cap.exports_final_normalized_row = true;
    ane_cap.masks_last_chunk_padding = true;
    ane_cap.imports_prefix_from_metal = false;
    ane_cap.direct_shared_backing = true;
    ane_cap.supports_staged_transfer = true;
    ane_cap.kv_output_encoding = Encoding::kF16;
    ane_cap.kv_output_alignment = 256;
    ane_cap.max_chunk_tokens = 256;
    ane_cap.max_concurrent_predictions = 1;
    ane_cap.supports_overlap_with_decode = true;
    MeasuredPlacementEvidence ev{};
    ev.prefers_ane_fresh = true;
    ev.min_overlap_prompt_tokens = 64;
    ev.max_overlap_prompt_tokens = 1024;
    ane_cap.measured_evidence = ev;
    ane_opt.ane_capability = std::move(ane_cap);
    ExecutionRegistry ane_reg;
    ane_reg.add(std::make_shared<testing::TestOnlyExecution>(ane_opt));
    WorkloadSettings ws_ane = ws;
    ws_ane.ane_prefill = AnePrefillPolicy::kEnabled;
    const Assessment ane_a = assess(q3_06b, device_, ane_reg, ws_ane, ledger);
    ASSERT_EQ(ane_a.status, Assessment::Status::kEligible);
    ASSERT_TRUE(ane_a.plan.has_value());
    const CachePoolGeometry& ane_cg = ane_a.plan->cache_geometry();
    EXPECT_TRUE(ane_cg.supports_direct_ane_kv);
    EXPECT_EQ(ane_cg.planes.size(), 56U);
    for (const CachePlaneSpec& pl : ane_cg.planes) {
      EXPECT_EQ(pl.access, CacheStorageAccess::kSharedCpuGpu);
      EXPECT_TRUE(pl.direct_ane_compatible);
    }
    EXPECT_GT(ane_cg.transfer_resources.staging_slot_count, 0U);
    EXPECT_GT(ane_cg.transfer_resources.staging_bytes_per_slot, 0ULL);
    EXPECT_GT(ane_cg.transfer_resources.command_slot_count, 0U);
    EXPECT_EQ(ane_a.plan->estimate().cache_transfer_bytes,
              ane_cg.transfer_resources.dedicated_buffer_bytes);

    // Staged ANE 32 MiB plan reuses planned kStaging scratch rather than
    // double-charging staging in `cache_transfer_bytes`.
    testing::TestOnlyExecution::Options staged_opt;
    AnePrefillCapability staged_cap{};
    staged_cap.full_graph_coverage = true;
    staged_cap.exports_all_state_to_metal = true;
    staged_cap.exports_final_normalized_row = true;
    staged_cap.masks_last_chunk_padding = true;
    staged_cap.imports_prefix_from_metal = false;
    staged_cap.direct_shared_backing = false;
    staged_cap.supports_staged_transfer = true;
    staged_cap.kv_output_encoding = Encoding::kF16;
    staged_cap.kv_output_alignment = 256;
    staged_cap.max_chunk_tokens = 256;
    staged_cap.max_concurrent_predictions = 1;
    staged_cap.handoff_staging_bytes = 32ULL * kMiB;
    staged_cap.supports_overlap_with_decode = true;
    staged_cap.measured_evidence = ev;
    staged_opt.ane_capability = std::move(staged_cap);
    ExecutionRegistry staged_reg;
    staged_reg.add(std::make_shared<testing::TestOnlyExecution>(staged_opt));
    const Assessment staged_a =
        assess(q3_06b, device_, staged_reg, ws_ane, ledger);
    ASSERT_EQ(staged_a.status, Assessment::Status::kEligible);
    ASSERT_TRUE(staged_a.plan.has_value());
    const auto& staged_tr = staged_a.plan->cache_geometry().transfer_resources;
    EXPECT_TRUE(staged_tr.uses_planned_scratch_staging);
    EXPECT_GE(staged_tr.staging_bytes_per_slot, 32ULL * kMiB);
    EXPECT_EQ(staged_a.plan->estimate().cache_transfer_bytes,
              staged_tr.dedicated_buffer_bytes);
    EXPECT_LT(staged_tr.dedicated_buffer_bytes, 32ULL * kMiB);
  }

  // 2. Gemma 4 hybrid geometry: global KV + sliding 1024 KV + shared-KV alias
  //    counted once across planes and pool bytes.
  {
    auto g4 = models::AdapterRegistry::default_adapters().resolve(
        testing::gemma4_full_schedule_description());
    ASSERT_TRUE(g4) << g4.error().detail;
    g4->max_context = 4096;
    for (auto& st : g4->state) {
      if (auto* sw = std::get_if<models::SlidingWindowKvState>(&st.geometry)) {
        sw->window_tokens = 1024;
      }
    }
    // Add one explicit shared-KV semantic alias (Gemma 4 shared KV layer) so
    // we verify alias collapse charges its planes and pool bytes only once.
    std::optional<std::uint32_t> first_global_id;
    std::uint32_t max_state_id = 0;
    for (const auto& st : g4->state) {
      max_state_id = std::max(max_state_id, st.id);
      if (!first_global_id.has_value() &&
          std::holds_alternative<models::FullHistoryKvState>(st.geometry)) {
        first_global_id = st.id;
      }
    }
    ASSERT_TRUE(first_global_id.has_value());
    models::StateSpec shared_alias;
    for (const auto& st : g4->state) {
      if (st.id == *first_global_id) {
        shared_alias = st;
        break;
      }
    }
    shared_alias.id = max_state_id + 1U;
    shared_alias.alias_of_state = first_global_id;
    g4->state.push_back(shared_alias);

    std::size_t non_alias_kv = 0;
    bool has_alias = false;
    for (const auto& st : g4->state) {
      if (st.alias_of_state.has_value()) {
        has_alias = true;
      } else if (std::holds_alternative<models::FullHistoryKvState>(
                     st.geometry) ||
                 std::holds_alternative<models::SlidingWindowKvState>(
                     st.geometry)) {
        ++non_alias_kv;
      }
    }
    EXPECT_TRUE(has_alias);

    WorkloadSettings ws = settings(512 * kMiB, 2, 1025);
    ws.max_batch_tokens = 256;
    const Assessment g4_a = assess(*g4, device_, registry_, ws, ledger);
    ASSERT_EQ(g4_a.status, Assessment::Status::kEligible);
    ASSERT_TRUE(g4_a.plan.has_value());
    const CachePoolGeometry& cg = g4_a.plan->cache_geometry();
    std::size_t kv_planes = 0;
    const PhysicalStateGroup* global_grp = nullptr;
    const PhysicalStateGroup* sliding_grp = nullptr;
    for (const PhysicalStateGroup& g : cg.physical_groups) {
      if (g.kind == CachePhysicalGroupKind::kFullHistoryPages) {
        global_grp = &g;
      } else if (g.kind == CachePhysicalGroupKind::kSlidingWindowPages) {
        sliding_grp = &g;
      }
    }
    for (const CachePlaneSpec& p : cg.planes) {
      if (p.kind == CachePlaneKind::kKey || p.kind == CachePlaneKind::kValue) {
        ++kv_planes;
      }
    }
    ASSERT_NE(global_grp, nullptr);
    ASSERT_NE(sliding_grp, nullptr);
    EXPECT_NE(global_grp->group_id, sliding_grp->group_id);
    // Alias owners are collapsed: exactly 2 planes (K+V) per non-alias KV
    // owner.
    EXPECT_EQ(kv_planes, non_alias_kv * 2U);
    EXPECT_EQ(sliding_grp->window_tokens, 1024ULL);
    // At context 1025 with overlap, sliding min_live_per_sequence >= 65.
    EXPECT_GE(sliding_grp->min_live_per_sequence, 65U);
  }

  // 3. Qwen4 MoE hybrid: full KV + 4:1 compressed index share kFullHistoryPages
  //    physical group; fixed checkpoints funded explicitly by
  //    gpu_retained_checkpoint_slots and NOT by max_cache_entries.
  {
    auto q4 = models::AdapterRegistry::default_adapters().resolve(
        testing::qwen4_full_schedule_description());
    ASSERT_TRUE(q4) << q4.error().detail;

    WorkloadSettings ws0 = settings(512 * kMiB, 2, 256);
    ws0.max_cache_entries = 16;
    ws0.gpu_retained_checkpoint_slots = 0;
    const Assessment a0 = assess(*q4, device_, registry_, ws0, ledger);
    ASSERT_EQ(a0.status, Assessment::Status::kEligible);
    ASSERT_TRUE(a0.plan.has_value());

    WorkloadSettings ws_entries = ws0;
    ws_entries.max_cache_entries = 256;
    const Assessment a_entries =
        assess(*q4, device_, registry_, ws_entries, ledger);
    ASSERT_EQ(a_entries.status, Assessment::Status::kEligible);
    ASSERT_TRUE(a_entries.plan.has_value());

    WorkloadSettings ws_ckpt = ws0;
    ws_ckpt.gpu_retained_checkpoint_slots = 4;
    const Assessment a_ckpt = assess(*q4, device_, registry_, ws_ckpt, ledger);
    ASSERT_EQ(a_ckpt.status, Assessment::Status::kEligible);
    ASSERT_TRUE(a_ckpt.plan.has_value());

    auto find_fixed =
        [](const CachePoolGeometry& cg) -> const PhysicalStateGroup* {
      for (const auto& g : cg.physical_groups) {
        if (g.kind == CachePhysicalGroupKind::kFixedCheckpointSlots) {
          return &g;
        }
      }
      return nullptr;
    };
    const auto* f0 = find_fixed(a0.plan->cache_geometry());
    const auto* f_entries = find_fixed(a_entries.plan->cache_geometry());
    const auto* f_ckpt = find_fixed(a_ckpt.plan->cache_geometry());
    ASSERT_NE(f0, nullptr);
    ASSERT_NE(f_entries, nullptr);
    ASSERT_NE(f_ckpt, nullptr);

    // Changing max_cache_entries must NOT fund extra GPU checkpoint slots.
    EXPECT_EQ(f0->working_slot_count, 2U);
    EXPECT_EQ(f0->retained_checkpoint_slot_count, 0U);
    EXPECT_EQ(f0->capacity_count, 2U);
    EXPECT_EQ(f_entries->capacity_count, f0->capacity_count);
    EXPECT_EQ(a_entries.plan->cache_geometry().total_retained_checkpoint_bytes,
              0ULL);

    // Explicit gpu_retained_checkpoint_slots=4 funds exactly 4 GPU checkpoint
    // slots (2 working + 4 retained = 6 total).
    EXPECT_EQ(f_ckpt->working_slot_count, 2U);
    EXPECT_EQ(f_ckpt->retained_checkpoint_slot_count, 4U);
    EXPECT_EQ(f_ckpt->capacity_count, 6U);
    EXPECT_GT(a_ckpt.plan->cache_geometry().total_retained_checkpoint_bytes,
              0ULL);

    // Full-history KV and 4:1 compressed index share the same kFullHistoryPages
    // physical group.
    std::optional<std::uint32_t> kv_gid;
    std::optional<std::uint32_t> idx_gid;
    for (const CachePlaneSpec& p : a_ckpt.plan->cache_geometry().planes) {
      if (p.kind == CachePlaneKind::kKey) {
        kv_gid = p.physical_group_id;
      } else if (p.kind == CachePlaneKind::kCompressedIndexKey) {
        idx_gid = p.physical_group_id;
        EXPECT_EQ(p.token_to_row_divisor, 4U);
        EXPECT_EQ(p.rows_per_page, 4U);
      }
    }
    ASSERT_TRUE(kv_gid.has_value());
    ASSERT_TRUE(idx_gid.has_value());
    EXPECT_EQ(*kv_gid, *idx_gid);
  }
}

// Contract: format v9 persists and reloads CachePoolGeometry identically,
// rejects authentic previous-writer plan-v8 stores until reconfigured, and
// changes PreparedStateLayout::layout_digest on structural geometry changes
// while preserving PreparedStateLayout across worker_limit capacity resizing.
TEST_F(PlannerTest,
       FormatV9CacheGeometryPersistsRejectsPlanV8AndDigestsStructuralChanges) {
  constexpr std::uint64_t kMiB = 1ULL << 20;
  const ReservationLedger ledger(16 * kGiB, 8 * kGiB);

  // 1. Authentic previous-writer v8 store fixture rejected until reconfigured.
  {
    const testing::TempDir v8_dir;
    std::filesystem::copy(
        std::filesystem::path(METALLM_FIXTURE_DIR) / "plan-v8", v8_dir.path(),
        std::filesystem::copy_options::recursive);
    models::ModelStore v8_store = testing::open_store(v8_dir.path());
    auto arts = v8_store.list();
    ASSERT_TRUE(arts && arts->size() == 1U);
    const models::ArtifactId id = arts->front();
    models::ModelCatalog v8_cat(v8_store,
                                models::AdapterRegistry::default_adapters(),
                                models::ParseLimits{});
    auto readiness = inspect_configuration_readiness(
        v8_store, id, models::ModelSelection{}, device_, &registry_);
    ASSERT_TRUE(readiness) << readiness.error().detail;
    EXPECT_EQ(readiness->status, ConfigurationReadiness::Status::kIncompatible);

    auto loaded_stale = v8_cat.load_configuration(id, models::ModelSelection{},
                                                  device_, registry_, false);
    ASSERT_FALSE(loaded_stale.has_value());
    EXPECT_EQ(loaded_stale.error().code, ErrorCode::kInconsistent);

    WorkloadSettings ws = settings(64 * kMiB, 2, 64);
    ws.gpu_retained_checkpoint_slots = 2;
    ws.extra_paged_cache_pages = 8;
    auto rebuilt = v8_cat.configure(id, models::ModelSelection{}, device_,
                                    registry_, ws, std::stop_token{});
    if (!rebuilt || !rebuilt->plan.has_value()) {
      FAIL() << (rebuilt ? "missing rebuilt plan" : rebuilt.error().detail);
      return;
    }
    const ExecutionPlan& rebuilt_plan = *rebuilt->plan;

    models::ModelStore reopened = testing::open_store(v8_dir.path());
    const models::ModelCatalog reopened_cat(
        reopened, models::AdapterRegistry::default_adapters(),
        models::ParseLimits{});
    auto reloaded = reopened_cat.load_configuration(
        id, models::ModelSelection{}, device_, registry_, false);
    ASSERT_TRUE(reloaded) << reloaded.error().detail;
    EXPECT_EQ(reloaded->cache_geometry(), rebuilt_plan.cache_geometry());
    EXPECT_EQ(reloaded->settings().gpu_retained_checkpoint_slots, 2U);
    EXPECT_EQ(reloaded->settings().extra_paged_cache_pages, 8U);
  }

  // 2. Structural digest changes vs capacity resize invariance.
  const WorkloadSettings ws_2 = settings(64 * kMiB, 2, 64);
  const WorkloadSettings ws_4 = settings(128 * kMiB, 4, 64);
  const Assessment a_w2 = assess(*model_, device_, registry_, ws_2, ledger);
  const Assessment a_w4 = assess(*model_, device_, registry_, ws_4, ledger);
  ASSERT_EQ(a_w2.status, Assessment::Status::kEligible);
  ASSERT_EQ(a_w4.status, Assessment::Status::kEligible);
  if (!a_w2.plan.has_value() || !a_w4.plan.has_value()) {
    FAIL() << "expected eligible plans for resize invariance check";
    return;
  }
  const LoadPlan& plan_w2 = *a_w2.plan;
  const LoadPlan& plan_w4 = *a_w4.plan;
  EXPECT_EQ(plan_w2.state_layout(), plan_w4.state_layout());
  EXPECT_NE(plan_w2.cache_geometry(), plan_w4.cache_geometry());

  // Changing encoding (F16 -> BF16) changes structural layout_digest.
  testing::TestOnlyExecution::Options bf16_opt;
  bf16_opt.state_builder = [](const models::ResolvedModel& m) {
    std::vector<StateRequirement> reqs;
    for (const auto& st : m.state) {
      StateRequirement r{};
      r.state_id = st.id;
      r.owner_id = st.alias_of_state.value_or(st.id);
      r.alias_of_state_id = st.alias_of_state;
      r.encoding = Encoding::kBF16;
      r.alignment = 256;
      if (const auto* kv =
              std::get_if<models::FullHistoryKvState>(&st.geometry)) {
        const std::uint64_t row_bytes =
            static_cast<std::uint64_t>(kv->key_value_heads) *
            static_cast<std::uint64_t>(kv->key_dimension +
                                       kv->value_dimension) *
            2ULL;
        r.retention = FullHistoryStateAllocation{
            .bytes_per_block = row_bytes * 16ULL, .block_tokens = 16};
      }
      reqs.push_back(r);
    }
    return reqs;
  };
  ExecutionRegistry bf16_reg;
  bf16_reg.add(std::make_shared<testing::TestOnlyExecution>(bf16_opt));
  const Assessment a_bf16 = assess(*model_, device_, bf16_reg, ws_2, ledger);
  ASSERT_EQ(a_bf16.status, Assessment::Status::kEligible);
  if (!a_bf16.plan.has_value()) {
    FAIL() << "expected eligible BF16 plan";
    return;
  }
  EXPECT_NE(plan_w2.state_layout().layout_digest,
            a_bf16.plan->state_layout().layout_digest);

  // Changing storage access (kPrivateGpu -> kSharedCpuGpu) changes digest.
  testing::TestOnlyExecution::Options shared_opt;
  AnePrefillCapability shared_cap{};
  shared_cap.full_graph_coverage = true;
  shared_cap.exports_all_state_to_metal = true;
  shared_cap.exports_final_normalized_row = true;
  shared_cap.masks_last_chunk_padding = true;
  shared_cap.direct_shared_backing = true;
  shared_cap.kv_output_encoding = Encoding::kF16;
  shared_cap.max_chunk_tokens = 64;
  shared_cap.supports_overlap_with_decode = true;
  MeasuredPlacementEvidence shared_ev{};
  shared_ev.prefers_ane_fresh = true;
  shared_cap.measured_evidence = shared_ev;
  shared_opt.ane_capability = std::move(shared_cap);
  ExecutionRegistry shared_reg;
  shared_reg.add(std::make_shared<testing::TestOnlyExecution>(shared_opt));
  WorkloadSettings ws_shared = ws_2;
  ws_shared.ane_prefill = AnePrefillPolicy::kEnabled;
  const Assessment a_shared =
      assess(*model_, device_, shared_reg, ws_shared, ledger);
  ASSERT_EQ(a_shared.status, Assessment::Status::kEligible);
  if (!a_shared.plan.has_value()) {
    FAIL() << "expected eligible shared ANE plan";
    return;
  }
  EXPECT_NE(plan_w2.state_layout().layout_digest,
            a_shared.plan->state_layout().layout_digest);
}

TEST_F(PlannerTest,
       StagedSplitSlotFeasibilityAndMultiRowBatchTransferBudgeting) {
  constexpr std::uint64_t kMiB = 1ULL << 20;
  ReservationLedger ledger(32 * kGiB, 16 * kGiB);

  // 1. Qwen3-0.6B geometry (56 FP16 planes -> 28 MiB per 256-row chunk):
  //    32 MiB handoff staging with 1 slot fits (32 MiB >= 28 MiB); splitting
  //    32 MiB across 2 slots (16 MiB/slot) is infeasible and must be
  //    disqualified during planning rather than advertising an impossible
  //    route.
  models::ResolvedModel q3 = *model_;
  q3.max_context = 512;
  q3.hidden_size = 1024;
  q3.state.clear();
  for (std::uint32_t layer = 0; layer < 28U; ++layer) {
    models::StateSpec st{};
    st.id = layer + 1U;
    st.layer = layer;
    st.role = models::StateRole::kKeyValueCache;
    st.geometry = models::FullHistoryKvState{
        .key_value_heads = 8,
        .key_dimension = 128,
        .value_dimension = 128,
        .distinct_k_and_v = true,
    };
    q3.state.push_back(std::move(st));
  }

  auto make_staged_reg = [](std::uint32_t slots) {
    testing::TestOnlyExecution::Options opt;
    AnePrefillCapability cap{};
    cap.full_graph_coverage = true;
    cap.exports_all_state_to_metal = true;
    cap.exports_final_normalized_row = true;
    cap.masks_last_chunk_padding = true;
    cap.direct_shared_backing = false;
    cap.supports_staged_transfer = true;
    cap.handoff_staging_bytes = 32 * kMiB;
    cap.staging_slots = slots;
    cap.kv_output_encoding = Encoding::kF16;
    cap.kv_output_alignment = 256;
    cap.max_chunk_tokens = 256;
    cap.max_concurrent_predictions = 1;
    cap.supports_overlap_with_decode = true;
    MeasuredPlacementEvidence ev{};
    ev.prefers_ane_fresh = true;
    cap.measured_evidence = ev;
    opt.ane_capability = std::move(cap);
    ExecutionRegistry reg;
    reg.add(std::make_shared<testing::TestOnlyExecution>(opt));
    return reg;
  };

  WorkloadSettings ws_en = settings(256 * kMiB, 2, 512);
  ws_en.max_batch_tokens = 256;
  ws_en.ane_prefill = AnePrefillPolicy::kEnabled;

  // Single 32 MiB slot qualifies and reuses planned scratch staging.
  const ExecutionRegistry reg_s1 = make_staged_reg(1U);
  const Assessment a_s1 = assess(q3, device_, reg_s1, ws_en, ledger);
  ASSERT_EQ(a_s1.status, Assessment::Status::kEligible);
  if (!a_s1.plan.has_value()) {
    FAIL() << "expected eligible single-slot 32 MiB staged plan";
    return;
  }
  const LoadPlan& plan_s1 = *a_s1.plan;
  EXPECT_TRUE(plan_s1.cache_geometry().supports_staged_ane_kv);
  EXPECT_TRUE(
      plan_s1.cache_geometry().transfer_resources.uses_planned_scratch_staging);
  EXPECT_GE(plan_s1.cache_geometry().transfer_resources.staging_bytes_per_slot,
            56ULL * 256ULL * 2048ULL);

  // Split 2x16 MiB slots cannot hold a 28 MiB chunk -> kEnabled is ineligible.
  const ExecutionRegistry reg_s2 = make_staged_reg(2U);
  const Assessment a_s2_en = assess(q3, device_, reg_s2, ws_en, ledger);
  EXPECT_EQ(a_s2_en.status, Assessment::Status::kIneligible);
  EXPECT_FALSE(a_s2_en.plan.has_value());

  // Under kAuto, split 2x16 MiB slots fall back cleanly to Metal without
  // advertising staged ANE KV, and budget full dedicated staging.
  WorkloadSettings ws_auto = ws_en;
  ws_auto.ane_prefill = AnePrefillPolicy::kAuto;
  const Assessment a_s2_auto = assess(q3, device_, reg_s2, ws_auto, ledger);
  ASSERT_EQ(a_s2_auto.status, Assessment::Status::kEligible);
  if (!a_s2_auto.plan.has_value()) {
    FAIL() << "expected eligible Metal fallback plan under kAuto";
    return;
  }
  const LoadPlan& plan_s2_auto = *a_s2_auto.plan;
  EXPECT_EQ(plan_s2_auto.prefill_preview().selected_fresh_target,
            ExecutionTarget::kMetal);
  EXPECT_FALSE(plan_s2_auto.cache_geometry().supports_staged_ane_kv);
  EXPECT_FALSE(plan_s2_auto.cache_geometry()
                   .transfer_resources.uses_planned_scratch_staging);
  EXPECT_GE(
      plan_s2_auto.cache_geometry().transfer_resources.staging_bytes_per_slot,
      56ULL * 256ULL * 2048ULL);

  // 2. Two-worker Qwen4 model-scale fixed + paged workload remains eligible
  //    at the configured two workers under the planned budget without assuming
  //    internal staging-slot packing or descriptor multiplicity.
  models::ResolvedModel q4 = *model_;
  q4.max_context = 512;
  q4.state.clear();
  std::uint32_t sid = 1U;
  for (std::uint32_t l = 0; l < 10U; ++l) {
    models::StateSpec kv{};
    kv.id = sid++;
    kv.layer = l;
    kv.role = models::StateRole::kKeyValueCache;
    kv.geometry = models::FullHistoryKvState{
        .key_value_heads = 2, .key_dimension = 256, .value_dimension = 256};
    q4.state.push_back(std::move(kv));
  }
  for (std::uint32_t l = 0; l < 30U; ++l) {
    models::StateSpec rec{};
    rec.id = sid++;
    rec.layer = 10U + l;
    rec.role = models::StateRole::kRecurrentMatrix;
    rec.geometry = models::FixedTensorState{
        .shape = {32, 128, 128}, .preferred_encoding = Encoding::kF32};
    q4.state.push_back(std::move(rec));
    models::StateSpec conv{};
    conv.id = sid++;
    conv.layer = 10U + l;
    conv.role = models::StateRole::kConvolutionHistory;
    conv.geometry = models::FixedTensorState{
        .shape = {8192, 4}, .preferred_encoding = Encoding::kBF16};
    q4.state.push_back(std::move(conv));
  }
  WorkloadSettings ws_q4 = settings(2 * kGiB, 2, 32);
  ws_q4.max_context_tokens = 256;
  ws_q4.gpu_retained_checkpoint_slots = 4;
  const Assessment a_q4 = assess(q4, device_, registry_, ws_q4, ledger);
  ASSERT_EQ(a_q4.status, Assessment::Status::kEligible);
  if (!a_q4.plan.has_value()) {
    FAIL() << "expected eligible Qwen4 plan";
    return;
  }
  const LoadPlan& q4_plan = *a_q4.plan;
  EXPECT_EQ(q4_plan.max_sequences(), 2U);
  EXPECT_EQ(q4_plan.max_context_tokens(), 256U);
  EXPECT_LE(q4_plan.estimate().state_bytes, ws_q4.cache_budget_bytes);

  // Under a ledger matching the planned budget, the configured two-worker
  // workload remains eligible and reservable; strictly below the planned peak
  // it is rejected.
  ReservationLedger exact_ledger(q4_plan.estimate().peak_bytes(),
                                 q4_plan.estimate().metal_peak());
  const Assessment a_q4_exact =
      assess(q4, device_, registry_, ws_q4, exact_ledger);
  ASSERT_EQ(a_q4_exact.status, Assessment::Status::kEligible);
  if (!a_q4_exact.plan.has_value()) {
    FAIL() << "expected eligible Qwen4 plan at planned budget";
    return;
  }
  EXPECT_EQ(a_q4_exact.plan->max_sequences(), 2U);
  auto q4_res = exact_ledger.reserve(*a_q4_exact.plan);
  ASSERT_TRUE(q4_res) << q4_res.error().detail;

  ReservationLedger tight_ledger(q4_plan.estimate().peak_bytes() - 1ULL,
                                 q4_plan.estimate().metal_peak());
  const Assessment a_q4_tight =
      assess(q4, device_, registry_, ws_q4, tight_ledger);
  EXPECT_EQ(a_q4_tight.status, Assessment::Status::kIneligible);
  EXPECT_FALSE(a_q4_tight.plan.has_value());
}

}  // namespace
}  // namespace metallm::runtime
