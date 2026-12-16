// Contracts of the model index (describe()) and the catalog built on it:
// an artifact is inspected once per inspector version and parse limits and
// its outcome is read back afterwards, without reading the artifact's files
// or holding its lease; failures that describe the files are recorded, those
// of the attempt are not; damaged records are rebuilt; deleting an artifact
// removes its record. Fidelity of the recorded description to inspect() is
// checked in every reader suite (support/index_check.hpp).

#include <gtest/gtest.h>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <functional>
#include <stop_token>

#include "metallm/models/artifact.hpp"
#include "metallm/models/catalog.hpp"
#include "support/fixtures.hpp"
#include "support/gemma4_fixture.hpp"
#include "support/qwen3_fixture.hpp"
#include "support/qwen4_fixture.hpp"

namespace metallm::models {
namespace {

using std::filesystem::perms;

class IndexTest : public ::testing::Test {
 protected:
  ArtifactId import_qwen3() {
    return testing::publish_files(store_,
                                  {{"qwen3.gguf", testing::qwen3_gguf({})}})
        .manifest()
        .id;
  }
  // The weights file inside the published artifact.
  std::filesystem::path weights(const ArtifactId& id) const {
    return dir_.path() / "artifacts" / id.hex / "qwen3.gguf";
  }
  std::filesystem::path record(const ArtifactId& id) const {
    return dir_.path() / "index" / id.hex;
  }
  // Makes the artifact's file unreadable, so any re-inspection fails.
  void deny(const ArtifactId& id) {
    std::filesystem::permissions(weights(id), perms::none);
  }
  void allow(const ArtifactId& id) {
    std::filesystem::permissions(weights(id), perms::owner_read);
  }

  testing::TempDir dir_;
  ModelStore store_ = testing::open_store(dir_.path());
};

// Contract: once recorded, the outcome is read back without reading the
// artifact's files: a description stays available after the weights become
// unreadable, and so does a recorded inspection error. Catches an index that
// re-inspects on every request.
TEST_F(IndexTest, RecordedOutcomeIsReadWithoutReinspection) {
  const ArtifactId id = import_qwen3();
  auto first = describe(store_, id, ParseLimits{});
  ASSERT_TRUE(first) << first.error().detail;
  ASSERT_TRUE(first->inspection) << first->inspection.error().detail;
  EXPECT_TRUE(std::filesystem::exists(record(id)));

  deny(id);
  auto again = describe(store_, id, ParseLimits{});
  ASSERT_TRUE(again) << again.error().detail;
  ASSERT_TRUE(again->inspection) << again->inspection.error().detail;
  EXPECT_TRUE(*again->inspection == *first->inspection);
  EXPECT_TRUE(again->manifest == first->manifest);
  allow(id);

  // A recorded inspection error is likewise served from the record.
  testing::Qwen3Shape damaged;
  damaged.layers = 1;
  auto bytes = testing::qwen3_gguf(damaged);
  bytes.resize(bytes.size() - 1);  // The last tensor runs past the data.
  const ArtifactId broken =
      testing::publish_files(store_, {{"qwen3.gguf", bytes}}).manifest().id;
  auto failed = describe(store_, broken, ParseLimits{});
  ASSERT_TRUE(failed) << failed.error().detail;
  ASSERT_FALSE(failed->inspection);
  EXPECT_EQ(failed->inspection.error().stage, Stage::kInspection);
  const ErrorCode recorded = failed->inspection.error().code;
  deny(broken);
  auto failed_again = describe(store_, broken, ParseLimits{});
  ASSERT_TRUE(failed_again) << failed_again.error().detail;
  ASSERT_FALSE(failed_again->inspection);
  EXPECT_EQ(failed_again->inspection.error().code, recorded);
  allow(broken);
}

// Contract: a failure of the attempt (here, an unreadable file) is returned
// but not recorded, so the next request inspects again. Catches an index
// that pins a transient failure on the artifact.
TEST_F(IndexTest, AttemptFailuresAreNotRecorded) {
  const ArtifactId id = import_qwen3();
  deny(id);
  auto denied = describe(store_, id, ParseLimits{});
  ASSERT_TRUE(denied) << denied.error().detail;
  ASSERT_FALSE(denied->inspection);
  EXPECT_EQ(denied->inspection.error().code, ErrorCode::kPermissionDenied);
  EXPECT_FALSE(std::filesystem::exists(record(id)));
  allow(id);
  auto ok = describe(store_, id, ParseLimits{});
  ASSERT_TRUE(ok) << ok.error().detail;
  EXPECT_TRUE(ok->inspection) << ok->inspection.error().detail;
}

// Contract: a damaged record, a record belonging to another artifact and a
// record made under other parse limits are not trusted; the artifact is
// inspected again under the requested limits and the record replaced.
// Catches an index that serves a stale or foreign description.
TEST_F(IndexTest, UntrustedRecordsAreRebuilt) {
  const ArtifactId id = import_qwen3();
  testing::Qwen3Shape other_shape;
  other_shape.layers = 1;
  const ArtifactId other =
      testing::publish_files(store_,
                             {{"qwen3.gguf", testing::qwen3_gguf(other_shape)}})
          .manifest()
          .id;
  auto expected = describe(store_, id, ParseLimits{});
  ASSERT_TRUE(expected && expected->inspection);
  ASSERT_TRUE(describe(store_, other, ParseLimits{}));

  struct Row {
    const char* name;
    std::function<void()> damage;
  };
  const Row rows[] = {
      {"Garbage",
       [&] { std::ofstream(record(id), std::ios::binary) << "not an index"; }},
      {"Truncated",
       [&] {
         std::filesystem::resize_file(
             record(id), std::filesystem::file_size(record(id)) / 2);
       }},
      {"AnotherArtifactsRecord",
       [&] {
         std::filesystem::copy_file(
             record(other), record(id),
             std::filesystem::copy_options::overwrite_existing);
       }},
  };
  for (const Row& row : rows) {
    SCOPED_TRACE(row.name);
    row.damage();
    auto rebuilt = describe(store_, id, ParseLimits{});
    ASSERT_TRUE(rebuilt) << rebuilt.error().detail;
    ASSERT_TRUE(rebuilt->inspection) << rebuilt->inspection.error().detail;
    EXPECT_TRUE(*rebuilt->inspection == *expected->inspection);
    // The replacement record is trusted: it is served without the files.
    deny(id);
    auto served = describe(store_, id, ParseLimits{});
    allow(id);
    ASSERT_TRUE(served && served->inspection);
  }

  // Other limits: the artifact is judged under the limits asked for.
  ParseLimits strict;
  strict.max_tensors = 1;
  auto limited = describe(store_, id, strict);
  ASSERT_TRUE(limited) << limited.error().detail;
  ASSERT_FALSE(limited->inspection);
  EXPECT_EQ(limited->inspection.error().code, ErrorCode::kLimitExceeded);
  auto relaxed = describe(store_, id, ParseLimits{});
  ASSERT_TRUE(relaxed && relaxed->inspection);
}

// Contract: catalog entries hold no lease, so deleting an artifact listed
// moments ago completes at once; deletion removes the index record, and
// describing a deleted artifact is kNotFound. Catches a catalog that pins
// leases or an orphaned record.
TEST_F(IndexTest, CatalogHoldsNoLeaseAndDeletionRemovesTheRecord) {
  const ArtifactId id = import_qwen3();
  const ModelCatalog catalog(store_, AdapterRegistry::default_adapters(),
                             ParseLimits{});
  auto entries = catalog.entries(std::stop_token{});
  ASSERT_TRUE(entries) << entries.error().detail;
  ASSERT_EQ(entries->size(), 1U);
  ASSERT_TRUE((*entries)[0].inspection);
  const auto& resolution = (*entries)[0].resolution;
  if (!resolution.has_value()) {
    GTEST_FAIL() << "inspected entry has no resolution";
  }
  EXPECT_TRUE(resolution->has_value());

  // With entries alive, deletion must not wait: a stop already requested
  // would turn any wait into kCancelled.
  std::stop_source stopped;
  stopped.request_stop();
  auto removed = store_.remove(id, stopped.get_token());
  ASSERT_TRUE(removed) << removed.error().detail;
  EXPECT_FALSE(std::filesystem::exists(record(id)));
  auto gone = describe(store_, id, ParseLimits{});
  ASSERT_FALSE(gone);
  EXPECT_EQ(gone.error().code, ErrorCode::kNotFound);
}

// Contract: extended metadata (explicit JSON null values, nested text_config,
// processor_config.json, tokenizer-compat sidecars) survives index round-trip
// and reopening without reading weight files or holding a lease.
TEST_F(IndexTest, ExtendedQwen4AndGemma4MetadataSurvivesIndexRoundTrip) {
  const ArtifactId q4_id =
      testing::publish_files(store_, testing::qwen4_safetensors({}))
          .manifest()
          .id;
  const ArtifactId g4_id =
      testing::publish_files(store_, testing::gemma4_safetensors({}))
          .manifest()
          .id;

  auto q4_first = describe(store_, q4_id, ParseLimits{});
  auto g4_first = describe(store_, g4_id, ParseLimits{});
  ASSERT_TRUE(q4_first && q4_first->inspection)
      << (q4_first ? q4_first->inspection.error().detail
                   : q4_first.error().detail);
  ASSERT_TRUE(g4_first && g4_first->inspection)
      << (g4_first ? g4_first->inspection.error().detail
                   : g4_first.error().detail);

  // Verify explicit JSON null survived inspection into the index record.
  const auto has_null = [](const ArtifactDescription& d, std::string_view key) {
    return std::any_of(
        d.metadata.begin(), d.metadata.end(), [&](const MetadataEntry& e) {
          return e.key == key &&
                 std::holds_alternative<MetadataValue::Null>(e.value.value);
        });
  };
  EXPECT_TRUE(
      has_null(*q4_first->inspection, "config.json:text_config.rope_scaling"));

  // Deny reads on the published safetensors shards and reopen store to ensure
  // catalog listing reads solely from the persisted index without a lease.
  const auto deny_shards = [&](const ArtifactId& id) {
    for (const auto& f : {"model-00001-of-00002.safetensors",
                          "model-00002-of-00002.safetensors"}) {
      std::filesystem::permissions(dir_.path() / "artifacts" / id.hex / f,
                                   perms::none);
    }
  };
  const auto allow_shards = [&](const ArtifactId& id) {
    for (const auto& f : {"model-00001-of-00002.safetensors",
                          "model-00002-of-00002.safetensors"}) {
      std::filesystem::permissions(dir_.path() / "artifacts" / id.hex / f,
                                   perms::owner_read);
    }
  };
  deny_shards(q4_id);
  deny_shards(g4_id);

  const ModelStore reopened = testing::open_store(dir_.path());
  const ModelCatalog catalog(reopened, AdapterRegistry::default_adapters(),
                             ParseLimits{});
  auto entries = catalog.entries(std::stop_token{});
  allow_shards(q4_id);
  allow_shards(g4_id);

  ASSERT_TRUE(entries) << entries.error().detail;
  ASSERT_EQ(entries->size(), 2U);
  for (const CatalogEntry& e : *entries) {
    ASSERT_TRUE(e.inspection) << e.inspection.error().detail;
    if (!e.resolution.has_value()) {
      GTEST_FAIL() << "inspected entry has no resolution";
    }
    const auto& res = *e.resolution;
    ASSERT_TRUE(res.has_value()) << res.error().detail;
    if (e.manifest.id == q4_id) {
      EXPECT_TRUE(*e.inspection == *q4_first->inspection);
      EXPECT_EQ(res->family, "qwen4_moe");
    } else {
      EXPECT_TRUE(*e.inspection == *g4_first->inspection);
      EXPECT_EQ(res->family, "gemma4");
    }
  }
}

}  // namespace
}  // namespace metallm::models
