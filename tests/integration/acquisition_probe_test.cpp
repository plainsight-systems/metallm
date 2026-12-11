// Integration probe (the one allowed for acquisition, see agents/testing.md):
// acquire a small fixture from a controlled local source, publish it into a
// configured temporary store, and inspect and resolve it through the public
// library interface. Observes that the boundaries compose; parser, transfer
// and store behavior are covered by unit contracts.

#include <gtest/gtest.h>

#include <fstream>
#include <stop_token>

#include "metallm/models/acquisition.hpp"
#include "metallm/models/catalog.hpp"
#include "support/fixtures.hpp"
#include "support/qwen3_fixture.hpp"

namespace metallm::models {
namespace {

TEST(AcquisitionProbe, LocalPackageBecomesResolvedCatalogEntry) {
  testing::TempDir source;
  std::vector<std::string> paths;
  for (const auto& file : testing::qwen3_safetensors({})) {
    std::ofstream out(source.path() / file.path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(file.bytes.data()),
              static_cast<std::streamsize>(file.bytes.size()));
    paths.push_back(file.path);
  }
  testing::TempDir root;
  const ModelStore store = testing::open_store(root.path());
  auto transport = make_system_transport();
  ASSERT_TRUE(transport) << transport.error().detail;
  AcquisitionService service(store, *transport, Credentials{},
                             AcquisitionLimits{});
  ModelCatalog catalog(store, AdapterRegistry::default_adapters(),
                       ParseLimits{});
  const auto operation = catalog.begin_operation("probe import");

  ArtifactRequest request;
  request.source = LocalSource{.root = source.path(), .paths = paths};
  auto plan = service.resolve(request, operation.get(), std::stop_token{});
  ASSERT_TRUE(plan) << plan.error().detail;
  auto handle = service.acquire(*plan, operation.get(), std::stop_token{});
  operation->finish(handle);
  ASSERT_TRUE(handle) << handle.error().detail;

  const auto snapshot = operation->snapshot();
  if (!snapshot.result.has_value()) {
    GTEST_FAIL() << "operation has no terminal result";
  }
  const Result<ArtifactId>& recorded = *snapshot.result;
  ASSERT_TRUE(recorded) << recorded.error().detail;
  EXPECT_EQ(*recorded, handle->manifest().id);

  auto entry = catalog.entry(handle->manifest().id);
  ASSERT_TRUE(entry) << entry.error().detail;
  ASSERT_TRUE(entry->inspection) << entry->inspection.error().detail;
  EXPECT_EQ(entry->inspection->format, ContainerFormat::kSafetensors);
  if (!entry->resolution.has_value()) {
    GTEST_FAIL() << "inspected entry has no resolution";
  }
  const Result<ResolvedModel>& resolution = *entry->resolution;
  ASSERT_TRUE(resolution) << resolution.error().detail;
  EXPECT_EQ(resolution->family, "qwen3");
}

}  // namespace
}  // namespace metallm::models
