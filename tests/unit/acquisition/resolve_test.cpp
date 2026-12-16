// Contracts of AcquisitionService::resolve, observed through the public
// service with the TEST-ONLY scripted HttpTransport and local sources:
// Hugging Face revisions pin to commits and listings carry source digests;
// HTTPS probes record a strong validator and a query-free identity; URLs and
// listings outside the accepted profile are refused; local imports stay
// inside their root; dependencies are pinned separately; discovery reads
// package metadata with bounded range requests.

#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include "metallm/models/acquisition.hpp"
#include "metallm/models/artifact.hpp"
#include "support/digests.hpp"
#include "support/fixtures.hpp"
#include "support/gemma4_fixture.hpp"
#include "support/qwen4_fixture.hpp"
#include "support/scripted_transport.hpp"

namespace metallm::models {
namespace {

using testing::reply;
using testing::ScriptedResource;
using testing::ScriptedTransport;
using testing::TempDir;

constexpr const char* kCommit = "0123456789abcdef0123456789abcdef01234567";
constexpr const char* kToken = "hf_secret_token_value";

// A single-tensor safetensors file. `padding` widens the JSON header so
// tests can push it past the discovery read limit.
std::string safetensors_file(std::size_t padding = 0) {
  std::string header =
      R"({"w":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}})";
  header.append(padding, ' ');
  while ((8 + header.size()) % 8 != 0) {
    header.push_back(' ');
  }
  std::string file(8, '\0');
  const std::uint64_t length = header.size();
  std::memcpy(file.data(), &length, sizeof(length));
  return file + header + std::string(8, '\x01');
}

std::string config_file() { return R"({"model_type":"qwen3"})"; }

// A shard index naming `shard` for tensor "w"; `padding` widens it.
std::string index_file(const std::string& shard, std::size_t padding = 0) {
  return R"({"metadata":{},"weight_map":{"w":")" + shard + R"("}})" +
         std::string(padding, ' ');
}

std::string git_entry(const std::string& path, const std::string& body) {
  return R"({"type":"file","oid":")" + testing::git_blob_sha1_hex(body) +
         R"(","size":)" + std::to_string(body.size()) + R"(,"path":")" + path +
         R"("})";
}

std::string lfs_entry(const std::string& path, const std::string& body) {
  return R"({"type":"file","oid":")" + std::string(40, 'c') + R"(","size":)" +
         std::to_string(body.size()) + R"(,"lfs":{"oid":")" +
         testing::sha256_hex(body) + R"(","size":)" +
         std::to_string(body.size()) + R"(},"path":")" + path + R"("})";
}

ArtifactRequest request_for(SourceRequest source) {
  return ArtifactRequest{
      .source = std::move(source), .selection = {}, .dependencies = {}};
}

HuggingFaceSource hub_source(std::string endpoint = "https://huggingface.co",
                             std::string revision = "main") {
  return HuggingFaceSource{.repository = "org/model",
                           .revision = std::move(revision),
                           .endpoint = std::move(endpoint)};
}

class ResolveTest : public ::testing::Test {
 protected:
  ResolveTest() : store_(testing::open_store(dir_.path() / "store")) {
    limits_.min_free_disk_bytes = 0;
  }

  AcquisitionService service() {
    return AcquisitionService(
        store_, transport_, Credentials{.hugging_face_token = kToken}, limits_);
  }

  Result<DownloadPlan> resolve(SourceRequest source) {
    return service().resolve(request_for(std::move(source)), nullptr, {});
  }

  // Scripts the revision and first tree page for org/model at `endpoint`.
  // NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
  void script_listing(const std::string& endpoint, const std::string& revision,
                      const std::string& tree,
                      std::vector<HttpHeader> tree_headers = {}) {
    transport_->enqueue(
        endpoint + "/api/models/org/model/revision/" + revision,
        reply(200, {}, std::string(R"({"sha":")") + kCommit + "\"}"));
    transport_->enqueue(
        endpoint + "/api/models/org/model/tree/" + kCommit + "?recursive=true",
        reply(200, std::move(tree_headers), tree));
  }

  // NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
  void serve(const std::string& url, std::string body) {
    ScriptedResource resource;
    resource.body = std::move(body);
    transport_->serve(url, resource);
  }

  static std::string resolve_url(const std::string& endpoint,
                                 const std::string& path) {
    return endpoint + "/org/model/resolve/" + kCommit + "/" + path;
  }

  TempDir dir_;
  ModelStore store_;
  std::shared_ptr<ScriptedTransport> transport_ =
      std::make_shared<ScriptedTransport>();
  AcquisitionLimits limits_;
};

// Contract: a Hub branch resolves to its commit; the plan lists the files
// the reader needs (README and directories excluded) with their lengths and
// source digests (LFS SHA-256 or git blob SHA-1), percent-encoded resolve
// URLs, every listing page, and bounded discovery reads; the token goes to
// every endpoint request and into nothing the plan records.
TEST_F(ResolveTest, HubRevisionPinsAndListingCarriesDigests) {
  const std::string base = "https://huggingface.co";
  const std::string weights = safetensors_file();
  const std::string config = config_file();
  const std::string index = index_file("dir/a b+c.safetensors");
  const std::string tree_url = base + "/api/models/org/model/tree/" + kCommit;
  script_listing(base, "main",
                 R"([{"type":"directory","oid":")" + std::string(40, 'd') +
                     R"(","size":0,"path":"dir"},)" +
                     git_entry("config.json", config) + "," +
                     git_entry("README.md", "hello") + "," +
                     git_entry("model.safetensors.index.json", index) + "]",
                 {{"Link", "<" + tree_url + "?cursor=2>; rel=\"next\""}});
  transport_->enqueue(
      tree_url + "?cursor=2",
      reply(200, {}, "[" + lfs_entry("dir/a b+c.safetensors", weights) + "]"));
  serve(resolve_url(base, "dir/a%20b%2Bc.safetensors"), weights);
  serve(resolve_url(base, "config.json"), config);
  serve(resolve_url(base, "model.safetensors.index.json"), index);
  limits_.max_metadata_bytes = 4096;

  auto plan = resolve(hub_source(base + "/"));
  ASSERT_TRUE(plan) << plan.error().detail;
  ASSERT_EQ(plan->sources.size(), 1U);
  EXPECT_EQ(plan->sources[0].kind, SourceIdentity::Kind::kHuggingFace);
  EXPECT_EQ(plan->sources[0].locator, "org/model");
  EXPECT_EQ(plan->sources[0].requested_revision, "main");
  EXPECT_EQ(plan->sources[0].resolved_revision, kCommit);
  ASSERT_EQ(plan->files.size(), 3U);
  for (const PlannedFile& file : plan->files) {
    SCOPED_TRACE(file.path);
    EXPECT_NE(file.path, "README.md");
    if (!file.source_digest) {
      ADD_FAILURE() << "no source digest";
      continue;
    }
    const SourceDigest& digest = *file.source_digest;
    EXPECT_EQ(file.origin.find(kToken), std::string::npos);
    if (file.path == "model.safetensors.index.json") {
      EXPECT_EQ(file.role, FileRole::kWeightIndex);
      EXPECT_EQ(digest.hex, testing::git_blob_sha1_hex(index));
    } else if (file.path == "config.json") {
      EXPECT_EQ(file.role, FileRole::kConfig);
      EXPECT_EQ(file.expected_length, config.size());
      EXPECT_EQ(digest.algorithm, SourceDigest::Algorithm::kGitBlobSha1);
      EXPECT_EQ(digest.hex, testing::git_blob_sha1_hex(config));
    } else {
      EXPECT_EQ(file.path, "dir/a b+c.safetensors");
      EXPECT_EQ(file.role, FileRole::kWeights);
      EXPECT_EQ(file.origin, resolve_url(base, "dir/a%20b%2Bc.safetensors"));
      EXPECT_EQ(file.expected_length, weights.size());
      EXPECT_EQ(digest.algorithm, SourceDigest::Algorithm::kSha256);
      EXPECT_EQ(digest.hex, testing::sha256_hex(weights));
    }
  }
  bool read_metadata = false;
  for (const auto& request : transport_->requests()) {
    SCOPED_TRACE(request.url);
    const std::string* auth =
        ScriptedTransport::header(request, "Authorization");
    ASSERT_NE(auth, nullptr);
    EXPECT_EQ(*auth, std::string("Bearer ") + kToken);
    if (request.url.find("/resolve/") == std::string::npos) {
      continue;
    }
    // Discovery reads are closed byte ranges within the metadata limit.
    const std::string* range = ScriptedTransport::header(request, "Range");
    ASSERT_NE(range, nullptr);
    ASSERT_TRUE(range->starts_with("bytes="));
    const std::string spec = range->substr(6);
    const std::size_t dash = spec.find('-');
    ASSERT_NE(dash, std::string::npos);
    ASSERT_LT(dash + 1, spec.size());
    EXPECT_LE(std::stoull(spec.substr(dash + 1)) -
                  std::stoull(spec.substr(0, dash)) + 1,
              limits_.max_metadata_bytes);
    read_metadata = true;
  }
  EXPECT_TRUE(read_metadata);

  auto handle = service().acquire(*plan, nullptr, {});
  ASSERT_TRUE(handle) << handle.error().detail;
  EXPECT_EQ(handle->manifest().files.size(), 3U);
}

// Contract: a non-default endpoint is part of the source identity, and a
// revision containing '/' is one encoded path segment.
TEST_F(ResolveTest, NonDefaultEndpointIsPartOfTheIdentity) {
  const std::string base = "https://mirror.example";
  const std::string weights = safetensors_file();
  script_listing(base, "v1%2F2",
                 "[" + lfs_entry("model.safetensors", weights) + "]");
  serve(resolve_url(base, "model.safetensors"), weights);
  auto plan = resolve(hub_source(base, "v1/2"));
  ASSERT_TRUE(plan) << plan.error().detail;
  EXPECT_EQ(plan->sources[0].locator, "https://mirror.example/org/model");
  EXPECT_EQ(plan->sources[0].requested_revision, "v1/2");
}

// Contract: listings that could escape the artifact, contradict their own
// digests or leave the endpoint are protocol errors, not plans.
TEST_F(ResolveTest, RejectsUnsafeOrInconsistentListings) {
  const std::string base = "https://huggingface.co";
  struct Row {
    const char* name;
    std::string tree;
    std::vector<HttpHeader> headers;
  };
  const Row rows[] = {
      {"parent path", "[" + git_entry("../escape", "x") + "]", {}},
      {"lfs size disagrees",
       R"([{"type":"file","oid":")" + std::string(40, 'b') +
           R"(","size":5,"lfs":{"oid":")" + std::string(64, 'a') +
           R"(","size":6},"path":"w"}])",
       {}},
      {"not an array", R"({"not":"an array"})", {}},
      {"pagination leaves the endpoint",
       "[" + git_entry("a", "x") + "]",
       {{"Link", "<https://evil.example/x>; rel=next"}}},
  };
  for (const Row& row : rows) {
    SCOPED_TRACE(row.name);
    transport_ = std::make_shared<ScriptedTransport>();
    script_listing(base, "main", row.tree, row.headers);
    auto plan = resolve(hub_source());
    ASSERT_FALSE(plan);
    EXPECT_EQ(plan.error().code, ErrorCode::kProtocol);
    for (const auto& request : transport_->requests()) {
      EXPECT_EQ(request.url.find("evil.example"), std::string::npos);
    }
  }
}

// Contract: Hub failures are typed with retryability, never echo the token,
// and malformed repository IDs or endpoints are refused before any request.
TEST_F(ResolveTest, HubErrorsAreTyped) {
  const std::string revision_url =
      "https://huggingface.co/api/models/org/model/revision/main";
  transport_->enqueue(revision_url,
                      reply(401, {{"X-Error-Code", "RepoNotFound"}}));
  auto missing = resolve(hub_source());
  ASSERT_FALSE(missing);
  EXPECT_EQ(missing.error().code, ErrorCode::kNotFound);
  EXPECT_EQ(missing.error().stage, Stage::kResolution);
  EXPECT_EQ(missing.error().detail.find(kToken), std::string::npos);

  transport_->enqueue(revision_url, reply(429));
  auto limited = resolve(hub_source());
  ASSERT_FALSE(limited);
  EXPECT_EQ(limited.error().code, ErrorCode::kNetwork);
  EXPECT_EQ(limited.error().retryability, Retryability::kTransient);

  struct Row {
    const char* name;
    HuggingFaceSource source;
  };
  const Row rows[] = {
      {"repository escapes",
       {.repository = "../etc",
        .revision = "main",
        .endpoint = "https://huggingface.co"}},
      {"repository without owner",
       {.repository = "model",
        .revision = "main",
        .endpoint = "https://huggingface.co"}},
      {"empty revision",
       {.repository = "org/model",
        .revision = "",
        .endpoint = "https://huggingface.co"}},
      {"plain http endpoint",
       {.repository = "org/model",
        .revision = "main",
        .endpoint = "http://huggingface.co"}},
      {"endpoint with a path",
       {.repository = "org/model",
        .revision = "main",
        .endpoint = "https://huggingface.co/api"}},
  };
  for (const Row& row : rows) {
    SCOPED_TRACE(row.name);
    transport_ = std::make_shared<ScriptedTransport>();
    auto plan = resolve(row.source);
    ASSERT_FALSE(plan);
    EXPECT_EQ(plan.error().code, ErrorCode::kInvalidArgument);
    EXPECT_TRUE(transport_->requests().empty());
  }
}

// Contract: an HTTPS source is probed with HEAD and no token; the plan pins
// the strong validator (Last-Modified when the ETag is weak) and the
// normalized expected digest; the recorded identity is canonical and omits
// the query, which only the transfer origin keeps (presigned signatures live
// there); a 303 on the probe is followed with GET.
TEST_F(ResolveTest, HttpsProbeRecordsValidatorAndOmitsQuery) {
  const std::string weights = safetensors_file();
  const std::string url =
      "https://Files.Example:8443/dir/m%20x.safetensors?X-Signature=secret";
  const std::string canonical =
      "https://files.example:8443/dir/m%20x.safetensors?X-Signature=secret";
  std::string upper = testing::sha256_hex(weights);
  for (char& c : upper) {
    c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
  }
  transport_->enqueue(
      canonical,
      reply(200, {{"ETag", "\"v1\""},
                  {"Content-Length", std::to_string(weights.size())}}));
  serve(canonical, weights);
  auto plan = resolve(HttpsSource{
      .url = url, .path = "m.safetensors", .expected_sha256 = upper});
  ASSERT_TRUE(plan) << plan.error().detail;
  EXPECT_EQ(plan->sources[0].kind, SourceIdentity::Kind::kHttps);
  EXPECT_EQ(plan->sources[0].locator,
            "https://files.example:8443/dir/m%20x.safetensors");
  ASSERT_EQ(plan->files.size(), 1U);
  const PlannedFile& file = plan->files[0];
  EXPECT_EQ(file.path, "m.safetensors");
  EXPECT_EQ(file.origin, canonical);
  EXPECT_EQ(file.expected_length, weights.size());
  EXPECT_EQ(file.validator, "\"v1\"");
  if (!file.source_digest) {
    GTEST_FAIL() << "expected digest was not planned";
  }
  EXPECT_EQ(file.source_digest->hex, testing::sha256_hex(weights));
  const auto requests = transport_->requests();
  ASSERT_FALSE(requests.empty());
  EXPECT_EQ(requests[0].method, HttpRequest::Method::kHead);
  for (const auto& request : requests) {
    EXPECT_EQ(ScriptedTransport::header(request, "Authorization"), nullptr);
  }

  // A weak ETag cannot identify content; Last-Modified is pinned instead.
  transport_ = std::make_shared<ScriptedTransport>();
  const std::string weak_url = "https://files.example/w.safetensors";
  transport_->enqueue(
      weak_url,
      reply(200, {{"ETag", "W/\"weak\""},
                  {"Last-Modified", "Tue, 01 Dec 2026 00:00:00 GMT"},
                  {"Content-Length", std::to_string(weights.size())}}));
  serve(weak_url, weights);
  auto weak = resolve(HttpsSource{.url = weak_url,
                                  .path = "w.safetensors",
                                  .expected_sha256 = std::nullopt});
  ASSERT_TRUE(weak) << weak.error().detail;
  EXPECT_EQ(weak->files[0].validator, "Tue, 01 Dec 2026 00:00:00 GMT");
  EXPECT_FALSE(weak->files[0].source_digest.has_value());

  // 303 See Other turns the HEAD probe into a GET of the new location.
  transport_ = std::make_shared<ScriptedTransport>();
  const std::string moved = "https://files.example/moved.safetensors";
  transport_->enqueue(weak_url, testing::redirect(303, moved));
  transport_->enqueue(
      moved, reply(200,
                   {{"ETag", "\"v2\""},
                    {"Content-Length", std::to_string(weights.size())}},
                   weights));
  serve(weak_url, weights);
  auto see_other = resolve(HttpsSource{.url = weak_url,
                                       .path = "w.safetensors",
                                       .expected_sha256 = std::nullopt});
  ASSERT_TRUE(see_other) << see_other.error().detail;
  const auto hops = transport_->requests();
  ASSERT_GE(hops.size(), 2U);
  EXPECT_EQ(hops[0].method, HttpRequest::Method::kHead);
  EXPECT_EQ(hops[1].url, moved);
  EXPECT_EQ(hops[1].method, HttpRequest::Method::kGet);
}

// Contract: only https URLs without credentials, fragments, invalid ports or
// unencoded spaces are sources; loopback http is refused too. Expected
// digests must be 64 hex digits and destination paths must be safe. All are
// refused before any request.
TEST_F(ResolveTest, RejectsHttpsSourcesOutsideTheProfile) {
  struct Row {
    const char* name;
    HttpsSource source;
  };
  const auto at = [](const char* url) {
    return HttpsSource{
        .url = url, .path = "m.safetensors", .expected_sha256 = std::nullopt};
  };
  const Row rows[] = {
      {"loopback http", at("http://127.0.0.1/x")},
      {"localhost http", at("http://localhost/x")},
      {"ftp", at("ftp://h/x")},
      {"userinfo", at("https://user:pw@h/x")},
      {"fragment", at("https://h/x#frag")},
      {"no host", at("https:///x")},
      {"port zero", at("https://h:0/")},
      {"port too large", at("https://h:99999/")},
      {"unencoded space", at("https://h/a b")},
      {"short digest",
       {.url = "https://h/x",
        .path = "m.safetensors",
        .expected_sha256 = "abc"}},
      {"non-hex digest",
       {.url = "https://h/x",
        .path = "m.safetensors",
        .expected_sha256 = std::string(64, 'g')}},
      {"unsafe path",
       {.url = "https://h/x",
        .path = "../m.safetensors",
        .expected_sha256 = {}}},
  };
  for (const Row& row : rows) {
    SCOPED_TRACE(row.name);
    auto plan = resolve(row.source);
    ASSERT_FALSE(plan);
    EXPECT_EQ(plan.error().code, ErrorCode::kInvalidArgument);
  }
  EXPECT_TRUE(transport_->requests().empty());
}

// Contract: discovery refuses metadata larger than max_metadata_bytes
// before reading it, and returns exactly the requested bytes from a server
// that ignores Range.
TEST_F(ResolveTest, DiscoveryReadsAreBounded) {
  const std::string base = "https://huggingface.co";
  const std::string weights = safetensors_file();
  const auto script = [&](const std::string& index, bool ranges) {
    transport_ = std::make_shared<ScriptedTransport>();
    script_listing(base, "main",
                   "[" + git_entry("model.safetensors.index.json", index) +
                       "," + lfs_entry("model.safetensors", weights) + "]");
    ScriptedResource resource;
    resource.body = index;
    resource.ranges = ranges;
    transport_->serve(resolve_url(base, "model.safetensors.index.json"),
                      resource);
  };
  // Above the listing responses, below the padded index.
  limits_.max_metadata_bytes = 1024;
  script(index_file("model.safetensors", 2048), true);
  auto too_large = resolve(hub_source());
  ASSERT_FALSE(too_large);
  EXPECT_EQ(too_large.error().code, ErrorCode::kLimitExceeded);
  EXPECT_EQ(too_large.error().stage, Stage::kDiscovery);
  EXPECT_EQ(too_large.error().file, "model.safetensors.index.json");
  for (const auto& request : transport_->requests()) {
    EXPECT_EQ(request.url.find("/resolve/"), std::string::npos)
        << "oversized metadata was fetched";
  }

  script(index_file("model.safetensors"), false);
  auto whole = resolve(hub_source());
  ASSERT_TRUE(whole) << whole.error().detail;
  EXPECT_EQ(whole->files.size(), 2U);
}

// Contract: a local import lists only regular files inside its root: hidden
// entries and symlinks are not listed (an outside symlink would otherwise
// make discovery ambiguous), and naming a symlink or a parent path, or a
// root that is not a directory, is refused.
TEST_F(ResolveTest, LocalImportStaysInsideItsRoot) {
  const auto root = dir_.path() / "pkg";
  std::filesystem::create_directories(root / "sub");
  std::filesystem::create_directories(root / ".git");
  std::ofstream(root / "config.json") << config_file();
  std::ofstream(root / "sub" / "w.safetensors", std::ios::binary)
      << safetensors_file();
  std::ofstream(root / ".git" / "HEAD") << "ref";
  std::ofstream(dir_.path() / "outside.safetensors", std::ios::binary)
      << safetensors_file();
  std::filesystem::create_symlink(dir_.path() / "outside.safetensors",
                                  root / "link.safetensors");
  auto plan = resolve(LocalSource{.root = root, .paths = {}});
  ASSERT_TRUE(plan) << plan.error().detail;
  std::vector<std::string> paths;
  for (const auto& file : plan->files) {
    paths.push_back(file.path);
  }
  std::sort(paths.begin(), paths.end());
  EXPECT_EQ(paths,
            (std::vector<std::string>{"config.json", "sub/w.safetensors"}));
  EXPECT_EQ(plan->sources[0].kind, SourceIdentity::Kind::kLocal);
  EXPECT_EQ(plan->sources[0].locator,
            std::filesystem::canonical(root).string());

  struct Row {
    const char* name;
    LocalSource source;
  };
  const Row rows[] = {
      {"symlink", {.root = root, .paths = {"link.safetensors"}}},
      {"parent path", {.root = root, .paths = {"../outside.safetensors"}}},
      {"root is a file", {.root = root / "config.json", .paths = {}}},
  };
  for (const Row& row : rows) {
    SCOPED_TRACE(row.name);
    auto refused = resolve(row.source);
    ASSERT_FALSE(refused);
    EXPECT_EQ(refused.error().code, ErrorCode::kInvalidArgument);
  }
}

// Contract: a dependency from another source keeps its own identity and
// role in the plan; a dependency file that does not exist, or one that
// collides with a main-source path, fails resolution.
TEST_F(ResolveTest, DependenciesArePinnedSeparately) {
  const auto main_root = dir_.path() / "main";
  const auto tok_root = dir_.path() / "tok";
  std::filesystem::create_directories(main_root);
  std::filesystem::create_directories(tok_root);
  std::ofstream(main_root / "model.safetensors", std::ios::binary)
      << safetensors_file();
  std::ofstream(tok_root / "tokenizer.json") << "{}";
  std::ofstream(tok_root / "model.safetensors", std::ios::binary)
      << safetensors_file();
  const auto request = [&](const std::vector<std::string>& paths) {
    return ArtifactRequest{
        .source = LocalSource{.root = main_root, .paths = {}},
        .selection = {},
        .dependencies = {DependencyRequest{
            .source = LocalSource{.root = tok_root, .paths = paths},
            .paths = paths,
            .role = FileRole::kTokenizer}}};
  };
  auto plan = service().resolve(request({"tokenizer.json"}), nullptr, {});
  ASSERT_TRUE(plan) << plan.error().detail;
  ASSERT_EQ(plan->sources.size(), 2U);
  EXPECT_EQ(plan->sources[1].locator,
            std::filesystem::canonical(tok_root).string());
  bool found = false;
  for (const auto& file : plan->files) {
    if (file.path == "tokenizer.json") {
      found = true;
      EXPECT_EQ(file.source, 1U);
      EXPECT_EQ(file.role, FileRole::kTokenizer);
    }
  }
  EXPECT_TRUE(found);

  auto missing = service().resolve(request({"absent.json"}), nullptr, {});
  ASSERT_FALSE(missing);
  EXPECT_EQ(missing.error().code, ErrorCode::kNotFound);

  auto collision =
      service().resolve(request({"model.safetensors"}), nullptr, {});
  ASSERT_FALSE(collision);
  EXPECT_EQ(collision.error().code, ErrorCode::kInvalidArgument);
}

// Contract: model-profile discovery over bounded package metadata discovers
// profile-required auxiliary assets (Qwen4 tiktoken.model, auto_map tokenizer
// script, tokenizer-compat/*, processor/video configs; Gemma 4 processor and
// chat template) alongside container shards before publication.
TEST_F(ResolveTest, DiscoversModelProfileAuxiliaryAssets) {
  const auto q4_root = dir_.path() / "qwen4";
  std::filesystem::create_directories(q4_root / "tokenizer-compat");
  std::ofstream(q4_root / "model.safetensors", std::ios::binary)
      << safetensors_file();
  std::ofstream(q4_root / "config.json")
      << R"({"architectures":["Qwen4MoeForConditionalGeneration"],"model_type":"qwen4_moe"})";
  std::ofstream(q4_root / "tokenizer_config.json")
      << R"({"tokenizer_class":"Qwen4Tokenizer","auto_map":{"AutoTokenizer":["tokenization_qwen4.Qwen4Tokenizer",null]}})";
  std::ofstream(q4_root / "tiktoken.model") << "tiktoken";
  std::ofstream(q4_root / "tokenization_qwen4.py") << "# script\n";
  std::ofstream(q4_root / "encoding_qwen4.py") << "# encoding\n";
  std::ofstream(q4_root / "tokenizer-compat" / "tokenizer.json") << "{}";
  std::ofstream(q4_root / "tokenizer-compat" / "tokenizer_config.json") << "{}";
  std::ofstream(q4_root / "tokenizer-compat" / "chat_template.jinja")
      << "{{ messages }}";
  std::ofstream(q4_root / "processor_config.json") << "{}";
  std::ofstream(q4_root / "video_preprocessor_config.json") << "{}";
  std::ofstream(q4_root / "README.md") << "ignored";

  auto plan = service().resolve(
      ArtifactRequest{.source = LocalSource{.root = q4_root, .paths = {}},
                      .selection = {},
                      .dependencies = {}},
      nullptr, {});
  ASSERT_TRUE(plan) << plan.error().detail;
  std::set<std::string> paths;
  for (const auto& f : plan->files) {
    paths.insert(f.path);
  }
  EXPECT_TRUE(paths.contains("model.safetensors"));
  EXPECT_TRUE(paths.contains("tiktoken.model"));
  EXPECT_TRUE(paths.contains("tokenization_qwen4.py"));
  EXPECT_TRUE(paths.contains("encoding_qwen4.py"));
  EXPECT_TRUE(paths.contains("tokenizer-compat/tokenizer.json"));
  EXPECT_TRUE(paths.contains("tokenizer-compat/tokenizer_config.json"));
  EXPECT_TRUE(paths.contains("tokenizer-compat/chat_template.jinja"));
  EXPECT_TRUE(paths.contains("processor_config.json"));
  EXPECT_TRUE(paths.contains("video_preprocessor_config.json"));
  EXPECT_FALSE(paths.contains("README.md"));
}

// Contract: component-aware acquisition omits shards whose tensors belong
// exclusively to unselected optional components, acquires shared shards whole,
// and produces an artifact that inspects and resolves cleanly for the selected
// entry point.
TEST_F(ResolveTest, ComponentAwareShardSelectionOmitsOptionalOnlyShards) {
  const auto q4_root = dir_.path() / "qwen4_sharded";
  std::filesystem::create_directories(q4_root / "tokenizer-compat");

  testing::Qwen4Shape shape;
  shape.include_visual = true;
  shape.include_mtp = true;
  auto all = testing::qwen4_tensors(shape);

  // Split into 3 shards:
  //  - shard 1: text-only (required)
  //  - shard 2: shared (last required text tensor + first visual tensor)
  //  - shard 3: optional-only (remaining visual + MTP tensors)
  std::vector<testing::TypedTensorSpec> required_tensors;
  std::vector<testing::TypedTensorSpec> optional_tensors;
  for (const auto& t : all) {
    if (t.name.starts_with("model.visual.") || t.name.starts_with("mtp.")) {
      optional_tensors.push_back(t);
    } else {
      required_tensors.push_back(t);
    }
  }
  ASSERT_GE(required_tensors.size(), 2U);
  ASSERT_GE(optional_tensors.size(), 2U);

  std::vector<testing::TypedTensorSpec> shard1(required_tensors.begin(),
                                               required_tensors.end() - 1);
  std::vector<testing::TypedTensorSpec> shard2 = {required_tensors.back(),
                                                  optional_tensors.front()};
  std::vector<testing::TypedTensorSpec> shard3(optional_tensors.begin() + 1,
                                               optional_tensors.end());

  const auto write_bytes = [](const std::filesystem::path& p,
                              const std::vector<std::byte>& bytes) {
    std::ofstream out(p, std::ios::binary);
    out.write(reinterpret_cast<const char*>(bytes.data()),
              static_cast<std::streamsize>(bytes.size()));
  };
  write_bytes(q4_root / "model-00001-of-00003.safetensors",
              testing::build_safetensors_shard(shard1));
  write_bytes(q4_root / "model-00002-of-00003.safetensors",
              testing::build_safetensors_shard(shard2));
  write_bytes(q4_root / "model-00003-of-00003.safetensors",
              testing::build_safetensors_shard(shard3));

  std::string index = "{\"metadata\":{},\"weight_map\":{";
  bool first = true;
  const auto add_map = [&](const std::vector<testing::TypedTensorSpec>& specs,
                           std::string_view fname) {
    for (const auto& t : specs) {
      if (!first) {
        index.push_back(',');
      }
      index.append("\"" + t.name + "\":\"" + std::string(fname) + "\"");
      first = false;
    }
  };
  add_map(shard1, "model-00001-of-00003.safetensors");
  add_map(shard2, "model-00002-of-00003.safetensors");
  add_map(shard3, "model-00003-of-00003.safetensors");
  index.append("}}");

  std::ofstream(q4_root / "model.safetensors.index.json") << index;
  std::ofstream(q4_root / "config.json") << testing::qwen4_config_json(shape);
  std::ofstream(q4_root / "generation_config.json")
      << R"({"bos_token_id":null,"eos_token_id":[12,10],"pad_token_id":10})";
  std::ofstream(q4_root / "tokenizer_config.json")
      << R"({"tokenizer_class":"Qwen4Tokenizer","auto_map":{"AutoTokenizer":["tokenization_qwen4.Qwen4Tokenizer",null]}})";
  std::ofstream(q4_root / "tiktoken.model") << "dummy-tiktoken";
  std::ofstream(q4_root / "tokenization_qwen4.py") << "# tok\n";
  std::ofstream(q4_root / "encoding_qwen4.py") << "# enc\n";

  // 1. Text-generation component selection omits optional-only shard 3 while
  // keeping required shard 1 and shared shard 2 whole.
  const ModelSelection text_only{.entry_point = EntryPoint::kTextGeneration,
                                 .extra_components = {}};
  auto text_plan = service().resolve(
      ArtifactRequest{
          .source = LocalSource{.root = q4_root, .paths = {}},
          .selection = VariantSelection{.filename = std::nullopt,
                                        .quantization = std::nullopt,
                                        .components = text_only},
          .dependencies = {}},
      nullptr, {});
  ASSERT_TRUE(text_plan) << text_plan.error().detail;
  std::set<std::string> text_paths;
  for (const auto& f : text_plan->files) {
    text_paths.insert(f.path);
  }
  EXPECT_TRUE(text_paths.contains("model-00001-of-00003.safetensors"));
  EXPECT_TRUE(text_paths.contains("model-00002-of-00003.safetensors"));
  EXPECT_FALSE(text_paths.contains("model-00003-of-00003.safetensors"));
  EXPECT_NE(text_plan->selection.find("#components=text_generation"),
            std::string::npos);

  // Acquiring, inspecting, and resolving the component-filtered artifact
  // succeeds cleanly.
  auto acquired = service().acquire(*text_plan, nullptr, {});
  ASSERT_TRUE(acquired) << acquired.error().detail;
  auto inspected = inspect(*acquired, ParseLimits{});
  ASSERT_TRUE(inspected) << inspected.error().detail;
  auto resolved = AdapterRegistry::default_adapters().resolve(
      inspected->description(), text_only);
  ASSERT_TRUE(resolved) << resolved.error().detail;
  EXPECT_EQ(resolved->family, "qwen4_moe");

  // 2. Full package acquisition (no component filter) and requesting optional
  // components both include all 3 shards.
  auto full_plan = service().resolve(
      ArtifactRequest{.source = LocalSource{.root = q4_root, .paths = {}},
                      .selection = {},
                      .dependencies = {}},
      nullptr, {});
  ASSERT_TRUE(full_plan) << full_plan.error().detail;
  std::set<std::string> full_paths;
  for (const auto& f : full_plan->files) {
    full_paths.insert(f.path);
  }
  EXPECT_TRUE(full_paths.contains("model-00001-of-00003.safetensors"));
  EXPECT_TRUE(full_paths.contains("model-00002-of-00003.safetensors"));
  EXPECT_TRUE(full_paths.contains("model-00003-of-00003.safetensors"));
}

// Contract: component-filtered shard selection shares the adapters' exact
// positive classification rules for both Qwen4 and Gemma 4. Only shards whose
// entire indexed inventory is positively identified as unselected optional
// tensors may be omitted; unknown tensors under recognized prefixes and
// out-of-bounds block/layer indices are kept and rejected identically across
// full and filtered acquisition.
TEST_F(ResolveTest, ComponentFilteringRetainsUnknownAndOutOfBoundsTensors) {
  const auto run_case = [&](std::string_view label,
                            std::vector<testing::InMemoryFile> base_files,
                            const std::string& extra_tensor_name,
                            bool expect_omitted) {
    SCOPED_TRACE(std::string(label));
    const std::string extra_shard = "model-extra.safetensors";
    auto idx_it =
        std::find_if(base_files.begin(), base_files.end(),
                     [](const testing::InMemoryFile& f) {
                       return f.path == "model.safetensors.index.json";
                     });
    ASSERT_NE(idx_it, base_files.end());
    std::string index_text(reinterpret_cast<const char*>(idx_it->bytes.data()),
                           idx_it->bytes.size());
    ASSERT_EQ(index_text.find("\"" + extra_tensor_name + "\""),
              std::string::npos);
    index_text.resize(index_text.size() - 2);
    index_text += ",\"" + extra_tensor_name + "\":\"" + extra_shard + "\"}}";
    idx_it->bytes = testing::to_bytes(index_text);
    base_files.push_back(
        {extra_shard, testing::build_safetensors_shard(
                          {{extra_tensor_name, "F32", Encoding::kF32, {8}}})});

    const ModelSelection text_only{.entry_point = EntryPoint::kTextGeneration,
                                   .extra_components = {}};
    for (const bool filtered : {false, true}) {
      SCOPED_TRACE(filtered ? "filtered" : "full");
      testing::TempDir case_dir;
      const ModelStore case_store = testing::open_store(case_dir.path());
      VariantSelection sel;
      if (filtered) {
        sel.components = text_only;
      }
      auto handle = testing::import_files(case_store, base_files, sel);
      ASSERT_TRUE(handle) << handle.error().detail;
      auto inspected = inspect(*handle, ParseLimits{});
      ASSERT_TRUE(inspected) << inspected.error().detail;
      const auto& desc = inspected->description();
      if (!desc.tensors.has_value()) {
        GTEST_FAIL() << "missing tensors";
      }
      const bool included = desc.tensors->find(extra_tensor_name).has_value();
      auto resolved =
          AdapterRegistry::default_adapters().resolve(desc, text_only);
      if (expect_omitted && filtered) {
        EXPECT_FALSE(included);
        EXPECT_TRUE(resolved) << resolved.error().detail;
      } else if (expect_omitted) {
        EXPECT_TRUE(included);
        EXPECT_TRUE(resolved) << resolved.error().detail;
      } else {
        // Unknown or out-of-bounds tensor MUST be retained and rejected
        // identically across both full and filtered acquisition.
        EXPECT_TRUE(included);
        ASSERT_FALSE(resolved);
        EXPECT_EQ(resolved.error().code, ErrorCode::kUnsupported);
        EXPECT_NE(resolved.error().detail.find(extra_tensor_name),
                  std::string::npos)
            << resolved.error().detail;
      }
    }
  };

  // Qwen4: known optional tensor in its own shard is omitted; unknown name
  // under model.visual./mtp. and out-of-bounds block/layer indices are kept
  // and strictly rejected.
  {
    testing::Qwen4Shape known_q4;
    known_q4.omit.insert("model.visual.merger.linear_fc2.bias");
    run_case("Qwen4KnownOptional", testing::qwen4_safetensors(known_q4),
             "model.visual.merger.linear_fc2.bias", /*expect_omitted=*/true);
  }
  run_case("Qwen4UnknownVisualPrefix", testing::qwen4_safetensors({}),
           "model.visual.unrecognized.weight", /*expect_omitted=*/false);
  run_case("Qwen4OutOfBoundsVisualBlock", testing::qwen4_safetensors({}),
           "model.visual.blocks.1.norm1.weight", /*expect_omitted=*/false);
  run_case("Qwen4UnknownMtpPrefix", testing::qwen4_safetensors({}),
           "mtp.unrecognized.weight", /*expect_omitted=*/false);
  run_case("Qwen4OutOfBoundsMtpLayer", testing::qwen4_safetensors({}),
           "mtp.layers.1.self_attn.q_proj.weight", /*expect_omitted=*/false);

  // Gemma 4: known optional projector/vision tensor in its own shard is
  // omitted; unknown name under model.vision_tower./model.embed_vision. and
  // out-of-bounds vision layer index are kept and strictly rejected.
  {
    testing::Gemma4Shape known_g4;
    known_g4.omit.insert("model.embed_vision.embedding_projection.weight");
    run_case("Gemma4KnownOptionalProjector",
             testing::gemma4_safetensors(known_g4),
             "model.embed_vision.embedding_projection.weight",
             /*expect_omitted=*/true);
  }
  {
    testing::Gemma4Shape known_g4_vis;
    known_g4_vis.omit.insert(
        "model.vision_tower.encoder.layers.0.input_layernorm.weight");
    run_case("Gemma4KnownOptionalVisionLayer",
             testing::gemma4_safetensors(known_g4_vis),
             "model.vision_tower.encoder.layers.0.input_layernorm.weight",
             /*expect_omitted=*/true);
  }
  run_case("Gemma4UnknownVisionPrefix", testing::gemma4_safetensors({}),
           "model.vision_tower.unrecognized.weight", /*expect_omitted=*/false);
  run_case("Gemma4OutOfBoundsVisionLayer", testing::gemma4_safetensors({}),
           "model.vision_tower.encoder.layers.1.input_layernorm.weight",
           /*expect_omitted=*/false);
  run_case("Gemma4UnknownEmbedVisionPrefix", testing::gemma4_safetensors({}),
           "model.embed_vision.extra.weight", /*expect_omitted=*/false);
}

// Contract: sharded reconciliation verifies every omitted shard against the
// recorded `#components=` selection; the marker alone cannot authorize omitting
// a shard that contains an unrecognized or selected tensor.
TEST_F(ResolveTest, ComponentReconciliationRejectsUnauthorizedOmittedShard) {
  auto files = testing::qwen4_safetensors({});
  const std::string omitted_shard = "model-extra.safetensors";
  auto idx_it = std::find_if(files.begin(), files.end(),
                             [](const testing::InMemoryFile& f) {
                               return f.path == "model.safetensors.index.json";
                             });
  ASSERT_NE(idx_it, files.end());
  std::string index_text(reinterpret_cast<const char*>(idx_it->bytes.data()),
                         idx_it->bytes.size());
  index_text.resize(index_text.size() - 2);
  index_text +=
      ",\"model.visual.unrecognized.weight\":\"" + omitted_shard + "\"}}";
  idx_it->bytes = testing::to_bytes(index_text);
  files.push_back({omitted_shard, testing::build_safetensors_shard(
                                      {{"model.visual.unrecognized.weight",
                                        "F32",
                                        Encoding::kF32,
                                        {8}}})});

  // Publish an artifact carrying `#components=text_generation` in its manifest
  // selection while omitting `model-extra.safetensors` (which indexes an
  // unrecognized tensor). Inspection MUST reject the unauthorized omission.
  testing::TempDir case_dir;
  const ModelStore case_store = testing::open_store(case_dir.path());
  const std::filesystem::path src_dir = case_dir.path() / "src";
  std::filesystem::create_directories(src_dir / "tokenizer-compat");
  for (const auto& f : files) {
    const auto p = src_dir / f.path;
    std::filesystem::create_directories(p.parent_path());
    std::ofstream out(p, std::ios::binary);
    out.write(reinterpret_cast<const char*>(f.bytes.data()),
              static_cast<std::streamsize>(f.bytes.size()));
  }
  AcquisitionService acq(case_store, transport_, {}, {});
  auto plan = acq.resolve(
      ArtifactRequest{.source = LocalSource{.root = src_dir, .paths = {}},
                      .selection = {},
                      .dependencies = {}},
      nullptr, {});
  ASSERT_TRUE(plan) << plan.error().detail;
  std::erase_if(plan->files,
                [&](const PlannedFile& f) { return f.path == omitted_shard; });
  plan->selection = "model.safetensors.index.json#components=text_generation";
  auto acquired = acq.acquire(*plan, nullptr, {});
  ASSERT_TRUE(acquired) << acquired.error().detail;
  auto inspected = inspect(*acquired, ParseLimits{});
  ASSERT_FALSE(inspected);
  EXPECT_EQ(inspected.error().code, ErrorCode::kInconsistent);
  EXPECT_NE(inspected.error().detail.find("model.visual.unrecognized.weight"),
            std::string::npos)
      << inspected.error().detail;
}

}  // namespace
}  // namespace metallm::models
