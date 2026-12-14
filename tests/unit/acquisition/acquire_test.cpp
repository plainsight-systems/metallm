// Contracts of AcquisitionService::acquire, observed through the public
// service and the TEST-ONLY scripted HttpTransport: verified publication,
// redirect following with per-hop credential scoping, typed HTTP failures,
// resume with Range/If-Range, restart on changed content, writer-lock
// coordination, cancellation, limits, plan validation and local import.
// Digests are checked against CommonCrypto, not the library's own hashing.

#include <gtest/gtest.h>

#include <atomic>
#include <barrier>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include "metallm/models/acquisition.hpp"
#include "support/digests.hpp"
#include "support/fixtures.hpp"
#include "support/scripted_transport.hpp"

namespace metallm::models {
namespace {

using testing::redirect;
using testing::reply;
using testing::ScriptedResource;
using testing::ScriptedResponse;
using testing::ScriptedTransport;
using testing::TempDir;

constexpr const char* kCommit = "0123456789abcdef0123456789abcdef01234567";
constexpr const char* kToken = "hf_secret_token_value";

using testing::git_blob_sha1_hex;
using testing::sha256_hex;

// NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
std::string pattern(std::size_t size, char seed) {
  std::string text(size, '\0');
  for (std::size_t i = 0; i < size; ++i) {
    text[i] = static_cast<char>(seed + static_cast<char>(i % 31));
  }
  return text;
}

std::string read_artifact_file(const ArtifactHandle& handle,
                               std::uint32_t index) {
  auto mapping = handle.map_file(index);
  if (!mapping) {
    ADD_FAILURE() << mapping.error().detail;
    return {};
  }
  const auto bytes = mapping->bytes();
  return {reinterpret_cast<const char*>(bytes.data()), bytes.size()};
}

// Records events and checks they never overlap.
class RecordingProgress final : public ProgressSink {
 public:
  void on_progress(const ProgressEvent& event) override {
    EXPECT_FALSE(inside_.exchange(true)) << "progress calls overlapped";
    events.push_back(event);
    inside_.store(false);
  }
  std::vector<ProgressEvent> events;

 private:
  std::atomic<bool> inside_{false};
};

class AcquireTest : public ::testing::Test {
 protected:
  AcquireTest() : store_(testing::open_store(dir_.path() / "store")) {
    limits_.min_free_disk_bytes = 0;
    limits_.write_buffer_bytes = 16;  // Exercise buffer flushing.
  }

  AcquisitionService service() {
    return AcquisitionService(
        store_, transport_, Credentials{.hugging_face_token = kToken}, limits_);
  }

  static std::string hub_url(const std::string& path) {
    return std::string("https://huggingface.co/org/model/resolve/") + kCommit +
           "/" + path;
  }

  // A two-file Hub plan: an LFS weight served from a CDN after a redirect,
  // and a small git file served directly.
  DownloadPlan hub_plan() {
    DownloadPlan plan;
    plan.sources.push_back(
        SourceIdentity{.kind = SourceIdentity::Kind::kHuggingFace,
                       .locator = "org/model",
                       .requested_revision = "main",
                       .resolved_revision = kCommit});
    plan.selection = "model.safetensors";
    plan.files.push_back(PlannedFile{
        .source = 0,
        .path = "model.safetensors",
        .role = FileRole::kWeights,
        .origin = hub_url("model.safetensors"),
        .expected_length = weights_.size(),
        .source_digest =
            SourceDigest{.algorithm = SourceDigest::Algorithm::kSha256,
                         .hex = sha256_hex(weights_)},
        .validator = "\"" + sha256_hex(weights_) + "\""});
    plan.files.push_back(PlannedFile{
        .source = 0,
        .path = "config.json",
        .role = FileRole::kConfig,
        .origin = hub_url("config.json"),
        .expected_length = config_.size(),
        .source_digest =
            SourceDigest{.algorithm = SourceDigest::Algorithm::kGitBlobSha1,
                         .hex = git_blob_sha1_hex(config_)},
        .validator = std::nullopt});
    return plan;
  }

  void serve_hub() {
    transport_->serve(
        hub_url("model.safetensors"),
        ScriptedResource{
            .body = {}, .etag = {}, .ranges = false, .extra_headers = {}});
    // Every resolve request redirects to the CDN object.
    for (int i = 0; i < 32; ++i) {
      transport_->enqueue(hub_url("model.safetensors"), redirect(302, kCdn));
    }
    ScriptedResource weights;
    weights.body = weights_;
    weights.etag = "\"s3-etag-differs\"";
    transport_->serve(kCdn, weights);
    ScriptedResource config;
    config.body = config_;
    transport_->serve(hub_url("config.json"), config);
  }

  static constexpr const char* kCdn = "https://cdn.example/obj?sig=abc";
  TempDir dir_;
  ModelStore store_;
  std::shared_ptr<ScriptedTransport> transport_ =
      std::make_shared<ScriptedTransport>();
  AcquisitionLimits limits_;
  std::string weights_ = pattern(1000, 'A');
  std::string config_ = R"({"model_type":"qwen3"})";
};

// Contract: success means a published artifact whose bytes, lengths and
// local digests match the source, with the token sent only to the endpoint
// and absent from progress and the store. Catches leaking the token to a CDN
// or recording it under the root.
TEST_F(AcquireTest, PublishesVerifiedArtifactAndScopesToken) {
  serve_hub();
  RecordingProgress progress;
  auto handle = service().acquire(hub_plan(), &progress, {});
  ASSERT_TRUE(handle) << handle.error().detail;
  const ArtifactManifest& manifest = handle->manifest();
  ASSERT_EQ(manifest.files.size(), 2U);
  EXPECT_EQ(manifest.sources[0].resolved_revision, kCommit);
  EXPECT_EQ(manifest.selection, "model.safetensors");
  for (std::uint32_t i = 0; i < 2; ++i) {
    const ManifestFile& file = manifest.files[i];
    const std::string& expected =
        file.path == "config.json" ? config_ : weights_;
    EXPECT_EQ(read_artifact_file(*handle, i), expected);
    EXPECT_EQ(file.length, expected.size());
    EXPECT_EQ(testing::hex_of(file.content_digest), sha256_hex(expected));
    ASSERT_TRUE(file.source_digest);
  }
  // The token reaches the Hub, never the CDN.
  for (const auto& request : transport_->requests()) {
    const std::string* auth =
        ScriptedTransport::header(request, "Authorization");
    if (request.url.starts_with("https://huggingface.co/")) {
      ASSERT_NE(auth, nullptr) << request.url;
      EXPECT_EQ(*auth, std::string("Bearer ") + kToken);
    } else {
      EXPECT_EQ(auth, nullptr) << request.url;
    }
    EXPECT_EQ(*ScriptedTransport::header(request, "Accept-Encoding"),
              "identity");
  }
  // Progress: transfers, verification, then publication; no credentials.
  ASSERT_FALSE(progress.events.empty());
  EXPECT_EQ(progress.events.back().phase, ProgressEvent::Phase::kPublishing);
  for (const auto& event : progress.events) {
    EXPECT_EQ(event.path.find(kToken), std::string::npos);
  }
  // Nothing in the store root mentions the token.
  for (const auto& entry : std::filesystem::recursive_directory_iterator(
           store_.effective_directory())) {
    if (entry.is_regular_file()) {
      std::ifstream in(entry.path());
      const std::string text((std::istreambuf_iterator<char>(in)), {});
      EXPECT_EQ(text.find(kToken), std::string::npos) << entry.path();
    }
  }
}

// Contract: the artifact ID is content-addressed, so re-acquiring a pinned
// plan returns the published artifact without network traffic.
TEST_F(AcquireTest, ReacquiringAPublishedPlanTransfersNothing) {
  serve_hub();
  auto first = service().acquire(hub_plan(), nullptr, {});
  ASSERT_TRUE(first) << first.error().detail;
  const std::size_t requests = transport_->requests().size();
  auto second = service().acquire(hub_plan(), nullptr, {});
  ASSERT_TRUE(second) << second.error().detail;
  EXPECT_EQ(second->manifest().id, first->manifest().id);
  EXPECT_EQ(transport_->requests().size(), requests);
}

// Contract: a transient drop keeps verified bytes and the retry resumes with
// Range; digest-pinned files skip If-Range because CDN validators differ.
TEST_F(AcquireTest, ResumesAfterConnectionDropWithRange) {
  serve_hub();
  ScriptedResponse dropped = reply(200, {{"Content-Length", "1000"}}, weights_);
  dropped.drop_after = 600;
  transport_->enqueue(kCdn, dropped);
  limits_.max_concurrent_transfers = 1;
  auto failed = service().acquire(hub_plan(), nullptr, {});
  ASSERT_FALSE(failed);
  EXPECT_EQ(failed.error().code, ErrorCode::kNetwork);
  EXPECT_EQ(failed.error().retryability, Retryability::kTransient);
  EXPECT_EQ(failed.error().file, "model.safetensors");
  EXPECT_EQ(failed.error().detail.find(kToken), std::string::npos);

  auto resumed = service().acquire(hub_plan(), nullptr, {});
  ASSERT_TRUE(resumed) << resumed.error().detail;
  const auto cdn = transport_->requests_for(kCdn);
  ASSERT_EQ(cdn.size(), 2U);
  EXPECT_EQ(ScriptedTransport::header(cdn[0], "Range"), nullptr);
  ASSERT_NE(ScriptedTransport::header(cdn[1], "Range"), nullptr);
  EXPECT_EQ(*ScriptedTransport::header(cdn[1], "Range"), "bytes=600-");
  // Digest-pinned files resume without If-Range: CDN validators differ.
  EXPECT_EQ(ScriptedTransport::header(cdn[1], "If-Range"), nullptr);
  const std::uint32_t index =
      resumed->manifest().files[0].path == "model.safetensors" ? 0 : 1;
  EXPECT_EQ(read_artifact_file(*resumed, index), weights_);
}

// Contract: a server that ignores Range causes a clean restart, not a
// corrupt concatenation.
TEST_F(AcquireTest, RangeIgnoredByServerRestartsFromZero) {
  serve_hub();
  ScriptedResponse dropped = reply(200, {}, weights_);
  dropped.drop_after = 500;
  transport_->enqueue(kCdn, dropped);
  ASSERT_FALSE(service().acquire(hub_plan(), nullptr, {}));
  ScriptedResource no_ranges;
  no_ranges.body = weights_;
  no_ranges.ranges = false;
  transport_->serve(kCdn, no_ranges);
  auto handle = service().acquire(hub_plan(), nullptr, {});
  ASSERT_TRUE(handle) << handle.error().detail;
  const auto cdn = transport_->requests_for(kCdn);
  EXPECT_NE(ScriptedTransport::header(cdn.back(), "Range"), nullptr);
  bool found = false;
  for (std::uint32_t i = 0; i < 2; ++i) {
    if (handle->manifest().files[i].path == "model.safetensors") {
      EXPECT_EQ(read_artifact_file(*handle, i), weights_);
      found = true;
    }
  }
  EXPECT_TRUE(found);
}

// Contract: each source digest algorithm (LFS SHA-256, git blob SHA-1) is
// verified; a mismatch publishes nothing and the bad bytes are not resumed.
TEST_F(AcquireTest, DigestMismatchFailsAndDiscardsPartialData) {
  struct Row {
    const char* file;
    std::string url;
    std::string* body;
  };
  const Row rows[] = {{"model.safetensors", kCdn, &weights_},
                      {"config.json", hub_url("config.json"), &config_}};
  for (const Row& row : rows) {
    SCOPED_TRACE(row.file);
    TempDir dir;
    store_ = testing::open_store(dir.path());
    transport_ = std::make_shared<ScriptedTransport>();
    serve_hub();
    ScriptedResource corrupt;
    corrupt.body = *row.body;
    corrupt.body[5] = '!';
    transport_->serve(row.url, corrupt);
    auto failed = service().acquire(hub_plan(), nullptr, {});
    ASSERT_FALSE(failed);
    EXPECT_EQ(failed.error().code, ErrorCode::kIntegrity);
    EXPECT_EQ(failed.error().stage, Stage::kVerification);
    EXPECT_EQ(failed.error().file, row.file);
    EXPECT_TRUE(store_.list()->empty());

    ScriptedResource good;
    good.body = *row.body;
    transport_->serve(row.url, good);
    ASSERT_TRUE(service().acquire(hub_plan(), nullptr, {}));
    EXPECT_EQ(ScriptedTransport::header(
                  transport_->requests_for(row.url).back(), "Range"),
              nullptr);
  }
}

// Contract: bytes beyond the planned length are an integrity failure.
TEST_F(AcquireTest, WrongLengthIsAnIntegrityError) {
  serve_hub();
  ScriptedResource longer;
  longer.body = weights_ + "extra";
  transport_->serve(kCdn, longer);
  auto failed = service().acquire(hub_plan(), nullptr, {});
  ASSERT_FALSE(failed);
  EXPECT_EQ(failed.error().code, ErrorCode::kIntegrity);
}

// Contract: HTTP failures map to typed codes with retryability the caller
// can act on, Hub error headers refine the code, and the detail names the
// server's error. Catches retrying permanent failures or giving up on
// transient ones.
TEST_F(AcquireTest, HttpStatusErrorsAreTypedAndRetryable) {
  struct Row {
    std::vector<HttpHeader> headers;
    int status;
    ErrorCode code;
    Retryability retry;
  };
  const Row rows[] = {
      {{}, 401, ErrorCode::kPermissionDenied, Retryability::kPermanent},
      {{}, 403, ErrorCode::kPermissionDenied, Retryability::kPermanent},
      {{}, 404, ErrorCode::kNotFound, Retryability::kPermanent},
      {{{"X-Error-Code", "RepoNotFound"}},
       401,
       ErrorCode::kNotFound,
       Retryability::kPermanent},
      {{{"X-Error-Code", "GatedRepo"}},
       403,
       ErrorCode::kPermissionDenied,
       Retryability::kPermanent},
      {{}, 408, ErrorCode::kNetwork, Retryability::kTransient},
      {{}, 429, ErrorCode::kNetwork, Retryability::kTransient},
      {{}, 500, ErrorCode::kNetwork, Retryability::kTransient},
      {{}, 503, ErrorCode::kNetwork, Retryability::kTransient},
      {{}, 400, ErrorCode::kProtocol, Retryability::kPermanent},
  };
  serve_hub();
  for (const Row& row : rows) {
    SCOPED_TRACE(row.status);
    transport_->enqueue(hub_url("config.json"), reply(row.status, row.headers));
    auto failed = service().acquire(hub_plan(), nullptr, {});
    ASSERT_FALSE(failed);
    EXPECT_EQ(failed.error().code, row.code);
    EXPECT_EQ(failed.error().retryability, row.retry);
    EXPECT_EQ(failed.error().stage, Stage::kTransfer);
    EXPECT_EQ(failed.error().file, "config.json");
  }
  transport_->enqueue(hub_url("config.json"),
                      reply(404, {{"x-error-code", "EntryNotFound"},
                                  {"x-error-message", "Entry not found"}}));
  auto detailed = service().acquire(hub_plan(), nullptr, {});
  ASSERT_FALSE(detailed);
  EXPECT_NE(detailed.error().detail.find("EntryNotFound"), std::string::npos);
}

// Contract: acquisition follows relative, scheme-relative and absolute
// redirects itself and attaches the token on each hop only when that hop is
// the endpoint's own host and port. Catches forwarding the token across a
// redirect or matching hosts by prefix.
TEST_F(AcquireTest, RedirectsCarryTheTokenOnlyToTheEndpoint) {
  DownloadPlan plan = hub_plan();
  plan.files.erase(plan.files.begin());  // config.json only.
  const std::string cdn = "https://cdn.example/o?sig=1";
  transport_->enqueue(hub_url("config.json"),
                      reply(307, {{"Location", "/cache/config.json"}}, "x"));
  transport_->enqueue("https://huggingface.co/cache/config.json",
                      reply(302, {{"location", "//cdn.example/o?sig=1"}}));
  ScriptedResource config;
  config.body = config_;
  transport_->serve(cdn, config);
  auto handle = service().acquire(plan, nullptr, {});
  ASSERT_TRUE(handle) << handle.error().detail;
  EXPECT_EQ(read_artifact_file(*handle, 0), config_);
  const auto requests = transport_->requests();
  ASSERT_EQ(requests.size(), 3U);
  for (std::size_t i = 0; i < 2; ++i) {
    const std::string* auth =
        ScriptedTransport::header(requests[i], "Authorization");
    ASSERT_NE(auth, nullptr) << requests[i].url;
    EXPECT_EQ(*auth, std::string("Bearer ") + kToken);
  }
  EXPECT_EQ(requests[2].url, cdn);
  EXPECT_EQ(ScriptedTransport::header(requests[2], "Authorization"), nullptr);

  for (const char* lookalike :
       {"https://huggingface.co.evil.com/x", "https://huggingface.co:8443/x"}) {
    SCOPED_TRACE(lookalike);
    TempDir dir;
    store_ = testing::open_store(dir.path());
    transport_ = std::make_shared<ScriptedTransport>();
    transport_->enqueue(hub_url("config.json"), redirect(302, lookalike));
    transport_->serve(lookalike, config);
    ASSERT_TRUE(service().acquire(plan, nullptr, {}));
    EXPECT_EQ(ScriptedTransport::header(transport_->requests().back(),
                                        "Authorization"),
              nullptr);
  }
}

// Contract: redirect chains are bounded and never leave https. Catches an
// unbounded loop or a downgrade to plain http.
TEST_F(AcquireTest, RejectsRedirectLoopsAndPlainHttpTargets) {
  DownloadPlan plan = hub_plan();
  plan.files.erase(plan.files.begin());
  limits_.max_redirects = 2;
  for (int i = 0; i < 4; ++i) {
    transport_->enqueue(hub_url("config.json"),
                        redirect(302, hub_url("config.json")));
  }
  auto loop = service().acquire(plan, nullptr, {});
  ASSERT_FALSE(loop);
  EXPECT_EQ(loop.error().code, ErrorCode::kProtocol);
  EXPECT_EQ(transport_->requests().size(), 3U);

  transport_ = std::make_shared<ScriptedTransport>();
  transport_->enqueue(hub_url("config.json"),
                      redirect(301, "http://cdn.example/config.json"));
  auto downgrade = service().acquire(plan, nullptr, {});
  ASSERT_FALSE(downgrade);
  EXPECT_EQ(downgrade.error().code, ErrorCode::kProtocol);
  EXPECT_EQ(transport_->requests().size(), 1U);
}

// Contract: a resumed transfer accepts only a 206 whose Content-Range starts
// at the resume offset and ends at the full length. Catches splicing a
// mismatched range onto partial data.
TEST_F(AcquireTest, ResumeRejectsMismatchedContentRange) {
  serve_hub();
  limits_.max_concurrent_transfers = 1;
  ScriptedResponse dropped = reply(200, {{"Content-Length", "1000"}}, weights_);
  dropped.drop_after = 600;
  transport_->enqueue(kCdn, dropped);
  ASSERT_FALSE(service().acquire(hub_plan(), nullptr, {}));
  transport_->enqueue(kCdn, reply(206, {{"Content-Range", "bytes 0-399/1000"}},
                                  weights_.substr(0, 400)));
  auto mismatched = service().acquire(hub_plan(), nullptr, {});
  ASSERT_FALSE(mismatched);
  EXPECT_EQ(mismatched.error().code, ErrorCode::kProtocol);
  EXPECT_EQ(mismatched.error().retryability, Retryability::kTransient);
  EXPECT_TRUE(store_.list()->empty());
}

DownloadPlan https_plan(const std::string& body, std::string validator) {
  DownloadPlan plan;
  plan.sources.push_back(
      SourceIdentity{.kind = SourceIdentity::Kind::kHttps,
                     .locator = "https://files.example/m.gguf",
                     .requested_revision = {},
                     .resolved_revision = {}});
  plan.selection = "m.gguf";
  plan.files.push_back(PlannedFile{.source = 0,
                                   .path = "m.gguf",
                                   .role = FileRole::kWeights,
                                   .origin = "https://files.example/m.gguf",
                                   .expected_length = body.size(),
                                   .source_digest = std::nullopt,
                                   .validator = std::move(validator)});
  return plan;
}

// Contract: without a digest the validator is the content identity: resume
// sends If-Range, and content that changed at the source is refused.
TEST_F(AcquireTest, HttpsResumeUsesIfRangeAndDetectsChangedContent) {
  const std::string url = "https://files.example/m.gguf";
  const std::string body = pattern(300, 'a');
  ScriptedResource resource;
  resource.body = body;
  resource.etag = "\"v1\"";
  transport_->serve(url, resource);
  ScriptedResponse dropped =
      reply(200, {{"ETag", "\"v1\""}, {"Content-Length", "300"}}, body);
  dropped.drop_after = 100;
  transport_->enqueue(url, dropped);
  ASSERT_FALSE(service().acquire(https_plan(body, "\"v1\""), nullptr, {}));
  auto handle = service().acquire(https_plan(body, "\"v1\""), nullptr, {});
  ASSERT_TRUE(handle) << handle.error().detail;
  EXPECT_EQ(read_artifact_file(*handle, 0), body);
  EXPECT_FALSE(handle->manifest().files[0].source_digest);  // Unverified.
  EXPECT_EQ(handle->manifest().files[0].validator, "\"v1\"");
  const auto requests = transport_->requests_for(url);
  EXPECT_EQ(*ScriptedTransport::header(requests.back(), "If-Range"), "\"v1\"");

  // The file changed at the source: If-Range fails, the server sends the new
  // content with a new ETag, and acquisition refuses it.
  const std::string changed = pattern(300, 'b');
  const std::string url2 = "https://files.example/m.gguf";
  ScriptedResponse partial =
      reply(200, {{"ETag", "\"v1\""}, {"Content-Length", "300"}}, changed);
  partial.drop_after = 50;
  TempDir other;
  ModelStore store2 = testing::open_store(other.path());
  auto transport2 = std::make_shared<ScriptedTransport>();
  transport2->enqueue(url2, partial);
  ScriptedResource v2;
  v2.body = changed;
  v2.etag = "\"v2\"";
  transport2->serve(url2, v2);
  AcquisitionService service2(store2, transport2, {}, limits_);
  ASSERT_FALSE(service2.acquire(https_plan(body, "\"v1\""), nullptr, {}));
  auto refused = service2.acquire(https_plan(body, "\"v1\""), nullptr, {});
  ASSERT_FALSE(refused);
  EXPECT_EQ(refused.error().code, ErrorCode::kInconsistent);
}

// Contract: cancellation is one terminal result that publishes nothing and
// keeps resumable data.
TEST_F(AcquireTest, CancellationKeepsPartialDataForResume) {
  serve_hub();
  limits_.max_concurrent_transfers = 1;
  std::stop_source stop;
  transport_->stop_after(kCdn, 300, stop);
  auto cancelled = service().acquire(hub_plan(), nullptr, stop.get_token());
  ASSERT_FALSE(cancelled);
  EXPECT_EQ(cancelled.error().code, ErrorCode::kCancelled);
  EXPECT_TRUE(store_.list()->empty());

  transport_ = std::make_shared<ScriptedTransport>();
  serve_hub();
  auto resumed = service().acquire(hub_plan(), nullptr, {});
  ASSERT_TRUE(resumed) << resumed.error().detail;
  const auto cdn = transport_->requests_for(kCdn);
  ASSERT_FALSE(cdn.empty());
  ASSERT_NE(ScriptedTransport::header(cdn.front(), "Range"), nullptr);
}

// Contract: concurrent acquisitions of one plan coordinate through the
// writer lock: one transfer, one artifact.
TEST_F(AcquireTest, ConcurrentAcquisitionsOfOnePlanTransferOnce) {
  serve_hub();
  std::optional<Result<ArtifactHandle>> a;
  std::optional<Result<ArtifactHandle>> b;
  {
    std::jthread first([&] { a = service().acquire(hub_plan(), nullptr, {}); });
    std::jthread second(
        [&] { b = service().acquire(hub_plan(), nullptr, {}); });
  }
  if (!a.has_value() || !b.has_value() || !a->has_value() || !b->has_value()) {
    GTEST_FAIL() << "an acquisition failed";
  }
  EXPECT_EQ((*a)->manifest().id, (*b)->manifest().id);
  EXPECT_EQ(transport_->requests_for(hub_url("config.json")).size(), 1U);
}

// Contract: concurrent acquisitions of distinct plans through independently
// opened ModelStore handles on the same root are isolated in staging and each
// publishes exactly its own manifest's files and bytes. Catches shared staging
// path collisions across separate store handles.
TEST_F(AcquireTest,
       ConcurrentDifferentPlansAcrossIndependentStoresStayIsolated) {
  constexpr int kTrials = 8;
  constexpr int kFilesPerPlan = 8;
  constexpr std::size_t kPayloadBytes = 256;

  auto make_plan = [](const std::string& tag, char seed,
                      ScriptedTransport& transport) {
    DownloadPlan plan;
    const std::string base = "https://files.example/" + tag;
    plan.sources.push_back(SourceIdentity{.kind = SourceIdentity::Kind::kHttps,
                                          .locator = base,
                                          .requested_revision = {},
                                          .resolved_revision = {}});
    plan.selection = tag;
    std::vector<std::string> bodies;
    bodies.reserve(kFilesPerPlan);
    for (int i = 0; i < kFilesPerPlan; ++i) {
      const std::string name = "weight" + std::to_string(i) + ".bin";
      std::string origin = base;
      origin += '/';
      origin += name;
      std::string body = pattern(kPayloadBytes, static_cast<char>(seed + i));
      ScriptedResource resource;
      resource.body = body;
      transport.serve(origin, resource);
      plan.files.push_back(PlannedFile{
          .source = 0,
          .path = name,
          .role = FileRole::kWeights,
          .origin = origin,
          .expected_length = body.size(),
          .source_digest =
              SourceDigest{.algorithm = SourceDigest::Algorithm::kSha256,
                           .hex = sha256_hex(body)},
          .validator = std::nullopt});
      bodies.push_back(std::move(body));
    }
    return std::pair{std::move(plan), std::move(bodies)};
  };

  auto verify_artifact = [](const ArtifactHandle& handle,
                            const std::vector<std::string>& expected_bodies) {
    const ArtifactManifest& manifest = handle.manifest();
    ASSERT_EQ(manifest.files.size(), expected_bodies.size());
    for (std::uint32_t i = 0; i < manifest.files.size(); ++i) {
      const ManifestFile& file = manifest.files[i];
      const std::string expected_path = "weight" + std::to_string(i) + ".bin";
      EXPECT_EQ(file.path, expected_path);
      EXPECT_EQ(file.length, expected_bodies[i].size());
      EXPECT_EQ(testing::hex_of(file.content_digest),
                sha256_hex(expected_bodies[i]));
      EXPECT_EQ(read_artifact_file(handle, i), expected_bodies[i]);
    }
  };

  for (int trial = 0; trial < kTrials; ++trial) {
    SCOPED_TRACE(trial);
    TempDir shared_root;
    ModelStore store_a = testing::open_store(shared_root.path());
    ModelStore store_b = testing::open_store(shared_root.path());
    auto transport = std::make_shared<ScriptedTransport>();
    auto [plan_a, bodies_a] = make_plan("plan-a", 'a', *transport);
    auto [plan_b, bodies_b] = make_plan("plan-b", 'A', *transport);
    AcquisitionService service_a(store_a, transport, {}, limits_);
    AcquisitionService service_b(store_b, transport, {}, limits_);

    std::optional<Result<ArtifactHandle>> result_a;
    std::optional<Result<ArtifactHandle>> result_b;
    std::barrier start(2);
    {
      std::jthread worker_a([&] {
        start.arrive_and_wait();
        result_a = service_a.acquire(plan_a, nullptr, {});
      });
      std::jthread worker_b([&] {
        start.arrive_and_wait();
        result_b = service_b.acquire(plan_b, nullptr, {});
      });
    }
    if (!result_a.has_value() || !result_a->has_value()) {
      GTEST_FAIL() << (result_a.has_value() ? result_a->error().detail
                                            : "worker_a produced no result");
    }
    if (!result_b.has_value() || !result_b->has_value()) {
      GTEST_FAIL() << (result_b.has_value() ? result_b->error().detail
                                            : "worker_b produced no result");
    }
    const ArtifactHandle& handle_a = result_a->value();
    const ArtifactHandle& handle_b = result_b->value();
    EXPECT_NE(handle_a.manifest().id, handle_b.manifest().id);

    verify_artifact(handle_a, bodies_a);
    verify_artifact(handle_b, bodies_b);

    auto reopened_a = store_b.open_artifact(handle_a.manifest().id);
    ASSERT_TRUE(reopened_a) << reopened_a.error().detail;
    verify_artifact(*reopened_a, bodies_a);

    auto reopened_b = store_a.open_artifact(handle_b.manifest().id);
    ASSERT_TRUE(reopened_b) << reopened_b.error().detail;
    verify_artifact(*reopened_b, bodies_b);
  }
}

// Contract: a known-empty remote file (expected_length == 0) transfers
// through HTTP normally, publishes a real zero-length file with the SHA-256
// of empty bytes and an empty mapping, and enforces digest, length and HTTP
// error boundaries without manufacturing a fake artifact.
TEST_F(AcquireTest, AcquiresKnownEmptyRemoteFileAndEnforcesBoundaries) {
  const auto empty_plan = [&](std::optional<SourceDigest> merges_digest) {
    DownloadPlan plan;
    plan.sources.push_back(
        SourceIdentity{.kind = SourceIdentity::Kind::kHuggingFace,
                       .locator = "org/model",
                       .requested_revision = "main",
                       .resolved_revision = kCommit});
    plan.selection = "empty-sidecar";
    plan.files.push_back(PlannedFile{
        .source = 0,
        .path = "config.json",
        .role = FileRole::kConfig,
        .origin = hub_url("config.json"),
        .expected_length = config_.size(),
        .source_digest =
            SourceDigest{.algorithm = SourceDigest::Algorithm::kSha256,
                         .hex = sha256_hex(config_)},
        .validator = std::nullopt});
    plan.files.push_back(PlannedFile{.source = 0,
                                     .path = "merges.txt",
                                     .role = FileRole::kTokenizer,
                                     .origin = hub_url("merges.txt"),
                                     .expected_length = 0,
                                     .source_digest = std::move(merges_digest),
                                     .validator = std::nullopt});
    return plan;
  };

  const SourceDigest empty_sha256{.algorithm = SourceDigest::Algorithm::kSha256,
                                  .hex = sha256_hex("")};
  ScriptedResource config_res;
  config_res.body = config_;
  ScriptedResource empty_res;
  empty_res.body = "";
  transport_->serve(hub_url("config.json"), config_res);
  transport_->serve(hub_url("merges.txt"), empty_res);

  const DownloadPlan valid_plan = empty_plan(empty_sha256);
  auto handle = service().acquire(valid_plan, nullptr, {});
  ASSERT_TRUE(handle) << handle.error().detail;
  ASSERT_EQ(handle->manifest().files.size(), 2U);

  auto verify_empty_sidecar = [&](const ArtifactHandle& h) {
    bool found = false;
    for (std::uint32_t i = 0; i < h.manifest().files.size(); ++i) {
      const ManifestFile& file = h.manifest().files[i];
      if (file.path == "merges.txt") {
        found = true;
        EXPECT_EQ(file.length, 0U);
        EXPECT_EQ(testing::hex_of(file.content_digest), sha256_hex(""));
        auto mapping = h.map_file(i);
        ASSERT_TRUE(mapping) << mapping.error().detail;
        EXPECT_TRUE(mapping->bytes().empty());
      }
    }
    EXPECT_TRUE(found);
  };
  verify_empty_sidecar(*handle);

  auto reopened = store_.open_artifact(handle->manifest().id);
  ASSERT_TRUE(reopened) << reopened.error().detail;
  verify_empty_sidecar(*reopened);

  // Re-acquiring the pinned artifact deduplicates without transferring again.
  const std::size_t before = transport_->requests().size();
  auto again = service().acquire(valid_plan, nullptr, {});
  ASSERT_TRUE(again) << again.error().detail;
  EXPECT_EQ(again->manifest().id, handle->manifest().id);
  EXPECT_EQ(transport_->requests().size(), before);

  // Zero-length failure boundaries: wrong digest, unexpected body bytes, and
  // HTTP failure on a fresh planned-empty file must not publish an artifact.
  struct FailureCase {
    const char* name;
    SourceDigest digest;
    ScriptedResponse response;
    ErrorCode expected_code;
    Stage expected_stage;
  };
  const FailureCase cases[] = {
      {"wrong digest",
       SourceDigest{.algorithm = SourceDigest::Algorithm::kSha256,
                    .hex = sha256_hex("not empty")},
       reply(200, {{"Content-Length", "0"}}, ""), ErrorCode::kIntegrity,
       Stage::kVerification},
      {"unexpected bytes", empty_sha256,
       reply(200, {{"Content-Length", "1"}}, "x"), ErrorCode::kIntegrity,
       Stage::kTransfer},
      {"http not found", empty_sha256, reply(404, {}, ""), ErrorCode::kNotFound,
       Stage::kTransfer},
      {"http server error", empty_sha256, reply(503, {}, ""),
       ErrorCode::kNetwork, Stage::kTransfer},
  };
  for (const FailureCase& row : cases) {
    SCOPED_TRACE(row.name);
    TempDir case_dir;
    ModelStore case_store = testing::open_store(case_dir.path());
    auto case_transport = std::make_shared<ScriptedTransport>();
    case_transport->serve(hub_url("config.json"), config_res);
    case_transport->enqueue(hub_url("merges.txt"), row.response);
    AcquisitionService case_service(case_store, case_transport,
                                    Credentials{.hugging_face_token = kToken},
                                    limits_);
    const DownloadPlan plan = empty_plan(row.digest);
    auto failed = case_service.acquire(plan, nullptr, {});
    ASSERT_FALSE(failed);
    EXPECT_EQ(failed.error().code, row.expected_code);
    EXPECT_EQ(failed.error().stage, row.expected_stage);
    EXPECT_EQ(failed.error().file, "merges.txt");
    EXPECT_TRUE(case_store.list()->empty());

    // A failed fresh empty GET must not leave a staged zero-length file that
    // causes a subsequent attempt to skip GET and publish on another failure.
    if (row.expected_code == ErrorCode::kNetwork) {
      case_transport->enqueue(hub_url("merges.txt"), reply(404, {}, ""));
      auto retry_failed = case_service.acquire(plan, nullptr, {});
      ASSERT_FALSE(retry_failed);
      EXPECT_EQ(retry_failed.error().code, ErrorCode::kNotFound);
      EXPECT_TRUE(case_store.list()->empty());
    }
  }
}

// Contract: artifact size and free-disk limits are enforced before transfer
// when lengths are planned and while streaming when they are not.
TEST_F(AcquireTest, EnforcesArtifactAndDiskLimits) {
  serve_hub();
  limits_.max_artifact_bytes = 100;
  auto large = service().acquire(hub_plan(), nullptr, {});
  ASSERT_FALSE(large);
  EXPECT_EQ(large.error().code, ErrorCode::kLimitExceeded);
  EXPECT_TRUE(transport_->requests().empty());

  limits_.max_artifact_bytes = 1ULL << 40U;
  limits_.min_free_disk_bytes = UINT64_MAX / 2;
  auto full = service().acquire(hub_plan(), nullptr, {});
  ASSERT_FALSE(full);
  EXPECT_EQ(full.error().code, ErrorCode::kResourceExhausted);

  // Without a planned length, the byte budget is enforced while streaming.
  limits_.min_free_disk_bytes = 0;
  limits_.max_artifact_bytes = 500;
  DownloadPlan plan = hub_plan();
  plan.files.resize(1);
  plan.files[0].expected_length.reset();
  auto streamed = service().acquire(plan, nullptr, {});
  ASSERT_FALSE(streamed);
  EXPECT_EQ(streamed.error().code, ErrorCode::kLimitExceeded);
}

// Contract: a plan is validated before any transfer: pinned revisions,
// https origins, unique and safe artifact paths that cannot escape the
// artifact or overwrite the store's reserved files.
TEST_F(AcquireTest, RejectsMalformedPlans) {
  struct Row {
    const char* name;
    void (*mutate)(DownloadPlan&);
  };
  const Row rows[] = {
      {"unpinned revision",
       [](DownloadPlan& p) { p.sources[0].resolved_revision = "main"; }},
      {"duplicate path",
       [](DownloadPlan& p) { p.files[1].path = p.files[0].path; }},
      {"plain http origin",
       [](DownloadPlan& p) { p.files[0].origin = "http://huggingface.co/x"; }},
      {"unknown source", [](DownloadPlan& p) { p.files[1].source = 7; }},
      {"parent path", [](DownloadPlan& p) { p.files[1].path = "../escape"; }},
      {"absolute path", [](DownloadPlan& p) { p.files[1].path = "/abs"; }},
      {"empty segment", [](DownloadPlan& p) { p.files[1].path = "a//b"; }},
      {"backslash", [](DownloadPlan& p) { p.files[1].path = "a\\b"; }},
      {"reserved manifest name",
       [](DownloadPlan& p) { p.files[1].path = ".metallm-manifest.json"; }},
      {"reserved lease name",
       [](DownloadPlan& p) { p.files[1].path = "dir/.metallm-lease"; }},
      {"non-hex digest",
       [](DownloadPlan& p) { p.files[0].source_digest->hex[0] = 'g'; }},
  };
  for (const Row& row : rows) {
    SCOPED_TRACE(row.name);
    DownloadPlan plan = hub_plan();
    row.mutate(plan);
    auto result = service().acquire(plan, nullptr, {});
    ASSERT_FALSE(result);
    EXPECT_EQ(result.error().code, ErrorCode::kInvalidArgument);
  }
  EXPECT_TRUE(transport_->requests().empty());
}

class LocalImportTest : public AcquireTest {
 protected:
  static DownloadPlan local_plan(const std::filesystem::path& root,
                                 const std::string& path = "w.gguf") {
    DownloadPlan plan;
    plan.sources.push_back(SourceIdentity{.kind = SourceIdentity::Kind::kLocal,
                                          .locator = root.string(),
                                          .requested_revision = {},
                                          .resolved_revision = {}});
    plan.selection = path;
    plan.files.push_back(PlannedFile{.source = 0,
                                     .path = path,
                                     .role = FileRole::kWeights,
                                     .origin = (root / path).string(),
                                     .expected_length = 5,
                                     .source_digest = std::nullopt,
                                     .validator = std::nullopt});
    return plan;
  }
};

// Contract: import snapshots the bytes into the store (later edits to the
// original do not reach the artifact) and leaves the original in place.
// Nested paths whose names merely resemble reserved suffixes are accepted.
TEST_F(LocalImportTest, SnapshotsFilesIndependentOfTheOriginal) {
  const auto root = std::filesystem::canonical(dir_.path()) / "pkg";
  std::filesystem::create_directories(root / "onnx");
  std::ofstream(root / "onnx" / "model.onnx_data") << "hello";
  AcquisitionService local(store_, nullptr, {}, limits_);
  auto handle =
      local.acquire(local_plan(root, "onnx/model.onnx_data"), nullptr, {});
  ASSERT_TRUE(handle) << handle.error().detail;
  std::ofstream(root / "onnx" / "model.onnx_data") << "HELLO";
  EXPECT_EQ(read_artifact_file(*handle, 0), "hello");
  EXPECT_EQ(testing::hex_of(handle->manifest().files[0].content_digest),
            sha256_hex("hello"));
  EXPECT_TRUE(std::filesystem::exists(root / "onnx" / "model.onnx_data"));
}

// Contract: an import snapshots the bytes present when it runs, so
// re-importing a file whose content changed publishes a new artifact with
// the new digest. Catches reusing a stale artifact because the plan (root,
// path, length) is unchanged.
TEST_F(LocalImportTest, ReimportOfChangedBytesPublishesNewArtifact) {
  const auto root = std::filesystem::canonical(dir_.path()) / "pkg";
  std::filesystem::create_directories(root);
  AcquisitionService local(store_, nullptr, {}, limits_);
  std::ofstream(root / "w.gguf") << "hello";
  auto first = local.acquire(local_plan(root), nullptr, {});
  ASSERT_TRUE(first) << first.error().detail;
  std::ofstream(root / "w.gguf") << "HELLO";  // Same length, new bytes.
  auto second = local.acquire(local_plan(root), nullptr, {});
  ASSERT_TRUE(second) << second.error().detail;
  EXPECT_NE(second->manifest().id, first->manifest().id);
  EXPECT_EQ(testing::hex_of(second->manifest().files[0].content_digest),
            sha256_hex("HELLO"));
  EXPECT_EQ(read_artifact_file(*second, 0), "HELLO");
}

// Contract: a local file that no longer matches the plan, an origin outside
// the source root, and remote files without a transport are refused.
TEST_F(LocalImportTest, RejectsChangedAndEscapingFiles) {
  const auto root = std::filesystem::canonical(dir_.path()) / "pkg";
  std::filesystem::create_directories(root);
  std::ofstream(root / "w.gguf") << "longer than planned";
  AcquisitionService local(store_, nullptr, {}, limits_);
  auto changed = local.acquire(local_plan(root), nullptr, {});
  ASSERT_FALSE(changed);
  EXPECT_EQ(changed.error().code, ErrorCode::kInconsistent);

  DownloadPlan escaping = local_plan(root);
  escaping.files[0].origin = (dir_.path() / "other" / "w.gguf").string();
  EXPECT_EQ(local.acquire(escaping, nullptr, {}).error().code,
            ErrorCode::kInvalidArgument);

  DownloadPlan remote = hub_plan();
  EXPECT_EQ(local.acquire(remote, nullptr, {}).error().code,
            ErrorCode::kInvalidArgument);  // No transport configured.
}

}  // namespace
}  // namespace metallm::models
