#include <sys/mount.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <mutex>
#include <optional>
#include <set>
#include <stop_token>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "core/checked.hpp"
#include "core/errors.hpp"
#include "core/files.hpp"
#include "core/json.hpp"
#include "core/sha256.hpp"
#include "models/acquisition/acquisition_internal.hpp"
#include "models/acquisition/huggingface.hpp"
#include "models/acquisition/transfer.hpp"
#include "models/store/store_internal.hpp"

namespace metallm::models {

using internal::fail;
using internal::JsonValue;

namespace acquisition {

std::string hub_locator(const Url& endpoint, std::string_view repository) {
  return endpoint.origin() == kDefaultEndpoint
             ? std::string(repository)
             : endpoint.origin() + "/" + std::string(repository);
}

Result<HubLocation> parse_hub_locator(std::string_view locator) {
  std::string_view repository = locator;
  auto endpoint = parse_endpoint(kDefaultEndpoint);
  if (locator.starts_with("https://")) {
    const std::size_t path = locator.find('/', 8);
    if (path == std::string_view::npos) {
      return fail(Stage::kConfiguration, ErrorCode::kInvalidArgument,
                  "Hugging Face locator has no repository");
    }
    endpoint = parse_endpoint(locator.substr(0, path));
    repository = locator.substr(path + 1);
  }
  if (!endpoint) {
    return std::unexpected(endpoint.error());
  }
  if (!is_valid_repository(repository)) {
    return fail(Stage::kConfiguration, ErrorCode::kInvalidArgument,
                "invalid Hugging Face repository: " + std::string(repository));
  }
  return HubLocation{.endpoint = std::move(*endpoint),
                     .repository = std::string(repository)};
}

namespace {

constexpr Stage kStage = Stage::kTransfer;
constexpr std::string_view kPublishedRecord = "published";

std::string digest_text(const std::optional<SourceDigest>& digest) {
  if (!digest) {
    return {};
  }
  return std::string(digest->algorithm == SourceDigest::Algorithm::kSha256
                         ? "sha256:"
                         : "git-blob-sha1:") +
         digest->hex;
}

// Identifies a plan for the writer lock and its work directory.
std::string plan_key(const DownloadPlan& plan) {
  std::vector<JsonValue> sources;
  sources.reserve(plan.sources.size());
  for (const auto& source : plan.sources) {
    sources.push_back(JsonValue::make_object({
        {"kind",
         JsonValue::make_unsigned(static_cast<std::uint64_t>(source.kind))},
        {"locator", JsonValue::make_string(source.locator)},
        {"resolved", JsonValue::make_string(source.resolved_revision)},
    }));
  }
  std::vector<JsonValue> files;
  files.reserve(plan.files.size());
  for (const auto& file : plan.files) {
    files.push_back(JsonValue::make_object({
        {"source", JsonValue::make_unsigned(file.source)},
        {"path", JsonValue::make_string(file.path)},
        {"origin", JsonValue::make_string(file.origin)},
        {"length", file.expected_length
                       ? JsonValue::make_unsigned(*file.expected_length)
                       : JsonValue{}},
        {"digest", JsonValue::make_string(digest_text(file.source_digest))},
        {"validator", JsonValue::make_string(file.validator.value_or(""))},
    }));
  }
  const std::string text = internal::write_json(JsonValue::make_object({
      {"selection", JsonValue::make_string(plan.selection)},
      {"sources", JsonValue::make_array(std::move(sources))},
      {"files", JsonValue::make_array(std::move(files))},
  }));
  return internal::to_hex(internal::sha256(
      {reinterpret_cast<const std::byte*>(text.data()), text.size()}));
}

bool is_lower_hex(std::string_view text, std::size_t length) {
  return text.size() == length &&
         std::all_of(text.begin(), text.end(), [](char c) {
           return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
         });
}

// The relative path of `origin` under `root`, or nullopt if it is not under it.
std::optional<std::string> relative_to(const std::filesystem::path& root,
                                       const std::filesystem::path& origin) {
  const std::string prefix = root.string() + "/";
  const std::string text = origin.string();
  if (!text.starts_with(prefix)) {
    return std::nullopt;
  }
  return text.substr(prefix.size());
}

Result<void> validate_plan(const DownloadPlan& plan,
                           const AcquisitionLimits& limits) {
  const auto invalid = [](std::string detail, std::string file = {}) {
    return fail(Stage::kConfiguration, ErrorCode::kInvalidArgument,
                "download plan: " + std::move(detail), std::move(file));
  };
  if (limits.max_concurrent_transfers == 0 || limits.write_buffer_bytes == 0) {
    return invalid("transfer concurrency and buffer size must be positive");
  }
  if (plan.sources.empty() || plan.files.empty()) {
    return invalid("no sources or no files");
  }
  for (const auto& source : plan.sources) {
    switch (source.kind) {
      case SourceIdentity::Kind::kHuggingFace: {
        if (auto location = parse_hub_locator(source.locator); !location) {
          return std::unexpected(location.error());
        }
        if (!is_commit_sha(source.resolved_revision)) {
          return invalid("Hugging Face source is not pinned to a commit");
        }
        break;
      }
      case SourceIdentity::Kind::kHttps:
        if (!parse_https_url(source.locator, Stage::kConfiguration)) {
          return invalid("HTTPS source locator is not an https URL");
        }
        break;
      case SourceIdentity::Kind::kLocal:
        if (!std::filesystem::path(source.locator).is_absolute()) {
          return invalid("local source root is not absolute");
        }
        break;
    }
  }
  std::set<std::string> paths;
  std::uint64_t total = 0;
  for (const auto& file : plan.files) {
    if (file.source >= plan.sources.size()) {
      return invalid("file refers to an unknown source", file.path);
    }
    if (!store_internal::is_valid_package_path(file.path)) {
      return invalid("unsafe artifact path", file.path);
    }
    if (!paths.insert(file.path).second) {
      return invalid("duplicate artifact path", file.path);
    }
    if (file.source_digest) {
      const bool sha256 =
          file.source_digest->algorithm == SourceDigest::Algorithm::kSha256;
      if (!is_lower_hex(file.source_digest->hex, sha256 ? 64 : 40)) {
        return invalid("malformed source digest", file.path);
      }
    }
    const SourceIdentity& source = plan.sources[file.source];
    if (source.kind == SourceIdentity::Kind::kLocal) {
      if (!relative_to(source.locator, file.origin)) {
        return invalid("local file is outside its source root", file.path);
      }
    } else if (!parse_https_url(file.origin, Stage::kConfiguration)) {
      return invalid("remote file origin is not an https URL", file.path);
    }
    const auto sum =
        internal::checked_add(total, file.expected_length.value_or(0));
    if (!sum) {
      return invalid("total length overflows");
    }
    total = *sum;
  }
  if (total > limits.max_artifact_bytes) {
    return fail(kStage, ErrorCode::kLimitExceeded,
                "artifact needs " + std::to_string(total) +
                    " bytes, more than max_artifact_bytes");
  }
  return {};
}

Result<void> check_free_space(const std::filesystem::path& staging,
                              std::uint64_t needed, std::uint64_t reserve) {
  struct statfs info{};
  if (::statfs(staging.c_str(), &info) != 0) {
    return internal::errno_error(kStage, "statfs", staging.string());
  }
  const auto available =
      internal::checked_mul(static_cast<std::uint64_t>(info.f_bavail),
                            static_cast<std::uint64_t>(info.f_bsize));
  const auto required = internal::checked_add(needed, reserve);
  if (!available || !required || *available < *required) {
    return fail(kStage, ErrorCode::kResourceExhausted,
                "insufficient free disk space: need " +
                    std::to_string(required.value_or(UINT64_MAX)) +
                    " bytes including the min_free_disk_bytes reserve",
                staging.string());
  }
  return {};
}

void clear_work(const std::filesystem::path& work) {
  std::error_code ec;
  for (const auto& entry : std::filesystem::directory_iterator(work, ec)) {
    if (entry.path().filename() != kPublishedRecord) {
      std::filesystem::remove_all(entry.path(), ec);
    }
  }
}

}  // namespace
}  // namespace acquisition

using acquisition::ByteBudget;
using acquisition::StagedTransfer;
using acquisition::TransferLimits;

AcquisitionService::AcquisitionService(ModelStore store,
                                       std::shared_ptr<HttpTransport> transport,
                                       Credentials credentials,
                                       AcquisitionLimits limits)
    : state_(
          std::make_shared<State>(State{.store = std::move(store),
                                        .transport = std::move(transport),
                                        .credentials = std::move(credentials),
                                        .limits = limits})) {}

Result<ArtifactHandle> AcquisitionService::acquire(
    const DownloadPlan& plan, ProgressSink* progress,
    const std::stop_token& stop) {
  using acquisition::kPublishedRecord;
  const State& state = *state_;
  if (auto ok = acquisition::validate_plan(plan, state.limits); !ok) {
    return std::unexpected(ok.error());
  }
  for (const auto& file : plan.files) {
    const SourceIdentity::Kind kind = plan.sources[file.source].kind;
    if (kind != SourceIdentity::Kind::kLocal && !state.transport) {
      return fail(Stage::kConfiguration, ErrorCode::kInvalidArgument,
                  "remote files need an HTTP transport");
    }
  }
  const auto& store = *state.store.state();
  const std::string key = acquisition::plan_key(plan);
  auto lock = internal::FileLock::acquire(
      store.staging / "locks" / (key + ".lock"),
      internal::FileLock::Mode::kExclusive, Stage::kTransfer,
      store.limits.lock_poll_interval, stop);
  if (!lock) {
    return std::unexpected(lock.error());
  }
  const auto work = store.staging / "work" / key;
  std::error_code ec;
  std::filesystem::create_directories(work, ec);
  if (ec) {
    return fail(Stage::kTransfer, ErrorCode::kIo,
                "cannot create work directory: " + ec.message(), work.string());
  }
  // A plan acquired before (by any process) is not transferred again, but
  // only when the plan pins every file's content by a source digest or
  // validator. A local file is pinned by neither: its bytes can change
  // without changing the plan, so it is snapshotted and hashed again and the
  // artifact ID decides whether it is already published.
  const bool content_pinned =
      std::all_of(plan.files.begin(), plan.files.end(), [](const auto& f) {
        return f.source_digest.has_value() || f.validator.has_value();
      });
  if (auto record = content_pinned
                        ? internal::read_file(work / kPublishedRecord, 128,
                                              Stage::kTransfer)
                        : Result<std::string>(std::unexpected(Error{}));
      record && store_internal::is_artifact_id(*record)) {
    if (auto existing = state.store.open_artifact(ArtifactId{*record})) {
      return existing;
    }
  }

  std::uint64_t needed = 0;
  for (const auto& file : plan.files) {
    if (file.expected_length) {
      needed += *file.expected_length -
                std::min(*file.expected_length,
                         acquisition::resumable_bytes(file, work));
    }
  }
  if (auto ok = acquisition::check_free_space(store.staging, needed,
                                              state.limits.min_free_disk_bytes);
      !ok) {
    return std::unexpected(ok.error());
  }

  // Progress events from concurrent transfers are serialized here.
  std::mutex progress_mutex;
  const acquisition::ProgressFn report = [&](const ProgressEvent& event) {
    if (progress != nullptr) {
      const std::lock_guard guard(progress_mutex);
      progress->on_progress(event);
    }
  };

  // One failure stops the other transfers; their partial data is retained.
  std::stop_source abort;
  const std::stop_callback forward(stop, [&] { abort.request_stop(); });
  const TransferLimits limits{
      .write_buffer_bytes = state.limits.write_buffer_bytes,
      .max_artifact_bytes = state.limits.max_artifact_bytes};
  ByteBudget budget{.limit = state.limits.max_artifact_bytes};
  std::vector<std::optional<Result<StagedTransfer>>> results(plan.files.size());
  std::atomic<std::size_t> next{0};
  const auto worker = [&] {
    while (!abort.stop_requested()) {
      const std::size_t index = next.fetch_add(1);
      if (index >= plan.files.size()) {
        return;
      }
      const PlannedFile& file = plan.files[index];
      const SourceIdentity& source = plan.sources[file.source];
      Result<StagedTransfer> result = std::unexpected(Error{});
      if (source.kind == SourceIdentity::Kind::kLocal) {
        result = acquisition::import_local(file, work, limits, budget, report,
                                           abort.get_token());
      } else {
        std::optional<acquisition::Url> token_origin;
        if (source.kind == SourceIdentity::Kind::kHuggingFace) {
          token_origin =
              acquisition::parse_hub_locator(source.locator)->endpoint;
        }
        const acquisition::Exchange exchange =
            acquisition::make_exchange(*state.transport, state.credentials,
                                       state.limits, std::move(token_origin));
        result = acquisition::transfer_remote(
            exchange, file, work, limits, budget, report, abort.get_token());
      }
      if (!result) {
        abort.request_stop();
      }
      results[index] = std::move(result);
    }
  };
  {
    const std::size_t count = std::min<std::size_t>(
        state.limits.max_concurrent_transfers, plan.files.size());
    std::vector<std::jthread> workers;
    workers.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
      workers.emplace_back(worker);
    }
  }

  // Report the first real failure; cancellation of the others is a
  // consequence of it. With no failure, an external stop is the result.
  std::optional<Error> cancelled;
  for (const auto& result : results) {
    if (result && !*result) {
      if (result->error().code != ErrorCode::kCancelled) {
        return std::unexpected(result->error());
      }
      cancelled = result->error();
    }
  }
  if (stop.stop_requested() || cancelled) {
    return fail(Stage::kTransfer, ErrorCode::kCancelled,
                "acquisition cancelled; partial data is kept for resume", {},
                Retryability::kTransient);
  }

  report(ProgressEvent{.phase = ProgressEvent::Phase::kPublishing,
                       .path = {},
                       .bytes_done = 0,
                       .bytes_total = std::nullopt});
  std::vector<store_internal::StagedFile> staged;
  staged.reserve(plan.files.size());
  for (std::size_t i = 0; i < plan.files.size(); ++i) {
    const PlannedFile& file = plan.files[i];
    const std::optional<Result<StagedTransfer>>& slot = results[i];
    if (!slot.has_value() || !slot.value().has_value()) {
      return fail(Stage::kTransfer, ErrorCode::kInconsistent,
                  "transfer finished without a result", file.path);
    }
    const StagedTransfer& transfer = slot.value().value();
    staged.push_back(store_internal::StagedFile{
        .entry = ManifestFile{.path = file.path,
                              .role = file.role,
                              .source = file.source,
                              .length = transfer.length,
                              .content_digest = transfer.content_digest,
                              .source_digest = file.source_digest,
                              .validator = file.validator},
        .location = transfer.location});
  }
  auto handle = store_internal::publish(state.store, plan.sources,
                                        plan.selection, staged);
  if (!handle) {
    return std::unexpected(handle.error());
  }
  if (auto ok = internal::write_file_atomic(work / kPublishedRecord,
                                            handle->manifest().id.hex,
                                            Stage::kPublication);
      !ok) {
    return std::unexpected(ok.error());
  }
  acquisition::clear_work(work);
  return handle;
}

}  // namespace metallm::models
