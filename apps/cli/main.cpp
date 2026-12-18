// metallm command-line application: acquire, import, list, inspect, plan and
// delete artifacts in a model store.

#include <signal.h>

#include <charconv>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <map>
#include <optional>
#include <span>
#include <stop_token>
#include <string>
#include <string_view>
#include <thread>
#include <variant>
#include <vector>

#include "metallm/models/acquisition.hpp"
#include "metallm/models/adapter.hpp"
#include "metallm/models/artifact.hpp"
#include "metallm/models/catalog.hpp"
#include "metallm/models/store.hpp"
#include "metallm/runtime/execution.hpp"
#include "metallm/runtime/planner.hpp"

namespace metallm::cli {

using models::AcquisitionLimits;
using models::AcquisitionService;
using models::ArtifactDescription;
using models::ArtifactId;
using models::ArtifactRequest;
using models::CatalogEntry;
using models::ContainerFormat;
using models::Credentials;
using models::FrameworkProgram;
using models::GraphProgram;
using models::HttpsSource;
using models::HuggingFaceSource;
using models::LocalSource;
using models::make_system_transport;
using models::ModelCatalog;
using models::ModelStore;
using models::ResolvedModel;
using models::TensorSet;
using runtime::Assessment;
using runtime::ExecutionRegistry;
using runtime::query_default_device;
using runtime::ReservationLedger;
using runtime::WorkloadSettings;

namespace {

constexpr std::string_view kUsage =
    R"(usage: metallm [--model-dir DIR] COMMAND [ARGS]

Commands:
  acquire hf REPO [--revision REV] [--file PATH | --quant LABEL]
                  [--endpoint URL] [--hf-token-file FILE]
  acquire https URL --path NAME [--sha256 HEX]
  import ROOT PATH...         Import local files under ROOT.
  list                        List published artifacts.
  inspect ID                  Inspect and resolve one artifact.
  plan ID --cache-bytes N --workers N --context N --batch N
                              Assess eligibility on the default Metal device.
  delete ID                   Delete an artifact once its leases are released.

Options:
  --model-dir DIR   Model store root.)"
#ifdef METALLM_DEV_MODEL_DIR
    R"( Development builds default to
                    )" METALLM_DEV_MODEL_DIR R"(.)"
#else
    R"( Required.)"
#endif
    R"(

The Hugging Face token is read from --hf-token-file, or else from the HF_TOKEN
environment variable of this command. It is sent only to the endpoint host.
)";

int report(const Error& error) {
  std::cerr << "error: " << metallm::stage_name(error.stage) << '/'
            << metallm::error_code_name(error.code);
  if (error.retryability == metallm::Retryability::kTransient) {
    std::cerr << " (transient)";
  }
  if (!error.artifact.empty()) {
    std::cerr << " artifact " << error.artifact;
  }
  if (!error.file.empty()) {
    std::cerr << " file " << error.file;
  }
  std::cerr << ": " << error.detail << '\n';
  return 1;
}

int usage_error(std::string_view message) {
  std::cerr << "metallm: " << message << "\n\n" << kUsage;
  return 2;
}

// Command arguments: positionals plus --name value options.
struct Arguments {
  std::vector<std::string> positional;
  std::map<std::string, std::string, std::less<>> options;

  std::optional<std::string> option(std::string_view name) const {
    const auto it = options.find(name);
    return it == options.end() ? std::nullopt
                               : std::optional<std::string>(it->second);
  }
};

std::optional<Arguments> parse(std::span<char*> args) {
  Arguments parsed;
  for (std::size_t i = 0; i < args.size(); ++i) {
    const std::string_view arg = args[i];
    if (arg.starts_with("--")) {
      if (i + 1 >= args.size()) {
        return std::nullopt;
      }
      parsed.options[std::string(arg.substr(2))] = args[++i];
    } else {
      parsed.positional.emplace_back(arg);
    }
  }
  return parsed;
}

std::optional<std::uint64_t> number(const std::optional<std::string>& text) {
  if (!text) {
    return std::nullopt;
  }
  std::uint64_t value = 0;
  const auto [end, ec] =
      std::from_chars(text->data(), text->data() + text->size(), value);
  if (ec != std::errc() || end != text->data() + text->size()) {
    return std::nullopt;
  }
  return value;
}

// Cancels `source` on SIGINT. SIGINT is blocked in every thread and received
// synchronously by a dedicated thread, so no work happens in a signal handler.
class InterruptWatcher {
 public:
  explicit InterruptWatcher(std::stop_source source) {
    sigset_t set;
    sigemptyset(&set);
    sigaddset(&set, SIGINT);
    sigaddset(&set, SIGUSR1);
    pthread_sigmask(SIG_BLOCK, &set, nullptr);
    thread_ = std::jthread([set, source]() mutable {
      int signal = 0;
      sigwait(&set, &signal);
      if (signal == SIGINT) {
        std::cerr << "\ncancelling...\n";
        source.request_stop();
      }
    });
  }
  ~InterruptWatcher() {
    // Wake the watcher so it can exit.
    pthread_kill(thread_.native_handle(), SIGUSR1);
  }
  InterruptWatcher(const InterruptWatcher&) = delete;
  InterruptWatcher& operator=(const InterruptWatcher&) = delete;

 private:
  std::jthread thread_;
};

class ConsoleProgress final : public models::ProgressSink {
 public:
  void on_progress(const models::ProgressEvent& event) override {
    using Phase = models::ProgressEvent::Phase;
    static constexpr const char* kNames[] = {
        "resolving", "discovering", "transferring", "verifying", "publishing"};
    const auto phase = static_cast<std::size_t>(event.phase);
    if (event.phase == Phase::kTransferring && event.path == last_path_ &&
        event.bytes_done < next_report_ && event.bytes_total &&
        event.bytes_done != *event.bytes_total) {
      return;  // Throttle transfer lines to every 64 MiB per file.
    }
    last_path_ = event.path;
    next_report_ = event.bytes_done + (64ULL << 20);
    std::cerr << kNames[phase];
    if (!event.path.empty()) {
      std::cerr << ' ' << event.path;
    }
    if (event.bytes_total) {
      std::cerr << ' ' << event.bytes_done << '/' << *event.bytes_total;
    } else if (event.bytes_done > 0) {
      std::cerr << ' ' << event.bytes_done;
    }
    std::cerr << '\n';
  }

 private:
  std::string last_path_;
  std::uint64_t next_report_ = 0;
};

std::string format_name(models::ContainerFormat format) {
  using models::ContainerFormat;
  switch (format) {
    case ContainerFormat::kGguf:
      return "gguf";
    case ContainerFormat::kSafetensors:
      return "safetensors";
    case ContainerFormat::kPytorch:
      return "pytorch";
    case ContainerFormat::kOnnx:
      return "onnx";
    case ContainerFormat::kCoreMl:
      return "coreml";
  }
  return "unknown";
}

// Prints the published artifact's ID on stdout, records its model index entry,
// resolves it, and compiles its primary tokenizer asset via the shared library
// helper. Publication is independent: an artifact that fails inspection or
// tokenizer compilation remains published, and stderr reports the
// stage-specific outcome distinctly.
int finish_acquisition(const models::ModelStore& store,
                       const models::ModelCatalog& catalog,
                       const Result<models::ArtifactHandle>& handle,
                       const std::stop_token& stop) {
  if (!handle) {
    return report(handle.error());
  }
  const models::ArtifactId id = handle->manifest().id;
  std::cout << id.hex << '\n';
  auto outcome =
      models::prepare_acquired_artifact(store, catalog, *handle, stop);
  if (!outcome) {
    return report(outcome.error());
  }
  if (!outcome->inspection) {
    std::cerr << "published, but inspection failed\n";
    return report(outcome->inspection.error());
  }
  if (outcome->resolution && !*outcome->resolution) {
    // A valid artifact no adapter claims is still a successful acquisition.
    std::cerr << "note: no model adapter resolved it: "
              << outcome->resolution->error().detail << '\n';
    return 0;
  }
  if (outcome->tokenizer && !*outcome->tokenizer) {
    std::cerr << "published, but tokenizer compilation failed\n";
    return report(outcome->tokenizer->error());
  }
  return 0;
}

int acquire(const models::ModelStore& store,
            const models::ModelCatalog& catalog, const Arguments& args,
            const std::stop_token& stop) {
  ArtifactRequest request;
  Credentials credentials;
  const std::string kind = args.positional.size() > 1 ? args.positional[1] : "";
  if (kind == "hf" && args.positional.size() == 3) {
    HuggingFaceSource source{.repository = args.positional[2]};
    if (const auto rev = args.option("revision")) {
      source.revision = *rev;
    }
    if (const auto endpoint = args.option("endpoint")) {
      source.endpoint = *endpoint;
    }
    request.source = source;
    request.selection.filename = args.option("file");
    request.selection.quantization = args.option("quant");
    if (const auto file = args.option("hf-token-file")) {
      std::ifstream in(*file);
      std::string token;
      if (!in || !std::getline(in, token) || token.empty()) {
        return usage_error("cannot read a token from --hf-token-file");
      }
      credentials.hugging_face_token = token;
    } else if (const char* token = std::getenv("HF_TOKEN");
               token != nullptr && *token != '\0') {
      credentials.hugging_face_token = std::string(token);
    }
  } else if (kind == "https" && args.positional.size() == 3) {
    const auto path = args.option("path");
    if (!path) {
      return usage_error("acquire https needs --path");
    }
    request.source = HttpsSource{.url = args.positional[2],
                                 .path = *path,
                                 .expected_sha256 = args.option("sha256")};
  } else {
    return usage_error("acquire needs 'hf REPO' or 'https URL'");
  }
  auto transport = make_system_transport();
  if (!transport) {
    return report(transport.error());
  }
  AcquisitionService service(store, *transport, credentials,
                             AcquisitionLimits{});
  ConsoleProgress progress;
  auto plan = service.resolve(request, &progress, stop);
  if (!plan) {
    return report(plan.error());
  }
  return finish_acquisition(store, catalog,
                            service.acquire(*plan, &progress, stop), stop);
}

int import_local(const models::ModelStore& store,
                 const models::ModelCatalog& catalog, const Arguments& args,
                 const std::stop_token& stop) {
  if (args.positional.size() < 3) {
    return usage_error("import needs ROOT and at least one PATH");
  }
  ArtifactRequest request;
  request.source = LocalSource{
      .root = args.positional[1],
      .paths = {args.positional.begin() + 2, args.positional.end()}};
  auto transport = make_system_transport();
  if (!transport) {
    return report(transport.error());
  }
  AcquisitionService service(store, *transport, Credentials{},
                             AcquisitionLimits{});
  ConsoleProgress progress;
  auto plan = service.resolve(request, &progress, stop);
  if (!plan) {
    return report(plan.error());
  }
  return finish_acquisition(store, catalog,
                            service.acquire(*plan, &progress, stop), stop);
}

void print_entry(const models::CatalogEntry& entry, bool detailed) {
  std::cout << entry.manifest.id.hex << "  " << entry.manifest.selection;
  if (!entry.inspection) {
    std::cout << "  inspection failed: "
              << metallm::error_code_name(entry.inspection.error().code)
              << '\n';
    if (detailed) {
      report(entry.inspection.error());
    }
    return;
  }
  const ArtifactDescription& artifact = *entry.inspection;
  std::cout << "  " << format_name(artifact.format);
  if (entry.resolution && *entry.resolution) {
    std::cout << "  " << (*entry.resolution)->family;
    if (entry.tokenizer) {
      using Status = tokenizer::TokenizerReadiness::Status;
      std::cout << "  tokenizer:";
      switch (entry.tokenizer->status) {
        case Status::kReady:
          std::cout << "ready";
          break;
        case Status::kMissing:
          std::cout << "missing";
          break;
        case Status::kIncompatible:
          std::cout << "incompatible";
          break;
      }
    }
  } else if (entry.resolution) {
    std::cout << "  unresolved: "
              << metallm::error_code_name(entry.resolution->error().code);
  }
  std::cout << '\n';
  if (!detailed) {
    return;
  }
  std::cout << "files:\n";
  for (const auto& file : artifact.manifest.files) {
    std::cout << "  " << file.path << "  " << file.length << " bytes\n";
  }
  std::cout << "metadata entries: " << artifact.metadata.size() << '\n';
  if (const auto& tensors = artifact.tensors) {
    std::cout << "tensors: " << tensors->tensors.size() << " in "
              << tensors->storages.size() << " storages\n";
  }
  if (const auto& graph = artifact.graph) {
    std::cout << "graph: " << graph->dialect << ", " << graph->graphs.size()
              << " graphs, " << graph->functions.size() << " functions\n";
  }
  if (const auto& framework = artifact.framework) {
    std::cout << "framework program: " << framework->model_type
              << " (specification " << framework->specification_version
              << ")\n";
  }
  if (entry.resolution && *entry.resolution) {
    const ResolvedModel& model = **entry.resolution;
    std::cout << "resolved: " << model.family << " (" << model.architecture
              << "), " << model.layers.size() << " layers, hidden "
              << model.hidden_size << ", vocabulary " << model.vocabulary_size
              << ", context " << model.max_context
              << (model.output.tied_embedding ? ", tied output head" : "")
              << '\n';
  } else if (entry.resolution) {
    report(entry.resolution->error());
  }
}

int plan(const models::ModelCatalog& catalog, const Arguments& args) {
  if (args.positional.size() != 2) {
    return usage_error("plan needs an artifact ID");
  }
  const auto cache = number(args.option("cache-bytes"));
  const auto workers = number(args.option("workers"));
  const auto context = number(args.option("context"));
  const auto batch = number(args.option("batch"));
  if (!cache || !workers || !context || !batch || *workers > UINT32_MAX ||
      *batch > UINT32_MAX) {
    return usage_error(
        "plan needs numeric --cache-bytes, --workers, --context and --batch");
  }
  auto device = query_default_device();
  if (!device) {
    return report(device.error());
  }
  const ReservationLedger ledger(device->recommended_max_working_set);
  auto assessment = catalog.assess(
      models::ArtifactId{args.positional[1]}, *device,
      ExecutionRegistry::production(),
      WorkloadSettings{.cache_budget_bytes = *cache,
                       .worker_limit = static_cast<std::uint32_t>(*workers),
                       .max_context_tokens = *context,
                       .max_batch_tokens = static_cast<std::uint32_t>(*batch)},
      ledger);
  if (!assessment) {
    return report(assessment.error());
  }
  static constexpr const char* kStatus[] = {"eligible", "ineligible",
                                            "incomplete"};
  std::cout << "device: " << device->name << '\n'
            << "assessment: "
            << kStatus[static_cast<std::size_t>(assessment->status)] << '\n';
  for (const auto& reason : assessment->reasons) {
    std::cout << "  " << metallm::error_code_name(reason.code) << ": "
              << reason.message << '\n';
  }
  if (assessment->estimate) {
    std::cout << "steady bytes: " << assessment->estimate->steady_bytes()
              << ", peak bytes: " << assessment->estimate->peak_bytes() << '\n';
  }
  return assessment->status == Assessment::Status::kEligible ? 0 : 3;
}

int run(int argc, char** argv) {
  auto parsed = parse(std::span<char*>(
      argv + 1, static_cast<std::size_t>(argc > 0 ? argc - 1 : 0)));
  if (!parsed || parsed->positional.empty()) {
    return usage_error("missing command");
  }
  std::optional<std::string> model_dir = parsed->option("model-dir");
#ifdef METALLM_DEV_MODEL_DIR
  if (!model_dir) {
    model_dir = METALLM_DEV_MODEL_DIR;
  }
#endif
  if (!model_dir) {
    return usage_error("--model-dir is required");
  }
  auto store =
      models::ModelStore::open({.model_directory = *model_dir, .limits = {}});
  if (!store) {
    return report(store.error());
  }
  std::stop_source stop;
  const InterruptWatcher watcher(stop);
  const std::string& command = parsed->positional[0];
  const models::ModelCatalog catalog(
      *store, models::AdapterRegistry::default_adapters(),
      models::ParseLimits{});

  if (command == "acquire") {
    return acquire(*store, catalog, *parsed, stop.get_token());
  }
  if (command == "import") {
    return import_local(*store, catalog, *parsed, stop.get_token());
  }
  if (command == "list") {
    auto entries = catalog.entries(stop.get_token());
    if (!entries) {
      return report(entries.error());
    }
    for (const auto& entry : *entries) {
      print_entry(entry, false);
    }
    return 0;
  }
  if (command == "inspect" && parsed->positional.size() == 2) {
    auto entry = catalog.entry(models::ArtifactId{parsed->positional[1]});
    if (!entry) {
      return report(entry.error());
    }
    print_entry(*entry, true);
    return entry->inspection && entry->resolution && *entry->resolution ? 0 : 1;
  }
  if (command == "plan") {
    return plan(catalog, *parsed);
  }
  if (command == "delete" && parsed->positional.size() == 2) {
    auto removed = store->remove(models::ArtifactId{parsed->positional[1]},
                                 stop.get_token());
    if (!removed) {
      return report(removed.error());
    }
    return 0;
  }
  return usage_error("unknown command or wrong arguments: " + command);
}

}  // namespace
}  // namespace metallm::cli

int main(int argc, char** argv) {
  try {
    return metallm::cli::run(argc, argv);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "metallm: unexpected failure: %s\n", e.what());
    return 1;
  }
}
