// Repository-owned local steady-state allocation diagnostic harness.
// Built ONLY under METALLM_DIAGNOSTICS=ON (excluded from Release and CI).
//
// Measures the single canonical allocation-free public API end-to-end:
//   - Session::submit / InferenceEngine::generate / GenerationRequest
//     (next_output, wait, cancel)
//   - Session::messages / Session::committed_tokens
//   - PreparedTokenizer::encode_ordinary / encode_prompt /
//     encode_prompt_append / decode_all
//   - SequenceCachePool::publish_shared_prefix / store_private /
//     select_and_pin / pin_for_resume / TurnExecutionSink::on_state_update /
//     TurnCancellation
//
// Every steady-state scenario MUST report 0 metallm heap allocations and pass
// all outcome assertions. External framework/ICU allocations (e.g.
// NSRegularExpression on Qwen BPE) are tracked and reported separately.
//
// Exits non-zero (2) if the positive control fails to detect deliberate heap
// allocations, or (1) if any steady-state scenario allocates in metallm or
// fails an outcome assertion.

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>

#include "core/alloc_diag.hpp"
#include "inference/scheduler_internal.hpp"
#include "metal/metal_internal.hpp"
#include "metallm/inference/scheduler.hpp"
#include "metallm/inference/session.hpp"
#include "metallm/metal/runtime.hpp"
#include "metallm/models/adapter.hpp"
#include "metallm/models/store.hpp"
#include "metallm/runtime/planner.hpp"
#include "metallm/runtime/preparation.hpp"
#include "metallm/tokenizer/tokenizer.hpp"
#include "support/attention_fixture.hpp"
#include "support/fixtures.hpp"
#include "support/gemma4_fixture.hpp"
#include "support/metal_cache_test_producer.hpp"
#include "support/minimal_tokenizer_fixture.hpp"
#include "support/qwen3_fixture.hpp"
#include "support/qwen4_fixture.hpp"
#include "support/test_execution.hpp"

namespace diag = metallm::diag;
namespace testing = metallm::testing;
using metallm::Encoding;
using metallm::Error;
using metallm::ErrorCode;
using metallm::Result;
using metallm::Retryability;
using metallm::inference::BatchCapabilities;
using metallm::inference::BatchCompletion;
using metallm::inference::BatchCompletionStatus;
using metallm::inference::BatchExecutor;
using metallm::inference::BatchRow;
using metallm::inference::BatchRowOutcome;
using metallm::inference::BatchRowPhase;
using metallm::inference::BatchSubmission;
using metallm::inference::CacheCandidate;
using metallm::inference::EngineConfig;
using metallm::inference::FinishReason;
using metallm::inference::GenerationOptions;
using metallm::inference::InferenceEngine;
using metallm::inference::PhysicalCheckpointSlot;
using metallm::inference::PhysicalGroupPages;
using metallm::inference::SequenceCachePool;
using metallm::inference::SequenceCacheUpdate;
using metallm::inference::SessionOptions;
using metallm::inference::StateOwnerCheckpoint;
using metallm::inference::TurnCancellation;
using metallm::inference::TurnExecutionInput;
using metallm::inference::TurnExecutionSink;
using metallm::inference::TurnExecutor;
using metallm::models::AdapterRegistry;
using metallm::models::ContainerFormat;
using metallm::models::FullHistoryKvState;
using metallm::models::inspect;
using metallm::models::ModelStore;
using metallm::models::ResolvedModel;
using metallm::models::StateRole;
using metallm::models::StateSpec;
using metallm::models::TokenizerSpec;
using metallm::tokenizer::DecodeStreamOptions;
using metallm::tokenizer::EncodingScratch;
using metallm::tokenizer::EncodingScratchPool;
using metallm::tokenizer::MessageRole;
using metallm::tokenizer::PreparedTokenizer;
using metallm::tokenizer::PromptMessage;
using metallm::tokenizer::PromptOptions;
using metallm::tokenizer::PromptSegment;
using metallm::tokenizer::TerminationReason;
using metallm::tokenizer::ToolCall;
using metallm::tokenizer::ToolDefinition;
namespace fs = std::filesystem;

namespace {

thread_local bool g_in_alloc_hook = false;
std::atomic<std::uint64_t> g_cpp_new_calls{0};
std::atomic<std::uint64_t> g_cpp_new_bytes{0};

}  // namespace

extern "C" __attribute__((visibility("default"))) void
metallm_diag_record_c_alloc(std::size_t bytes) {
  if (!g_in_alloc_hook) {
    g_in_alloc_hook = true;
    diag::record_host_alloc(bytes);
    g_in_alloc_hook = false;
  }
}

void* operator new(std::size_t sz) {
  const bool top = !g_in_alloc_hook;
  if (top) {
    g_in_alloc_hook = true;
    if (diag::window_active() &&
        diag::current_context().owner == diag::AllocOwner::kMetallm) {
      g_cpp_new_calls.fetch_add(1, std::memory_order_relaxed);
      g_cpp_new_bytes.fetch_add(sz, std::memory_order_relaxed);
    }
    diag::record_host_alloc(sz);
  }
  void* p = std::malloc(sz == 0 ? 1 : sz);
  if (top) g_in_alloc_hook = false;
  if (!p) throw std::bad_alloc();
  return p;
}

void* operator new[](std::size_t sz) { return ::operator new(sz); }

void* operator new(std::size_t sz, std::align_val_t al) {
  const bool top = !g_in_alloc_hook;
  if (top) {
    g_in_alloc_hook = true;
    if (diag::window_active() &&
        diag::current_context().owner == diag::AllocOwner::kMetallm) {
      g_cpp_new_calls.fetch_add(1, std::memory_order_relaxed);
      g_cpp_new_bytes.fetch_add(sz, std::memory_order_relaxed);
    }
    diag::record_host_alloc(sz);
  }
  void* p = nullptr;
  const std::size_t a = std::max(static_cast<std::size_t>(al), sizeof(void*));
  const int rc = ::posix_memalign(&p, a, sz == 0 ? a : sz);
  if (top) g_in_alloc_hook = false;
  if (rc != 0 || !p) throw std::bad_alloc();
  return p;
}

void* operator new[](std::size_t sz, std::align_val_t al) {
  return ::operator new(sz, al);
}

void* operator new(std::size_t sz, const std::nothrow_t&) noexcept {
  const bool top = !g_in_alloc_hook;
  if (top) {
    g_in_alloc_hook = true;
    diag::record_host_alloc(sz);
  }
  void* p = std::malloc(sz == 0 ? 1 : sz);
  if (top) g_in_alloc_hook = false;
  return p;
}

void* operator new[](std::size_t sz, const std::nothrow_t& nt) noexcept {
  return ::operator new(sz, nt);
}

void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept {
  std::free(p);  // NOLINT(clang-analyzer-unix.MismatchedDeallocator)
}
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { std::free(p); }
void operator delete[](void* p, std::align_val_t) noexcept { std::free(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept {
  std::free(p);
}
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept {
  std::free(p);
}

namespace {

class ZeroAllocTurnExecutor final : public TurnExecutor {
 public:
  std::vector<std::uint32_t> tokens;
  std::vector<std::uint32_t> state_owner_ids;
  bool emit_state_update_view = false;
  std::atomic<bool> block_on_gate{false};
  std::atomic<std::uint32_t> hold_delay_us{0};
  mutable std::atomic<std::uint32_t> calls{0};
  mutable std::mutex gate_mutex;
  mutable std::condition_variable gate_cv;
  mutable bool gate_open = false;
  mutable std::atomic<std::uint32_t> waiting_on_gate{0};

  void reset_gate(bool block) {
    const std::scoped_lock lock(gate_mutex);
    gate_open = false;
    waiting_on_gate.store(0, std::memory_order_release);
    block_on_gate.store(block, std::memory_order_release);
  }

  void wait_until_gated() const {
    while (waiting_on_gate.load(std::memory_order_acquire) == 0) {
      std::this_thread::yield();
    }
  }

  Result<void> run_turn(const TurnExecutionInput& input,
                        TurnExecutionSink& sink,
                        const TurnCancellation& cancel) const override {
    calls.fetch_add(1, std::memory_order_relaxed);
    const std::size_t prefill_pos = input.prompt_tokens.size();
    sink.on_prefill_complete(prefill_pos);

    if (block_on_gate.load(std::memory_order_acquire)) {
      std::unique_lock lock(gate_mutex);
      waiting_on_gate.fetch_add(1, std::memory_order_release);
      (void)cancel.wait(gate_cv, lock, [&] { return gate_open; });
      waiting_on_gate.fetch_sub(1, std::memory_order_release);
      if (cancel.stop_requested()) {
        return {};
      }
    }

    const std::uint32_t delay = hold_delay_us.load(std::memory_order_relaxed);
    for (const std::uint32_t id : tokens) {
      if (cancel.stop_requested()) {
        break;
      }
      if (delay > 0) {
        std::this_thread::sleep_for(std::chrono::microseconds(delay));
      }
      if (!sink.on_token(id, true)) {
        break;
      }
    }

    if (emit_state_update_view && !cancel.stop_requested() &&
        !state_owner_ids.empty()) {
      std::array<StateOwnerCheckpoint, 128> owners{};
      const std::size_t n = std::min(state_owner_ids.size(), owners.size());
      for (std::size_t i = 0; i < n; ++i) {
        owners[i] = StateOwnerCheckpoint{.state_id = state_owner_ids[i],
                                         .processed_position = prefill_pos,
                                         .checkpoint_positions = {},
                                         .earliest_retained_position = 0};
      }
      const SequenceCacheUpdate upd{.cached_tokens = input.prompt_tokens,
                                    .processed_tokens = prefill_pos,
                                    .has_next_token_logits = false,
                                    .state_owners = std::span(owners.data(), n),
                                    .storage_generation = 1};
      sink.on_state_update(upd);
    }
    return {};
  }
};

struct LoadedModel {
  std::unique_ptr<testing::TempDir> store_dir;
  std::optional<ModelStore> store;
  ResolvedModel model;
  std::shared_ptr<const PreparedTokenizer> tokenizer;
};

std::string build_synthetic_byte_tokenizer_json(
    const std::vector<std::pair<std::uint32_t, std::string>>& specials) {
  static const auto kByteToCp = []() {
    std::array<std::uint32_t, 256> m{};
    std::array<bool, 256> direct{};
    for (int b = 33; b <= 126; ++b) direct[static_cast<std::size_t>(b)] = true;
    for (int b = 161; b <= 172; ++b) direct[static_cast<std::size_t>(b)] = true;
    for (int b = 174; b <= 255; ++b) direct[static_cast<std::size_t>(b)] = true;
    std::uint32_t extra = 0;
    for (int b = 0; b < 256; ++b) {
      if (direct[static_cast<std::size_t>(b)]) {
        m[static_cast<std::size_t>(b)] = static_cast<std::uint32_t>(b);
      } else {
        m[static_cast<std::size_t>(b)] = 256U + extra++;
      }
    }
    return m;
  }();
  auto esc = [](std::uint32_t cp) -> std::string {
    if (cp == '"') return "\\\"";
    if (cp == '\\') return "\\\\";
    std::string out;
    if (cp <= 0x7F) {
      out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FF) {
      out.push_back(static_cast<char>(0xC0U | (cp >> 6U)));
      out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
    } else {
      out.push_back(static_cast<char>(0xE0U | (cp >> 12U)));
      out.push_back(static_cast<char>(0x80U | ((cp >> 6U) & 0x3FU)));
      out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
    }
    return out;
  };

  std::string vocab = "{";
  for (std::uint32_t b = 0; b < 256; ++b) {
    if (b > 0) vocab += ",";
    vocab += "\"" + esc(kByteToCp[b]) + "\":" + std::to_string(b);
  }
  std::string added = "[";
  for (std::size_t i = 0; i < specials.size(); ++i) {
    const auto& [id, text] = specials[i];
    if (i > 0) added += ",";
    added += "{\"id\":" + std::to_string(id) + ",\"content\":\"";
    for (char c : text) {
      if (c == '"' || c == '\\') added.push_back('\\');
      added.push_back(c);
    }
    added += "\",\"special\":true}";
  }
  vocab += "}";
  added += "]";
  return R"({"normalizer":{"type":"NFC"},"pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false,"use_regex":false},"decoder":{"type":"ByteLevel","add_prefix_space":false,"use_regex":false},"added_tokens":)" +
         added + R"(,"model":{"type":"BPE","vocab":)" + vocab +
         R"(,"merges":[]}})";
}

LoadedModel build_synthetic_model(std::string_view family_tag) {
  const std::string include_builtin =
      family_tag == "qwen4" ? "metallm/qwen4_compat"
                            : "metallm/" + std::string(family_tag);
  LoadedModel out;
  out.store_dir = std::make_unique<testing::TempDir>();
  out.store = testing::open_store(out.store_dir->path());

  std::vector<std::pair<std::uint32_t, std::string>> specials;
  std::uint32_t eos_id = 258;
  std::optional<std::uint32_t> bos_id;
  if (include_builtin == "metallm/gemma4") {
    specials = {{256, "<bos>"},
                {257, "<eos>"},
                {258, "<|turn>"},
                {259, "<turn|>"},
                {260, "<|think|>"},
                {261, "<|channel>"},
                {262, "<channel|>"},
                {263, "<|tool>"},
                {264, "<tool|>"},
                {265, "<|tool_call>"},
                {266, "<tool_call|>"},
                {267, "<|tool_response>"},
                {268, "<tool_response|>"},
                {269, "<|\"|>"}};
    bos_id = 256;
    eos_id = 257;
  } else {
    specials = {{256, "<|endoftext|>"},   {257, "<|im_start|>"},
                {258, "<|im_end|>"},      {259, "<think>"},
                {260, "</think>"},        {261, "<tool_call>"},
                {262, "</tool_call>"},    {263, "<tool_response>"},
                {264, "</tool_response>"}};
    eos_id = 258;
  }
  const std::uint32_t vocab_size =
      static_cast<std::uint32_t>(256U + specials.size());

  const std::string tok_json = build_synthetic_byte_tokenizer_json(specials);
  const std::string tok_cfg =
      "{\"chat_template\":\"{% include '" + include_builtin + "' %}\"}";
  std::vector<std::byte> minimal_st(10, std::byte{0});
  minimal_st[0] = std::byte{2};  // little-endian uint64 header length = 2
  minimal_st[8] = std::byte{'{'};
  minimal_st[9] = std::byte{'}'};
  std::vector<testing::InMemoryFile> files = {
      {"model.safetensors", std::move(minimal_st)},
      {"tokenizer.json", testing::to_bytes(tok_json)},
      {"tokenizer_config.json", testing::to_bytes(tok_cfg)},
  };
  auto art = testing::import_files(*out.store, files).value();

  std::vector<std::uint32_t> tok_indices;
  std::optional<std::uint32_t> tpl_idx;
  for (std::uint32_t idx = 0; idx < art.manifest().files.size(); ++idx) {
    const auto& p = art.manifest().files[idx].path;
    if (p == "tokenizer.json" || p == "tokenizer_config.json") {
      tok_indices.push_back(idx);
    }
    if (p == "tokenizer_config.json") {
      tpl_idx = idx;
    }
  }

  out.model.artifact.manifest = art.manifest();
  out.model.artifact.format = ContainerFormat::kSafetensors;
  out.model.family = std::string(family_tag);
  out.model.architecture = "SyntheticCausalLM";
  out.model.hidden_size = 64;
  out.model.vocabulary_size = vocab_size;
  out.model.max_context = 4096;
  out.model.state.push_back(
      StateSpec{.id = 0,
                .role = StateRole::kKeyValueCache,
                .reset_token_id = {},
                .geometry = FullHistoryKvState{.key_value_heads = 2,
                                               .key_dimension = 8,
                                               .value_dimension = 8,
                                               .distinct_k_and_v = true},
                .alias_of_state = {}});
  out.model.tokenizer =
      TokenizerSpec{.source = TokenizerSpec::Source::kTokenizerJson,
                    .model = std::string(family_tag),
                    .vocabulary_size = vocab_size,
                    .file_indices = std::move(tok_indices),
                    .compat_file_indices = {},
                    .bos_token = bos_id,
                    .pad_token = {},
                    .eos_tokens = {eos_id},
                    .chat_template_file = tpl_idx,
                    .chat_template_key = "tokenizer_config.json:chat_template"};

  auto tok_res = PreparedTokenizer::load(*out.store, out.model);
  if (!tok_res) {
    std::cerr << "FATAL: synthetic tokenizer load failed for " << family_tag
              << ": " << tok_res.error().detail << "\n";
    std::exit(3);
  }
  out.tokenizer = std::move(*tok_res);
  return out;
}

std::optional<LoadedModel> try_load_real_model(const fs::path& fixtures_root,
                                               const std::string& name) {
  const fs::path base = fixtures_root / "tokenization-and-sessions";
  const fs::path dir =
      fixtures_root / "model-architecture-coverage/probe-inputs" / name;
  if (!fs::is_directory(dir) || !fs::is_regular_file(dir.string() + ".tsv")) {
    return std::nullopt;
  }

  LoadedModel out;
  out.store_dir = std::make_unique<testing::TempDir>();
  out.store = testing::open_store(out.store_dir->path());

  std::vector<testing::InMemoryFile> files;
  for (const auto& f : fs::recursive_directory_iterator(dir)) {
    if (!f.is_regular_file()) continue;
    const auto path = fs::relative(f.path(), dir).string();
    fs::path payload = base / "inputs" / name / path;
    if (path.starts_with("tokenizer-compat/")) {
      payload = base / "independent-assets" / path;
    }
    std::ifstream s(fs::is_regular_file(payload) ? payload : f.path(),
                    std::ios::binary);
    files.push_back({path, testing::to_bytes(std::string(
                               std::istreambuf_iterator<char>(s), {}))});
  }
  auto art = testing::import_files(*out.store, files).value();
  auto insp = inspect(art, {}).value();
  auto desc = insp.description();
  if (!desc.tensors) {
    throw std::runtime_error("Missing tensor metadata for " + name);
  }
  auto& tensors = *desc.tensors;
  std::ifstream shapes(dir.string() + ".tsv");
  std::string n;
  std::size_t rank = 0;
  while (shapes >> n >> rank) {
    const auto idx = tensors.find(n);
    if (!idx) {
      std::string detail = "Unknown fixture tensor ";
      detail.append(n).append(" for ").append(name);
      throw std::runtime_error(detail);
    }
    auto& t = tensors.tensors[*idx];
    t.dims.resize(rank);
    t.byte_extent = t.encoding == Encoding::kI64 ? 8 : 2;
    for (auto& v : t.dims) {
      shapes >> v;
      t.byte_extent *= v;
    }
  }
  std::unordered_map<unsigned, std::uint64_t> offsets;
  for (auto& t : tensors.tensors) {
    auto& st = tensors.storages[t.storage];
    t.byte_offset = offsets[st.file_index];
    offsets[st.file_index] += t.byte_extent;
    st.offset = 0;
    st.length = offsets[st.file_index];
    desc.manifest.files[st.file_index].length = st.length;
  }
  out.model = AdapterRegistry::default_adapters().resolve(desc).value();
  out.tokenizer = PreparedTokenizer::load(*out.store, out.model).value();
  return out;
}

struct Totals {
  std::uint64_t metallm_calls = 0;
  std::uint64_t metallm_bytes = 0;
  std::uint64_t framework_calls = 0;
  std::uint64_t framework_bytes = 0;
  std::uint64_t caller_calls = 0;
  std::uint64_t caller_bytes = 0;
  std::uint64_t device_calls = 0;
  std::uint64_t device_bytes = 0;
};

Totals summarize(const diag::AllocSnapshot& snap) noexcept {
  Totals t;
  for (std::size_t p = 0; p < diag::kPhaseCount; ++p) {
    t.metallm_calls += snap.by_owner_phase[0][p].alloc_calls;
    t.metallm_bytes += snap.by_owner_phase[0][p].alloc_bytes;
    t.framework_calls += snap.by_owner_phase[1][p].alloc_calls;
    t.framework_bytes += snap.by_owner_phase[1][p].alloc_bytes;
    t.caller_calls += snap.by_owner_phase[2][p].alloc_calls;
    t.caller_bytes += snap.by_owner_phase[2][p].alloc_bytes;
    t.device_calls += snap.by_owner_phase[0][p].device_alloc_calls;
    t.device_bytes += snap.by_owner_phase[0][p].device_alloc_bytes;
  }
  return t;
}

struct HarnessState {
  std::size_t passed = 0;
  std::size_t failed = 0;

  void report(std::string_view label, const diag::AllocSnapshot& snap,
              bool enforce_zero_metallm, bool outcome_ok,
              std::string_view outcome_detail) {
    const Totals t = summarize(snap);
    const bool alloc_ok =
        !enforce_zero_metallm || (t.metallm_calls == 0 && t.device_calls == 0);
    const bool ok = alloc_ok && outcome_ok;
    if (ok) {
      ++passed;
    } else {
      ++failed;
    }
    std::cout << (ok ? "[PASS] " : "[FAIL] ") << label << "\n"
              << "  metallm=" << t.metallm_calls << "/" << t.metallm_bytes
              << "B | framework=" << t.framework_calls << "/"
              << t.framework_bytes << "B | caller=" << t.caller_calls << "/"
              << t.caller_bytes << "B | device=" << t.device_calls << "/"
              << t.device_bytes << "B | outcome=" << outcome_detail << "\n";
    if (!alloc_ok) {
      for (std::size_t p = 0; p < diag::kPhaseCount; ++p) {
        const auto& b = snap.by_owner_phase[0][p];
        if (b.alloc_calls == 0 && b.device_alloc_calls == 0) continue;
        std::cout << "    [metallm/"
                  << diag::phase_name(static_cast<diag::AllocPhase>(p))
                  << "] calls=" << b.alloc_calls << " bytes=" << b.alloc_bytes
                  << " first=" << diag::symbolize_site(b.first_site) << "\n";
      }
    }
  }
  // Reports a live Metal 4 GPU scenario using the same attribution rule as
  // `metal_segment_diag`: enforces 0 C++ operator new calls across ALL threads,
  // 0 metallm allocations across all instrumented phases, and 0 device backing
  // allocations, while reporting Apple Metal's internal GCD completion-thread
  // C allocations (`kUnattributed`) separately.
  void report_gpu(std::string_view label, const diag::AllocSnapshot& snap,
                  std::uint64_t cpp_new_calls, std::uint64_t cpp_new_bytes,
                  bool outcome_ok, std::string_view outcome_detail) {
    std::uint64_t phase_calls = 0;
    std::uint64_t phase_bytes = 0;
    std::uint64_t bg_calls = 0;
    std::uint64_t bg_bytes = 0;
    std::uint64_t fw_calls = 0;
    std::uint64_t fw_bytes = 0;
    std::uint64_t dev_calls = 0;
    std::uint64_t dev_bytes = 0;
    for (std::size_t p = 0; p < diag::kPhaseCount; ++p) {
      const auto& m = snap.by_owner_phase[0][p];
      const auto& f = snap.by_owner_phase[1][p];
      if (p == static_cast<std::size_t>(diag::AllocPhase::kUnattributed)) {
        bg_calls += m.alloc_calls;
        bg_bytes += m.alloc_bytes;
      } else {
        phase_calls += m.alloc_calls;
        phase_bytes += m.alloc_bytes;
      }
      fw_calls += f.alloc_calls;
      fw_bytes += f.alloc_bytes;
      dev_calls += m.device_alloc_calls;
      dev_bytes += m.device_alloc_bytes;
    }
    const bool alloc_ok = (cpp_new_calls == 0 && phase_calls == 0 &&
                           dev_calls == 0 && dev_bytes == 0);
    const bool ok = alloc_ok && outcome_ok;
    if (ok) {
      ++passed;
    } else {
      ++failed;
    }
    std::cout << (ok ? "[PASS] " : "[FAIL] ") << label << "\n"
              << "  metallm_phases=" << phase_calls << "/" << phase_bytes
              << "B | cpp_new=" << cpp_new_calls << "/" << cpp_new_bytes
              << "B | framework=" << fw_calls << "/" << fw_bytes
              << "B | metal_gcd_bg=" << bg_calls << "/" << bg_bytes
              << "B | device=" << dev_calls << "/" << dev_bytes
              << "B | outcome=" << outcome_detail << "\n";
  }
};

template <typename Fn>
diag::AllocSnapshot measure_scenario(Fn&& fn) {
  diag::reset_stats();
  g_cpp_new_calls.store(0, std::memory_order_relaxed);
  g_cpp_new_bytes.store(0, std::memory_order_relaxed);
  diag::set_current_context(
      diag::DiagContext{.owner = diag::AllocOwner::kCaller,
                        .phase = diag::AllocPhase::kUnattributed,
                        .request_id = diag::kSharedBatchRequestId});
  diag::begin_window();
  fn();
  diag::end_window();
  return diag::snapshot_stats();
}

constexpr std::array<ToolDefinition, 2> kToolDefs = {
    ToolDefinition{
        .name = "get_weather",
        .description =
            "Return the current weather forecast for a requested location.",
        .parameters_json =
            R"({"type":"object","properties":{"location":{"type":"string","description":"City and country"},"unit":{"type":"string","enum":["celsius","fahrenheit"]},"days":{"type":"integer"}},"required":["location"]})",
        .raw_json = {}},
    ToolDefinition{
        .name = {},
        .description = {},
        .parameters_json = {},
        .raw_json =
            R"({"type":"function","function":{"name":"lookup_stock","description":"Look up a ticker quote","parameters":{"type":"object","properties":{"symbol":{"type":"string"},"meta":{"type":"object","properties":{"exchange":{"type":"string"}},"required":["exchange"]}},"required":["symbol"]}}})"}};

PromptOptions make_tool_options() {
  PromptOptions opts;
  opts.tools = kToolDefs;
  return opts;
}

PromptMessage message(MessageRole role, std::string_view content) {
  PromptMessage msg;
  msg.role = role;
  msg.content = content;
  return msg;
}

void run_tool_suite(HarnessState& hs, std::string_view tag, LoadedModel& lm,
                    const std::vector<std::uint32_t>& reply_ids,
                    std::vector<char>& read_buf) {
  auto exec = std::make_shared<ZeroAllocTurnExecutor>();
  exec->tokens = reply_ids;
  exec->emit_state_update_view = true;
  for (const auto& sp : lm.model.state) {
    if (!sp.alias_of_state.has_value()) {
      exec->state_owner_ids.push_back(sp.id);
    }
  }
  EngineConfig cfg;
  cfg.model = lm.model;
  cfg.tokenizer = lm.tokenizer;
  cfg.worker_limit = 1;
  cfg.max_context_tokens = std::min<std::uint64_t>(lm.model.max_context, 32768);
  cfg.executor = exec;
  auto engine = InferenceEngine::create(std::move(cfg)).value();

  const PromptOptions tool_opts = make_tool_options();
  const GenerationOptions gopts{};

  // 1. Stateless turn with tool schemas (parameters_json + raw_json).
  {
    const std::array<PromptMessage, 1> msgs{
        {message(MessageRole::kUser, "What is the weather in Tokyo?")}};
    bool ok = false;
    std::size_t got = 0;
    auto snap = measure_scenario([&] {
      auto h = engine->generate(msgs, tool_opts, gopts).value();
      while (h.next_output(read_buf)) {
      }
      const auto& r = h.wait();
      ok = (r.finish_reason == FinishReason::kEosToken ||
            r.finish_reason == FinishReason::kTokenLimit) &&
           !r.assistant_text.empty() && !r.has_error;
      got = r.assistant_text.size();
    });
    hs.report(std::string(tag) + "_tool_schema_stateless", snap, true, ok,
              "bytes=" + std::to_string(got));
  }

  // 2. Stateless multi-turn tool-call + tool-response history.
  {
    const std::array<ToolCall, 1> tcs{
        {{.id = "call_1",
          .name = "get_weather",
          .arguments_json =
              R"({"location":"Tokyo","unit":"celsius","days":3,"nested":{"z":1,"a":[true,false,null,2.5]}})"}}};
    const std::array<PromptMessage, 3> history{
        {message(MessageRole::kUser, "Check Tokyo weather for 3 days."),
         {.role = MessageRole::kAssistant,
          .content = "",
          .reasoning_content = {},
          .tool_calls = tcs,
          .tool_call_id = {},
          .name = {}},
         {.role = MessageRole::kTool,
          .content = R"({"temp_c":21,"condition":"clear"})",
          .reasoning_content = {},
          .tool_calls = {},
          .tool_call_id = std::string_view("call_1"),
          .name = std::string_view("get_weather")}}};
    bool ok = false;
    std::size_t got = 0;
    auto snap = measure_scenario([&] {
      auto h = engine->generate(history, tool_opts, gopts).value();
      while (h.next_output(read_buf)) {
      }
      const auto& r = h.wait();
      ok = (r.finish_reason == FinishReason::kEosToken ||
            r.finish_reason == FinishReason::kTokenLimit) &&
           !r.assistant_text.empty() && !r.has_error;
      got = r.assistant_text.size();
    });
    hs.report(std::string(tag) + "_tool_call_and_response_history", snap, true,
              ok, "bytes=" + std::to_string(got));
  }

  // 3. Stateful session with tool schemas + multi-turn follow-up.
  {
    SessionOptions sopts;
    sopts.prompt_options = tool_opts;
    auto sess = engine->open_session(sopts).value();
    const auto u1 = message(MessageRole::kUser, "Check weather in Paris.");
    const auto u2 = message(MessageRole::kUser, "Also check London.");
    bool ok = false;
    std::size_t got = 0;
    auto snap = measure_scenario([&] {
      auto h1 = sess->submit(u1, gopts).value();
      while (h1.next_output(read_buf)) {
      }
      const bool c1 = h1.wait().turn_committed;
      auto h2 = sess->submit(u2, gopts).value();
      while (h2.next_output(read_buf)) {
      }
      const auto& r2 = h2.wait();
      ok = c1 && r2.turn_committed && !r2.assistant_text.empty();
      got = r2.assistant_text.size();
    });
    hs.report(std::string(tag) + "_tool_session_multiturn", snap, true, ok,
              "bytes=" + std::to_string(got));
  }
}

void run_cache_pressure_and_cancel_suite(
    HarnessState& hs, std::string_view tag, LoadedModel& lm,
    const std::vector<std::uint32_t>& reply_ids, std::vector<char>& read_buf) {
  auto exec = std::make_shared<ZeroAllocTurnExecutor>();
  exec->tokens = reply_ids;
  exec->emit_state_update_view = true;
  for (const auto& sp : lm.model.state) {
    if (!sp.alias_of_state.has_value()) {
      exec->state_owner_ids.push_back(sp.id);
    }
  }

  const auto v1 = message(MessageRole::kUser, "What is 2 + 2?");
  const auto v2 = message(MessageRole::kUser, "And what is 3 + 3?");
  const GenerationOptions gopts{};

  // A. Sequence cache pressure: 2-slot pool across 3 sessions + follow-up turns
  //    + full-pinned pressure fallback + shared prefix publish/lookup.
  {
    auto tiny_pool = std::make_shared<SequenceCachePool>(2);
    EngineConfig cc;
    cc.model = lm.model;
    cc.tokenizer = lm.tokenizer;
    cc.max_context_tokens =
        std::min<std::uint64_t>(lm.model.max_context, 32768);
    cc.executor = exec;
    cc.cache_pool = tiny_pool;
    auto tiny = InferenceEngine::create(std::move(cc)).value();
    auto s1 = tiny->open_session({}).value();
    auto s2 = tiny->open_session({}).value();
    auto s3 = tiny->open_session({}).value();

    std::uint64_t prev_h1 = 0;
    for (int j = 0; j < 5; ++j) {
      auto& target = (j == 1) ? s2 : ((j == 4) ? s3 : s1);
      bool ok = false;
      std::uint64_t hid = 0;
      auto snap = measure_scenario([&] {
        auto h = target->submit(j < 2 ? v1 : v2, gopts).value();
        while (h.next_output(read_buf)) {
        }
        const auto& r = h.wait();
        hid = target->cache_handle_id().value_or(0);
        ok = r.turn_committed && !r.assistant_text.empty() && hid != 0;
        if (&target == &s1 && j >= 2) {
          ok = ok && (hid > prev_h1);
        }
        if (&target == &s1) {
          prev_h1 = hid;
        }
      });
      hs.report(
          std::string(tag) + "_cache_pressure_turn_" + std::to_string(j + 1),
          snap, true, ok, "handle=" + std::to_string(hid));
    }

    // Full-pinned cache saturation: pin both slots while s2 runs another turn.
    auto p1 = tiny_pool->pin(s1->cache_handle_id().value_or(0));
    auto p2 = tiny_pool->pin(s3->cache_handle_id().value_or(0));
    {
      bool ok = false;
      auto snap = measure_scenario([&] {
        auto h = s2->submit(v2, gopts).value();
        while (h.next_output(read_buf)) {
        }
        const auto& r = h.wait();
        ok = r.turn_committed && !r.assistant_text.empty();
      });
      hs.report(std::string(tag) + "_cache_all_pinned_fallback", snap, true, ok,
                "committed=" + std::to_string(ok));
    }
    p1 = SequenceCachePool::Lease{};
    p2 = SequenceCachePool::Lease{};

    // Shared prefix publish + single-op select_and_pin (zero alloc).
    {
      std::array<StateOwnerCheckpoint, 128> owners{};
      const std::size_t n =
          std::min(exec->state_owner_ids.size(), owners.size());
      for (std::size_t i = 0; i < n; ++i) {
        owners[i] = StateOwnerCheckpoint{.state_id = exec->state_owner_ids[i],
                                         .processed_position = 4,
                                         .checkpoint_positions = {}};
      }
      const std::array<std::uint32_t, 4> prefix{10, 11, 12, 13};
      const SequenceCacheUpdate upd{.cached_tokens = prefix,
                                    .processed_tokens = 4,
                                    .has_next_token_logits = false,
                                    .state_owners = std::span(owners.data(), n),
                                    .storage_generation = 7};
      bool ok = false;
      std::uint64_t sh_id = 0;
      auto snap = measure_scenario([&] {
        auto pub = tiny_pool->publish_shared_prefix(
            "shared-scope", tiny->execution_identity(), upd);
        if (pub) {
          sh_id = *pub;
          auto res = tiny_pool->select_and_pin(
              {.prompt_tokens = prefix,
               .expected_identity = &tiny->execution_identity(),
               .sharing_scope = "shared-scope"});
          ok = static_cast<bool>(res.lease) && res.lease.handle_id() == sh_id &&
               res.plan.resume_position == 3U && res.plan.replay_tokens == 1U;
        }
      });
      hs.report(std::string(tag) + "_shared_prefix_publish_and_pin", snap, true,
                ok, "handle=" + std::to_string(sh_id));
    }
  }

  // B. Overlapping concurrent requests + slow consumer + repeated cancellation
  //    (25 consecutive cancels >> 4-slot pool) + live gate + retry commit.
  {
    EngineConfig cfg;
    cfg.model = lm.model;
    cfg.tokenizer = lm.tokenizer;
    cfg.worker_limit = 2;
    cfg.max_in_flight_requests = 4;
    cfg.max_context_tokens =
        std::min<std::uint64_t>(lm.model.max_context, 32768);
    cfg.executor = exec;
    auto engine = InferenceEngine::create(std::move(cfg)).value();

    // Overlapping 2 concurrent sessions.
    {
      auto sa = engine->open_session({}).value();
      auto sb = engine->open_session({}).value();
      std::vector<char> read_buf_b(read_buf.size());
      bool ok = false;
      std::size_t bytes_ab = 0;
      auto snap = measure_scenario([&] {
        auto ha = sa->submit(v1, gopts).value();
        auto hb = sb->submit(v2, gopts).value();
        while (ha.next_output(read_buf)) {
        }
        while (hb.next_output(read_buf_b)) {
        }
        const auto& ra = ha.wait();
        const auto& rb = hb.wait();
        ok = ra.turn_committed && rb.turn_committed &&
             !ra.assistant_text.empty() && !rb.assistant_text.empty();
        bytes_ab = ra.assistant_text.size() + rb.assistant_text.size();
      });
      hs.report(std::string(tag) + "_concurrent_2_sessions", snap, true, ok,
                "bytes=" + std::to_string(bytes_ab));
    }

    // Slow consumer with 16-byte output ring backpressure.
    SessionOptions slow;
    slow.max_output_queue_bytes = 16;
    auto target = engine->open_session(slow).value();
    {
      std::array<char, 8> tiny_dst{};
      bool ok = false;
      std::size_t streamed = 0;
      auto snap = measure_scenario([&] {
        auto h = target->submit(v1, gopts).value();
        while (auto n = h.next_output(tiny_dst)) {
          streamed += *n;
        }
        const auto& r = h.wait();
        ok = r.turn_committed && streamed == r.assistant_text.size() &&
             streamed > 0;
      });
      hs.report(std::string(tag) + "_slow_consumer_ring16", snap, true, ok,
                "streamed=" + std::to_string(streamed));
    }

    std::uint64_t total_cancel_allocs = 0;
    bool all_cancelled = true;
    diag::AllocSnapshot worst_cancel_snap{};
    for (int i = 1; i <= 25; ++i) {
      const bool live_gate = (i % 5 == 0);
      exec->reset_gate(live_gate);
      auto snap = measure_scenario([&] {
        auto h = target->submit(v1, gopts).value();
        if (live_gate) {
          exec->wait_until_gated();
        } else {
          while (h.queued_output_bytes() == 0 && !h.done()) {
            std::this_thread::yield();
          }
        }
        h.cancel();
        const auto& r = h.wait();
        if (r.finish_reason != FinishReason::kCancelled || r.turn_committed) {
          all_cancelled = false;
        }
      });
      const Totals t = summarize(snap);
      if (t.metallm_calls > 0 || t.device_calls > 0) {
        total_cancel_allocs += t.metallm_calls + t.device_calls;
        worst_cancel_snap = snap;
      }
    }
    exec->reset_gate(false);
    hs.report(std::string(tag) + "_repeated_cancel_25x_and_live_gate",
              worst_cancel_snap, true,
              all_cancelled && total_cancel_allocs == 0,
              "cancelled_25=" + std::to_string(all_cancelled) +
                  " total_allocs=" + std::to_string(total_cancel_allocs));

    bool retry_ok = false;
    std::size_t retry_bytes = 0;
    auto retry_snap = measure_scenario([&] {
      auto h = target->submit(v1, gopts).value();
      while (h.next_output(read_buf)) {
      }
      const auto& r = h.wait();
      retry_ok = r.turn_committed && !r.assistant_text.empty() && !r.has_error;
      retry_bytes = r.assistant_text.size();
    });
    hs.report(std::string(tag) + "_retry_after_25_cancels", retry_snap, true,
              retry_ok, "bytes=" + std::to_string(retry_bytes));
  }
}

struct EncodeInputs {
  std::string_view code_69k;
  std::string_view src_core_concat;
};

void run_real_model_suite(HarnessState& hs, std::string_view tag,
                          LoadedModel& lm,
                          const std::vector<std::uint32_t>& reply_ids,
                          EncodeInputs inputs, std::vector<char>& read_buf,
                          std::vector<std::uint32_t>& token_out_buf) {
  const auto [code_69k, src_core_concat] = inputs;
  auto exec = std::make_shared<ZeroAllocTurnExecutor>();
  exec->tokens = reply_ids;
  exec->emit_state_update_view = true;
  for (const auto& sp : lm.model.state) {
    if (!sp.alias_of_state.has_value()) {
      exec->state_owner_ids.push_back(sp.id);
    }
  }
  EngineConfig cfg;
  cfg.model = lm.model;
  cfg.tokenizer = lm.tokenizer;
  cfg.worker_limit = 1;
  cfg.max_context_tokens = 32768;
  cfg.executor = exec;
  auto engine = InferenceEngine::create(std::move(cfg)).value();
  auto sess = engine->open_session({}).value();
  const GenerationOptions gopts{
      .max_output_tokens = 512, .stop_strings = {}, .extra_stop_token_ids = {}};
  const auto v1 =
      message(MessageRole::kUser, "What is 2 + 2? Explain briefly.");
  const auto v2 = message(MessageRole::kUser, "Now multiply that by 5.");

  for (int turn = 1; turn <= 2; ++turn) {
    bool ok = false;
    std::size_t got = 0;
    auto snap = measure_scenario([&] {
      auto h = sess->submit(turn == 1 ? v1 : v2, gopts).value();
      while (h.next_output(read_buf)) {
      }
      const auto& r = h.wait();
      ok = r.turn_committed && !r.assistant_text.empty() && !r.has_error;
      got = r.assistant_text.size();
    });
    hs.report(std::string(tag) + "_turn_" + std::to_string(turn), snap, true,
              ok, "bytes=" + std::to_string(got));
  }

  // Zero-alloc session history inspection & decode_all.
  {
    std::array<PromptMessage, 16> msg_buf{};
    std::vector<std::uint32_t> tok_buf(4096);
    std::vector<char> dec_buf(16384);
    bool ok = false;
    std::size_t msg_cnt = 0;
    std::size_t tok_cnt = 0;
    std::size_t dec_bytes = 0;
    auto snap = measure_scenario([&] {
      auto mn = sess->messages(msg_buf);
      auto tn = sess->committed_tokens(tok_buf);
      if (mn && tn) {
        msg_cnt = *mn;
        tok_cnt = *tn;
        auto dn = lm.tokenizer->decode_all(std::span(tok_buf.data(), tok_cnt),
                                           dec_buf);
        if (dn) {
          dec_bytes = *dn;
          ok = msg_cnt == 4 && tok_cnt > 0 && dec_bytes > 0;
        }
      }
    });
    hs.report(
        std::string(tag) + "_session_history_and_decode_all", snap, true, ok,
        "msgs=" + std::to_string(msg_cnt) + " toks=" + std::to_string(tok_cnt) +
            " bytes=" + std::to_string(dec_bytes));
  }

  auto scratch = lm.tokenizer->create_scratch();
  for (int pass = 1; pass <= 2; ++pass) {
    bool ok = false;
    std::size_t toks = 0;
    auto snap = measure_scenario([&] {
      METALLM_DIAG_PHASE(kFormatAndEncode);
      auto n = lm.tokenizer->encode_ordinary(code_69k, scratch, token_out_buf);
      ok = n.has_value() && *n > 0;
      if (n) toks = *n;
    });
    hs.report(std::string(tag) + "_encode_69kb_pass_" + std::to_string(pass),
              snap, true, ok, "tokens=" + std::to_string(toks));
  }
  if (!src_core_concat.empty()) {
    bool ok = false;
    std::size_t toks = 0;
    auto snap = measure_scenario([&] {
      METALLM_DIAG_PHASE(kFormatAndEncode);
      auto n = lm.tokenizer->encode_ordinary(src_core_concat, scratch,
                                             token_out_buf);
      ok = n.has_value() && *n > 0;
      if (n) toks = *n;
    });
    hs.report(std::string(tag) + "_encode_src_core_concat", snap, true, ok,
              "tokens=" + std::to_string(toks));
  }

  // Zero-alloc encode_prompt + in-place encode_prompt_append.
  {
    std::vector<PromptSegment> seg_buf(64);
    const std::array<PromptMessage, 1> m1{v1};
    const std::array<PromptMessage, 2> m2_app{
        message(MessageRole::kAssistant, "4."), v2};
    const PromptOptions popts{};
    bool ok = false;
    std::size_t total_toks = 0;
    auto snap = measure_scenario([&] {
      METALLM_DIAG_PHASE(kFormatAndEncode);
      auto e1 = lm.tokenizer->encode_prompt(m1, popts, scratch, token_out_buf,
                                            seg_buf);
      if (e1) {
        auto e2 = lm.tokenizer->encode_prompt_append(
            *e1, m1, m2_app, popts, scratch, token_out_buf, seg_buf);
        if (e2) {
          total_toks = e2->token_ids.size();
          ok = total_toks > e1->token_ids.size() && e2->reused_segments;
        }
      }
    });
    hs.report(std::string(tag) + "_encode_prompt_and_append", snap, true, ok,
              "tokens=" + std::to_string(total_toks));
  }

  run_tool_suite(hs, tag, lm, reply_ids, read_buf);
}

}  // namespace

void run_capacity_refusal_suite(HarnessState& hs, std::string_view tag,
                                LoadedModel& lm,
                                const std::vector<std::uint32_t>& reply_ids,
                                std::vector<char>& read_buf) {
  auto exec = std::make_shared<ZeroAllocTurnExecutor>();
  exec->tokens = reply_ids;

  EngineConfig cfg;
  cfg.model = lm.model;
  cfg.tokenizer = lm.tokenizer;
  cfg.max_context_tokens = std::min<std::uint64_t>(lm.model.max_context, 32768);
  cfg.max_in_flight_requests = 1;
  cfg.worker_limit = 1;
  cfg.executor = exec;
  auto engine = InferenceEngine::create(std::move(cfg)).value();

  auto sess = engine->open_session({}).value();
  const auto hello_msg = message(MessageRole::kUser, "Hello there!");
  const std::array<PromptMessage, 1> msgs{hello_msg};
  const GenerationOptions gopts{};

  // 1 & 2. Retained completed request occupies the sole engine slot -> both
  //    generate() and submit() return kBusy / kTransient with 0 metallm allocs.
  {
    auto held = engine->generate(msgs, PromptOptions{}, gopts).value();
    (void)held.wait();

    bool ok_gen = false;
    auto snap_gen = measure_scenario([&] {
      auto r = engine->generate(msgs, PromptOptions{}, gopts);
      ok_gen = !r.has_value() && r.error().code == ErrorCode::kBusy &&
               r.error().retryability == Retryability::kTransient &&
               !r.error().detail.empty();
    });
    hs.report(std::string(tag) + "_refusal_busy_generate_slot", snap_gen, true,
              ok_gen, ok_gen ? "code=busy" : "unexpected");

    bool ok_sub = false;
    auto snap_sub = measure_scenario([&] {
      auto r = sess->submit(hello_msg, gopts);
      ok_sub = !r.has_value() && r.error().code == ErrorCode::kBusy &&
               r.error().retryability == Retryability::kTransient &&
               !r.error().detail.empty() && sess->message_count() == 0;
    });
    hs.report(std::string(tag) + "_refusal_busy_submit_slot", snap_sub, true,
              ok_sub, ok_sub ? "code=busy" : "unexpected");
  }

  // 3. Busy EncodingScratchPool -> try_acquire() returns kBusy / kTransient
  //    with 0 metallm allocs.
  {
    EncodingScratchPool pool(
        EncodingScratchPool::Config{.max_concurrent = 1,
                                    .max_input_bytes = 64U << 10U,
                                    .max_scratch_bytes = 256U << 10U});
    auto leased = pool.try_acquire().value();
    bool ok = false;
    auto snap = measure_scenario([&] {
      METALLM_DIAG_PHASE(kFormatAndEncode);
      auto r = pool.try_acquire();
      ok = !r.has_value() && r.error().code == ErrorCode::kBusy &&
           r.error().retryability == Retryability::kTransient &&
           !r.error().detail.empty();
    });
    hs.report(std::string(tag) + "_refusal_busy_scratch_pool", snap, true, ok,
              ok ? "code=busy" : "unexpected");
  }

  // 4. Exhausted session history arena leaves prior committed history intact
  //    and a later valid request succeeds with 0 metallm allocs.
  {
    // Commit one valid turn on `sess` first, then test an arena-bounded session
    // with one initial message + refusal + recovery on `sess`.
    SessionOptions tiny_opts;
    tiny_opts.max_history_text_bytes = 100;
    const std::array<PromptMessage, 1> init_msgs{
        message(MessageRole::kUser, "kept-history")};
    tiny_opts.initial_messages = init_msgs;
    auto tiny_sess = engine->open_session(tiny_opts).value();

    std::array<PromptMessage, 4> check_msgs{};
    bool ok_refuse = false;
    auto snap_refuse = measure_scenario([&] {
      auto r = tiny_sess->submit(hello_msg, gopts);
      const auto n = tiny_sess->messages(check_msgs);
      ok_refuse = !r.has_value() &&
                  r.error().code == ErrorCode::kLimitExceeded &&
                  !r.error().detail.empty() && n.has_value() && *n == 1 &&
                  check_msgs[0].content == "kept-history";
    });
    hs.report(std::string(tag) + "_refusal_history_exhausted", snap_refuse,
              true, ok_refuse,
              ok_refuse ? "code=limit_exceeded intact=1" : "unexpected");

    // Subsequent valid submit on the engine succeeds cleanly after refusals.
    bool ok_recover = false;
    std::size_t got = 0;
    auto snap_recover = measure_scenario([&] {
      auto h = sess->submit(hello_msg, gopts);
      if (h) {
        while (h->next_output(read_buf)) {
        }
        const auto& r = h->wait();
        ok_recover = r.turn_committed && !r.assistant_text.empty() &&
                     sess->message_count() == 2;
        got = r.assistant_text.size();
      }
    });
    hs.report(std::string(tag) + "_refusal_recovery_valid_submit", snap_recover,
              true, ok_recover, "bytes=" + std::to_string(got));
  }

  // 5. Undersized caller token buffer in encode_ordinary().
  {
    auto scratch = lm.tokenizer->create_scratch();
    std::array<std::uint32_t, 3> tiny_ids{};
    bool ok = false;
    auto snap = measure_scenario([&] {
      METALLM_DIAG_PHASE(kFormatAndEncode);
      auto r = lm.tokenizer->encode_ordinary(
          "Quick brown fox jumps over the lazy dog.", scratch, tiny_ids);
      ok = !r.has_value() && r.error().code == ErrorCode::kLimitExceeded &&
           !r.error().detail.empty();
    });
    hs.report(std::string(tag) + "_refusal_encode_token_buffer", snap, true, ok,
              ok ? "code=limit_exceeded" : "unexpected");
  }

  // 6 & 7. Undersized decode destination in DecodeStream::advance() and
  //    finalize(), followed by exact retry with larger destination.
  {
    auto scratch = lm.tokenizer->create_scratch();
    std::array<std::uint32_t, 8> word_ids{};
    std::string_view word = "hello";
    auto wcount = lm.tokenizer->encode_ordinary(word, scratch, word_ids);
    const bool single_token_word = wcount.has_value() && *wcount == 1;

    auto dec = lm.tokenizer->create_decode_stream();
    dec->reset().value();
    std::array<char, 3> small3{};
    std::array<char, 2> small2{};
    std::array<char, 64> big64{};

    bool ok_adv = false;
    auto snap_adv = measure_scenario([&] {
      if (single_token_word) {
        auto first = dec->advance(word_ids[0], small3);
        auto second = dec->advance(word_ids[0], big64);
        ok_adv = !first.has_value() &&
                 first.error().code == ErrorCode::kLimitExceeded &&
                 !first.error().detail.empty() && second.has_value() &&
                 second->emitted_text == word;
      } else {
        // Synthetic byte-only tokenizer: split 4-byte UTF-8 emoji into 3-byte
        // destination -> kLimitExceeded, retry emits exact 4-byte emoji once.
        auto b0 = dec->advance(0xF0, big64);
        auto b1 = dec->advance(0x9F, big64);
        auto b2 = dec->advance(0xAB, big64);
        auto first = dec->advance(0xA0, small3);
        auto second = dec->advance(0xA0, big64);
        ok_adv = b0.has_value() && b1.has_value() && b2.has_value() &&
                 !first.has_value() &&
                 first.error().code == ErrorCode::kLimitExceeded &&
                 !first.error().detail.empty() && second.has_value() &&
                 second->emitted_text == "\xF0\x9F\xAB\xA0";
      }
    });
    hs.report(std::string(tag) + "_refusal_decode_advance_retry", snap_adv,
              true, ok_adv, ok_adv ? "retry_exact=1" : "unexpected");

    const std::string stop_str =
        single_token_word ? (std::string(word) + "!") : std::string("abc!");
    const std::string_view held_expected =
        single_token_word ? word : std::string_view("abc");
    const std::array<std::string_view, 1> stops{stop_str};
    dec->reset(DecodeStreamOptions{.stop_strings = stops}).value();
    bool pre_held_ok = true;
    if (single_token_word) {
      auto held = dec->advance(word_ids[0], big64).value();
      pre_held_ok = held.emitted_text.empty();
    } else {
      for (const char ch : held_expected) {
        auto held =
            dec->advance(
                   static_cast<std::uint32_t>(static_cast<unsigned char>(ch)),
                   big64)
                .value();
        pre_held_ok = pre_held_ok && held.emitted_text.empty();
      }
    }
    const std::span<char> fin_small =
        single_token_word ? std::span<char>(small3) : std::span<char>(small2);
    bool ok_fin = false;
    auto snap_fin = measure_scenario([&] {
      auto first = dec->finalize(TerminationReason::kEosToken, fin_small);
      const bool still_open = !dec->finalized();
      auto second = dec->finalize(TerminationReason::kEosToken, big64);
      ok_fin = pre_held_ok && !first.has_value() &&
               first.error().code == ErrorCode::kLimitExceeded &&
               !first.error().detail.empty() && still_open &&
               second.has_value() && *second == held_expected.size() &&
               std::string_view(big64.data(), *second) == held_expected &&
               dec->finalized();
    });
    hs.report(std::string(tag) + "_refusal_decode_finalize_retry", snap_fin,
              true, ok_fin, ok_fin ? "retry_exact=1" : "unexpected");
  }

  // 8. Undersized caller buffers for Session::messages(), committed_tokens(),
  //    and PreparedTokenizer::decode_all().
  {
    std::array<PromptMessage, 1> small_msgs{};
    std::array<std::uint32_t, 1> small_toks{};
    std::array<char, 2> small_text{};
    bool ok = false;
    auto snap = measure_scenario([&] {
      auto rm = sess->messages(small_msgs);
      auto rt = sess->committed_tokens(small_toks);
      auto rd = lm.tokenizer->decode_all(reply_ids, small_text);
      ok = !rm.has_value() && rm.error().code == ErrorCode::kLimitExceeded &&
           !rt.has_value() && rt.error().code == ErrorCode::kLimitExceeded &&
           !rd.has_value() && rd.error().code == ErrorCode::kLimitExceeded;
    });
    hs.report(std::string(tag) + "_refusal_caller_output_buffers", snap, true,
              ok, ok ? "all_limit_exceeded=1" : "unexpected");
  }
}

// Zero-allocation asynchronous BatchExecutor for measuring coordinator, worker,
// and completion paths without test-double heap traffic.
class ZeroAllocAsyncBatchExecutor final : public BatchExecutor {
 public:
  static constexpr std::size_t kRingCap = 16;
  static constexpr std::size_t kMaxRowsPerSub = 8;

  struct RowCopy {
    std::uint64_t turn_id = 0;
    std::uint32_t slot_index = 0;
    BatchRowPhase phase = BatchRowPhase::kDecodeStep;
    std::uint64_t start_position = 0;
    std::uint32_t valid_tokens = 0;
    std::uint64_t storage_generation = 0;
  };

  struct PendingSub {
    BatchCompletion completion;
    std::array<RowCopy, kMaxRowsPerSub> rows{};
    std::size_t row_count = 0;
    bool inject_failure = false;
    bool inject_multirow_distinct = false;
    bool hold_until_released = false;
  };

  std::vector<std::uint32_t> tokens;
  std::uint32_t eos_token = 258;
  std::uint32_t max_in_flight_subs = 2;
  mutable std::atomic<bool> refuse_next{false};
  mutable std::atomic<bool> fail_next_async{false};
  mutable std::atomic<bool> fail_next_multirow_distinct{false};

  explicit ZeroAllocAsyncBatchExecutor(std::vector<std::uint32_t> scripted,
                                       std::uint32_t eos)
      : tokens(std::move(scripted)), eos_token(eos) {
    completion_thread_ = std::thread([this] { completion_loop(); });
    std::unique_lock lock(mutex_);
    started_cv_.wait(lock, [&] { return started_; });
  }

  void set_max_in_flight(std::uint32_t limit) noexcept {
    max_in_flight_subs = limit;
  }

  ~ZeroAllocAsyncBatchExecutor() override {
    {
      const std::scoped_lock lock(mutex_);
      shutting_down_ = true;
      gate_released_ = true;
    }
    cv_.notify_all();
    state_cv_.notify_all();
    if (completion_thread_.joinable()) {
      completion_thread_.join();
    }
  }

  void configure_multirow_targets(
      std::span<const std::uint32_t> ids_a,
      std::span<const std::uint32_t> ids_b,
      std::span<const std::uint32_t> ids_gate) noexcept {
    const std::scoped_lock lock(mutex_);
    expected_ids_a_ = ids_a;
    expected_ids_b_ = ids_b;
    expected_ids_gate_ = ids_gate;
    reset_multirow_state_locked();
  }

  void reset_multirow_state() noexcept {
    const std::scoped_lock lock(mutex_);
    reset_multirow_state_locked();
  }

  void arm_gate_hold(bool on_project = false) noexcept {
    const std::scoped_lock lock(mutex_);
    hold_gate_prefill_ = !on_project;
    hold_gate_project_ = on_project;
    turn_id_gate_ = 0;
    gate_held_ = false;
    gate_released_ = false;
  }

  bool wait_until_both_decoded_once_and_idle(
      std::chrono::milliseconds timeout) noexcept {
    std::unique_lock lock(mutex_);
    return state_cv_.wait_for(lock, timeout, [&] {
      return turn_id_a_ != 0 && turn_id_b_ != 0 && decode_steps_a_ >= 1U &&
             decode_steps_b_ >= 1U && in_flight_count_ == 0U;
    });
  }

  bool wait_until_gate_held(std::chrono::milliseconds timeout) noexcept {
    std::unique_lock lock(mutex_);
    return state_cv_.wait_for(lock, timeout, [&] { return gate_held_; });
  }

  void release_gate() noexcept {
    {
      const std::scoped_lock lock(mutex_);
      hold_gate_prefill_ = false;
      hold_gate_project_ = false;
      gate_released_ = true;
    }
    cv_.notify_one();
    state_cv_.notify_all();
  }

  bool observed_multirow_decode() const noexcept {
    const std::scoped_lock lock(mutex_);
    return observed_multirow_decode_;
  }

  std::uint32_t injected_multirow_count() const noexcept {
    return injected_multirow_count_.load(std::memory_order_acquire);
  }

  BatchCapabilities capabilities() const override {
    return BatchCapabilities{.max_in_flight_submissions = max_in_flight_subs,
                             .supports_mixed_prefill_decode_batch = false,
                             .variant_compatibility_key = 0};
  }

  Result<void> submit_batch(const BatchSubmission& submission,
                            BatchCompletion&& completion) const override {
    if (refuse_next.exchange(false, std::memory_order_acq_rel)) {
      return std::unexpected(
          Error{.stage = metallm::Stage::kInference,
                .code = ErrorCode::kResourceExhausted,
                .retryability = Retryability::kTransient,
                .artifact = {},
                .file = {},
                .detail = metallm::ErrorDetail::from_static_literal(
                    "diag refused submission")});
    }
    const bool fail_this =
        fail_next_async.exchange(false, std::memory_order_acq_rel);
    const bool is_multirow_decode =
        (submission.phase == metallm::runtime::ExecutionPhase::kDecode &&
         submission.rows.size() >= 2U);
    const bool fail_multirow =
        is_multirow_decode &&
        fail_next_multirow_distinct.exchange(false, std::memory_order_acq_rel);
    if (fail_multirow) {
      injected_multirow_count_.fetch_add(1U, std::memory_order_acq_rel);
    }
    {
      const std::scoped_lock lock(mutex_);
      bool hold_this = false;
      if (submission.phase == metallm::runtime::ExecutionPhase::kPrefill &&
          submission.rows.size() == 1U) {
        const BatchRow& r = submission.rows[0];
        if (r.phase == BatchRowPhase::kPrefillChunk && r.start_position == 0) {
          if (!expected_ids_a_.empty() &&
              std::ranges::equal(r.input_tokens, expected_ids_a_)) {
            turn_id_a_ = r.turn_id;
          } else if (!expected_ids_b_.empty() &&
                     std::ranges::equal(r.input_tokens, expected_ids_b_)) {
            turn_id_b_ = r.turn_id;
          } else if ((hold_gate_prefill_ || hold_gate_project_) &&
                     !expected_ids_gate_.empty() &&
                     std::ranges::equal(r.input_tokens, expected_ids_gate_)) {
            turn_id_gate_ = r.turn_id;
            if (hold_gate_prefill_) {
              hold_this = true;
            }
          }
        }
      }
      if (hold_gate_project_ && turn_id_gate_ != 0 &&
          submission.phase ==
              metallm::runtime::ExecutionPhase::kProjectAndSample) {
        for (const BatchRow& r : submission.rows) {
          if (r.turn_id == turn_id_gate_) {
            hold_this = true;
            break;
          }
        }
      }
      if (submission.phase == metallm::runtime::ExecutionPhase::kDecode) {
        if (is_multirow_decode) {
          observed_multirow_decode_ = true;
        }
        for (const BatchRow& r : submission.rows) {
          if (turn_id_a_ != 0 && r.turn_id == turn_id_a_) {
            ++decode_steps_a_;
          } else if (turn_id_b_ != 0 && r.turn_id == turn_id_b_) {
            ++decode_steps_b_;
          }
        }
      }
      PendingSub& slot = ring_[tail_];
      slot.completion = std::move(completion);
      slot.row_count = std::min(submission.rows.size(), kMaxRowsPerSub);
      slot.inject_failure = fail_this;
      slot.inject_multirow_distinct = fail_multirow;
      slot.hold_until_released = hold_this;
      for (std::size_t i = 0; i < slot.row_count; ++i) {
        const BatchRow& r = submission.rows[i];
        slot.rows[i] =
            RowCopy{.turn_id = r.turn_id,
                    .slot_index = r.slot_index,
                    .phase = r.phase,
                    .start_position = r.start_position,
                    .valid_tokens = r.valid_tokens,
                    .storage_generation = r.private_state.storage_generation};
      }
      tail_ = (tail_ + 1) % kRingCap;
      ++count_;
      ++in_flight_count_;
    }
    cv_.notify_one();
    return {};
  }

 private:
  void reset_multirow_state_locked() noexcept {
    turn_id_a_ = 0;
    turn_id_b_ = 0;
    turn_id_gate_ = 0;
    decode_steps_a_ = 0;
    decode_steps_b_ = 0;
    hold_gate_prefill_ = false;
    hold_gate_project_ = false;
    gate_held_ = false;
    gate_released_ = false;
    has_held_gate_sub_ = false;
    observed_multirow_decode_ = false;
    injected_multirow_count_.store(0U, std::memory_order_release);
  }

  std::uint32_t next_token(std::uint64_t turn_id) const noexcept {
    // Fixed direct-mapped cursor table (zero allocations).
    const std::size_t bucket = static_cast<std::size_t>(turn_id % kTurnBuckets);
    if (cursor_turn_id_[bucket] != turn_id) {
      cursor_turn_id_[bucket] = turn_id;
      cursor_pos_[bucket] = 0;
    }
    const std::size_t pos = cursor_pos_[bucket]++;
    if (pos < tokens.size()) {
      return tokens[pos];
    }
    return eos_token;
  }

  void completion_loop() {
    // Touch diagnostic TLS once at startup (init boundary).
    (void)diag::current_context();
    {
      const std::scoped_lock lock(mutex_);
      started_ = true;
    }
    started_cv_.notify_one();

    for (;;) {
      PendingSub local{};
      std::uint64_t snap_tid_a = 0;
      std::uint64_t snap_tid_b = 0;
      {
        std::unique_lock lock(mutex_);
        cv_.wait(lock, [&] {
          return shutting_down_ || count_ > 0 ||
                 (has_held_gate_sub_ && gate_released_);
        });
        if (has_held_gate_sub_ && (gate_released_ || shutting_down_)) {
          local = std::move(held_gate_sub_);
          has_held_gate_sub_ = false;
          gate_held_ = false;
        } else if (count_ > 0) {
          local.completion = std::move(ring_[head_].completion);
          local.rows = ring_[head_].rows;
          local.row_count = ring_[head_].row_count;
          local.inject_failure = ring_[head_].inject_failure;
          local.inject_multirow_distinct =
              ring_[head_].inject_multirow_distinct;
          local.hold_until_released = ring_[head_].hold_until_released;
          head_ = (head_ + 1) % kRingCap;
          --count_;
          if (local.hold_until_released && !gate_released_ && !shutting_down_) {
            held_gate_sub_ = std::move(local);
            has_held_gate_sub_ = true;
            gate_held_ = true;
            state_cv_.notify_all();
            continue;
          }
        } else {
          return;
        }
        snap_tid_a = turn_id_a_;
        snap_tid_b = turn_id_b_;
      }

      auto finish_submission = [&]() noexcept {
        {
          const std::scoped_lock lock(mutex_);
          if (in_flight_count_ > 0) {
            --in_flight_count_;
          }
        }
        state_cv_.notify_all();
      };

      auto outcomes = local.completion.outcomes();
      if (local.inject_failure) {
        for (std::size_t i = 0; i < local.row_count && i < outcomes.size();
             ++i) {
          outcomes[i].turn_id = local.rows[i].turn_id;
          outcomes[i].slot_index = local.rows[i].slot_index;
          outcomes[i].has_error = true;
          outcomes[i].error_code = ErrorCode::kIo;
          outcomes[i].error_retryability = Retryability::kTransient;
          outcomes[i].error_detail = "diag async failure";
        }
        local.completion.complete(
            BatchCompletionStatus{.ok = false,
                                  .error_code = ErrorCode::kIo,
                                  .retryability = Retryability::kTransient,
                                  .detail = "diag async failure",
                                  .fallback_eligible = false});
        finish_submission();
        continue;
      }

      if (local.inject_multirow_distinct) {
        for (std::size_t i = 0; i < local.row_count && i < outcomes.size();
             ++i) {
          const std::uint64_t tid = local.rows[i].turn_id;
          outcomes[i].turn_id = tid;
          outcomes[i].slot_index = local.rows[i].slot_index;
          outcomes[i].has_error = true;
          if (snap_tid_a != 0 && tid == snap_tid_a) {
            outcomes[i].error_code = ErrorCode::kIo;
            outcomes[i].error_retryability = Retryability::kTransient;
            outcomes[i].error_detail = "diag distinct alpha transient error";
          } else if (snap_tid_b != 0 && tid == snap_tid_b) {
            outcomes[i].error_code = ErrorCode::kResourceExhausted;
            outcomes[i].error_retryability = Retryability::kPermanent;
            outcomes[i].error_detail = "diag distinct bravo permanent error";
          } else {
            outcomes[i].error_code = ErrorCode::kInconsistent;
            outcomes[i].error_retryability = Retryability::kPermanent;
            outcomes[i].error_detail = "diag unexpected row identity";
          }
        }
        local.completion.complete(BatchCompletionStatus{});
        finish_submission();
        continue;
      }

      for (std::size_t i = 0; i < local.row_count && i < outcomes.size(); ++i) {
        const RowCopy& r = local.rows[i];
        outcomes[i].turn_id = r.turn_id;
        outcomes[i].slot_index = r.slot_index;
        outcomes[i].storage_generation = r.storage_generation;
        const std::uint32_t consumed =
            (r.phase == BatchRowPhase::kPrefillChunk)       ? r.valid_tokens
            : (r.phase == BatchRowPhase::kProjectAndSample) ? 0U
                                                            : 1U;
        outcomes[i].consumed_tokens = consumed;
        outcomes[i].state_confirmed = true;
        outcomes[i].owner_delta_count = 0;
        if (r.phase == BatchRowPhase::kPrefillChunk) {
          outcomes[i].produced_token = false;
        } else {
          outcomes[i].produced_token = true;
          outcomes[i].sampled_token_id = next_token(r.turn_id);
          outcomes[i].sampled_token_processed = false;
        }
      }
      local.completion.complete(BatchCompletionStatus{});
      finish_submission();
    }
  }

  static constexpr std::size_t kTurnBuckets = 64;
  mutable std::array<std::uint64_t, kTurnBuckets> cursor_turn_id_{};
  mutable std::array<std::size_t, kTurnBuckets> cursor_pos_{};
  mutable std::mutex mutex_;
  mutable std::condition_variable cv_;
  mutable std::condition_variable state_cv_;
  std::condition_variable started_cv_;
  bool started_ = false;
  bool shutting_down_ = false;
  mutable std::array<PendingSub, kRingCap> ring_{};
  mutable std::size_t head_ = 0;
  mutable std::size_t tail_ = 0;
  mutable std::size_t count_ = 0;
  mutable std::size_t in_flight_count_ = 0;
  std::span<const std::uint32_t> expected_ids_a_;
  std::span<const std::uint32_t> expected_ids_b_;
  std::span<const std::uint32_t> expected_ids_gate_;
  mutable std::uint64_t turn_id_a_ = 0;
  mutable std::uint64_t turn_id_b_ = 0;
  mutable std::uint64_t turn_id_gate_ = 0;
  mutable std::uint32_t decode_steps_a_ = 0;
  mutable std::uint32_t decode_steps_b_ = 0;
  mutable bool hold_gate_prefill_ = false;
  mutable bool hold_gate_project_ = false;
  mutable bool gate_held_ = false;
  mutable bool gate_released_ = false;
  mutable bool has_held_gate_sub_ = false;
  mutable PendingSub held_gate_sub_{};
  mutable bool observed_multirow_decode_ = false;
  mutable std::atomic<std::uint32_t> injected_multirow_count_{0};
  std::thread completion_thread_;
};

void run_scheduler_suite(HarnessState& hs, std::string_view tag,
                         const LoadedModel& lm,
                         const std::vector<std::uint32_t>& reply_ids,
                         std::vector<char>& read_buf) {
  const std::uint32_t eos_id =
      lm.tokenizer->eos_tokens().empty() ? 258U : lm.tokenizer->eos_tokens()[0];
  std::vector<std::uint32_t> short_reply;
  const std::size_t short_len = std::min<std::size_t>(reply_ids.size(), 12);
  short_reply.assign(
      reply_ids.begin(),
      reply_ids.begin() + static_cast<std::ptrdiff_t>(short_len));

  auto batch_exec =
      std::make_shared<ZeroAllocAsyncBatchExecutor>(short_reply, eos_id);
  EngineConfig cfg;
  cfg.model = lm.model;
  cfg.tokenizer = lm.tokenizer;
  cfg.worker_limit = 3;
  cfg.max_context_tokens = std::min<std::uint64_t>(lm.model.max_context, 32768);
  cfg.max_batch_tokens = 4;  // Forces multi-chunk prefill + decode rotation!
  cfg.max_in_flight_requests = 6;
  cfg.batch_executor = batch_exec;
  auto engine = InferenceEngine::create(std::move(cfg)).value();

  auto sess_a = engine->open_session({}).value();
  auto sess_b = engine->open_session({}).value();
  SessionOptions slow_opts;
  slow_opts.max_output_queue_bytes = 4;
  auto sess_slow = engine->open_session(slow_opts).value();

  const auto m_short = message(MessageRole::kUser, "Hello scheduler.");
  const auto m_follow = message(MessageRole::kUser, "Follow-up turn.");
  const auto m_long = message(
      MessageRole::kUser,
      "Long prompt with enough tokens to span multiple bounded prefill chunks "
      "while concurrent streaming requests continue decoding cleanly.");
  GenerationOptions gopts{};
  gopts.max_output_tokens = 24;

  // 1. First turn through coordinator + async completion + worker + release
  //    (never warmed away!).
  {
    bool ok = false;
    auto snap = measure_scenario([&] {
      auto h = sess_a->submit(m_short, gopts).value();
      while (h.next_output(read_buf)) {
      }
      const auto& r = h.wait();
      ok = r.turn_committed && !r.assistant_text.empty() &&
           r.finish_reason == FinishReason::kEosToken;
    });
    hs.report(std::string(tag) + "_scheduler_first_turn", snap, true, ok,
              "committed=" + std::to_string(ok));
  }

  // 2. Steady-state follow-up turn resuming private sequence cache.
  {
    bool ok = false;
    bool resumed = false;
    auto snap = measure_scenario([&] {
      auto h = sess_a->submit(m_follow, gopts).value();
      while (h.next_output(read_buf)) {
      }
      const auto& r = h.wait();
      resumed = r.resume_plan.resume_position > 0;
      ok = r.turn_committed && resumed && !r.assistant_text.empty();
    });
    hs.report(std::string(tag) + "_scheduler_steady_resume_turn", snap, true,
              ok, "resumed=" + std::to_string(resumed));
  }

  // 3. Concurrent streams + long chunked prompt under small max_batch_tokens.
  {
    bool ok = false;
    auto snap = measure_scenario([&] {
      auto h1 = sess_a->submit(m_short, gopts).value();
      auto h2 = sess_b->submit(m_long, gopts).value();
      auto h3 = engine->generate(std::span(&m_short, 1), {}, gopts).value();
      while (h1.next_output(read_buf)) {
      }
      while (h2.next_output(read_buf)) {
      }
      while (h3.next_output(read_buf)) {
      }
      const auto& r1 = h1.wait();
      const auto& r2 = h2.wait();
      const auto& r3 = h3.wait();
      ok = r1.turn_committed && r2.turn_committed &&
           r3.finish_reason == FinishReason::kEosToken &&
           !r1.assistant_text.empty() && !r2.assistant_text.empty() &&
           !r3.assistant_text.empty();
    });
    hs.report(std::string(tag) + "_scheduler_concurrent_stream_and_chunk", snap,
              true, ok, "all_ok=" + std::to_string(ok));
  }

  // 4. Slow reader backpressure alongside live concurrent turn through release.
  {
    bool ok = false;
    auto snap = measure_scenario([&] {
      auto h_slow = sess_slow->submit(m_short, gopts).value();
      auto h_fast = sess_b->submit(m_short, gopts).value();
      while (h_fast.next_output(read_buf)) {
      }
      const auto& r_fast = h_fast.wait();
      while (h_slow.next_output(read_buf)) {
      }
      const auto& r_slow = h_slow.wait();
      ok = r_fast.turn_committed && r_slow.turn_committed &&
           !r_fast.assistant_text.empty() && !r_slow.assistant_text.empty();
    });
    hs.report(std::string(tag) + "_scheduler_backpressure", snap, true, ok,
              "both_committed=" + std::to_string(ok));
  }

  // 5. Submission refusal + immediate lease rollback + retry through release.
  {
    bool ok = false;
    auto snap = measure_scenario([&] {
      batch_exec->refuse_next.store(true, std::memory_order_release);
      auto h_ref = engine->generate(std::span(&m_short, 1), {}, gopts).value();
      const auto& r_ref = h_ref.wait();
      auto h_retry =
          engine->generate(std::span(&m_short, 1), {}, gopts).value();
      while (h_retry.next_output(read_buf)) {
      }
      const auto& r_retry = h_retry.wait();
      ok = (r_ref.finish_reason == FinishReason::kError) &&
           (r_ref.error_code == ErrorCode::kResourceExhausted) &&
           (r_retry.finish_reason == FinishReason::kEosToken) &&
           !r_retry.assistant_text.empty();
    });
    hs.report(std::string(tag) + "_scheduler_refusal_and_retry", snap, true, ok,
              "ok=" + std::to_string(ok));
  }

  // 6. Async failure + repeated cancellation + single-slot immediate reuse.
  {
    auto single_exec =
        std::make_shared<ZeroAllocAsyncBatchExecutor>(short_reply, eos_id);
    EngineConfig scfg;
    scfg.model = lm.model;
    scfg.tokenizer = lm.tokenizer;
    scfg.worker_limit = 1;
    scfg.max_context_tokens =
        std::min<std::uint64_t>(lm.model.max_context, 32768);
    scfg.max_batch_tokens = 4;
    scfg.max_in_flight_requests = 1;
    scfg.batch_executor = single_exec;
    auto single = InferenceEngine::create(std::move(scfg)).value();

    bool ok = true;
    auto snap = measure_scenario([&] {
      single_exec->fail_next_async.store(true, std::memory_order_release);
      {
        auto h_fail =
            single->generate(std::span(&m_short, 1), {}, gopts).value();
        const auto& r = h_fail.wait();
        ok = ok && (r.finish_reason == FinishReason::kError);
      }
      for (int i = 0; i < 6; ++i) {
        auto h = single->generate(std::span(&m_short, 1), {}, gopts).value();
        if (i % 2 == 0) {
          h.cancel();
          const auto& r = h.wait();
          ok = ok && (r.finish_reason == FinishReason::kCancelled ||
                      r.finish_reason == FinishReason::kEosToken);
        } else {
          while (h.next_output(read_buf)) {
          }
          const auto& r = h.wait();
          ok = ok && (r.finish_reason == FinishReason::kEosToken) &&
               !r.assistant_text.empty();
        }
      }
    });
    hs.report(std::string(tag) + "_scheduler_failure_cancel_reuse", snap, true,
              ok, "ok=" + std::to_string(ok));
  }

  // 7. Multi-row distinct per-row errors + retained completed handle reuse.
  //    Synchronizes two eligible turns into one 2-row decode batch via bounded
  //    preallocated gating, requires actual multi-row injection and both
  //    distinct terminal errors matched by observable input identity, and
  //    verifies retained completed handle reuse through final release.
  {
    const auto m_err_a = message(MessageRole::kUser, "diag-row-error-alpha");
    const auto m_err_b = message(MessageRole::kUser, "diag-row-error-bravo");
    const auto m_gate = message(MessageRole::kUser, "diag-sync-gate");

    auto encode_one = [&](const PromptMessage& pm) {
      metallm::tokenizer::EncodingScratch enc_scratch;
      std::vector<std::uint32_t> buf(256);
      auto res = lm.tokenizer->encode_prompt(std::span(&pm, 1), {}, enc_scratch,
                                             std::span<std::uint32_t>(buf));
      buf.resize(res ? res->token_ids.size() : 0U);
      return buf;
    };
    const std::vector<std::uint32_t> ids_a = encode_one(m_err_a);
    const std::vector<std::uint32_t> ids_b = encode_one(m_err_b);
    const std::vector<std::uint32_t> ids_gate = encode_one(m_gate);

    auto multirow_exec =
        std::make_shared<ZeroAllocAsyncBatchExecutor>(short_reply, eos_id);
    multirow_exec->set_max_in_flight(1);
    multirow_exec->configure_multirow_targets(ids_a, ids_b, ids_gate);

    EngineConfig mcfg;
    mcfg.model = lm.model;
    mcfg.tokenizer = lm.tokenizer;
    mcfg.worker_limit = 3;
    mcfg.max_context_tokens =
        std::min<std::uint64_t>(lm.model.max_context, 32768);
    mcfg.max_batch_tokens = 64;
    mcfg.max_in_flight_requests = 6;
    mcfg.batch_executor = multirow_exec;
    auto multirow_engine = InferenceEngine::create(std::move(mcfg)).value();

    // Measure exact decoded byte lengths of token 0 and token 1 during setup
    // so the bounded output ring parks both turns deterministically on token 1
    // regardless of whether the tokenizer emits 1-byte or multi-byte pieces.
    auto decoded_bytes = [&](std::span<const std::uint32_t> toks) {
      std::array<char, 256> tmp{};
      auto d = lm.tokenizer->decode_all(toks, tmp);
      return d ? *d : std::size_t{1};
    };
    const std::size_t tok0_bytes = std::max<std::size_t>(
        1U, short_reply.empty()
                ? 1U
                : decoded_bytes(std::span(short_reply.data(), 1U)));
    const std::size_t first_two_bytes = std::max<std::size_t>(
        tok0_bytes + 1U, short_reply.size() >= 2U
                             ? decoded_bytes(std::span(short_reply.data(), 2U))
                             : (tok0_bytes + 1U));

    SessionOptions park_opts;
    park_opts.max_output_queue_bytes = tok0_bytes;
    auto sess_err_a = multirow_engine->open_session(park_opts).value();
    auto sess_err_b = multirow_engine->open_session(park_opts).value();
    auto sess_ret = multirow_engine->open_session({}).value();

    GenerationOptions gate_opts{};
    gate_opts.max_output_tokens = 0;

    bool batch_formed = false;
    bool injected_ok = false;
    bool r1_ok = false;
    bool r2_ok = false;
    bool retained_ok = false;
    bool ok = false;
    auto snap = measure_scenario([&] {
      multirow_exec->reset_multirow_state();
      multirow_exec->fail_next_multirow_distinct.store(
          true, std::memory_order_release);
      {
        auto h1 = sess_err_a->submit(m_err_a, gopts).value();
        auto h2 = sess_err_b->submit(m_err_b, gopts).value();

        const bool parked =
            multirow_exec->wait_until_both_decoded_once_and_idle(
                std::chrono::seconds(5));
        if (parked) {
          multirow_exec->arm_gate_hold();
          auto h_gate =
              multirow_engine->generate(std::span(&m_gate, 1), {}, gate_opts)
                  .value();
          const bool gate_held =
              multirow_exec->wait_until_gate_held(std::chrono::seconds(5));
          if (gate_held) {
            // Drain all bytes of tokens 0 and 1 while the gate holds the single
            // submission slot so both turns exit backpressure and enter
            // kReadyForDecode together with empty output rings.
            auto drain_at_least =
                [&](metallm::inference::GenerationRequest& req,
                    std::size_t target) noexcept {
                  std::size_t got = 0;
                  while (got < target) {
                    const auto n = req.next_output(read_buf);
                    if (!n.has_value()) {
                      break;
                    }
                    got += *n;
                  }
                };
            drain_at_least(h1, first_two_bytes);
            drain_at_least(h2, first_two_bytes);
          }
          multirow_exec->release_gate();
          (void)h_gate.wait();
        }
        const auto& r1 = h1.wait();
        const auto& r2 = h2.wait();

        batch_formed = multirow_exec->observed_multirow_decode();
        injected_ok = (multirow_exec->injected_multirow_count() == 1U);
        r1_ok = (r1.finish_reason == FinishReason::kError) && r1.has_error &&
                (r1.error_code == ErrorCode::kIo) &&
                (r1.error_retryability == Retryability::kTransient) &&
                (r1.error_detail == "diag distinct alpha transient error") &&
                !r1.turn_committed;
        r2_ok = (r2.finish_reason == FinishReason::kError) && r2.has_error &&
                (r2.error_code == ErrorCode::kResourceExhausted) &&
                (r2.error_retryability == Retryability::kPermanent) &&
                (r2.error_detail == "diag distinct bravo permanent error") &&
                !r2.turn_committed;
      }

      // Retain completed handle `h_retained` while a subsequent turn commits
      // and reuses private sequence state cleanly through final release.
      multirow_exec->fail_next_multirow_distinct.store(
          false, std::memory_order_release);
      auto h_retained = sess_ret->submit(m_short, gopts).value();
      while (h_retained.next_output(read_buf)) {
      }
      const auto& rr = h_retained.wait();
      auto h_next = sess_ret->submit(m_follow, gopts).value();
      while (h_next.next_output(read_buf)) {
      }
      const auto& rn = h_next.wait();
      retained_ok = rr.turn_committed && rn.turn_committed &&
                    rn.resume_plan.resume_position > 0 &&
                    !rr.assistant_text.empty();
      ok = batch_formed && injected_ok && r1_ok && r2_ok && retained_ok;
    });
    const std::string detail = "batch=" + std::to_string(batch_formed) +
                               " injected=" + std::to_string(injected_ok) +
                               " r1_err=" + std::to_string(r1_ok) +
                               " r2_err=" + std::to_string(r2_ok) +
                               " retained=" + std::to_string(retained_ok);
    hs.report(std::string(tag) + "_scheduler_multirow_errors_and_retained",
              snap, true, ok, detail);
  }

  // 8. Sequence cache integrated paths: radix branch mutation (>64 entries,
  //    splits, merges, duplicate keys, nested prefixes, LRU eviction), queued
  //    retry + scope epoch refresh, queued cancellation, completion & release.
  {
    const auto layout =
        metallm::runtime::compile_prepared_state_layout(lm.model);
    const std::size_t owner_cnt = layout.owners.size();
    SequenceCachePool radix_pool(SequenceCachePool::Config{
        .max_entries = 96,
        .max_tokens_per_entry = 512,
        .max_state_owners = std::max<std::size_t>(owner_cnt, 1U),
        .max_checkpoints_per_owner = 8});
    radix_pool.bind_state_layout(layout);
    const auto id = metallm::inference::make_execution_identity(
        lm.model, lm.tokenizer.get());

    std::vector<std::uint32_t> tok_buf(256);
    std::vector<std::uint64_t> cp_buf(std::max<std::size_t>(owner_cnt, 1U), 0);
    std::vector<StateOwnerCheckpoint> owner_buf(owner_cnt);
    std::array<CacheCandidate, 8> cands{};

    bool radix_ok = true;
    std::size_t hits = 0;
    auto snap = measure_scenario([&] {
      // Insert 110 mixed-length entries into a 96-entry pool to force splits,
      // duplicate keys, nested prefixes, LRU evictions, and edge merges.
      for (std::uint32_t i = 0; i < 110; ++i) {
        const std::size_t len = 24U + (i % 8U) * 24U;
        for (std::size_t t = 0; t < len; ++t) {
          if (t < 16U) {
            tok_buf[t] = static_cast<std::uint32_t>(100U + t);
          } else if (i % 5U == 0 && t < 32U) {
            tok_buf[t] = static_cast<std::uint32_t>(200U + t);  // nested/dup
          } else {
            tok_buf[t] = static_cast<std::uint32_t>(10000U + i * 256U + t);
          }
        }
        for (std::size_t o = 0; o < owner_cnt; ++o) {
          cp_buf[o] = len;
          owner_buf[o] = StateOwnerCheckpoint{
              .state_id = layout.owners[o].primary_state_id,
              .processed_position = len,
              .checkpoint_positions =
                  (layout.owners[o].restore_rule ==
                   metallm::runtime::StateRestoreRule::kSparseCheckpoint)
                      ? std::span<const std::uint64_t>(&cp_buf[o], 1)
                      : std::span<const std::uint64_t>{}};
        }
        auto pub = radix_pool.publish_shared_prefix(
            "bench-scope", id,
            SequenceCacheUpdate{
                .cached_tokens = std::span(tok_buf.data(), len),
                .processed_tokens = len,
                .has_next_token_logits = (i % 3U == 0),
                .retained_logits_slot =
                    (i % 3U == 0) ? std::optional<std::uint32_t>(i % 4U)
                                  : std::nullopt,
                .state_owners = owner_buf,
                .storage_generation = static_cast<std::uint64_t>(i + 1U)});
        if (!pub) {
          radix_ok = false;
        }
        std::size_t cand_n = 0;
        std::uint64_t epoch = 0;
        auto sel = radix_pool.select_and_pin(
            {.prompt_tokens = std::span(tok_buf.data(), len),
             .expected_identity = &id,
             .sharing_scope = "bench-scope",
             .out_candidates = cands,
             .out_candidate_count = &cand_n,
             .out_scope_epoch = &epoch});
        if (sel.lease && sel.plan.resume_position > 0) {
          ++hits;
        }
      }
      // Evict remaining idle entries to exercise full radix teardown/merge.
      (void)radix_pool.evict_idle();
    });
    hs.report(std::string(tag) + "_seqcache_radix_branch_mutation_evict", snap,
              true, radix_ok && hits >= 100U && radix_pool.live_count() == 0U,
              "hits=" + std::to_string(hits));
  }

  // 9. Integrated actual queued retry (free worker available, failed
  //    post-selection reservation, smaller bypass barrier, unpinned eviction +
  //    better match republication, queued cancellation, and zero-alloc retry).
  {
    const auto m_wait =
        message(MessageRole::kUser, "diag-queued-waiter-long-prefix-prompt");
    const auto m_bypass = message(MessageRole::kUser, "tiny-bypass");
    const auto m_cancel_q = message(MessageRole::kUser, "diag-queued-cancel");
    const auto m_gate_q = message(MessageRole::kUser, "diag-queued-gate");

    auto encode_one = [&](const PromptMessage& pm) {
      metallm::tokenizer::EncodingScratch enc_scratch;
      std::vector<std::uint32_t> buf(256);
      auto res = lm.tokenizer->encode_prompt(std::span(&pm, 1), {}, enc_scratch,
                                             std::span<std::uint32_t>(buf));
      buf.resize(res ? res->token_ids.size() : 0U);
      return buf;
    };
    const std::vector<std::uint32_t> wait_ids = encode_one(m_wait);
    const std::vector<std::uint32_t> bypass_ids = encode_one(m_bypass);
    const std::vector<std::uint32_t> gate_ids = encode_one(m_gate_q);
    const std::size_t old_len =
        wait_ids.size() > 6U ? (wait_ids.size() / 2U) : 1U;

    const std::uint32_t kWaitOut =
        static_cast<std::uint32_t>(bypass_ids.size() + 64U);
    const std::uint32_t kGateOut = kWaitOut + 20U;
    const std::uint64_t gate_need = gate_ids.size() + kGateOut;
    const std::uint64_t tight_budget =
        gate_need + old_len + bypass_ids.size() + 8ULL;

    auto q_pool = std::make_shared<SequenceCachePool>(16);
    auto q_exec =
        std::make_shared<ZeroAllocAsyncBatchExecutor>(short_reply, eos_id);
    q_exec->max_in_flight_subs = 2;
    q_exec->configure_multirow_targets({}, {}, gate_ids);

    EngineConfig qcfg;
    qcfg.model = lm.model;
    qcfg.tokenizer = lm.tokenizer;
    qcfg.worker_limit = 2;
    qcfg.max_context_tokens =
        std::min<std::uint64_t>(lm.model.max_context, 32768);
    qcfg.max_active_sequence_tokens = tight_budget;
    qcfg.max_batch_tokens = 64;
    qcfg.max_in_flight_requests = 6;
    qcfg.cache_pool = q_pool;
    qcfg.batch_executor = q_exec;
    auto q_eng = InferenceEngine::create(std::move(qcfg)).value();

    const auto q_layout =
        metallm::runtime::compile_prepared_state_layout(lm.model);
    std::vector<StateOwnerCheckpoint> old_owners(q_layout.owners.size());
    std::vector<std::uint64_t> old_cps(q_layout.owners.size(), old_len);
    std::vector<StateOwnerCheckpoint> wait_owners(q_layout.owners.size());
    std::vector<std::uint64_t> wait_cps(q_layout.owners.size(),
                                        wait_ids.size());
    for (std::size_t i = 0; i < q_layout.owners.size(); ++i) {
      const bool sparse =
          (q_layout.owners[i].restore_rule ==
           metallm::runtime::StateRestoreRule::kSparseCheckpoint);
      old_owners[i] = StateOwnerCheckpoint{
          .state_id = q_layout.owners[i].primary_state_id,
          .processed_position = old_len,
          .checkpoint_positions =
              sparse ? std::span<const std::uint64_t>(&old_cps[i], 1)
                     : std::span<const std::uint64_t>{}};
      wait_owners[i] = StateOwnerCheckpoint{
          .state_id = q_layout.owners[i].primary_state_id,
          .processed_position = wait_ids.size(),
          .checkpoint_positions =
              sparse ? std::span<const std::uint64_t>(&wait_cps[i], 1)
                     : std::span<const std::uint64_t>{}};
    }
    GenerationOptions gate_opts{};
    gate_opts.max_output_tokens = kGateOut;
    GenerationOptions wait_opts{};
    wait_opts.max_output_tokens = kWaitOut;
    GenerationOptions bypass_opts{};
    bypass_opts.max_output_tokens = 0;

    bool ok = false;
    auto snap = measure_scenario([&] {
      auto pub_old = q_pool->publish_shared_prefix(
          "q-scope", q_eng->execution_identity(),
          SequenceCacheUpdate{
              .cached_tokens = std::span(wait_ids.data(), old_len),
              .processed_tokens = old_len,
              .has_next_token_logits = false,
              .state_owners = old_owners,
              .storage_generation = 40});
      q_exec->arm_gate_hold(/*on_project=*/true);
      auto h_gate =
          q_eng->generate(std::span(&m_gate_q, 1), {}, gate_opts).value();
      const bool held = q_exec->wait_until_gate_held(std::chrono::seconds(5));
      // Worker 1 is FREE, so `h_wait` runs selection against `pub_old`, fails
      // token reservation after selection, drops its pin, and stays queued.
      auto h_wait =
          q_eng->generate(std::span(&m_wait, 1), {}, wait_opts, "q-scope")
              .value();
      // Smaller `h_bypass` bypasses `h_wait` onto free worker 1 and completes
      // cleanly — deterministic barrier proving `h_wait` already attempted
      // admission!
      auto h_bypass =
          q_eng->generate(std::span(&m_bypass, 1), {}, bypass_opts).value();
      const auto& rb = h_bypass.wait();

      auto h_canc =
          q_eng->generate(std::span(&m_cancel_q, 1), {}, wait_opts, "q-scope")
              .value();
      h_canc.cancel();
      const auto& rc = h_canc.wait();

      // Prove `pub_old` is unpinned by evicting it, then publish a better
      // match.
      const bool evicted_old =
          pub_old.has_value() && q_pool->evict_handle(*pub_old);
      auto pub_new = q_pool->publish_shared_prefix(
          "q-scope", q_eng->execution_identity(),
          SequenceCacheUpdate{.cached_tokens = wait_ids,
                              .processed_tokens = wait_ids.size(),
                              .has_next_token_logits = true,
                              .retained_logits_slot = 10U,
                              .state_owners = wait_owners,
                              .storage_generation = 44});
      q_exec->release_gate();
      (void)h_gate.wait();
      while (h_wait.next_output(read_buf)) {
      }
      const auto& rw = h_wait.wait();
      ok = held && pub_old.has_value() && evicted_old && pub_new.has_value() &&
           rb.finish_reason == FinishReason::kTokenLimit &&
           rc.finish_reason == FinishReason::kCancelled &&
           rw.finish_reason == FinishReason::kEosToken &&
           rw.resume_plan.shared_prefix_hit &&
           rw.resume_plan.source_handle_id == *pub_new &&
           rw.resume_plan.uses_retained_logits &&
           rw.resume_plan.replay_tokens == 0U;
    });
    hs.report(std::string(tag) + "_seqcache_queued_retry_refresh_cancel", snap,
              true, ok, "ok=" + std::to_string(ok));
  }
}

void run_cache_memory_layout_diag_suite(
    HarnessState& hs, std::vector<char>& read_buf,
    const std::shared_ptr<const PreparedTokenizer>& q4_tok) {
  namespace rt = metallm::runtime;
  namespace models = metallm::models;
  constexpr std::uint64_t kMiB = 1ULL << 20U;
  constexpr std::uint64_t kGiB = 1ULL << 30U;

  // Helper: deterministic 28-layer Qwen3-0.6B model backed by a temp store.
  auto make_qwen3_06b = [](models::ModelStore& store) {
    testing::Qwen3Shape shape;
    shape.context = 4096;
    shape.vocabulary = 262;
    shape.include_tokenizer = false;
    auto files = testing::qwen3_safetensors(shape);
    files.push_back(testing::InMemoryFile{
        "tokenizer.json",
        testing::to_bytes(testing::minimal_qwen3_tokenizer_json())});
    files.push_back(testing::InMemoryFile{
        "tokenizer_config.json",
        testing::to_bytes(testing::minimal_qwen3_tokenizer_config_json())});
    const auto id = testing::publish_files(store, files).manifest().id;
    auto idx = models::describe(store, id, models::ParseLimits{}).value();
    auto resolved =
        AdapterRegistry::default_adapters().resolve(*idx.inspection).value();
    resolved.max_context = 4096;
    resolved.hidden_size = 1024;
    resolved.tokenizer.eos_tokens = {258U};
    resolved.tokenizer.bos_token.reset();
    resolved.tokenizer.pad_token = 256U;
    resolved.state.clear();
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
      resolved.state.push_back(std::move(st));
    }
    return resolved;
  };

  // A. Device-backed Qwen4 multi-group checkpoint capture, pinning, LRU
  //    eviction under pressure, and recovery/reuse after pin release on a real
  //    prepared Metal 4 GPU pool + production `create_cache_batch_executor`.
  if (auto dev = rt::query_default_device(); dev.has_value()) {
    testing::TempDir tmp;
    auto store = testing::open_store(tmp.path());
    testing::Qwen4Shape q4s{};
    q4s.context = 512;
    const auto q4_id =
        testing::publish_files(store, testing::qwen4_safetensors(q4s))
            .manifest()
            .id;
    auto q4_idx = models::describe(store, q4_id, models::ParseLimits{}).value();
    auto q4_model =
        AdapterRegistry::default_adapters().resolve(*q4_idx.inspection).value();
    q4_model.tokenizer.eos_tokens = {258U};
    q4_model.tokenizer.bos_token.reset();
    q4_model.tokenizer.pad_token = 256U;

    testing::TestOnlyExecution impl;
    rt::ExecutionRegistry reg;
    reg.add(std::shared_ptr<const rt::ExecutionImplementation>(
        &impl, [](const rt::ExecutionImplementation*) {}));
    rt::WorkloadSettings ws{};
    ws.cache_budget_bytes = 256ULL * kMiB;
    ws.worker_limit = 2;
    ws.reserved_sessions = 8;
    ws.max_context_tokens = 256;
    ws.max_batch_tokens = 32;
    ws.gpu_retained_checkpoint_slots = 4;
    rt::ReservationLedger ledger(16ULL * kGiB, 12ULL * kGiB);
    auto a = rt::assess(q4_model, *dev, reg, ws, ledger, q4_tok->resources());
    if (!a.plan.has_value()) {
      throw std::runtime_error("Qwen4 alloc_diag assessment ineligible");
    }
    const rt::LoadPlan& plan = *a.plan;
    auto res = ledger.reserve(plan).value();
    auto prepared = rt::prepare(q4_model, plan, std::move(res), impl, store,
                                std::stop_token{})
                        .value();
    auto q4_rt = metallm::metal::MetalCacheRuntime::create(prepared).value();
    std::uint32_t q4_paged_gid = 0;
    for (const auto& pg : plan.cache_geometry().physical_groups) {
      if (pg.kind == rt::CachePhysicalGroupKind::kFullHistoryPages) {
        q4_paged_gid = pg.group_id;
        break;
      }
    }
    Encoding q4_native_enc = Encoding::kF16;
    for (const auto& pl : prepared->cache_planes()) {
      if (pl.physical_group_id == q4_paged_gid) {
        q4_native_enc = pl.encoding;
        break;
      }
    }
    auto q4_prod = std::make_shared<testing::ControlledCacheRowProducer>(
        testing::ControlledCacheRowProducer::Config{
            .prepared_model = prepared,
            .scripted_tokens = {65U, 66U, 258U},
            .staged_encoding = q4_native_enc});
    auto q4_exec =
        metallm::metal::create_cache_batch_executor(q4_rt, q4_prod).value();
    auto pool = std::make_shared<SequenceCachePool>(SequenceCachePool::Config{
        .max_entries = 16,
        .max_tokens_per_entry = 256,
        .max_state_owners =
            std::max<std::size_t>(plan.state_layout().owners.size(), 1U),
        .max_checkpoints_per_owner = 8});
    EngineConfig q4_ecfg{};
    q4_ecfg.model = q4_model;
    q4_ecfg.tokenizer = q4_tok;
    q4_ecfg.prepared_model = prepared;
    q4_ecfg.cache_pool = pool;
    q4_ecfg.batch_executor = q4_exec;
    auto q4_eng = InferenceEngine::create(std::move(q4_ecfg)).value();

    // Pre-open sessions and warm up one turn so framework/Metal one-time init
    // completes before steady-state allocation measurement.
    auto s_warm = q4_eng->open_session({}).value();
    auto s_pin = q4_eng->open_session({}).value();
    auto s_churn_a = q4_eng->open_session({}).value();
    auto s_churn_b = q4_eng->open_session({}).value();
    auto s_churn_c = q4_eng->open_session({}).value();
    auto s_recover = q4_eng->open_session({}).value();
    std::array<char, 256> q4_read_buf{};
    GenerationOptions q4_gopts{};
    q4_gopts.max_output_tokens = 4;
    q4_gopts.known_branch_point = 19ULL;

    auto make_q4_user = [](std::string_view text) {
      PromptMessage pm{};
      pm.role = MessageRole::kUser;
      pm.content = text;
      return pm;
    };
    const PromptMessage p_pin =
        make_q4_user("qwen4-device-backed-pinned-ckpt-0123456789");
    const PromptMessage p_a =
        make_q4_user("qwen4-device-backed-churn-alpha-0123456789");
    const PromptMessage p_b =
        make_q4_user("qwen4-device-backed-churn-betaz-9876543210");
    const PromptMessage p_c =
        make_q4_user("qwen4-device-backed-churn-gamma-1122334455");
    const PromptMessage p_rec =
        make_q4_user("qwen4-device-backed-recover-slot-5555555555");

    // Warm-up turn to prime framework/Metal pipeline caches.
    {
      auto rw = s_warm->submit(p_rec, q4_gopts).value();
      while (rw.next_output(q4_read_buf)) {
      }
      (void)rw.wait();
      s_warm->close();
      (void)pool->evict_idle();
    }

    bool ok = true;
    std::uint64_t pinned_handle_id = 0;
    std::uint64_t recovered_handle_id = 0;
    bool pinned_had_19 = false;
    bool recovered_had_19 = false;
    auto snap = measure_scenario([&] {
      // 1. Real GPU turn captures checkpoint 19 into a device-backed slot; pin
      //    it so LRU eviction under pressure cannot reclaim its physical slots.
      {
        auto r_pin = s_pin->submit(p_pin, q4_gopts).value();
        while (r_pin.next_output(q4_read_buf)) {
        }
        const auto& res_pin = r_pin.wait();
        if (!res_pin.turn_committed || !s_pin->cache_handle_id().has_value()) {
          ok = false;
          return;
        }
      }
      pinned_handle_id = *s_pin->cache_handle_id();
      auto pin_guard = pool->pin(pinned_handle_id);
      if (!pin_guard) {
        ok = false;
        return;
      }
      for (std::uint64_t cp : pin_guard->joint_checkpoints) {
        if (cp == 19ULL) pinned_had_19 = true;
      }

      // 2. Drive real device-backed Qwen4 checkpoint pressure across fresh
      //    sessions triggering LRU eviction of unpinned checkpoint handles
      //    while verifying the pinned handle stays live and protected.
      {
        auto ra = s_churn_a->submit(p_a, q4_gopts).value();
        while (ra.next_output(q4_read_buf)) {
        }
        if (!ra.wait().turn_committed) ok = false;
      }
      {
        auto rb = s_churn_b->submit(p_b, q4_gopts).value();
        while (rb.next_output(q4_read_buf)) {
        }
        if (!rb.wait().turn_committed) ok = false;
      }
      {
        auto rc = s_churn_c->submit(p_c, q4_gopts).value();
        while (rc.next_output(q4_read_buf)) {
        }
        if (!rc.wait().turn_committed) ok = false;
      }

      if (!pool->is_live(pinned_handle_id) ||
          pool->pin_count(pinned_handle_id) < 1U) {
        ok = false;
      }

      // 3. Release pin & close churn/pin sessions, evict idle handles to
      //    reclaim device-backed slots, then verify recovery and reuse via a
      //    fresh GPU Qwen4 turn on `s_recover`.
      s_churn_a->close();
      s_churn_b->close();
      s_churn_c->close();
      s_pin->close();
      pin_guard = SequenceCachePool::Lease{};
      while (pool->evict_idle() > 0U) {
      }
      if (pool->live_count() != 0U) {
        ok = false;
      }

      {
        auto r_rec = s_recover->submit(p_rec, q4_gopts).value();
        while (r_rec.next_output(q4_read_buf)) {
        }
        const auto& res_rec = r_rec.wait();
        if (!res_rec.turn_committed ||
            !s_recover->cache_handle_id().has_value()) {
          ok = false;
          return;
        }
      }
      recovered_handle_id = *s_recover->cache_handle_id();
      auto rec_lease = pool->pin(recovered_handle_id);
      if (!rec_lease) {
        ok = false;
        return;
      }
      for (std::uint64_t cp : rec_lease->joint_checkpoints) {
        if (cp == 19ULL) recovered_had_19 = true;
      }
    });

    // Post-measurement byte check on the recovered device-backed handle via
    // GPU `kPagedGather` to prove real device bytes survived recovery & reuse.
    bool bytes_ok = false;
    if (ok && recovered_handle_id != 0) {
      auto rl = pool->pin(recovered_handle_id);
      if (rl && rl->processed_tokens > 0) {
        const auto& h = rl.handle();
        std::span<const std::uint32_t> paged_pt = h.retained_block_ids;
        for (const auto& rg : h.retained_group_pages) {
          if (rg.physical_group_id == q4_paged_gid && !rg.page_ids.empty()) {
            paged_pt = rg.page_ids;
            break;
          }
        }
        const std::uint32_t check_rows = static_cast<std::uint32_t>(
            std::min<std::uint64_t>(h.processed_tokens, 16ULL));
        std::uint64_t total_gather_bytes = 0;
        for (const auto& pl : prepared->cache_planes()) {
          if (pl.physical_group_id == q4_paged_gid) {
            const std::uint32_t div =
                std::max<std::uint32_t>(1U, pl.token_to_row_divisor);
            total_gather_bytes +=
                (static_cast<std::uint64_t>(check_rows) / div) *
                pl.row_stride_bytes;
          }
        }
        auto gl = q4_rt->acquire_staging_lease(total_gather_bytes);
        if (gl && !paged_pt.empty() && total_gather_bytes > 0) {
          metallm::metal::CacheTransferDescriptor gdesc{};
          gdesc.op = metallm::metal::CacheTransferDescriptor::Op::kPagedGather;
          gdesc.physical_group_id = q4_paged_gid;
          gdesc.start_token = 0ULL;
          gdesc.valid_tokens = check_rows;
          gdesc.page_table_base_logical_page = 0ULL;
          gdesc.page_table = paged_pt;
          gdesc.staging_slot = gl->slot_index();
          gdesc.staging_byte_length = total_gather_bytes;
          if (q4_rt->execute_transfers(std::span(&gdesc, 1)).has_value()) {
            bytes_ok = true;
            std::uint64_t off = 0;
            std::vector<std::byte> exp;
            for (std::uint32_t pi = 0; pi < prepared->cache_planes().size();
                 ++pi) {
              const auto& pl = prepared->cache_planes()[pi];
              if (pl.physical_group_id != q4_paged_gid) continue;
              const std::uint32_t div =
                  std::max<std::uint32_t>(1U, pl.token_to_row_divisor);
              const std::uint64_t r_cnt = check_rows / div;
              exp.resize(static_cast<std::size_t>(pl.row_stride_bytes));
              for (std::uint64_t r = 0; r < r_cnt; ++r) {
                const std::uint64_t rep_pos = r * div + (div - 1U);
                testing::fill_cache_test_row_bytes(
                    exp,
                    testing::ControlledCacheRowProducer::token_tag(
                        h.cached_tokens[static_cast<std::size_t>(rep_pos)]),
                    pi, r);
                if (std::memcmp(
                        gl->bytes().data() + off, exp.data(),
                        static_cast<std::size_t>(pl.row_stride_bytes)) != 0) {
                  bytes_ok = false;
                  break;
                }
                off += pl.row_stride_bytes;
              }
              if (!bytes_ok) break;
            }
          }
        }
      }
    }
    const bool final_ok = ok && pinned_had_19 && recovered_had_19 && bytes_ok;
    hs.report_gpu("cache_layout_qwen4_multigroup_checkpoint_lru_evict", snap,
                  g_cpp_new_calls.load(std::memory_order_relaxed),
                  g_cpp_new_bytes.load(std::memory_order_relaxed), final_ok,
                  "ok=" + std::to_string(final_ok) +
                      " pin19=" + std::to_string(pinned_had_19) +
                      " rec19=" + std::to_string(recovered_had_19) +
                      " bytes=" + std::to_string(bytes_ok));
  }

  // B. Live Metal 4 GPU steady-state cache transfers + direct ANE views
  //    using DEFAULT planned MetalCacheRuntime::create(prepared) (zero
  //    unbudgeted staging allocations, zero metallm heap allocations).
  if (auto dev = rt::query_default_device(); dev.has_value()) {
    testing::TempDir tmp;
    auto store = testing::open_store(tmp.path());
    auto model = make_qwen3_06b(store);
    auto tok = PreparedTokenizer::load(store, model).value();

    testing::TestOnlyExecution::Options opt;
    rt::AnePrefillCapability cap{};
    cap.full_graph_coverage = true;
    cap.exports_all_state_to_metal = true;
    cap.exports_final_normalized_row = true;
    cap.masks_last_chunk_padding = true;
    cap.imports_prefix_from_metal = false;
    cap.direct_shared_backing = true;
    cap.supports_staged_transfer = true;
    cap.kv_output_encoding = Encoding::kF16;
    cap.kv_output_alignment = 256;
    cap.max_chunk_tokens = 256;
    cap.max_concurrent_predictions = 1;
    cap.supports_overlap_with_decode = true;
    rt::MeasuredPlacementEvidence ev{};
    ev.prefers_ane_fresh = true;
    ev.min_overlap_prompt_tokens = 64;
    ev.max_overlap_prompt_tokens = 1024;
    cap.measured_evidence = ev;
    opt.ane_capability = std::move(cap);
    testing::TestOnlyExecution impl(opt);
    rt::ExecutionRegistry reg;
    reg.add(std::shared_ptr<const rt::ExecutionImplementation>(
        &impl, [](const rt::ExecutionImplementation*) {}));

    rt::WorkloadSettings ws{};
    ws.cache_budget_bytes = 256ULL * kMiB;
    ws.worker_limit = 3;
    ws.max_context_tokens = 512;
    ws.max_batch_tokens = 256;
    ws.ane_prefill = rt::AnePrefillPolicy::kEnabled;
    ws.reserved_sessions = 4;
    ws.session_shared_prefix_scope_bytes = 64;
    rt::ReservationLedger ledger(16ULL * kGiB, 12ULL * kGiB);
    auto a = rt::assess(model, *dev, reg, ws, ledger, tok->resources());
    if (!a.plan.has_value()) {
      throw std::runtime_error("Metal4 alloc_diag assessment ineligible");
    }
    const rt::LoadPlan& plan = *a.plan;
    auto res = ledger.reserve(plan).value();
    auto prepared =
        rt::prepare(model, plan, std::move(res), impl, store, std::stop_token{})
            .value();
    auto cache_rt = metallm::metal::MetalCacheRuntime::create(prepared).value();

    std::array<metallm::metal::DirectAnePlaneView, 64> views{};
    std::array<const void*, 64> ptrs{};
    const std::array<std::uint32_t, 16> pt = {
        0U, 1U, 2U, 3U, 4U, 5U, 6U, 7U, 8U, 9U, 10U, 11U, 12U, 13U, 14U, 15U};
    const std::uint64_t rows16_bytes = 56ULL * 16ULL * 2048ULL;
    const std::uint64_t rows32_bytes = 56ULL * 32ULL * 2048ULL;

    {
      auto l_warm =
          cache_rt->acquire_staging_lease(rows16_bytes + rows32_bytes).value();
      std::array<metallm::metal::CacheTransferDescriptor, 3> xfers{};
      xfers[0].op =
          metallm::metal::CacheTransferDescriptor::Op::kCopyPartialTail;
      xfers[0].physical_group_id = 0U;
      xfers[0].src_page_or_slot = 1U;
      xfers[0].dst_page_or_slot = 2U;
      xfers[0].valid_tokens = 4U;

      xfers[1].op = metallm::metal::CacheTransferDescriptor::Op::kPagedAppend;
      xfers[1].physical_group_id = 0U;
      xfers[1].start_token = 0ULL;
      xfers[1].valid_tokens = 16U;
      xfers[1].page_table_base_logical_page = 0ULL;
      xfers[1].page_table = pt;
      xfers[1].source_encoding = Encoding::kF16;
      xfers[1].staging_slot = l_warm.slot_index();
      xfers[1].staging_offset_bytes = 0ULL;
      xfers[1].staging_byte_length = rows16_bytes;

      xfers[2].op = metallm::metal::CacheTransferDescriptor::Op::kStagedScatter;
      xfers[2].physical_group_id = 0U;
      xfers[2].start_token = 0ULL;
      xfers[2].valid_tokens = 32U;
      xfers[2].padded_tokens = 32U;
      xfers[2].page_table_base_logical_page = 0ULL;
      xfers[2].page_table = pt;
      xfers[2].source_encoding = Encoding::kF16;
      xfers[2].staging_slot = l_warm.slot_index();
      xfers[2].staging_offset_bytes = rows16_bytes;
      xfers[2].staging_byte_length = rows32_bytes;
      (void)cache_rt->execute_transfers(xfers).value();
    }

    bool gpu_ok = true;
    auto snap = measure_scenario([&] {
      for (int i = 0; i < 8; ++i) {
        auto n = cache_rt->bind_direct_ane_output_views(0U, 2U, 16U, views);
        if (!n || *n != 56U) {
          gpu_ok = false;
          break;
        }
        for (std::size_t k = 0; k < *n; ++k) {
          ptrs[k] = views[k].data;
        }
        if (!metallm::metal::MetalCacheRuntime::
                accept_direct_ane_output_backing(std::span(views.data(), *n),
                                                 std::span(ptrs.data(), *n))) {
          gpu_ok = false;
          break;
        }
        auto lease =
            cache_rt->try_acquire_staging_lease(rows16_bytes + rows32_bytes);
        if (!lease) {
          gpu_ok = false;
          break;
        }
        std::array<metallm::metal::CacheTransferDescriptor, 3> xfers{};
        xfers[0].op =
            metallm::metal::CacheTransferDescriptor::Op::kCopyPartialTail;
        xfers[0].physical_group_id = 0U;
        xfers[0].src_page_or_slot = 1U;
        xfers[0].dst_page_or_slot = 2U;
        xfers[0].valid_tokens = 4U;

        xfers[1].op = metallm::metal::CacheTransferDescriptor::Op::kPagedAppend;
        xfers[1].physical_group_id = 0U;
        xfers[1].start_token = 0ULL;
        xfers[1].valid_tokens = 16U;
        xfers[1].page_table_base_logical_page = 0ULL;
        xfers[1].page_table = pt;
        xfers[1].source_encoding = Encoding::kF16;
        xfers[1].staging_slot = lease->slot_index();
        xfers[1].staging_offset_bytes = 0ULL;
        xfers[1].staging_byte_length = rows16_bytes;

        xfers[2].op =
            metallm::metal::CacheTransferDescriptor::Op::kStagedScatter;
        xfers[2].physical_group_id = 0U;
        xfers[2].start_token = 0ULL;
        xfers[2].valid_tokens = 32U;
        xfers[2].padded_tokens = 32U;
        xfers[2].page_table_base_logical_page = 0ULL;
        xfers[2].page_table = pt;
        xfers[2].source_encoding = Encoding::kF16;
        xfers[2].staging_slot = lease->slot_index();
        xfers[2].staging_offset_bytes = rows16_bytes;
        xfers[2].staging_byte_length = rows32_bytes;

        auto m = cache_rt->execute_transfers(xfers);
        if (!m || m->dispatches_encoded == 0U) {
          gpu_ok = false;
          break;
        }
      }
    });
    hs.report_gpu("cache_layout_metal4_gpu_steady_state_transfers_and_views",
                  snap, g_cpp_new_calls.load(std::memory_order_relaxed),
                  g_cpp_new_bytes.load(std::memory_order_relaxed), gpu_ok,
                  "ok=" + std::to_string(gpu_ok));

    // C. End-to-end InferenceEngine with production
    // `create_cache_batch_executor`
    //    and `ControlledCacheRowProducer`: explicit shared-prefix publication,
    //    real GPU fork CoW hit (`shared_prefix_hit && resume_position > 0`),
    //    and exclusive tail growth with zero metallm heap/device allocations.
    auto producer = std::make_shared<testing::ControlledCacheRowProducer>(
        testing::ControlledCacheRowProducer::Config{
            .prepared_model = prepared,
            .scripted_tokens = {65U, 66U, 258U},
            .staged_encoding = Encoding::kF16});
    auto exec =
        metallm::metal::create_cache_batch_executor(cache_rt, producer).value();
    auto eng_pool = std::make_shared<SequenceCachePool>(16);
    EngineConfig ecfg{};
    ecfg.model = model;
    ecfg.tokenizer = tok;
    ecfg.prepared_model = prepared;
    ecfg.cache_pool = eng_pool;
    ecfg.batch_executor = exec;
    auto eng = InferenceEngine::create(std::move(ecfg)).value();

    PromptMessage sys{};
    sys.role = MessageRole::kSystem;
    sys.content = "shared-system-prefix-for-steady-state-alloc-diag";
    SessionOptions sopts{};
    sopts.initial_messages = std::span(&sys, 1);
    sopts.shared_prefix_scope = "alloc-gpu-scope";
    auto s1 = eng->open_session(sopts).value();
    auto s2 = eng->open_session(sopts).value();

    PromptMessage u1{};
    u1.role = MessageRole::kUser;
    u1.content = "branch-one";
    PromptMessage u2{};
    u2.role = MessageRole::kUser;
    u2.content = "branch-two";
    GenerationOptions gopts{};
    gopts.max_output_tokens = 4;

    std::uint64_t orig_hid = 0;
    std::vector<std::uint32_t> orig_tokens;
    std::vector<std::uint32_t> orig_pages;
    {
      auto rw = s1->submit(u1, gopts).value();
      while (rw.next_output(read_buf)) {
      }
      (void)rw.wait();
      const auto s1_hid = s1->cache_handle_id();
      if (!s1_hid.has_value()) {
        throw std::runtime_error("alloc_diag s1 missing cache handle");
      }
      auto s1_lease = eng_pool->pin(*s1_hid);
      if (!s1_lease) {
        throw std::runtime_error("alloc_diag s1 pin failed");
      }
      const auto& h = s1_lease.handle();
      orig_tokens.assign(h.cached_tokens.begin(), h.cached_tokens.end());
      orig_pages.assign(h.retained_block_ids.begin(),
                        h.retained_block_ids.end());
      orig_hid = eng_pool
                     ->publish_shared_prefix(
                         "alloc-gpu-scope", eng->execution_identity(),
                         SequenceCacheUpdate{
                             .cached_tokens = h.cached_tokens,
                             .processed_tokens = h.processed_tokens,
                             .has_next_token_logits = h.has_next_token_logits,
                             .retained_logits_slot = h.retained_logits_slot,
                             .state_owners = h.state_owners,
                             .storage_generation = h.storage_generation,
                             .backing_id = h.backing_id,
                             .retained_block_ids = h.retained_block_ids,
                             .retained_group_pages = h.retained_group_pages})
                     .value();
    }

    // Keep the published original shared-prefix handle pinned across the
    // steady-state fork & continuation measurement so we can verify its GPU
    // bytes remain 100% untouched alongside both diverging branches.
    auto orig_pin = eng_pool->pin(orig_hid);
    if (!orig_pin) {
      throw std::runtime_error("alloc_diag orig_hid pin failed");
    }

    bool eng_ok = true;
    std::uint64_t fork_resume_pos = 0;
    auto eng_snap = measure_scenario([&] {
      auto r2 = s2->submit(u2, gopts).value();
      while (r2.next_output(read_buf)) {
      }
      const auto& res2 = r2.wait();
      auto r1_next = s1->submit(u1, gopts).value();
      while (r1_next.next_output(read_buf)) {
      }
      const auto& res1 = r1_next.wait();
      fork_resume_pos = res2.resume_plan.resume_position;
      eng_ok = (res2.finish_reason == FinishReason::kEosToken &&
                res2.resume_plan.shared_prefix_hit &&
                res2.resume_plan.resume_position > 0ULL &&
                res1.finish_reason == FinishReason::kEosToken &&
                res1.resume_plan.resume_position > 0ULL);
    });

    // Post-measurement byte-exact GPU readback of preserved original prefix,
    // Session 1 continuation, and Session 2 forked branch via `kPagedGather`.
    auto verify_gpu_rows = [&](std::span<const std::uint32_t> toks,
                               std::span<const std::uint32_t> pages,
                               std::uint64_t n_rows) -> bool {
      if (n_rows == 0 || toks.size() < n_rows || pages.empty()) return false;
      const auto& planes = prepared->cache_planes();
      const std::uint64_t row_bytes_all =
          static_cast<std::uint64_t>(planes.size()) * 2048ULL;
      const std::uint64_t slot_cap = cache_rt->staging_slot_capacity_bytes(0);
      const std::uint32_t chunk_cap = static_cast<std::uint32_t>(
          std::max<std::uint64_t>(1ULL, slot_cap / row_bytes_all));
      std::vector<std::byte> exp(2048U);
      for (std::uint64_t start = 0; start < n_rows;) {
        const std::uint32_t take = static_cast<std::uint32_t>(
            std::min<std::uint64_t>(chunk_cap, n_rows - start));
        auto gl = cache_rt->acquire_staging_lease(row_bytes_all * take);
        if (!gl) return false;
        metallm::metal::CacheTransferDescriptor gd{};
        gd.op = metallm::metal::CacheTransferDescriptor::Op::kPagedGather;
        gd.physical_group_id = 0U;
        gd.start_token = start;
        gd.valid_tokens = take;
        gd.page_table_base_logical_page = 0ULL;
        gd.page_table = pages;
        gd.staging_slot = gl->slot_index();
        gd.staging_byte_length = row_bytes_all * take;
        if (!cache_rt->execute_transfers(std::span(&gd, 1)).has_value()) {
          return false;
        }
        std::uint64_t off = 0;
        for (std::uint32_t pi = 0; pi < planes.size(); ++pi) {
          for (std::uint32_t r = 0; r < take; ++r) {
            const std::uint64_t abs_r = start + r;
            testing::fill_cache_test_row_bytes(
                exp,
                testing::ControlledCacheRowProducer::token_tag(
                    toks[static_cast<std::size_t>(abs_r)]),
                pi, abs_r);
            if (std::memcmp(gl->bytes().data() + off, exp.data(), 2048U) != 0) {
              return false;
            }
            off += 2048U;
          }
        }
        start += take;
      }
      return true;
    };

    bool iso_ok = false;
    if (eng_ok && orig_hid != 0 && s1->cache_handle_id().has_value() &&
        s2->cache_handle_id().has_value()) {
      auto l_s1 = eng_pool->pin(*s1->cache_handle_id());
      auto l_s2 = eng_pool->pin(*s2->cache_handle_id());
      if (orig_pin && l_s1 && l_s2) {
        const bool orig_intact =
            verify_gpu_rows(orig_tokens, orig_pages, orig_tokens.size());
        const bool s1_ok =
            verify_gpu_rows(l_s1->cached_tokens, l_s1->retained_block_ids,
                            l_s1->processed_tokens);
        const bool s2_ok =
            verify_gpu_rows(l_s2->cached_tokens, l_s2->retained_block_ids,
                            l_s2->processed_tokens);
        const bool diverged =
            (l_s1->cached_tokens.size() > fork_resume_pos &&
             l_s2->cached_tokens.size() > fork_resume_pos &&
             l_s1->cached_tokens[static_cast<std::size_t>(fork_resume_pos)] !=
                 l_s2->cached_tokens[static_cast<std::size_t>(
                     fork_resume_pos)]);
        iso_ok = orig_intact && s1_ok && s2_ok && diverged;
      }
    }
    hs.report_gpu("cache_layout_metal4_engine_fork_and_exclusive_tail",
                  eng_snap, g_cpp_new_calls.load(std::memory_order_relaxed),
                  g_cpp_new_bytes.load(std::memory_order_relaxed),
                  eng_ok && iso_ok,
                  "ok=" + std::to_string(eng_ok && iso_ok) +
                      " fork_resume=" + std::to_string(fork_resume_pos) +
                      " gpu_iso=" + std::to_string(iso_ok));
  }
}

void run_metal_attention_alloc_diag_suite(HarnessState& hs) {
  auto dev = metallm::runtime::query_default_device();
  if (!dev || !dev->supports_metal4) {
    std::cout << "[INFO] skipping metal_attention alloc diag (no Metal 4 "
                 "device available)\n";
    return;
  }

  testing::SyntheticAttentionModelSpec spec{};
  spec.layers = 1;
  spec.hidden = 256;
  spec.query_heads = 4;
  spec.kv_heads = 2;
  spec.head_dim = 128;
  spec.rope_dim = 128;
  spec.rope_theta = 1000000.0;
  auto fx = testing::build_synthetic_attention_fixture(spec);

  metallm::metal::MetalExecutionOptions opts{};
  opts.execution_scope = metallm::metal::ExecutionScope::kAttentionLayer;
  opts.attention_layer_index = 0;
  opts.selection_mode = metallm::metal::KernelSelectionMode::kFused;
  opts.attention_decode_mode = metallm::metal::AttentionDecodeMode::kSplitKv;
  opts.kv_cache_encoding = Encoding::kBF16;
  opts.kv_cache_access = metallm::runtime::CacheStorageAccess::kPrivateGpu;
  opts.attention_input_rows = 64;
  opts.split_kv_partitions = 4;

  metallm::runtime::WorkloadSettings settings{};
  settings.cache_budget_bytes = 64ULL << 20U;
  settings.worker_limit = 4;
  settings.max_context_tokens = 256;
  settings.max_batch_tokens = 64;

  auto exec_impl = metallm::metal::make_metal_execution(opts);
  metallm::runtime::ExecutionRegistry reg;
  reg.add(exec_impl);
  std::stop_source stop;
  auto outcome = metallm::runtime::configure_model(
      fx.store, fx.model, *dev, reg, settings, stop.get_token());
  if (!outcome || !outcome->plan.has_value()) {
    throw std::runtime_error("attention alloc diag configure failed: " +
                             (outcome ? "no plan" : outcome.error().detail));
  }
  const metallm::runtime::ReservationLedger ledger(
      dev->recommended_max_working_set);
  const auto assessed =
      metallm::runtime::assess(*outcome->plan, fx.model, *dev, reg, ledger);
  if (assessed.status != metallm::runtime::Assessment::Status::kEligible ||
      !assessed.plan.has_value()) {
    throw std::runtime_error("attention alloc diag assess failed");
  }
  auto reservation = ledger.reserve(*assessed.plan);
  if (!reservation) {
    throw std::runtime_error("attention alloc diag reserve failed: " +
                             reservation.error().detail);
  }
  auto prep = metallm::runtime::prepare(fx.model, *assessed.plan,
                                        std::move(*reservation), *exec_impl,
                                        fx.store, stop.get_token());
  if (!prep) {
    throw std::runtime_error("attention alloc diag prepare failed: " +
                             prep.error().detail);
  }
  auto runner = metallm::metal::AttentionSegmentRunner::create(*prep);
  if (!runner) {
    throw std::runtime_error("attention alloc diag runner failed: " +
                             runner.error().detail);
  }

  std::vector<std::byte> x_buf(static_cast<std::size_t>(64) * spec.hidden * 2U,
                               std::byte{0x3C});
  if (auto wr = (*runner)->write_input_rows(0, x_buf); !wr) {
    throw std::runtime_error("write_input_rows failed: " + wr.error().detail);
  }

  std::array<std::uint32_t, 3> pages_a = {0, 1, 2};
  std::array<std::uint32_t, 2> pages_b = {0, 3};
  std::array<metallm::inference::BatchStateCopy, 1> cow_b = {
      metallm::inference::BatchStateCopy{
          .kind = metallm::inference::BatchStateCopy::Kind::kPartialKvBlock,
          .physical_group_id = 0,
          .src_block_or_slot = 1,
          .dst_block_or_slot = 3,
          .valid_rows = 4,
      }};
  std::array<metallm::metal::AttentionSegmentRow, 2> rows{};

  auto run_step = [&](metallm::runtime::ExecutionPhase phase,
                      std::size_t nrows) -> bool {
    metallm::metal::AttentionSegmentRequest req{};
    req.phase = phase;
    req.rows = std::span(rows.data(), nrows);
    return (*runner)->execute(req).has_value();
  };

  // Warmup both prefill and real kDecode (split-KV) so one-time Metal command
  // allocator and pipeline state are settled before steady-state measurement.
  rows[0] = metallm::metal::AttentionSegmentRow{};
  rows[0].turn_id = 1;
  rows[0].slot_index = 0;
  rows[0].backing_id = 1;
  rows[0].start_position = 0;
  rows[0].valid_tokens = 20;
  rows[0].padded_tokens = 20;
  rows[0].page_table_version = 1;
  rows[0].page_table = std::span(pages_a.data(), 2);
  if (!run_step(metallm::runtime::ExecutionPhase::kPrefill, 1)) {
    throw std::runtime_error("attention alloc diag prefill warmup failed");
  }
  rows[0].start_position = 20;
  rows[0].valid_tokens = 1;
  rows[0].padded_tokens = 1;
  if (!run_step(metallm::runtime::ExecutionPhase::kDecode, 1)) {
    throw std::runtime_error("attention alloc diag decode warmup failed");
  }

  const auto alloc_before =
      metallm::metal::detail::query_attention_runner_allocator_sizes(**runner);
  bool attn_ok = true;
  auto attn_snap = measure_scenario([&] {
    // 1. Mid-page CoW fork + prefill on row B (slot 1) via kPrefill.
    rows[0] = metallm::metal::AttentionSegmentRow{};
    rows[0].turn_id = 2;
    rows[0].slot_index = 1;
    rows[0].backing_id = 2;
    rows[0].start_position = 20;
    rows[0].valid_tokens = 8;
    rows[0].padded_tokens = 8;
    rows[0].page_table_version = 1;
    rows[0].page_table = std::span(pages_b.data(), 2);
    rows[0].pending_copies = cow_b;
    if (!run_step(metallm::runtime::ExecutionPhase::kPrefill, 1)) {
      attn_ok = false;
      return;
    }

    // 2. Concurrent multi-row split-KV decode via real ExecutionPhase::kDecode
    //    with incremental page-table reuse across 16 steps (including appending
    //    page 2 on row A).
    for (std::uint32_t step = 0; step < 16U; ++step) {
      const bool append_page = (step >= 12U);
      rows[0] = metallm::metal::AttentionSegmentRow{};
      rows[0].turn_id = 1;
      rows[0].slot_index = 0;
      rows[0].backing_id = 1;
      rows[0].start_position = 20ULL + step;
      rows[0].valid_tokens = 1;
      rows[0].padded_tokens = 1;
      rows[0].page_table_version = append_page ? 2ULL : 1ULL;
      rows[0].page_table = std::span(pages_a.data(), append_page ? 3U : 2U);

      rows[1] = metallm::metal::AttentionSegmentRow{};
      rows[1].turn_id = 2;
      rows[1].slot_index = 1;
      rows[1].backing_id = 2;
      rows[1].start_position = 28ULL + (step % 4U);
      rows[1].valid_tokens = 1;
      rows[1].padded_tokens = 1;
      rows[1].page_table_version = 1;
      rows[1].page_table = std::span(pages_b.data(), 2);

      if (!run_step(metallm::runtime::ExecutionPhase::kDecode, 2)) {
        attn_ok = false;
        return;
      }
    }
  });
  const auto alloc_after =
      metallm::metal::detail::query_attention_runner_allocator_sizes(**runner);
  const bool no_cmd_growth = (alloc_before == alloc_after);
  hs.report_gpu("metal4_attention_prefill_cow_splitkv_steady_state", attn_snap,
                g_cpp_new_calls.load(std::memory_order_relaxed),
                g_cpp_new_bytes.load(std::memory_order_relaxed),
                attn_ok && no_cmd_growth,
                "ok=" + std::to_string(attn_ok) +
                    " cmd_alloc_stable=" + std::to_string(no_cmd_growth));
}

void run_metal_decoder_alloc_diag_suite(HarnessState& hs) {
  auto dev = metallm::runtime::query_default_device();
  if (!dev || !metallm::metal::check_metal4_device_support(*dev)) {
    std::cout << "[INFO] skipping Metal 4 decoder alloc diag (no Apple9+ "
                 "Metal 4 device)\n";
    return;
  }

  testing::SyntheticAttentionModelSpec spec{};
  spec.family = "alloc-diag-decoder";
  spec.layers = 4;
  spec.hidden = 128;
  spec.query_heads = 4;
  spec.kv_heads = 2;
  spec.head_dim = 32;
  spec.rope_dim = 32;
  spec.ffn = 256;
  spec.vocab = 264;
  spec.context = 256;
  auto fx = testing::build_synthetic_attention_fixture(spec);

  auto run_variant = [&](const std::string& label,
                         metallm::metal::DecoderResidualMode rmode,
                         std::uint32_t layers_per_cb) {
    metallm::metal::MetalExecutionOptions opts{};
    opts.execution_scope = metallm::metal::ExecutionScope::kDecoderStack;
    opts.decoder_layer_count = 4;
    opts.decoder_residual_mode = rmode;
    opts.decoder_layers_per_command_buffer = layers_per_cb;
    opts.attention_decode_mode = metallm::metal::AttentionDecodeMode::kSplitKv;
    opts.kv_cache_encoding = Encoding::kBF16;
    opts.kv_cache_access = metallm::runtime::CacheStorageAccess::kPrivateGpu;
    opts.split_kv_partitions = 4;
    opts.share_decoder_output_buffer = false;

    metallm::runtime::WorkloadSettings settings{};
    settings.cache_budget_bytes = 64ULL << 20U;
    settings.worker_limit = 4;
    settings.max_context_tokens = 256;
    settings.max_batch_tokens = 64;

    auto exec_impl = metallm::metal::make_metal_execution(opts);
    metallm::runtime::ExecutionRegistry reg;
    reg.add(exec_impl);
    std::stop_source stop;
    auto outcome = metallm::runtime::configure_model(
        fx.store, fx.model, *dev, reg, settings, stop.get_token());
    if (!outcome || !outcome->plan.has_value()) {
      throw std::runtime_error("decoder alloc diag configure failed: " +
                               (outcome ? "no plan" : outcome.error().detail));
    }
    const metallm::runtime::ReservationLedger ledger(
        dev->recommended_max_working_set);
    const auto assessed =
        metallm::runtime::assess(*outcome->plan, fx.model, *dev, reg, ledger);
    if (assessed.status != metallm::runtime::Assessment::Status::kEligible ||
        !assessed.plan.has_value()) {
      throw std::runtime_error("decoder alloc diag assess failed");
    }
    auto reservation = ledger.reserve(*assessed.plan);
    if (!reservation) {
      throw std::runtime_error("decoder alloc diag reserve failed: " +
                               reservation.error().detail);
    }
    auto prep = metallm::runtime::prepare(fx.model, *assessed.plan,
                                          std::move(*reservation), *exec_impl,
                                          fx.store, stop.get_token());
    if (!prep) {
      throw std::runtime_error("decoder alloc diag prepare failed: " +
                               prep.error().detail);
    }
    auto runner = metallm::metal::DecoderStackRunner::create(*prep);
    if (!runner) {
      throw std::runtime_error("decoder alloc diag runner failed: " +
                               runner.error().detail);
    }

    std::array<std::uint32_t, 20> prompt_toks{};
    for (std::size_t i = 0; i < prompt_toks.size(); ++i) {
      prompt_toks[i] = static_cast<std::uint32_t>(5 + i * 3);
    }
    std::array<std::uint32_t, 8> fork_toks = {101, 102, 103, 104,
                                              105, 106, 107, 108};
    std::array<std::uint32_t, 2> dec_toks = {201, 202};
    std::array<std::uint32_t, 3> pages_a = {0, 1, 2};
    std::array<std::uint32_t, 2> pages_b = {0, 3};
    std::array<metallm::inference::BatchStateCopy, 1> cow_b = {
        metallm::inference::BatchStateCopy{
            .kind = metallm::inference::BatchStateCopy::Kind::kPartialKvBlock,
            .physical_group_id = 0,
            .src_block_or_slot = 1,
            .dst_block_or_slot = 3,
            .valid_rows = 4,
        }};
    std::array<metallm::metal::DecoderStackRow, 2> rows{};

    auto run_step = [&](metallm::runtime::ExecutionPhase phase,
                        std::size_t nrows) -> bool {
      metallm::metal::DecoderStackRequest req{};
      req.phase = phase;
      req.rows = std::span(rows.data(), nrows);
      return (*runner)->execute(req).has_value();
    };

    // Warmup both prefill and real kDecode (split-KV) outside measurement.
    rows[0] = metallm::metal::DecoderStackRow{};
    rows[0].turn_id = 1;
    rows[0].slot_index = 0;
    rows[0].backing_id = 1;
    rows[0].start_position = 0;
    rows[0].valid_tokens = 20;
    rows[0].padded_tokens = 20;
    rows[0].page_table_version = 1;
    rows[0].page_table = std::span(pages_a.data(), 2);
    rows[0].input_tokens = prompt_toks;
    if (!run_step(metallm::runtime::ExecutionPhase::kPrefill, 1)) {
      throw std::runtime_error("decoder alloc diag prefill warmup failed");
    }
    rows[0].start_position = 20;
    rows[0].valid_tokens = 1;
    rows[0].padded_tokens = 1;
    rows[0].input_tokens = std::span(dec_toks.data(), 1);
    if (!run_step(metallm::runtime::ExecutionPhase::kDecode, 1)) {
      throw std::runtime_error("decoder alloc diag decode warmup failed");
    }

    const auto alloc_before =
        metallm::metal::detail::query_decoder_runner_allocator_sizes(**runner);
    bool dec_ok = true;
    auto dec_snap = measure_scenario([&] {
      // 1. Mid-page CoW fork across all 4 layers + resumed prefill.
      rows[0] = metallm::metal::DecoderStackRow{};
      rows[0].turn_id = 2;
      rows[0].slot_index = 1;
      rows[0].backing_id = 2;
      rows[0].start_position = 20;
      rows[0].valid_tokens = 8;
      rows[0].padded_tokens = 8;
      rows[0].page_table_version = 1;
      rows[0].page_table = std::span(pages_b.data(), 2);
      rows[0].input_tokens = fork_toks;
      rows[0].pending_copies = cow_b;
      if (!run_step(metallm::runtime::ExecutionPhase::kPrefill, 1)) {
        dec_ok = false;
        return;
      }

      // 2. Concurrent multi-row split-KV decode across all 4 layers with
      //    page-table reuse and page append across 16 steps.
      for (std::uint32_t step = 0; step < 16U; ++step) {
        const bool append_page = (step >= 12U);
        rows[0] = metallm::metal::DecoderStackRow{};
        rows[0].turn_id = 1;
        rows[0].slot_index = 0;
        rows[0].backing_id = 1;
        rows[0].start_position = 20ULL + step;
        rows[0].valid_tokens = 1;
        rows[0].padded_tokens = 1;
        rows[0].page_table_version = append_page ? 2ULL : 1ULL;
        rows[0].page_table = std::span(pages_a.data(), append_page ? 3U : 2U);
        rows[0].input_tokens = std::span(dec_toks.data(), 1);

        rows[1] = metallm::metal::DecoderStackRow{};
        rows[1].turn_id = 2;
        rows[1].slot_index = 1;
        rows[1].backing_id = 2;
        rows[1].start_position = 28ULL + (step % 4U);
        rows[1].valid_tokens = 1;
        rows[1].padded_tokens = 1;
        rows[1].page_table_version = 1;
        rows[1].page_table = std::span(pages_b.data(), 2);
        rows[1].input_tokens = std::span(dec_toks.data() + 1, 1);

        if (!run_step(metallm::runtime::ExecutionPhase::kDecode, 2)) {
          dec_ok = false;
          return;
        }
      }
    });
    const auto alloc_after =
        metallm::metal::detail::query_decoder_runner_allocator_sizes(**runner);
    const bool no_cmd_growth = (alloc_before == alloc_after);
    hs.report_gpu(label, dec_snap,
                  g_cpp_new_calls.load(std::memory_order_relaxed),
                  g_cpp_new_bytes.load(std::memory_order_relaxed),
                  dec_ok && no_cmd_growth,
                  "ok=" + std::to_string(dec_ok) +
                      " cmd_alloc_stable=" + std::to_string(no_cmd_growth));
  };

  run_variant("metal4_decoder_4l_fused_rms_1cb_steady_state",
              metallm::metal::DecoderResidualMode::kFusedResidualRmsNorm, 0);
  run_variant("metal4_decoder_4l_fused_proj_cb2_steady_state",
              metallm::metal::DecoderResidualMode::kFusedProjectionResidual, 2);
}

void run_metal_full_model_alloc_diag_suite(HarnessState& hs) {
  auto dev = metallm::runtime::query_default_device();
  if (!dev || !metallm::metal::check_metal4_device_support(*dev)) {
    std::cout << "[INFO] skipping Metal 4 full-model steady-state allocation "
                 "scenarios (no Metal 4 GPU available)\n";
    return;
  }

  testing::SyntheticAttentionModelSpec spec{};
  spec.family = "alloc-diag-full-model";
  spec.layers = 2;
  spec.hidden = 128;
  spec.query_heads = 4;
  spec.kv_heads = 2;
  spec.head_dim = 32;
  spec.rope_dim = 32;
  spec.ffn = 256;
  spec.vocab = 317;
  spec.tied_output_head = true;
  spec.seed = 31337;

  auto run_full_variant = [&](const std::string& prefix,
                              metallm::metal::OutputNormMode norm_mode) {
    auto fx = testing::build_synthetic_attention_fixture(spec);
    metallm::metal::MetalExecutionOptions opts{};
    opts.execution_scope = metallm::metal::ExecutionScope::kFullModel;
    opts.output_norm_mode = norm_mode;
    opts.enable_retained_logits = true;
    opts.max_in_flight_submissions = 2;
    opts.command_slots = 3;

    metallm::runtime::WorkloadSettings settings{};
    settings.worker_limit = 4;
    settings.max_context_tokens = 256;
    settings.cache_budget_bytes = 512ULL << 20U;
    settings.max_batch_tokens = 64;

    auto exec_impl = metallm::metal::make_metal_execution(opts);
    metallm::runtime::ExecutionRegistry reg;
    reg.add(exec_impl);
    std::stop_source stop;
    auto outcome = metallm::runtime::configure_model(
        fx.store, fx.model, *dev, reg, settings, stop.get_token());
    if (!outcome || !outcome->plan.has_value()) {
      throw std::runtime_error("full-model alloc diag configure failed: " +
                               (outcome ? "no plan" : outcome.error().detail));
    }
    const metallm::runtime::ReservationLedger ledger(
        dev->recommended_max_working_set);
    const auto assessed =
        metallm::runtime::assess(*outcome->plan, fx.model, *dev, reg, ledger);
    if (assessed.status != metallm::runtime::Assessment::Status::kEligible ||
        !assessed.plan.has_value()) {
      throw std::runtime_error("full-model alloc diag assess failed");
    }
    auto reservation = ledger.reserve(*assessed.plan);
    if (!reservation) {
      throw std::runtime_error("full-model alloc diag reserve failed: " +
                               reservation.error().detail);
    }
    auto prep = metallm::runtime::prepare(fx.model, *assessed.plan,
                                          std::move(*reservation), *exec_impl,
                                          fx.store, stop.get_token());
    if (!prep) {
      throw std::runtime_error("full-model alloc diag prepare failed: " +
                               prep.error().detail);
    }
    auto runner = metallm::metal::MetalPredictionRunner::create(*prep);
    if (!runner) {
      throw std::runtime_error("full-model alloc diag runner failed: " +
                               runner.error().detail);
    }

    std::array<std::uint32_t, 12> prompt_a{};
    std::array<std::uint32_t, 12> prompt_b{};
    for (std::size_t i = 0; i < 12U; ++i) {
      prompt_a[i] = static_cast<std::uint32_t>(3U + i * 5U);
      prompt_b[i] = static_cast<std::uint32_t>(7U + i * 7U);
    }
    std::array<std::uint32_t, 4> pages_a = {0, 1, 2, 3};
    std::array<std::uint32_t, 4> pages_b = {4, 5, 6, 7};

    auto make_pol = [](metallm::inference::ResolvedSamplingPolicy pol) {
      return pol;
    };

    // Warmup prefill -> handoff -> project_and_sample (retaining logits) +
    // decode + general sampling + retained-only replay outside measurement.
    metallm::metal::HandoffRowLease warm_h;
    metallm::metal::RetainedLogitsLease retained_pin;
    {
      metallm::metal::PredictionPrefillRow pr{};
      pr.turn_id = 1;
      pr.slot_index = 0;
      pr.backing_id = 1;
      pr.start_position = 0;
      pr.valid_tokens = 12;
      pr.is_final_chunk = true;
      pr.input_tokens = prompt_a;
      pr.page_table = std::span(pages_a.data(), 2);
      pr.page_table_version = 1;
      pr.handoff_out = &warm_h;
      metallm::metal::PredictionRowResult pres{};
      if (!(*runner)->prefill_chunk(std::span(&pr, 1), std::span(&pres, 1))) {
        throw std::runtime_error("full-model alloc diag warmup prefill failed");
      }
      metallm::metal::PredictionSampleRow sr{};
      sr.turn_id = 1;
      sr.slot_index = 0;
      sr.handoff_row = &warm_h;
      sr.sampling = make_pol({.temperature = 0.6F,
                              .top_k = 20U,
                              .top_p = 0.95F,
                              .seed = 11ULL,
                              .generation_index = 0ULL});
      sr.retain_logits_out = &retained_pin;
      metallm::metal::PredictionRowResult sres{};
      if (!(*runner)->project_and_sample(std::span(&sr, 1),
                                         std::span(&sres, 1))) {
        throw std::runtime_error("full-model alloc diag warmup sample failed");
      }
      warm_h.release();

      metallm::metal::PredictionDecodeRow dr{};
      dr.turn_id = 1;
      dr.slot_index = 0;
      dr.backing_id = 1;
      dr.start_position = 12;
      dr.input_token = sres.selected_token_id;
      dr.page_table = std::span(pages_a.data(), 2);
      dr.page_table_version = 1;
      dr.sampling = make_pol({.temperature = 0.8F,
                              .top_k = 0U,
                              .top_p = 0.9F,
                              .seed = 11ULL,
                              .generation_index = 1ULL});
      metallm::metal::PredictionRowResult dres{};
      if (!(*runner)->decode_step(std::span(&dr, 1), std::span(&dres, 1))) {
        throw std::runtime_error("full-model alloc diag warmup decode failed");
      }
    }

    const auto alloc_before =
        metallm::metal::detail::query_prediction_runner_allocator_sizes(
            **runner);

    // 1. Steady-state prefill-to-first-prediction (batched handoff + fresh
    //    project_and_sample with greedy + top-k=20 + retained publish).
    {
      bool ok = true;
      std::array<metallm::metal::HandoffRowLease, 2> hs_leases;
      std::array<metallm::metal::RetainedLogitsLease, 1> ret_tmp;
      std::array<metallm::metal::PredictionPrefillRow, 2> pre{};
      std::array<metallm::metal::PredictionSampleRow, 2> samp{};
      std::array<metallm::metal::PredictionRowResult, 2> res{};
      auto snap = measure_scenario([&] {
        for (std::uint32_t it = 0; it < 6U; ++it) {
          pre[0] = {};
          pre[0].turn_id = 10;
          pre[0].slot_index = 0;
          pre[0].backing_id = 10;
          pre[0].valid_tokens = 12;
          pre[0].is_final_chunk = true;
          pre[0].input_tokens = prompt_a;
          pre[0].page_table = std::span(pages_a.data(), 2);
          pre[0].page_table_version = 1;
          pre[0].handoff_out = &hs_leases[0];

          pre[1] = {};
          pre[1].turn_id = 11;
          pre[1].slot_index = 1;
          pre[1].backing_id = 11;
          pre[1].valid_tokens = 12;
          pre[1].is_final_chunk = true;
          pre[1].input_tokens = prompt_b;
          pre[1].page_table = std::span(pages_b.data(), 2);
          pre[1].page_table_version = 1;
          pre[1].handoff_out = &hs_leases[1];

          if (!(*runner)->prefill_chunk(pre, res)) {
            ok = false;
            return;
          }

          samp[0] = {.turn_id = 10,
                     .slot_index = 0,
                     .handoff_row = &hs_leases[0],
                     .sampling = make_pol({.temperature = 0.0F,
                                           .top_k = 0U,
                                           .top_p = 1.0F,
                                           .seed = 0ULL,
                                           .generation_index = 0ULL}),
                     .retain_logits_out = &ret_tmp[0]};
          samp[1] = {.turn_id = 11,
                     .slot_index = 1,
                     .handoff_row = &hs_leases[1],
                     .sampling = make_pol({.temperature = 0.6F,
                                           .top_k = 20U,
                                           .top_p = 0.95F,
                                           .seed = 77ULL,
                                           .generation_index = it})};
          if (!(*runner)->project_and_sample(samp, res)) {
            ok = false;
            return;
          }
          hs_leases[0].release();
          hs_leases[1].release();
          ret_tmp[0].release();
        }
      });
      const auto alloc_after =
          metallm::metal::detail::query_prediction_runner_allocator_sizes(
              **runner);
      const bool stable = (alloc_before == alloc_after);
      hs.report_gpu(prefix + "_prefill_to_first_prediction", snap,
                    g_cpp_new_calls.load(std::memory_order_relaxed),
                    g_cpp_new_bytes.load(std::memory_order_relaxed),
                    ok && stable,
                    "ok=" + std::to_string(ok) +
                        " cmd_alloc_stable=" + std::to_string(stable));
    }

    // 2. Steady-state single-submission batched decode (greedy + k=20 + k=64 +
    //    general top_p in one batch + retained logits publish).
    {
      bool ok = true;
      std::array<metallm::metal::RetainedLogitsLease, 1> ret_tmp;
      std::array<metallm::metal::PredictionDecodeRow, 2> dec{};
      std::array<metallm::metal::PredictionRowResult, 2> res{};
      std::uint32_t tok0 = 15;
      std::uint32_t tok1 = 23;
      auto snap = measure_scenario([&] {
        for (std::uint32_t step = 0; step < 12U; ++step) {
          dec[0] = {};
          dec[0].turn_id = 10;
          dec[0].slot_index = 0;
          dec[0].backing_id = 10;
          dec[0].start_position = 12ULL + step;
          dec[0].input_token = tok0;
          dec[0].page_table = std::span(pages_a.data(), 3);
          dec[0].page_table_version = 2;
          dec[0].sampling = (step % 2U == 0U)
                                ? make_pol({.temperature = 0.6F,
                                            .top_k = 20U,
                                            .top_p = 0.95F,
                                            .seed = 100ULL,
                                            .generation_index = step})
                                : make_pol({.temperature = 0.8F,
                                            .top_k = 64U,
                                            .top_p = 0.92F,
                                            .seed = 100ULL,
                                            .generation_index = step});
          dec[0].retain_logits_out = &ret_tmp[0];

          dec[1] = {};
          dec[1].turn_id = 11;
          dec[1].slot_index = 1;
          dec[1].backing_id = 11;
          dec[1].start_position = 12ULL + step;
          dec[1].input_token = tok1;
          dec[1].page_table = std::span(pages_b.data(), 3);
          dec[1].page_table_version = 2;
          dec[1].sampling = (step % 2U == 0U)
                                ? make_pol({.temperature = 0.0F,
                                            .top_k = 0U,
                                            .top_p = 1.0F,
                                            .seed = 0ULL,
                                            .generation_index = step})
                                : make_pol({.temperature = 0.75F,
                                            .top_k = 0U,
                                            .top_p = 0.9F,
                                            .seed = 200ULL,
                                            .generation_index = step});
          if (!(*runner)->decode_step(dec, res)) {
            ok = false;
            return;
          }
          tok0 = res[0].selected_token_id;
          tok1 = res[1].selected_token_id;
          ret_tmp[0].release();
        }
      });
      const auto alloc_after =
          metallm::metal::detail::query_prediction_runner_allocator_sizes(
              **runner);
      const bool stable = (alloc_before == alloc_after);
      hs.report_gpu(prefix + "_decode_mixed_and_general", snap,
                    g_cpp_new_calls.load(std::memory_order_relaxed),
                    g_cpp_new_bytes.load(std::memory_order_relaxed),
                    ok && stable,
                    "ok=" + std::to_string(ok) +
                        " cmd_alloc_stable=" + std::to_string(stable));
    }

    // 3. Steady-state retained-only replay (zero fresh projection, general +
    //    temperature-only + bounded top-k policies).
    {
      bool ok = true;
      std::array<metallm::metal::PredictionSampleRow, 3> replay{};
      std::array<metallm::metal::PredictionRowResult, 3> res{};
      auto snap = measure_scenario([&] {
        for (std::uint32_t it = 0; it < 12U; ++it) {
          replay[0] = {.turn_id = 20,
                       .slot_index = 0,
                       .retained_logits = &retained_pin,
                       .sampling = make_pol({.temperature = 0.7F,
                                             .top_k = 0U,
                                             .top_p = 1.0F,
                                             .seed = 300ULL,
                                             .generation_index = it})};
          replay[1] = {.turn_id = 21,
                       .slot_index = 1,
                       .retained_logits = &retained_pin,
                       .sampling = make_pol({.temperature = 0.9F,
                                             .top_k = 80U,
                                             .top_p = 0.95F,
                                             .seed = 301ULL,
                                             .generation_index = it})};
          replay[2] = {.turn_id = 22,
                       .slot_index = 2,
                       .retained_logits = &retained_pin,
                       .sampling = make_pol({.temperature = 0.6F,
                                             .top_k = 20U,
                                             .top_p = 0.95F,
                                             .seed = 302ULL,
                                             .generation_index = it})};
          if (!(*runner)->project_and_sample(replay, res)) {
            ok = false;
            return;
          }
        }
      });
      const auto alloc_after =
          metallm::metal::detail::query_prediction_runner_allocator_sizes(
              **runner);
      const bool stable = (alloc_before == alloc_after);
      hs.report_gpu(prefix + "_retained_only_replay_and_general", snap,
                    g_cpp_new_calls.load(std::memory_order_relaxed),
                    g_cpp_new_bytes.load(std::memory_order_relaxed),
                    ok && stable,
                    "ok=" + std::to_string(ok) +
                        " cmd_alloc_stable=" + std::to_string(stable));
    }

    retained_pin.release();
  };

  run_full_variant("metal4_full_model_standalone",
                   metallm::metal::OutputNormMode::kStandalone);
  run_full_variant("metal4_full_model_fused_final_norm",
                   metallm::metal::OutputNormMode::kFusedFinalResidualRmsNorm);

  // 4. Steady-state one-step single-row Metal decode lookahead end-to-end
  //    through `InferenceEngine` + `HostScheduler` + `MetalBatchExecutor`:
  //    covers sustained lookahead promotion across page boundaries AND stop/
  //    discard with multi-turn cache reuse.
  {
    testing::SyntheticAttentionModelSpec la_spec = spec;
    la_spec.family = "qwen3-lookahead-alloc-diag";
    la_spec.vocab = 261;
    la_spec.include_tokenizer = true;
    auto fx = testing::build_synthetic_attention_fixture(la_spec);
    auto tok = PreparedTokenizer::load(fx.store, fx.model);
    if (!tok) {
      throw std::runtime_error("lookahead alloc diag tokenizer load failed: " +
                               tok.error().detail);
    }

    metallm::metal::MetalExecutionOptions opts{};
    opts.execution_scope = metallm::metal::ExecutionScope::kFullModel;
    opts.enable_retained_logits = true;
    opts.enable_decode_lookahead = true;

    metallm::runtime::WorkloadSettings settings{};
    settings.worker_limit = 2;
    settings.reserved_sessions = 2;
    settings.max_context_tokens = 256;
    settings.cache_budget_bytes = 256ULL << 20U;
    settings.max_batch_tokens = 32;

    auto exec_impl = metallm::metal::make_metal_execution(opts);
    metallm::runtime::ExecutionRegistry reg;
    reg.add(exec_impl);
    std::stop_source stop;
    auto outcome = metallm::runtime::configure_model(
        fx.store, fx.model, *dev, reg, settings, stop.get_token(),
        (*tok)->resources());
    if (!outcome || !outcome->plan.has_value()) {
      throw std::runtime_error("lookahead alloc diag configure failed");
    }
    const metallm::runtime::ReservationLedger ledger(
        dev->recommended_max_working_set);
    const auto assessed =
        metallm::runtime::assess(*outcome->plan, fx.model, *dev, reg, ledger);
    if (assessed.status != metallm::runtime::Assessment::Status::kEligible ||
        !assessed.plan.has_value() ||
        !assessed.plan->decode_lookahead().enabled) {
      throw std::runtime_error("lookahead alloc diag assess failed");
    }
    auto reservation = ledger.reserve(*assessed.plan);
    if (!reservation) {
      throw std::runtime_error("lookahead alloc diag reserve failed");
    }
    auto prep = metallm::runtime::prepare(fx.model, *assessed.plan,
                                          std::move(*reservation), *exec_impl,
                                          fx.store, stop.get_token());
    if (!prep) {
      throw std::runtime_error("lookahead alloc diag prepare failed");
    }
    auto batch_exec = metallm::metal::create_metal_batch_executor(*prep);
    if (!batch_exec) {
      throw std::runtime_error("lookahead alloc diag executor failed");
    }

    // Zero-allocation public forwarding adapter observing actual accepted
    // decode and lookahead submissions during measurement without touching
    // production code or allocating on the hot path.
    class ZeroAllocLookaheadObserver final
        : public metallm::inference::BatchExecutor {
     public:
      explicit ZeroAllocLookaheadObserver(
          std::shared_ptr<const metallm::inference::BatchExecutor> inner)
          : inner_(std::move(inner)) {}

      metallm::inference::BatchCapabilities capabilities() const override {
        return inner_->capabilities();
      }

      metallm::Result<void> submit_batch(
          const metallm::inference::BatchSubmission& submission,
          metallm::inference::BatchCompletion&& completion) const override {
        const bool is_decode =
            (submission.phase == metallm::runtime::ExecutionPhase::kDecode &&
             submission.rows.size() == 1U);
        const bool is_lookahead =
            is_decode && submission.rows[0].lookahead_input.has_value();
        auto res = inner_->submit_batch(submission, std::move(completion));
        if (res && is_decode) {
          accepted_decode_.fetch_add(1U, std::memory_order_relaxed);
          if (is_lookahead) {
            accepted_lookahead_.fetch_add(1U, std::memory_order_relaxed);
          }
        }
        return res;
      }

      void reset_counts() const noexcept {
        accepted_decode_.store(0U, std::memory_order_relaxed);
        accepted_lookahead_.store(0U, std::memory_order_relaxed);
      }

      std::uint64_t accepted_decode() const noexcept {
        return accepted_decode_.load(std::memory_order_relaxed);
      }

      std::uint64_t accepted_lookahead() const noexcept {
        return accepted_lookahead_.load(std::memory_order_relaxed);
      }

     private:
      std::shared_ptr<const metallm::inference::BatchExecutor> inner_;
      mutable std::atomic<std::uint64_t> accepted_decode_{0};
      mutable std::atomic<std::uint64_t> accepted_lookahead_{0};
    };

    auto observer = std::make_shared<ZeroAllocLookaheadObserver>(*batch_exec);

    auto cache_pool = std::make_shared<SequenceCachePool>(8);
    EngineConfig ecfg{};
    ecfg.model = fx.model;
    ecfg.tokenizer = *tok;
    ecfg.prepared_model = *prep;
    ecfg.cache_pool = cache_pool;
    ecfg.batch_executor = observer;
    auto engine = InferenceEngine::create(std::move(ecfg));
    if (!engine) {
      throw std::runtime_error("lookahead alloc diag engine failed");
    }

    auto sess = (*engine)->open_session(SessionOptions{});
    if (!sess) {
      throw std::runtime_error("lookahead alloc diag session failed");
    }

    PromptMessage warm_msg{};
    warm_msg.role = MessageRole::kUser;
    warm_msg.content = "warmup";
    PromptMessage steady_msg{};
    steady_msg.role = MessageRole::kUser;
    steady_msg.content = "steady lookahead";
    PromptMessage resume_msg{};
    resume_msg.role = MessageRole::kUser;
    resume_msg.content = "resume";
    GenerationOptions g_prom{};
    g_prom.max_output_tokens = 24;
    g_prom.sampling.temperature = 0.0F;

    // Derive a concrete mid-stream stop string from the deterministic greedy
    // output of `steady_msg` outside the measurement window so the stop test
    // genuinely stops early (kStopString) well before max_output_tokens while
    // an accepted provisional lookahead tail is active and must be discarded.
    std::string early_stop_str;
    {
      auto wr = (*engine)->generate(std::span(&steady_msg, 1), {}, g_prom);
      if (!wr) throw std::runtime_error("lookahead warmup failed");
      const auto& wf = wr->wait();
      if (wf.generated_token_ids.size() < 16U) {
        throw std::runtime_error("lookahead warmup produced too few tokens");
      }
      std::string dec_buf(256, '\0');
      auto dec =
          (*tok)->decode_all(wf.generated_token_ids.subspan(8U, 4U), dec_buf,
                             /*skip_special_tokens=*/true);
      if (!dec || *dec == 0U) {
        throw std::runtime_error("failed to derive early stop string");
      }
      early_stop_str.assign(dec_buf.data(), *dec);
    }

    std::array<std::string_view, 1> early_stops{early_stop_str};
    GenerationOptions g_early_stop{};
    g_early_stop.max_output_tokens = 24;
    g_early_stop.stop_strings = early_stops;
    g_early_stop.sampling.temperature = 0.0F;

    GenerationOptions g_resume{};
    g_resume.max_output_tokens = 8;
    g_resume.sampling.temperature = 0.0F;

    // Warmup both single-turn promotion and session early-stop + resume paths
    // outside the measurement window so dyld TLS and initial Metal residency
    // are primed.
    {
      auto wr = (*engine)->generate(std::span(&warm_msg, 1), {}, g_prom);
      if (!wr) throw std::runtime_error("lookahead warmup2 failed");
      (void)wr->wait();
      auto ws1 = (*sess)->submit(steady_msg, g_early_stop);
      if (!ws1) throw std::runtime_error("lookahead stop warmup failed");
      (void)ws1->wait();
      auto ws2 = (*sess)->submit(resume_msg, g_resume);
      if (!ws2) throw std::runtime_error("lookahead resume warmup failed");
      (void)ws2->wait();
    }
    sess->reset();

    // Pre-open two fresh sessions outside the measurement window so both start
    // from identical empty history and deterministically hit `early_stop_str`
    // (kStopString) before max_output_tokens, discarding an accepted lookahead
    // tail and resuming cleanly on turn 2 with zero steady-state allocations.
    auto stop_sess_a = (*engine)->open_session(SessionOptions{});
    auto stop_sess_b = (*engine)->open_session(SessionOptions{});
    if (!stop_sess_a || !stop_sess_b) {
      throw std::runtime_error("lookahead stop session open failed");
    }

    const auto alloc_before =
        metallm::metal::detail::query_metal_executor_allocator_sizes(
            **batch_exec);

    // 4a. Sustained lookahead promotion across KV page boundaries with
    //     positive observed evidence of accepted lookahead submissions.
    {
      observer->reset_counts();
      bool ok = true;
      std::size_t gen_tokens = 0;
      auto snap = measure_scenario([&] {
        for (int it = 0; it < 3; ++it) {
          auto req = (*engine)->generate(std::span(&steady_msg, 1), {}, g_prom);
          if (!req) {
            ok = false;
            return;
          }
          const auto& fin = req->wait();
          if (fin.finish_reason != FinishReason::kTokenLimit &&
              fin.finish_reason != FinishReason::kEosToken) {
            ok = false;
            return;
          }
          gen_tokens += fin.generated_token_ids.size();
        }
      });
      const std::uint64_t la_accepted = observer->accepted_lookahead();
      const auto alloc_after =
          metallm::metal::detail::query_metal_executor_allocator_sizes(
              **batch_exec);
      const bool stable = (alloc_before == alloc_after);
      hs.report_gpu("metal4_decode_lookahead_steady_promotion", snap,
                    g_cpp_new_calls.load(std::memory_order_relaxed),
                    g_cpp_new_bytes.load(std::memory_order_relaxed),
                    ok && stable && gen_tokens > 0U && la_accepted > 0U,
                    "ok=" + std::to_string(ok) +
                        " tokens=" + std::to_string(gen_tokens) +
                        " la_accepted=" + std::to_string(la_accepted) +
                        " cmd_alloc_stable=" + std::to_string(stable));
    }

    // 4b. Actual early-stop discard of an accepted provisional lookahead tail
    //     (kStopString well before max_output_tokens) plus multi-turn KV cache
    //     resume, requiring positive observed evidence that accepted decode
    //     submissions exceeded delivered decode tokens (actual tail discard).
    {
      bool ok = true;
      std::size_t early_stops_ok = 0;
      std::size_t resumes_ok = 0;
      std::uint64_t la_accepted_total = 0;
      std::uint64_t discarded_tails = 0;

      std::array<metallm::inference::Session*, 2> sessions{stop_sess_a->get(),
                                                           stop_sess_b->get()};
      auto snap = measure_scenario([&] {
        for (metallm::inference::Session* s : sessions) {
          observer->reset_counts();
          auto r1 = s->submit(steady_msg, g_early_stop);
          if (!r1) {
            ok = false;
            return;
          }
          const auto& f1 = r1->wait();
          const std::uint64_t dec_sub = observer->accepted_decode();
          const std::uint64_t la_sub = observer->accepted_lookahead();
          const std::uint64_t delivered_dec =
              f1.generated_token_ids.size() > 1U
                  ? static_cast<std::uint64_t>(f1.generated_token_ids.size() -
                                               1U)
                  : 0ULL;
          la_accepted_total += la_sub;
          if (dec_sub > delivered_dec) {
            discarded_tails += (dec_sub - delivered_dec);
          }
          if (!f1.turn_committed ||
              f1.finish_reason != FinishReason::kStopString) {
            ok = false;
            return;
          }
          ++early_stops_ok;

          auto r2 = s->submit(resume_msg, g_resume);
          if (!r2) {
            ok = false;
            return;
          }
          const auto& f2 = r2->wait();
          if (!f2.turn_committed || f2.resume_plan.full_recompute ||
              f2.resume_plan.resume_position == 0U) {
            ok = false;
            return;
          }
          ++resumes_ok;
        }
      });
      const auto alloc_after =
          metallm::metal::detail::query_metal_executor_allocator_sizes(
              **batch_exec);
      const bool stable = (alloc_before == alloc_after);
      const bool passed = ok && stable && early_stops_ok == 2U &&
                          resumes_ok == 2U && la_accepted_total > 0U &&
                          discarded_tails > 0U;
      hs.report_gpu("metal4_decode_lookahead_stop_and_reuse", snap,
                    g_cpp_new_calls.load(std::memory_order_relaxed),
                    g_cpp_new_bytes.load(std::memory_order_relaxed), passed,
                    "ok=" + std::to_string(ok) +
                        " early_stops=" + std::to_string(early_stops_ok) +
                        " resumes=" + std::to_string(resumes_ok) +
                        " la_accepted=" + std::to_string(la_accepted_total) +
                        " discarded_tails=" + std::to_string(discarded_tails) +
                        " cmd_alloc_stable=" + std::to_string(stable));
    }
  }
}

int main(int argc, char** argv) try {
  fs::path fixtures_root = fs::current_path() / "research-raw";
  bool require_real_fixtures = false;
  for (int i = 1; i < argc; ++i) {
    const std::string_view arg(argv[i]);
    if (arg == "--fixtures-root" && i + 1 < argc) {
      fixtures_root = argv[++i];
    } else if (arg == "--require-real-fixtures") {
      require_real_fixtures = true;
    }
  }

  std::cout
      << "metallm_alloc_diag: interpose_mode=dyld_interpose+operator_new\n"
      << "MEASURED: host heap, METALLM_DIAG_DEVICE_ALLOC, and live Metal 4 "
         "MTL4CommandAllocator heap stability across cache, attention, "
         "decoder, and full-model output/sampling steady-state paths.\n";

  // 0. Positive control: deliberate heap allocations MUST be detected.
  {
    auto snap = measure_scenario([&] {
      METALLM_DIAG_PHASE(kControl);
      void* volatile p = ::operator new(137);
      ::operator delete(p);
      void* volatile q = std::malloc(211);
      if (q == nullptr) throw std::bad_alloc();
      void* resized = std::realloc(q, 509);
      if (resized == nullptr) {
        std::free(q);
        throw std::bad_alloc();
      }
      std::free(resized);
    });
    const auto& ctrl = snap.by_owner_phase[0][static_cast<std::size_t>(
        diag::AllocPhase::kControl)];
    std::cout << "[CONTROL] positive_control calls=" << ctrl.alloc_calls
              << " bytes=" << ctrl.alloc_bytes << "\n";
    if (ctrl.alloc_calls < 3 || ctrl.alloc_bytes < 857) {
      std::cerr << "FATAL: positive control failed (hooks inactive or "
                   "DYLD_INSERT_LIBRARIES not set)\n";
      return 2;
    }
  }

  HarnessState hs;
  std::vector<char> read_buf(4096);
  std::vector<std::uint32_t> token_out_buf(65536);

  // Part 1: Self-contained synthetic suite covering Qwen3, Qwen4, Gemma 4.
  {
    auto synth_q3 = build_synthetic_model("qwen3");
    auto synth_q4 = build_synthetic_model("qwen4");
    auto synth_g4 = build_synthetic_model("gemma4");

    std::vector<std::uint32_t> synth_reply;
    const std::string reply_str =
        "The quick brown fox jumps over the lazy dog. "
        "The quick brown fox jumps over the lazy dog.";
    for (const char c : reply_str) {
      synth_reply.push_back(
          static_cast<std::uint32_t>(static_cast<unsigned char>(c)));
    }

    run_tool_suite(hs, "synthetic_qwen3", synth_q3, synth_reply, read_buf);
    run_tool_suite(hs, "synthetic_qwen4", synth_q4, synth_reply, read_buf);
    run_tool_suite(hs, "synthetic_gemma4", synth_g4, synth_reply, read_buf);
    run_cache_pressure_and_cancel_suite(hs, "synthetic_qwen3", synth_q3,
                                        synth_reply, read_buf);
    run_capacity_refusal_suite(hs, "synthetic_qwen3", synth_q3, synth_reply,
                               read_buf);
    run_scheduler_suite(hs, "synthetic_qwen3", synth_q3, synth_reply, read_buf);
    run_cache_memory_layout_diag_suite(hs, read_buf, synth_q4.tokenizer);
    run_metal_attention_alloc_diag_suite(hs);
    run_metal_decoder_alloc_diag_suite(hs);
    run_metal_full_model_alloc_diag_suite(hs);
  }

  // Part 2: Real pinned model fixtures when available.
  auto real_q3 = try_load_real_model(fixtures_root, "Qwen3-0.6B");
  auto real_q4 = try_load_real_model(fixtures_root, "Qwen4-35B-A3B");
  auto real_g4 = try_load_real_model(fixtures_root, "gemma-4-26B-A4B-it");
  if (real_q3 && real_q4 && real_g4) {
    auto make_long_reply = [](const PreparedTokenizer& tok) {
      EncodingScratch s = tok.create_scratch();
      std::string text;
      for (int i = 0; i < 16; ++i) {
        text += "The quick brown fox jumps over the lazy dog. ";
      }
      std::vector<std::uint32_t> ids(4096);
      const std::size_t n = tok.encode_ordinary(text, s, ids).value();
      ids.resize(n);
      return ids;
    };
    const auto q3_ids = make_long_reply(*real_q3->tokenizer);
    const auto q4_ids = make_long_reply(*real_q4->tokenizer);
    const auto g4_ids = make_long_reply(*real_g4->tokenizer);

    std::string code_69k;
    for (int i = 0; i < 1000; ++i) {
      code_69k +=
          "if (auto ok = load_model(store, device); !ok) { return ok.error(); "
          "}\n";
    }
    std::string src_core_concat;
    const fs::path src_core = fs::current_path() / "src/core";
    if (fs::is_directory(src_core)) {
      std::vector<fs::path> core_files;
      for (const auto& entry : fs::directory_iterator(src_core)) {
        if (!entry.is_regular_file()) continue;
        const auto ext = entry.path().extension().string();
        if ((ext == ".cpp" || ext == ".hpp") &&
            entry.path().filename() != "alloc_diag.cpp" &&
            entry.path().filename() != "alloc_diag.hpp") {
          core_files.push_back(entry.path());
        }
      }
      std::sort(core_files.begin(), core_files.end());
      for (const auto& p : core_files) {
        std::ifstream s(p, std::ios::binary);
        src_core_concat.append(std::istreambuf_iterator<char>(s), {});
      }
    }

    const EncodeInputs inputs{.code_69k = code_69k,
                              .src_core_concat = src_core_concat};
    run_real_model_suite(hs, "real_qwen3", *real_q3, q3_ids, inputs, read_buf,
                         token_out_buf);
    run_real_model_suite(hs, "real_qwen4", *real_q4, q4_ids, inputs, read_buf,
                         token_out_buf);
    run_real_model_suite(hs, "real_gemma4", *real_g4, g4_ids, inputs, read_buf,
                         token_out_buf);
    run_cache_pressure_and_cancel_suite(hs, "real_qwen3", *real_q3, q3_ids,
                                        read_buf);
    run_capacity_refusal_suite(hs, "real_qwen3", *real_q3, q3_ids, read_buf);
    run_scheduler_suite(hs, "real_qwen3", *real_q3, q3_ids, read_buf);
  } else if (require_real_fixtures) {
    std::cerr << "FATAL: --require-real-fixtures set but fixtures not found "
                 "under "
              << fixtures_root << "\n";
    return 1;
  } else {
    std::cout << "[INFO] real model fixtures not present under "
              << fixtures_root << "; ran built-in synthetic suite only.\n";
  }
  std::cout << "SUMMARY: passed=" << hs.passed << " failed=" << hs.failed
            << "\n";
  return hs.failed == 0 ? 0 : 1;
} catch (const std::bad_expected_access<Error>& ex) {
  std::cerr << "FATAL unexpected metallm::Error: " << ex.error().detail << "\n";
  return 3;
} catch (const std::exception& ex) {
  std::cerr << "Diagnostic failed: " << ex.what() << "\n";
  return 3;
} catch (...) {
  return 3;
}
