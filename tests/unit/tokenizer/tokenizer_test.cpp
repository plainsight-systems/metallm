#include "metallm/tokenizer/tokenizer.hpp"

#include <gtest/gtest.h>
#include <sys/stat.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <optional>
#include <stop_token>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "core/bytes.hpp"
#include "core/files.hpp"
#include "core/sha256.hpp"
#include "metallm/models/adapter.hpp"
#include "metallm/models/catalog.hpp"
#include "metallm/models/store.hpp"
#include "metallm/runtime/execution.hpp"
#include "metallm/runtime/planner.hpp"
#include "models/store/store_internal.hpp"
#include "support/fixtures.hpp"
#include "support/qwen3_fixture.hpp"

namespace metallm::tokenizer {
namespace {

using models::AdapterRegistry;
using models::ArtifactDescription;
using models::ArtifactHandle;
using models::ContainerFormat;
using models::FileRole;
using models::ManifestFile;
using models::MetadataEntry;
using models::MetadataValue;
using models::ModelCatalog;
using models::ModelStore;
using models::ParseLimits;

Result<std::vector<std::uint32_t>> encode_ordinary_vec(
    const PreparedTokenizer& tok, std::string_view text,
    EncodingScratch& scratch, bool add_bos = false) {
  std::vector<std::uint32_t> buf(std::max<std::size_t>(text.size() + 16, 256));
  auto n = tok.encode_ordinary(text, scratch, buf, add_bos);
  if (!n) return std::unexpected(n.error());
  buf.resize(*n);
  return buf;
}

Result<std::string> decode_all_str(const PreparedTokenizer& tok,
                                   std::span<const std::uint32_t> ids,
                                   bool skip_special = false) {
  std::vector<char> buf(std::max<std::size_t>(ids.size() * 16 + 64, 1024));
  auto n = tok.decode_all(ids, buf, skip_special);
  if (!n) return std::unexpected(n.error());
  return std::string(buf.data(), *n);
}

struct OwnedPromptBuf {
  std::vector<std::uint32_t> token_ids = std::vector<std::uint32_t>(4096);
  std::vector<PromptSegment> segments = std::vector<PromptSegment>(128);
  EncodedPrompt view;

  Result<EncodedPrompt> encode(
      const PreparedTokenizer& tok, std::span<const PromptMessage> messages,
      const PromptOptions& options, EncodingScratch& scratch,
      const EncodedPrompt* previous = nullptr,
      std::span<const PromptMessage> previous_messages = {},
      const PromptOptions* previous_options = nullptr) {
    auto res =
        tok.encode_prompt(messages, options, scratch, token_ids, segments,
                          previous, previous_messages, previous_options);
    if (!res) return std::unexpected(res.error());
    view = *res;
    return view;
  }

  Result<EncodedPrompt> append(const PreparedTokenizer& tok,
                               const EncodedPrompt& previous,
                               std::span<const PromptMessage> committed,
                               std::span<const PromptMessage> appended,
                               const PromptOptions& options,
                               EncodingScratch& scratch) {
    auto res = tok.encode_prompt_append(previous, committed, appended, options,
                                        scratch, token_ids, segments);
    if (!res) return std::unexpected(res.error());
    view = *res;
    return view;
  }
};
using models::ResolvedModel;
using models::SourceIdentity;
using models::TokenizerSpec;

struct NamedAsset {
  std::string path;
  FileRole role;
  std::string content;
};

ArtifactHandle publish_assets(const ModelStore& store,
                              const std::string& selection,
                              const std::vector<NamedAsset>& assets) {
  std::vector<models::store_internal::StagedFile> staged;
  staged.reserve(assets.size());
  for (const auto& a : assets) {
    auto tmp = models::store_internal::create_staging_file(
        *store.state(), "toktest-", Stage::kTransfer);
    EXPECT_TRUE(tmp.has_value());
    const auto bytes = internal::as_bytes(a.content);
    EXPECT_TRUE(internal::write_all(tmp->fd(), bytes, Stage::kTransfer, a.path)
                    .has_value());
    tmp->close();
    staged.push_back(models::store_internal::StagedFile{
        .entry = ManifestFile{.path = a.path,
                              .role = a.role,
                              .source = 0,
                              .length = bytes.size(),
                              .content_digest = internal::sha256(bytes),
                              .source_digest = std::nullopt,
                              .validator = std::nullopt},
        .location = tmp->path()});
    tmp->release();
  }
  auto handle = models::store_internal::publish(
      store,
      {SourceIdentity{.kind = SourceIdentity::Kind::kLocal,
                      .locator = "/test/" + selection,
                      .requested_revision = "",
                      .resolved_revision = ""}},
      selection, staged);
  EXPECT_TRUE(handle.has_value()) << handle.error().detail;
  return std::move(*handle);
}

// Builds a minimal Qwen3-style byte-level BPE tokenizer.json with NFC, regex
// pre-tokenizer, multi-byte emoji support, <think>/</think> and ChatML tokens.
std::string make_qwen3_tokenizer_json() {
  // Include all 256 GPT-2 byte-level single-byte tokens so any UTF-8 (including
  // 4-byte emoji 🫠 = F0 9F AB A0) encodes losslessly!
  static constexpr auto kByteToCp = [] {
    std::array<std::uint32_t, 256> t{};
    std::array<bool, 256> direct{};
    for (std::uint32_t b = 0x21; b <= 0x7E; ++b) {
      direct[b] = true;
      t[b] = b;
    }
    for (std::uint32_t b = 0xA1; b <= 0xAC; ++b) {
      direct[b] = true;
      t[b] = b;
    }
    for (std::uint32_t b = 0xAE; b <= 0xFF; ++b) {
      direct[b] = true;
      t[b] = b;
    }
    std::uint32_t next = 256;
    for (std::uint32_t b = 0; b < 256; ++b) {
      if (!direct[b]) {
        t[b] = next++;
      }
    }
    return t;
  }();

  auto cp_to_json_escaped = [](std::uint32_t cp) -> std::string {
    if (cp == '"') return "\\\"";
    if (cp == '\\') return "\\\\";
    std::string out;
    if (cp <= 0x7F) {
      out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FF) {
      out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
      out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
      out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
      out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
      out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
    return out;
  };

  std::string json = R"({
  "version": "1.0",
  "normalizer": {"type": "NFC"},
  "pre_tokenizer": {
    "type": "Sequence",
    "pretokenizers": [
      {"type": "Split", "pattern": {"Regex": "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"}, "behavior": "Isolated", "invert": false},
      {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false}
    ]
  },
  "decoder": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false},
  "added_tokens": [
    {"id": 265, "content": "<|endoftext|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
    {"id": 266, "content": "<|im_start|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
    {"id": 267, "content": "<|im_end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
    {"id": 268, "content": "<think>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": false},
    {"id": 269, "content": "</think>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": false}
  ],
  "model": {
    "type": "BPE",
    "byte_fallback": false,
    "fuse_unk": false,
    "vocab": {)";

  for (std::uint32_t b = 0; b < 256; ++b) {
    if (b > 0) json.push_back(',');
    json.append("\"" + cp_to_json_escaped(kByteToCp[b]) +
                "\":" + std::to_string(b));
  }
  // Merged word pieces: "He"=256, "ll"=257, "Hello"=258 (via Hel=259,
  // Hell=260), "EN"=261, "END"=262, "user"=263, "assistant"=264.
  json.append(
      R"(,"He":256,"Hel":257,"Hell":258,"Hello":259,"EN":260,"END":261,"ĠEND":262,"Ġand":263,"Ġafter":264},
    "merges": [
      ["H","e"],["He","l"],["Hel","l"],["Hell","o"],
      ["E","N"],["EN","D"],["Ġ","E"],["ĠE","N"],["ĠEN","D"]
    ]
  }
})");
  return json;
}

std::string make_qwen3_tokenizer_config() {
  return R"({
  "tokenizer_class": "Qwen2Tokenizer",
  "chat_template": "{% include 'metallm/qwen3' %}"
})";
}

ResolvedModel make_resolved_from_handle(
    const ArtifactHandle& handle, const std::string& family,
    TokenizerSpec::Source source, std::uint64_t model_vocab_size,
    std::vector<std::uint32_t> file_indices,
    std::vector<std::uint32_t> compat_indices, std::optional<std::uint32_t> bos,
    std::optional<std::uint32_t> pad, std::vector<std::uint32_t> eos,
    std::optional<std::uint32_t> tpl_file, std::optional<std::string> tpl_key) {
  ResolvedModel model;
  model.artifact.manifest = handle.manifest();
  model.artifact.format = ContainerFormat::kSafetensors;
  model.family = family;
  model.architecture = family;
  model.hidden_size = 64;
  model.vocabulary_size = model_vocab_size;
  model.max_context = 4096;
  model.tokenizer =
      TokenizerSpec{.source = source,
                    .model = family,
                    .vocabulary_size = model_vocab_size,
                    .file_indices = std::move(file_indices),
                    .compat_file_indices = std::move(compat_indices),
                    .bos_token = bos,
                    .pad_token = pad,
                    .eos_tokens = std::move(eos),
                    .chat_template_file = tpl_file,
                    .chat_template_key = std::move(tpl_key)};
  return model;
}

// Encodes a minimal SentencePiece protobuf (.model) with either UNIGRAM (1),
// BPE (2), or WORD (3) model type.
std::string make_sentencepiece_proto(std::uint32_t model_type,
                                     bool byte_fallback) {
  auto varint = [](std::string& out, std::uint64_t v) {
    do {
      std::uint8_t byte = static_cast<std::uint8_t>(v & 0x7FU);
      v >>= 7U;
      if (v != 0) byte |= 0x80U;
      out.push_back(static_cast<char>(byte));
    } while (v != 0);
  };
  auto tag = [&](std::string& out, std::uint32_t field, std::uint32_t wire) {
    varint(out, (static_cast<std::uint64_t>(field) << 3U) | wire);
  };
  auto bytes_field = [&](std::string& out, std::uint32_t field,
                         std::string_view data) {
    tag(out, field, 2);
    varint(out, data.size());
    out.append(data);
  };
  struct PieceSpec {
    std::string_view piece;
    float score;
    std::uint32_t ptype;
  };
  auto add_piece = [&](std::string& out, PieceSpec spec) {
    std::string sub;
    bytes_field(sub, 1, spec.piece);
    tag(sub, 2, 5);  // fixed32
    std::uint32_t bits = 0;
    std::memcpy(&bits, &spec.score, 4);
    for (int i = 0; i < 4; ++i) {
      sub.push_back(static_cast<char>((bits >> (i * 8)) & 0xFFU));
    }
    tag(sub, 3, 0);
    varint(sub, spec.ptype);
    bytes_field(out, 1, sub);
  };

  std::string msg;
  add_piece(msg, {"<unk>", 0.0f, 2});
  add_piece(msg, {"<s>", 0.0f, 3});
  add_piece(msg, {"</s>", 0.0f, 3});
  add_piece(msg, {"\xE2\x96\x81", -2.0f, 1});
  add_piece(msg, {"a", -1.5f, 1});
  add_piece(msg, {"b", -1.5f, 1});
  add_piece(msg, {"ab", -0.5f, 1});
  add_piece(msg, {"\xE2\x96\x81"
                  "ab",
                  -0.2f, 1});
  if (byte_fallback) {
    for (std::uint32_t b = 0; b < 256; ++b) {
      char buf[8];
      std::snprintf(buf, sizeof(buf), "<0x%02X>", b);
      add_piece(msg, {buf, -10.0f, 6});
    }
  }
  // TrainerSpec (field 2)
  std::string trainer;
  tag(trainer, 3, 0);
  varint(trainer, model_type);
  tag(trainer, 35, 0);
  varint(trainer, byte_fallback ? 1 : 0);
  tag(trainer, 40, 0);
  varint(trainer, 0);  // unk
  tag(trainer, 41, 0);
  varint(trainer, 1);  // bos
  tag(trainer, 42, 0);
  varint(trainer, 2);  // eos
  bytes_field(msg, 2, trainer);

  // NormalizerSpec (field 3)
  std::string norm;
  tag(norm, 3, 0);
  varint(norm, 1);  // add_dummy_prefix = true
  tag(norm, 4, 0);
  varint(norm, 0);  // remove_extra_whitespaces = false
  bytes_field(msg, 3, norm);
  return msg;
}

TEST(TokenizerCompileTest,
     CompilesAtomicallyReusesBinaryAndRebuildsWhenCorrupt) {
  const testing::TempDir dir;
  auto store = ModelStore::open({.model_directory = dir.path(), .limits = {}});
  ASSERT_TRUE(store) << store.error().detail;

  auto handle = publish_assets(*store, "qwen3-unit",
                               {
                                   {.path = "tokenizer.json",
                                    .role = FileRole::kTokenizer,
                                    .content = make_qwen3_tokenizer_json()},
                                   {.path = "tokenizer_config.json",
                                    .role = FileRole::kTokenizer,
                                    .content = make_qwen3_tokenizer_config()},
                               });

  // Model embedding rows (512) > defined vocab (270).
  const ResolvedModel model = make_resolved_from_handle(
      handle, "qwen3", TokenizerSpec::Source::kTokenizerJson, 512, {0, 1}, {},
      std::nullopt, 265, {267, 265}, 1, "tokenizer_config.json:chat_template");

  // Lease-free inspection before compilation reports kMissing without creating
  // any files.
  const TokenizerReadiness before = inspect_compiled_tokenizer(*store, model);
  EXPECT_EQ(before.status, TokenizerReadiness::Status::kMissing);
  EXPECT_FALSE(before.asset.has_value());

  auto compiled1 = compile_tokenizer(*store, handle, model);
  ASSERT_TRUE(compiled1) << compiled1.error().detail;
  EXPECT_EQ(compiled1->defined_vocab_size, 270U);
  EXPECT_EQ(compiled1->model_vocab_size, 512U);
  EXPECT_GT(compiled1->resources.resident_mapped_bytes, 0U);
  EXPECT_TRUE(std::filesystem::exists(compiled1->path));

  struct stat st1{};
  ASSERT_EQ(::stat(compiled1->path.c_str(), &st1), 0);

  const TokenizerReadiness ready = inspect_compiled_tokenizer(*store, model);
  EXPECT_EQ(ready.status, TokenizerReadiness::Status::kReady);
  if (!ready.asset) {
    FAIL() << "expected ready asset";
    return;
  }
  EXPECT_EQ(ready.asset->derived_id, compiled1->derived_id);

  // Re-compiling reuses the exact published binary without rewriting (same
  // inode).
  auto compiled2 = compile_tokenizer(*store, handle, model);
  ASSERT_TRUE(compiled2) << compiled2.error().detail;
  struct stat st2{};
  ASSERT_EQ(::stat(compiled2->path.c_str(), &st2), 0);
  EXPECT_EQ(st1.st_ino, st2.st_ino);

  // Corrupting the derived binary is detected lease-free as kIncompatible, and
  // PreparedTokenizer::load() transparently rebuilds it locally.
  {
    std::ofstream out(compiled1->path, std::ios::binary | std::ios::trunc);
    out << "corrupt";
  }
  const TokenizerReadiness broken = inspect_compiled_tokenizer(*store, model);
  EXPECT_EQ(broken.status, TokenizerReadiness::Status::kIncompatible);

  auto loaded = PreparedTokenizer::load(*store, model);
  ASSERT_TRUE(loaded) << loaded.error().detail;
  EXPECT_EQ((*loaded)->defined_vocab_size(), 270U);
  EXPECT_EQ((*loaded)->model_vocab_size(), 512U);
  EXPECT_EQ(inspect_compiled_tokenizer(*store, model).status,
            TokenizerReadiness::Status::kReady);

  // Changing chat template produces a distinct derived identity.
  CompileTokenizerOptions override_opts;
  override_opts.chat_template_override =
      "<|im_start|>user\n{{ content }}<|im_end|>";
  const std::string id_override =
      compute_tokenizer_derived_id(model, override_opts);
  EXPECT_NE(id_override, compiled1->derived_id);
}

TEST(TokenizerCompileTest,
     CompatSelectionHasDistinctIdentityAndFailurePreservesSourceArtifact) {
  const testing::TempDir dir;
  auto store = ModelStore::open({.model_directory = dir.path(), .limits = {}});
  ASSERT_TRUE(store) << store.error().detail;

  // Primary is a minimal tiktoken.model; compat is a tokenizer.json.
  // Base64 of "a" = "YQ==", "b" = "Yg==", "ab" = "YWI=".
  std::string tiktoken_data;
  for (int b = 0; b < 256; ++b) {
    // Quick base64 for 1 byte.
    static constexpr char kB64[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    char enc[5];
    enc[0] = kB64[(b >> 2) & 0x3F];
    enc[1] = kB64[(b << 4) & 0x3F];
    enc[2] = '=';
    enc[3] = '=';
    enc[4] = '\0';
    tiktoken_data.append(enc);
    tiktoken_data.push_back(' ');
    tiktoken_data.append(std::to_string(b));
    tiktoken_data.push_back('\n');
  }
  tiktoken_data.append("YWI= 256\n");  // "ab"

  const std::string q4_cfg = R"({
    "tokenizer_class": "Qwen4Tokenizer",
    "pretokenize_regex": "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+",
    "added_tokens_decoder": {
      "257": {"content": "<|endoftext|>", "special": true},
      "258": {"content": "<|im_start|>", "special": true},
      "259": {"content": "<|im_end|>", "special": true},
      "260": {"content": "<think>", "special": true},
      "261": {"content": "</think>", "special": true},
      "262": {"content": "<tool_call>", "special": true},
      "263": {"content": "</tool_call>", "special": true}
    }
  })";

  auto handle =
      publish_assets(*store, "qwen4-compat",
                     {
                         {.path = "tiktoken.model",
                          .role = FileRole::kTokenizer,
                          .content = tiktoken_data},
                         {.path = "tokenizer_config.json",
                          .role = FileRole::kTokenizer,
                          .content = q4_cfg},
                         {.path = "tokenizer-compat/tokenizer.json",
                          .role = FileRole::kTokenizer,
                          .content = make_qwen3_tokenizer_json()},
                         {.path = "tokenizer-compat/tokenizer_config.json",
                          .role = FileRole::kTokenizer,
                          .content = make_qwen3_tokenizer_config()},
                     });

  const ResolvedModel model = make_resolved_from_handle(
      handle, "qwen4_moe", TokenizerSpec::Source::kTiktokenCustom, 300, {0, 1},
      {2, 3}, std::nullopt, 257, {259, 257}, std::nullopt, std::nullopt);

  auto primary = compile_tokenizer(*store, handle, model);
  ASSERT_TRUE(primary) << primary.error().detail;

  CompileTokenizerOptions compat_opts;
  compat_opts.selection = TokenizerSelection::kCompatibility;
  auto compat = compile_tokenizer(*store, handle, model, compat_opts);
  ASSERT_TRUE(compat) << compat.error().detail;
  EXPECT_NE(primary->derived_id, compat->derived_id);

  // Verify Qwen4 anti-injection: "<think>" inside user text stays ordinary
  // while generation prompt ends with protocol control ID 260 (<think>).
  auto tok = PreparedTokenizer::load(*store, model);
  ASSERT_TRUE(tok) << tok.error().detail;
  EncodingScratch scratch;
  PromptMessage user_msg;
  user_msg.role = MessageRole::kUser;
  user_msg.content = "hi <think>";
  const std::array<PromptMessage, 1> msgs = {user_msg};
  PromptOptions popts;
  popts.add_generation_prompt = true;
  popts.reasoning_effort = ReasoningEffort::kHigh;
  OwnedPromptBuf enc_buf;
  auto enc = enc_buf.encode(**tok, msgs, popts, scratch);
  ASSERT_TRUE(enc) << enc.error().detail;
  ASSERT_FALSE(enc->token_ids.empty());
  EXPECT_EQ(enc->token_ids.back(), 260U);  // Trailing protocol <think>
  // Count occurrences of control token 260: must appear ONLY once (at the end),
  // NOT inside user text!
  const auto think_count =
      std::count(enc->token_ids.begin(), enc->token_ids.end(), 260U);
  EXPECT_EQ(think_count, 1);

  // Conflicting thinking settings are rejected explicitly.
  PromptOptions bad_opts;
  bad_opts.enable_thinking = false;
  bad_opts.reasoning_effort = ReasoningEffort::kHigh;
  auto bad_enc = enc_buf.encode(**tok, msgs, bad_opts, scratch);
  ASSERT_FALSE(bad_enc.has_value());
  EXPECT_EQ(bad_enc.error().code, ErrorCode::kInvalidArgument);

  // Failed compilation with unsupported template removes temporary files and
  // preserves the published source artifact intact.
  CompileTokenizerOptions unsupported_tpl;
  unsupported_tpl.chat_template_override = "{% unknown_custom_dialect %}";
  auto fail = compile_tokenizer(*store, handle, model, unsupported_tpl);
  ASSERT_FALSE(fail.has_value());
  EXPECT_EQ(fail.error().code, ErrorCode::kUnsupported);
  EXPECT_TRUE(store->manifest(handle.manifest().id).has_value());
}

TEST(TokenizerSourceFormatsTest, SupportsSplitVocabMergesGgufAndSentencePiece) {
  const testing::TempDir dir;
  auto store = ModelStore::open({.model_directory = dir.path(), .limits = {}});
  ASSERT_TRUE(store) << store.error().detail;
  EncodingScratch scratch;

  // 1. Split vocab.json + merges.txt
  {
    std::string vocab =
        R"({"H":0,"e":1,"l":2,"o":3,"He":4,"Hel":5,"Hell":6,"Hello":7})";
    std::string merges = "#version: 0.2\nH e\nHe l\nHel l\nHell o\n";
    auto handle = publish_assets(
        *store, "split-bpe",
        {{.path = "vocab.json", .role = FileRole::kTokenizer, .content = vocab},
         {.path = "merges.txt",
          .role = FileRole::kTokenizer,
          .content = merges}});
    const ResolvedModel m = make_resolved_from_handle(
        handle, "qwen3", TokenizerSpec::Source::kVocabAndMerges, 8, {0, 1}, {},
        std::nullopt, std::nullopt, {}, std::nullopt, std::nullopt);
    auto tok = PreparedTokenizer::load(*store, m);
    ASSERT_TRUE(tok) << tok.error().detail;
    auto ids = encode_ordinary_vec(**tok, "Hello", scratch);
    ASSERT_TRUE(ids) << ids.error().detail;
    EXPECT_EQ(*ids, (std::vector<std::uint32_t>{7}));
    auto dec = decode_all_str(**tok, *ids);
    ASSERT_TRUE(dec);
    EXPECT_EQ(*dec, "Hello");
  }

  // 2. Embedded GGUF metadata (gpt2 BPE)
  {
    auto handle = publish_assets(*store, "gguf-tok",
                                 {{.path = "model.gguf",
                                   .role = FileRole::kWeights,
                                   .content = "stub"}});
    ResolvedModel m = make_resolved_from_handle(
        handle, "qwen3", TokenizerSpec::Source::kGgufMetadata, 8, {0}, {},
        std::nullopt, std::nullopt, {}, std::nullopt, std::nullopt);
    m.artifact.format = ContainerFormat::kGguf;
    m.tokenizer.model = "gpt2";
    MetadataValue::Array toks;
    for (const char* s : {"H", "e", "l", "o", "He", "Hel", "Hell", "Hello"}) {
      toks.push_back(MetadataValue{std::string(s)});
    }
    MetadataValue::Array merges;
    for (const char* s : {"H e", "He l", "Hel l", "Hell o"}) {
      merges.push_back(MetadataValue{std::string(s)});
    }
    m.artifact.metadata.push_back(
        MetadataEntry{.key = "tokenizer.ggml.model",
                      .value = MetadataValue{std::string("gpt2")},
                      .origin = MetadataEntry::Origin::kGgufKeyValue,
                      .file_index = 0});
    m.artifact.metadata.push_back(
        MetadataEntry{.key = "tokenizer.ggml.tokens",
                      .value = MetadataValue{std::move(toks)},
                      .origin = MetadataEntry::Origin::kGgufKeyValue,
                      .file_index = 0});
    m.artifact.metadata.push_back(
        MetadataEntry{.key = "tokenizer.ggml.merges",
                      .value = MetadataValue{std::move(merges)},
                      .origin = MetadataEntry::Origin::kGgufKeyValue,
                      .file_index = 0});
    auto tok = PreparedTokenizer::load(*store, m);
    ASSERT_TRUE(tok) << tok.error().detail;
    auto ids = encode_ordinary_vec(**tok, "Hello", scratch);
    ASSERT_TRUE(ids) << ids.error().detail;
    EXPECT_EQ(*ids, (std::vector<std::uint32_t>{7}));
  }

  // 3. SentencePiece Unigram (model_type=1) vs BPE (model_type=2) vs
  // unsupported WORD (model_type=3)
  {
    auto sp_uni_h =
        publish_assets(*store, "sp-unigram",
                       {{.path = "tokenizer.model",
                         .role = FileRole::kTokenizer,
                         .content = make_sentencepiece_proto(1, true)}});
    const ResolvedModel sp_uni_m = make_resolved_from_handle(
        sp_uni_h, "gemma4", TokenizerSpec::Source::kSentencePiece, 264, {0}, {},
        1, std::nullopt, {2}, std::nullopt, std::nullopt);
    auto tok_uni = PreparedTokenizer::load(*store, sp_uni_m);
    ASSERT_TRUE(tok_uni) << tok_uni.error().detail;
    auto ids = encode_ordinary_vec(**tok_uni, "ab", scratch);
    ASSERT_TRUE(ids) << ids.error().detail;
    EXPECT_EQ(*ids, (std::vector<std::uint32_t>{7}));  // "▁ab"
    auto dec = decode_all_str(**tok_uni, *ids);
    ASSERT_TRUE(dec);
    EXPECT_EQ(*dec, "ab");

    auto sp_bpe_h =
        publish_assets(*store, "sp-bpe",
                       {{.path = "tokenizer.model",
                         .role = FileRole::kTokenizer,
                         .content = make_sentencepiece_proto(2, true)}});
    const ResolvedModel sp_bpe_m = make_resolved_from_handle(
        sp_bpe_h, "gemma4", TokenizerSpec::Source::kSentencePiece, 264, {0}, {},
        1, std::nullopt, {2}, std::nullopt, std::nullopt);
    auto tok_bpe = PreparedTokenizer::load(*store, sp_bpe_m);
    ASSERT_TRUE(tok_bpe) << tok_bpe.error().detail;
    auto bpe_ids = encode_ordinary_vec(**tok_bpe, "ab", scratch);
    ASSERT_TRUE(bpe_ids) << bpe_ids.error().detail;
    EXPECT_EQ(*bpe_ids, (std::vector<std::uint32_t>{7}));

    auto sp_word_h =
        publish_assets(*store, "sp-word",
                       {{.path = "tokenizer.model",
                         .role = FileRole::kTokenizer,
                         .content = make_sentencepiece_proto(3, false)}});
    const ResolvedModel sp_word_m = make_resolved_from_handle(
        sp_word_h, "gemma4", TokenizerSpec::Source::kSentencePiece, 8, {0}, {},
        1, std::nullopt, {2}, std::nullopt, std::nullopt);
    auto tok_word = compile_tokenizer(*store, sp_word_h, sp_word_m);
    ASSERT_FALSE(tok_word.has_value());
    EXPECT_EQ(tok_word.error().code, ErrorCode::kUnsupported);
  }
}

TEST(DecodeStreamTest,
     HandlesUtf8BoundariesStopStringsSuppressionReplacementAndCancellation) {
  const testing::TempDir dir;
  auto store = ModelStore::open({.model_directory = dir.path(), .limits = {}});
  ASSERT_TRUE(store);

  auto handle = publish_assets(*store, "qwen3-decode",
                               {{.path = "tokenizer.json",
                                 .role = FileRole::kTokenizer,
                                 .content = make_qwen3_tokenizer_json()},
                                {.path = "tokenizer_config.json",
                                 .role = FileRole::kTokenizer,
                                 .content = make_qwen3_tokenizer_config()}});
  const ResolvedModel model = make_resolved_from_handle(
      handle, "qwen3", TokenizerSpec::Source::kTokenizerJson, 512, {0, 1}, {},
      std::nullopt, 265, {267, 265}, 1, "tokenizer_config.json:chat_template");
  auto tok = PreparedTokenizer::load(*store, model);
  ASSERT_TRUE(tok) << tok.error().detail;

  std::array<char, 256> out_buf{};
  // 1. Multi-ID 4-byte UTF-8 emoji 🫠 (F0 9F AB A0) split across single-byte
  // tokens: holds incomplete bytes until the 4th byte arrives.
  {
    auto stream = (*tok)->create_decode_stream();
    ASSERT_TRUE(stream->reset());
    const std::vector<std::uint32_t> emoji_bytes = {0xF0, 0x9F, 0xAB, 0xA0};
    for (std::size_t i = 0; i < 3; ++i) {
      auto step = stream->advance(emoji_bytes[i], out_buf);
      ASSERT_TRUE(step) << step.error().detail;
      EXPECT_TRUE(step->emitted_text.empty());
    }
    auto last = stream->advance(emoji_bytes[3], out_buf);
    ASSERT_TRUE(last);
    EXPECT_EQ(last->emitted_text, "🫠");
    auto tail = stream->finalize(TerminationReason::kEosToken, out_buf);
    ASSERT_TRUE(tail);
    EXPECT_EQ(*tail, 0U);
  }

  // 2. Stop string split across tokens ("E" + "N" + "D") + trailing text in
  // same fragment suppressed cleanly.
  {
    const std::array<std::string_view, 1> stops{"END"};
    auto stream = (*tok)->create_decode_stream();
    ASSERT_TRUE(stream->reset(DecodeStreamOptions{.stop_strings = stops}));
    std::string visible;
    auto s1 = stream->advance(259, out_buf);  // "Hello"
    ASSERT_TRUE(s1);
    visible.append(s1->emitted_text);
    EXPECT_EQ(visible, "Hello");

    auto s2 = stream->advance(260, out_buf);  // "EN" -> held as stop prefix!
    ASSERT_TRUE(s2);
    EXPECT_TRUE(s2->emitted_text.empty());
    EXPECT_FALSE(s2->stopped_by_text);

    auto s3 = stream->advance(static_cast<std::uint32_t>('D'),
                              out_buf);  // completes END
    ASSERT_TRUE(s3);
    EXPECT_TRUE(s3->stopped_by_text);
    EXPECT_EQ(s3->matched_stop_string, "END");
    EXPECT_TRUE(s3->emitted_text.empty());
  }

  // 3. False stop-string prefix ("EN") flushes on normal EOS/limit, discarded
  // on cancel.
  {
    const std::array<std::string_view, 1> stops{"END"};
    auto s_eos = (*tok)->create_decode_stream();
    ASSERT_TRUE(s_eos->reset(DecodeStreamOptions{.stop_strings = stops}));
    ASSERT_TRUE(s_eos->advance(260, out_buf));  // "EN" held
    auto tail = s_eos->finalize(TerminationReason::kTokenLimit, out_buf);
    ASSERT_TRUE(tail);
    EXPECT_EQ(std::string_view(out_buf.data(), *tail), "EN");

    auto s_cancel = (*tok)->create_decode_stream();
    ASSERT_TRUE(s_cancel->reset(DecodeStreamOptions{.stop_strings = stops}));
    ASSERT_TRUE(s_cancel->advance(260, out_buf));  // "EN" held
    auto ctail = s_cancel->finalize(TerminationReason::kCancelled, out_buf);
    ASSERT_TRUE(ctail);
    EXPECT_EQ(*ctail, 0U);
  }

  // 4. Incomplete trailing UTF-8 at EOS: U+FFFD under kReplace, kMalformed
  // under kError, empty on cancel.
  {
    auto s_rep = (*tok)->create_decode_stream();
    DecodeStreamOptions rep_opts;
    rep_opts.incomplete_tail_policy = InvalidUtf8Policy::kReplace;
    ASSERT_TRUE(s_rep->reset(rep_opts));
    ASSERT_TRUE(s_rep->advance(0xF0, out_buf));
    ASSERT_TRUE(s_rep->advance(0x9F, out_buf));
    auto tail = s_rep->finalize(TerminationReason::kEosToken, out_buf);
    ASSERT_TRUE(tail);
    EXPECT_EQ(std::string_view(out_buf.data(), *tail), "\xEF\xBF\xBD");

    auto s_err = (*tok)->create_decode_stream();
    DecodeStreamOptions err_opts;
    err_opts.incomplete_tail_policy = InvalidUtf8Policy::kError;
    ASSERT_TRUE(s_err->reset(err_opts));
    ASSERT_TRUE(s_err->advance(0xF0, out_buf));
    auto etail = s_err->finalize(TerminationReason::kEosToken, out_buf);
    ASSERT_FALSE(etail.has_value());
    EXPECT_EQ(etail.error().code, ErrorCode::kMalformed);
  }

  // 5. Out-of-range ID (>= defined_vocab_size) rejected; undersized caller
  // output buffer rejected with kLimitExceeded.
  {
    auto stream = (*tok)->create_decode_stream();
    ASSERT_TRUE(stream->reset());
    auto bad_id = stream->advance(400, out_buf);  // < 512 but >= 270!
    ASSERT_FALSE(bad_id.has_value());
    EXPECT_EQ(bad_id.error().code, ErrorCode::kInvalidArgument);

    std::array<char, 4> tiny_buf{};
    auto overflow = stream->advance(259, tiny_buf);  // "Hello" (5B > 4B)
    ASSERT_FALSE(overflow.has_value());
    EXPECT_EQ(overflow.error().code, ErrorCode::kLimitExceeded);
  }
}

TEST(TokenizerMultiTurnTest,
     IncrementalEncodingMatchesFreshEncodeAndHandlesConcurrentPool) {
  const testing::TempDir dir;
  auto store = ModelStore::open({.model_directory = dir.path(), .limits = {}});
  ASSERT_TRUE(store);
  auto handle = publish_assets(*store, "qwen3-mt",
                               {{.path = "tokenizer.json",
                                 .role = FileRole::kTokenizer,
                                 .content = make_qwen3_tokenizer_json()},
                                {.path = "tokenizer_config.json",
                                 .role = FileRole::kTokenizer,
                                 .content = make_qwen3_tokenizer_config()}});
  const ResolvedModel model = make_resolved_from_handle(
      handle, "qwen3", TokenizerSpec::Source::kTokenizerJson, 512, {0, 1}, {},
      std::nullopt, 265, {267, 265}, 1, "tokenizer_config.json:chat_template");
  auto tok = PreparedTokenizer::load(*store, model);
  ASSERT_TRUE(tok) << tok.error().detail;

  EncodingScratch scratch;
  PromptOptions opts;
  opts.add_generation_prompt = true;
  opts.enable_thinking = true;

  auto make_msg = [](MessageRole role, std::string_view content,
                     std::optional<std::string_view> reasoning = std::nullopt) {
    PromptMessage m;
    m.role = role;
    m.content = content;
    m.reasoning_content = reasoning;
    return m;
  };
  const std::vector<PromptMessage> turn1 = {
      make_msg(MessageRole::kSystem, "Hello"),
      make_msg(MessageRole::kUser, "a"),
  };
  OwnedPromptBuf buf1;
  auto enc1 = buf1.encode(**tok, turn1, opts, scratch);
  ASSERT_TRUE(enc1) << enc1.error().detail;

  const std::vector<PromptMessage> turn2 = {
      make_msg(MessageRole::kSystem, "Hello"),
      make_msg(MessageRole::kUser, "a"),
      make_msg(MessageRole::kAssistant, "b", "thought"),
      make_msg(MessageRole::kUser, "c"),
  };
  OwnedPromptBuf buf_inc2;
  auto inc2 = buf_inc2.encode(**tok, turn2, opts, scratch, &*enc1);
  ASSERT_TRUE(inc2) << inc2.error().detail;
  OwnedPromptBuf buf_fresh2;
  auto fresh2 = buf_fresh2.encode(**tok, turn2, opts, scratch, nullptr);
  ASSERT_TRUE(fresh2) << fresh2.error().detail;
  EXPECT_TRUE(std::ranges::equal(inc2->token_ids, fresh2->token_ids));
  EXPECT_TRUE(inc2->reused_segments);
  EXPECT_EQ(inc2->reused_prefix_tokens, enc1->token_ids.size());

  // Concurrent encoding through bounded EncodingScratchPool.
  EncodingScratchPool pool(EncodingScratchPool::Config{.max_concurrent = 2});
  EXPECT_EQ(pool.available(), 2U);
  std::atomic<int> ok_count{0};
  std::vector<std::jthread> threads;
  threads.reserve(4);
  for (int t = 0; t < 4; ++t) {
    threads.emplace_back([&] {
      for (int i = 0; i < 10; ++i) {
        auto lease = pool.acquire();
        ASSERT_TRUE(lease.has_value());
        auto ids = encode_ordinary_vec(**tok, "Hello 🫠", **lease);
        ASSERT_TRUE(ids.has_value());
        auto dec = decode_all_str(**tok, *ids);
        ASSERT_TRUE(dec.has_value());
        EXPECT_EQ(*dec, "Hello 🫠");
        ++ok_count;
      }
    });
  }
  threads.clear();
  EXPECT_EQ(ok_count.load(), 40);
  EXPECT_EQ(pool.available(), 2U);
}

TEST(TokenizerPlannerIntegrationTest,
     PlannerAccountsForMappedTablesOnceAndPerWorkerStateBeforeMapping) {
  // Minimal fake execution implementation to verify host overhead accounting.
  class MinimalExec final : public runtime::ExecutionImplementation {
   public:
    std::string_view id() const override { return "test-exec"; }
    std::uint32_t version() const override { return 1; }
    Result<runtime::ExecutionRequirements> requirements(
        const ResolvedModel& /*model*/,
        const runtime::DeviceCapabilities& /*device*/) const override {
      runtime::ExecutionRequirements req;
      req.host_overhead_bytes = 1024;
      return req;
    }
    Result<std::uint64_t> scratch_bytes(
        const ResolvedModel& /*model*/,
        const runtime::ShapeEnvelope& /*shape*/) const override {
      return 4096;
    }
    Result<void> transform(const ResolvedModel&,
                           const runtime::TransformOutputSpec&,
                           std::span<const runtime::NamedInputView>,
                           std::span<std::byte>) const override {
      return {};
    }
  };

  ResolvedModel model;
  model.artifact.manifest.id.hex = std::string(64, 'a');
  model.artifact.tensors = models::TensorSet{};
  model.family = "qwen3";
  model.max_context = 1024;

  runtime::DeviceCapabilities dev;
  dev.name = "TestGPU";
  dev.registry_id = 1;
  dev.apple_families = {9};
  dev.unified_memory = true;
  dev.max_buffer_length = 1ULL << 30U;
  dev.recommended_max_working_set = 1ULL << 30U;
  dev.page_size = 16384;
  runtime::ExecutionRegistry reg;
  reg.add(std::make_shared<MinimalExec>());
  const runtime::ReservationLedger ledger(1ULL << 30U);

  const TokenizerResourceRequirements tok_req{
      .resident_mapped_bytes = 10ULL << 20U,
      .runtime_binding_bytes = 1ULL << 20U,
      .scratch_bytes_per_encode = 512ULL << 10U,
      .decoder_bytes_per_stream = 64ULL << 10U};

  const auto a1 = runtime::assess(
      model, dev, reg,
      runtime::WorkloadSettings{.cache_budget_bytes = 64ULL << 20U,
                                .worker_limit = 1,
                                .max_context_tokens = 1024,
                                .max_batch_tokens = 64,
                                .max_in_flight_requests = 4},
      ledger, tok_req);
  ASSERT_EQ(a1.status, runtime::Assessment::Status::kEligible);
  if (!a1.plan || !a1.estimate) {
    FAIL() << "expected eligible plan and estimate";
    return;
  }
  EXPECT_EQ(a1.plan->tokenizer_resources(), tok_req);

  const auto a4 = runtime::assess(
      model, dev, reg,
      runtime::WorkloadSettings{.cache_budget_bytes = 64ULL << 20U,
                                .worker_limit = 4,
                                .max_context_tokens = 1024,
                                .max_batch_tokens = 64,
                                .max_in_flight_requests = 8},
      ledger, tok_req);
  ASSERT_EQ(a4.status, runtime::Assessment::Status::kEligible);
  if (!a4.plan || !a4.estimate) {
    FAIL() << "expected plan and estimate for 4 workers";
    return;
  }

  // Workers share the resident tokenizer tables and runtime bindings.
  const auto& r1 = a1.plan->host_storage_requirements();
  const auto& r4 = a4.plan->host_storage_requirements();
  EXPECT_EQ(r1.tokenizer_resident_bytes, tok_req.resident_mapped_bytes);
  EXPECT_EQ(r4.tokenizer_resident_bytes, tok_req.resident_mapped_bytes);
  EXPECT_EQ(r1.tokenizer_runtime_binding_bytes, tok_req.runtime_binding_bytes);
  EXPECT_EQ(r4.tokenizer_runtime_binding_bytes, tok_req.runtime_binding_bytes);
  // Per-worker scratch and decoder pools scale linearly (4x for 4 workers vs
  // 1 worker), each backing at least the tokenizer's declared per-encode /
  // per-stream requirement.
  EXPECT_GE(r1.worker_decoder_bytes, tok_req.decoder_bytes_per_stream);
  EXPECT_EQ(r4.worker_decoder_bytes, 4ULL * r1.worker_decoder_bytes);
  EXPECT_GE(r1.scratch_pool_bytes, tok_req.scratch_bytes_per_encode);
  EXPECT_EQ(r4.scratch_pool_bytes, 4ULL * r1.scratch_pool_bytes);
  // The second configuration reserves four additional request slots.
  EXPECT_GE(r4.request_pool_bytes,
            r1.request_pool_bytes + 4ULL * r1.request_slot_bytes);
  EXPECT_EQ(a1.estimate->host_overhead_bytes, 1024U + r1.total_host_bytes);
  EXPECT_EQ(a4.estimate->host_overhead_bytes, 1024U + r4.total_host_bytes);
  ASSERT_GE(a4.estimate->host_overhead_bytes, a1.estimate->host_overhead_bytes);
  const std::uint64_t worker_delta =
      a4.estimate->host_overhead_bytes - a1.estimate->host_overhead_bytes;
  // Delta includes 3 extra workers' scratch + decoder + 4 extra request slots
  // while NEVER re-multiplying the 10 MiB resident tokenizer tables.
  EXPECT_GE(worker_delta, 3ULL * (tok_req.scratch_bytes_per_encode +
                                  tok_req.decoder_bytes_per_stream) +
                              4ULL * r1.request_slot_bytes);
  EXPECT_LT(worker_delta, tok_req.resident_mapped_bytes);

  // Tight ledger rejects when tokenizer host overhead pushes peak over budget.
  const runtime::ReservationLedger tiny_ledger(5ULL << 20U);
  const auto tight = runtime::assess(
      model, dev, reg,
      runtime::WorkloadSettings{.cache_budget_bytes = 1ULL << 20U,
                                .worker_limit = 1,
                                .max_context_tokens = 1024,
                                .max_batch_tokens = 64},
      tiny_ledger, tok_req);
  EXPECT_EQ(tight.status, runtime::Assessment::Status::kIneligible);
}

TEST(TokenizerCatalogOrchestrationTest,
     CatalogIsLeaseFreeAndPrepareAcquiredCompilesOrPreservesOnCancel) {
  const testing::TempDir dir;
  auto store = ModelStore::open({.model_directory = dir.path(), .limits = {}});
  ASSERT_TRUE(store);

  testing::Qwen3Shape shape;
  shape.vocabulary = 300;
  shape.include_tokenizer = false;
  auto pkg_files = testing::qwen3_safetensors(shape);
  std::vector<NamedAsset> assets;
  for (const auto& f : pkg_files) {
    FileRole role = FileRole::kConfig;
    if (f.path == "model.safetensors") {
      role = FileRole::kWeights;
    } else if (f.path == "generation_config.json") {
      role = FileRole::kGenerationConfig;
    }
    assets.push_back(NamedAsset{
        .path = f.path,
        .role = role,
        .content = std::string(reinterpret_cast<const char*>(f.bytes.data()),
                               f.bytes.size())});
  }
  assets.push_back(NamedAsset{.path = "tokenizer.json",
                              .role = FileRole::kTokenizer,
                              .content = make_qwen3_tokenizer_json()});
  assets.push_back(NamedAsset{.path = "tokenizer_config.json",
                              .role = FileRole::kTokenizer,
                              .content = make_qwen3_tokenizer_config()});

  auto handle = publish_assets(*store, "qwen3-orch", assets);
  const auto id = handle.manifest().id;
  const ModelCatalog catalog(*store, AdapterRegistry::default_adapters(),
                             ParseLimits{});

  // 1. Listing before compilation reports kMissing and does NOT compile.
  auto listed_before = catalog.entries(std::stop_token{});
  ASSERT_TRUE(listed_before);
  ASSERT_EQ(listed_before->size(), 1U);
  const auto& before_entry = (*listed_before)[0];
  if (!before_entry.resolution || !before_entry.tokenizer) {
    FAIL() << "expected resolution and tokenizer readiness";
    return;
  }
  ASSERT_TRUE(before_entry.resolution->has_value());
  EXPECT_EQ(before_entry.tokenizer->status,
            TokenizerReadiness::Status::kMissing);

  // 2. Cancelled post-acquisition compilation fails with kCancelled while
  // keeping the published artifact intact.
  std::stop_source cancel_src;
  cancel_src.request_stop();
  auto cancelled = models::prepare_acquired_artifact(*store, catalog, handle,
                                                     cancel_src.get_token());
  ASSERT_TRUE(cancelled);
  if (!cancelled->tokenizer) {
    FAIL() << "expected tokenizer result on cancel";
    return;
  }
  ASSERT_FALSE(cancelled->tokenizer->has_value());
  EXPECT_EQ(cancelled->tokenizer->error().code, ErrorCode::kCancelled);
  EXPECT_TRUE(store->manifest(id).has_value());

  // 3. Normal post-acquisition orchestration compiles the tokenizer.
  auto ok = models::prepare_acquired_artifact(*store, catalog, handle);
  ASSERT_TRUE(ok);
  if (!ok->tokenizer) {
    FAIL() << "expected tokenizer compilation outcome";
    return;
  }
  ASSERT_TRUE(ok->tokenizer->has_value()) << ok->tokenizer->error().detail;

  // 4. Catalog now reports kReady, and holds NO lease so store->remove()
  // succeeds immediately once our local handle is released.
  auto listed_after = catalog.entries(std::stop_token{});
  ASSERT_TRUE(listed_after);
  ASSERT_EQ(listed_after->size(), 1U);
  const auto& after_entry = (*listed_after)[0];
  if (!after_entry.tokenizer) {
    FAIL() << "expected tokenizer readiness after compile";
    return;
  }
  EXPECT_EQ(after_entry.tokenizer->status, TokenizerReadiness::Status::kReady);
  {
    const auto released = std::move(handle);
  }
  auto removed = store->remove(id, std::stop_token{});
  EXPECT_TRUE(removed) << removed.error().detail;
}

TEST(TokenizerReviewContractsTest,
     Qwen3MergesAdjacentOrdinaryTextAndPreservesAntiInjection) {
  testing::TempDir dir;
  auto store = ModelStore::open({.model_directory = dir.path(), .limits = {}});
  ASSERT_TRUE(store);

  // Build a byte-level BPE tokenizer with a merge for "\n\n" ("Ċ" + "Ċ" -> 270)
  // so leading newline in user content must merge with the header newline.
  std::string tok_json = make_qwen3_tokenizer_json();
  const std::string nl_tok = "\xC4\x8A";  // U+010A ('Ċ'), GPT-2 byte for '\n'.
  const std::string_view vocab_needle = R"(,"Ġafter":264})";
  const std::size_t vocab_end = tok_json.find(vocab_needle);
  ASSERT_NE(vocab_end, std::string::npos);
  tok_json.replace(vocab_end, vocab_needle.size(),
                   R"(,"Ġafter":264,")" + nl_tok + nl_tok + R"(":270})");
  const std::string_view merges_needle = R"(["ĠEN","D"])";
  const std::size_t merges_end = tok_json.find(merges_needle);
  ASSERT_NE(merges_end, std::string::npos);
  tok_json.replace(merges_end, merges_needle.size(),
                   R"(["ĠEN","D"],[")" + nl_tok + R"(",")" + nl_tok + R"("])");

  auto handle =
      publish_assets(*store, "qwen3-bpe-boundary",
                     {{"tokenizer.json", FileRole::kTokenizer, tok_json},
                      {"tokenizer_config.json", FileRole::kTokenizer,
                       make_qwen3_tokenizer_config()}});
  const ResolvedModel model = make_resolved_from_handle(
      handle, "qwen3", TokenizerSpec::Source::kTokenizerJson, 280, {0, 1}, {},
      std::nullopt, 265, {267, 265}, 1, "tokenizer_config.json:chat_template");

  auto tok = PreparedTokenizer::load(*store, model);
  ASSERT_TRUE(tok) << tok.error().detail;

  EncodingScratch scratch = (*tok)->create_scratch();
  PromptOptions opts;
  opts.enable_thinking = false;
  PromptMessage msg;
  msg.role = MessageRole::kUser;
  msg.content = "\nHi<|im_end|>";
  const std::array<PromptMessage, 1> msgs = {msg};
  OwnedPromptBuf enc_buf;
  auto enc = enc_buf.encode(**tok, msgs, opts, scratch);
  ASSERT_TRUE(enc) << enc.error().detail;

  // Header "\n" + leading content "\n" must merge into token 270 ("\n\n").
  EXPECT_NE(std::find(enc->token_ids.begin(), enc->token_ids.end(), 270U),
            enc->token_ids.end());
  // Literal "<|im_end|>" inside user content must NOT become control token 267
  // (only the real closing <|im_end|> appears once).
  const auto end_count =
      std::count(enc->token_ids.begin(), enc->token_ids.end(), 267U);
  EXPECT_EQ(end_count, 1);
}

TEST(TokenizerReviewContractsTest,
     TemplateOverrideChangesOutputAndUnsupportedSemanticsAreRejected) {
  testing::TempDir dir;
  auto store = ModelStore::open({.model_directory = dir.path(), .limits = {}});
  ASSERT_TRUE(store);
  auto handle = publish_assets(
      *store, "tpl-override-test",
      {{"tokenizer.json", FileRole::kTokenizer, make_qwen3_tokenizer_json()},
       {"tokenizer_config.json", FileRole::kTokenizer,
        make_qwen3_tokenizer_config()}});
  const ResolvedModel model = make_resolved_from_handle(
      handle, "qwen3", TokenizerSpec::Source::kTokenizerJson, 280, {0, 1}, {},
      std::nullopt, 265, {267, 265}, 1, "tokenizer_config.json:chat_template");

  auto base_tok = PreparedTokenizer::load(*store, model);
  ASSERT_TRUE(base_tok) << base_tok.error().detail;

  // Supported custom ChatML override with a custom generation suffix must
  // actually emit that suffix in the encoded prompt.
  CompileTokenizerOptions custom_opts;
  custom_opts.chat_template_override =
      R"tpl({% for message in messages %}{{ '<|im_start|>' + message.role + '\n' + message.content + '<|im_end|>\n' }}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\nReply in JSON: ' }}{% endif %})tpl";
  auto alt_tok = PreparedTokenizer::load(*store, model, custom_opts);
  ASSERT_TRUE(alt_tok) << alt_tok.error().detail;
  EXPECT_NE((*alt_tok)->derived_id(), (*base_tok)->derived_id());

  EncodingScratch scratch = (*alt_tok)->create_scratch();
  PromptMessage hello_msg;
  hello_msg.role = MessageRole::kUser;
  hello_msg.content = "Hello";
  const std::array<PromptMessage, 1> msgs = {hello_msg};
  OwnedPromptBuf base_buf;
  OwnedPromptBuf alt_buf;
  auto base_enc = base_buf.encode(**base_tok, msgs, {}, scratch);
  auto alt_enc = alt_buf.encode(**alt_tok, msgs, {}, scratch);
  ASSERT_TRUE(base_enc);
  ASSERT_TRUE(alt_enc);
  EXPECT_FALSE(std::ranges::equal(base_enc->token_ids, alt_enc->token_ids));
  auto decoded = decode_all_str(**alt_tok, alt_enc->token_ids);
  ASSERT_TRUE(decoded);
  EXPECT_NE(decoded->find("Reply in JSON: "), std::string::npos);

  // Unsupported Jinja filters or modified canonical profiles must fail
  // explicitly with ErrorCode::kUnsupported rather than silently ignoring them.
  CompileTokenizerOptions bad_filter;
  bad_filter.chat_template_override =
      "{% for m in messages %}<|im_start|>{{ m.role }}\n"
      "{{ m.content | upper }}<|im_end|>\n{% endfor %}";
  auto bad_res = compile_tokenizer(*store, handle, model, bad_filter);
  ASSERT_FALSE(bad_res.has_value());
  EXPECT_EQ(bad_res.error().code, ErrorCode::kUnsupported);

  CompileTokenizerOptions bad_qwen3;
  bad_qwen3.chat_template_override =
      R"tpl({{- '<|im_start|>system\nReply in JSON.<|im_end|>\n' }}
You are provided with function signatures within <tools></tools> XML tags:
{{ ns.last_query_index }}
{%- if add_generation_prompt %}{{- '<|im_start|>assistant\n' }}
{%- if enable_thinking is defined and enable_thinking is false %}
{{- '<think>\n\n</think>\n\n' }}{%- endif %}{%- endif %})tpl";
  auto bad_res2 = compile_tokenizer(*store, handle, model, bad_qwen3);
  ASSERT_FALSE(bad_res2.has_value());
  EXPECT_EQ(bad_res2.error().code, ErrorCode::kUnsupported);
}

TEST(TokenizerReviewContractsTest,
     Gemma4FormatsToolDeclarationsCallsResponsesAndRejectsInvalidInputs) {
  testing::TempDir dir;
  auto store = ModelStore::open({.model_directory = dir.path(), .limits = {}});
  ASSERT_TRUE(store);

  // Minimal Gemma 4 BPE tokenizer with all required Gemma 4 control tokens.
  std::string tok_json = R"({
  "version": "1.0",
  "added_tokens": [
    {"id": 0, "content": "<pad>", "special": true},
    {"id": 1, "content": "<eos>", "special": true},
    {"id": 2, "content": "<bos>", "special": true},
    {"id": 3, "content": "<unk>", "special": true},
    {"id": 4, "content": "<|turn>", "special": true},
    {"id": 5, "content": "<turn|>", "special": true},
    {"id": 6, "content": "<|channel>", "special": true},
    {"id": 7, "content": "<channel|>", "special": true},
    {"id": 8, "content": "<|think|>", "special": true},
    {"id": 9, "content": "<|tool>", "special": true},
    {"id": 10, "content": "<tool|>", "special": true},
    {"id": 11, "content": "<|tool_call>", "special": true},
    {"id": 12, "content": "<tool_call|>", "special": true},
    {"id": 13, "content": "<|tool_response>", "special": true},
    {"id": 14, "content": "<tool_response|>", "special": true},
    {"id": 15, "content": "<|\"|>", "special": true}
  ],
  "normalizer": {"type": "Replace", "pattern": {"String": " "}, "content": "▁"},
  "pre_tokenizer": {"type": "Split", "pattern": {"String": " "}, "behavior": "MergedWithPrevious", "invert": false},
  "decoder": {"type": "Sequence", "decoders": [
    {"type": "Replace", "pattern": {"String": "▁"}, "content": " "},
    {"type": "ByteFallback"}
  ]},
  "model": {
    "type": "BPE",
    "byte_fallback": true,
    "vocab": {
      "<pad>":0,"<eos>":1,"<bos>":2,"<unk>":3,
      "<|turn>":4,"<turn|>":5,"<|channel>":6,"<channel|>":7,"<|think|>":8,
      "<|tool>":9,"<tool|>":10,"<|tool_call>":11,"<tool_call|>":12,
      "<|tool_response>":13,"<tool_response|>":14,"<|\"|>":15,"▁":16)";
  std::uint32_t next_id = 17;
  for (std::uint32_t b = 0; b < 256; ++b) {
    char hex[16];
    std::snprintf(hex, sizeof(hex), "<0x%02X>", b);
    tok_json.append(",\"" + std::string(hex) +
                    "\":" + std::to_string(next_id++));
  }
  for (int ch = 33; ch <= 126; ++ch) {
    std::string s;
    if (ch == '\\' || ch == '"') {
      s.push_back('\\');
    }
    s.push_back(static_cast<char>(ch));
    tok_json.append(",\"");
    tok_json.append(s);
    tok_json.append("\":");
    tok_json.append(std::to_string(next_id++));
  }
  tok_json.append(",\"\\n\":" + std::to_string(next_id++));
  tok_json.append(R"(},"merges":[]}})");

  const std::string gemma4_tpl = "{% include 'metallm/gemma4' %}";
  auto handle = publish_assets(
      *store, "gemma4-tools-test",
      {{"tokenizer.json", FileRole::kTokenizer, tok_json},
       {"chat_template.jinja", FileRole::kPromptTemplate, gemma4_tpl}});
  const ResolvedModel model = make_resolved_from_handle(
      handle, "gemma4_moe", TokenizerSpec::Source::kTokenizerJson, next_id, {0},
      {}, 2, 0, {1, 5}, 1, std::nullopt);

  auto tok = PreparedTokenizer::load(*store, model);
  ASSERT_TRUE(tok) << tok.error().detail;

  EncodingScratch scratch = (*tok)->create_scratch();
  const std::array<ToolDefinition, 1> tools = {ToolDefinition{
      .name = "get_build",
      .description = "Get build status",
      .parameters_json =
          R"({"type":"object","properties":{"branch":{"type":"string","description":"Git branch"},"a_id":{"type":"integer"}},"required":["branch"]})",
      .raw_json = {}}};
  PromptOptions opts;
  opts.tools = tools;

  PromptMessage u_msg;
  u_msg.role = MessageRole::kUser;
  u_msg.content = "What is the build status?";
  const std::array<ToolCall, 1> good_calls = {
      ToolCall{.id = "c1",
               .name = "get_build",
               .arguments_json = R"({"z":"main","a":42})"}};
  PromptMessage a_msg;
  a_msg.role = MessageRole::kAssistant;
  a_msg.tool_calls = good_calls;
  PromptMessage t_msg;
  t_msg.role = MessageRole::kTool;
  t_msg.content = "passed";
  t_msg.tool_call_id = "c1";
  t_msg.name = "get_build";
  const std::vector<PromptMessage> passed_msgs = {u_msg, a_msg, t_msg};
  OwnedPromptBuf passed_buf;
  auto passed_enc = passed_buf.encode(**tok, passed_msgs, opts, scratch);
  ASSERT_TRUE(passed_enc) << passed_enc.error().detail;
  auto passed_text = decode_all_str(**tok, passed_enc->token_ids);
  ASSERT_TRUE(passed_text);
  // Tool declaration sorted keys & uppercased types.
  EXPECT_NE(passed_text->find(
                "<|tool>declaration:get_build{description:<|\"|>Get build "
                "status<|\"|>,parameters:{properties:{a_id:{type:<|\"|>INTEGER"
                "<|\"|>},branch:{description:<|\"|>Git branch<|\"|>,type:"
                "<|\"|>STRING<|\"|>}},required:[<|\"|>branch<|\"|>],type:"
                "<|\"|>OBJECT<|\"|>}}<tool|>"),
            std::string::npos);
  // Tool call arguments sorted alphabetically (a before z) and tool response
  // preserved.
  EXPECT_NE(
      passed_text->find(
          "<|tool_call>call:get_build{a:42,z:<|\"|>main<|\"|>}<tool_call|>"
          "<|tool_response>response:get_build{value:<|\"|>passed<|\"|>}"
          "<tool_response|>"),
      std::string::npos);

  auto failed_msgs = passed_msgs;
  failed_msgs[2].content = "failed";
  OwnedPromptBuf failed_buf;
  auto failed_enc = failed_buf.encode(**tok, failed_msgs, opts, scratch);
  ASSERT_TRUE(failed_enc) << failed_enc.error().detail;
  EXPECT_FALSE(
      std::ranges::equal(passed_enc->token_ids, failed_enc->token_ids));

  // Non-object tool arguments must be rejected explicitly.
  const std::array<ToolCall, 1> bad_calls = {ToolCall{
      .id = "c1", .name = "get_build", .arguments_json = R"("not-an-object")"}};
  auto bad_args_msgs = passed_msgs;
  bad_args_msgs[1].tool_calls = bad_calls;
  OwnedPromptBuf bad_buf;
  auto bad_args = bad_buf.encode(**tok, bad_args_msgs, opts, scratch);
  ASSERT_FALSE(bad_args.has_value());
  EXPECT_EQ(bad_args.error().code, ErrorCode::kInvalidArgument);

  // Orphan tool response not preceded by assistant tool_calls must be rejected.
  PromptMessage orphan_u;
  orphan_u.role = MessageRole::kUser;
  orphan_u.content = "hi";
  PromptMessage orphan_t;
  orphan_t.role = MessageRole::kTool;
  orphan_t.content = "orphan";
  const std::vector<PromptMessage> orphan_tool = {orphan_u, orphan_t};
  auto orphan_res = bad_buf.encode(**tok, orphan_tool, opts, scratch);
  ASSERT_FALSE(orphan_res.has_value());
  EXPECT_EQ(orphan_res.error().code, ErrorCode::kInvalidArgument);
}

TEST(TokenizerReviewContractsTest,
     ScratchResourceContractAndIncrementalAppendMatchFreshEncode) {
  testing::TempDir dir;
  auto store = ModelStore::open({.model_directory = dir.path(), .limits = {}});
  ASSERT_TRUE(store);
  auto handle = publish_assets(
      *store, "scratch-and-append",
      {{"tokenizer.json", FileRole::kTokenizer, make_qwen3_tokenizer_json()},
       {"tokenizer_config.json", FileRole::kTokenizer,
        make_qwen3_tokenizer_config()}});
  const ResolvedModel model = make_resolved_from_handle(
      handle, "qwen3", TokenizerSpec::Source::kTokenizerJson, 280, {0, 1}, {},
      std::nullopt, 265, {267, 265}, 1, "tokenizer_config.json:chat_template");

  auto tok = PreparedTokenizer::load(*store, model);
  ASSERT_TRUE(tok) << tok.error().detail;

  // 1. Scratch created from tokenizer matches advertised resource budget and
  // enforces strict capacity bounds.
  EncodingScratch scratch = (*tok)->create_scratch();
  EXPECT_EQ(scratch.max_scratch_bytes(),
            (*tok)->resources().scratch_bytes_per_encode);
  std::string code;
  for (int i = 0; i < 500; ++i) {
    code.append("Hello and after END\n");
  }
  auto big_enc = encode_ordinary_vec(**tok, code, scratch);
  ASSERT_TRUE(big_enc) << big_enc.error().detail;
  scratch.clear();
  EXPECT_LE(scratch.allocated_bytes(),
            (*tok)->resources().scratch_bytes_per_encode);

  // A long mixed Unicode input must fit without a per-character offset table.
  const auto mixed = "🛠️ café\n" + code;
  EncodingScratch bounded(
      EncodingScratch::Config{.max_scratch_bytes = 16U << 10U});
  auto unicode_ids = encode_ordinary_vec(**tok, mixed, bounded);
  ASSERT_TRUE(unicode_ids) << unicode_ids.error().detail;
  EXPECT_EQ(decode_all_str(**tok, *unicode_ids).value(), mixed);
  EXPECT_LE(bounded.allocated_bytes(), bounded.max_scratch_bytes());

  // A tightly bounded scratch rejects oversized allocations with
  // kLimitExceeded and frees oversized buffers back within budget.
  EncodingScratch tight(EncodingScratch::Config{.max_input_bytes = 64U << 10U,
                                                .max_scratch_bytes = 256});
  auto over = encode_ordinary_vec(**tok, code, tight);
  ASSERT_FALSE(over.has_value());
  EXPECT_EQ(over.error().code, ErrorCode::kLimitExceeded);
  EXPECT_LE(tight.allocated_bytes(), tight.max_scratch_bytes());

  // 2. Incremental encode_prompt_append matches fresh full encode across
  // normal appends and Qwen3 thinking-strip rewrites (including in-place
  // buffer aliasing).
  auto make_msg = [](MessageRole role, std::string_view content,
                     std::optional<std::string_view> reasoning = std::nullopt) {
    PromptMessage m;
    m.role = role;
    m.content = content;
    m.reasoning_content = reasoning;
    return m;
  };
  PromptOptions opts;
  opts.enable_thinking = true;
  std::vector<PromptMessage> history = {
      make_msg(MessageRole::kSystem, "Be concise."),
      make_msg(MessageRole::kUser, "Hello"),
  };
  OwnedPromptBuf inc_buf;
  auto enc1 = inc_buf.encode(**tok, history, opts, scratch);
  ASSERT_TRUE(enc1);

  // Append an assistant reply with reasoning + next user turn in-place; prior
  // reasoning must be stripped on the new turn and match fresh encode.
  const std::vector<PromptMessage> turn2_append = {
      make_msg(MessageRole::kAssistant, "Hello", "internal thought"),
      make_msg(MessageRole::kUser, "and after")};
  auto inc2 =
      inc_buf.append(**tok, *enc1, history, turn2_append, opts, scratch);
  ASSERT_TRUE(inc2) << inc2.error().detail;
  EXPECT_TRUE(inc2->reused_segments);

  std::vector<PromptMessage> full2 = history;
  full2.insert(full2.end(), turn2_append.begin(), turn2_append.end());
  OwnedPromptBuf fresh2_buf;
  auto fresh2 = fresh2_buf.encode(**tok, full2, opts, scratch);
  ASSERT_TRUE(fresh2);
  EXPECT_TRUE(std::ranges::equal(inc2->token_ids, fresh2->token_ids));

  // Third turn append reuses all earlier segments in place.
  const std::vector<PromptMessage> turn3_append = {
      make_msg(MessageRole::kAssistant, "END"),
      make_msg(MessageRole::kUser, "Hello")};
  auto inc3 = inc_buf.append(**tok, *inc2, full2, turn3_append, opts, scratch);
  ASSERT_TRUE(inc3) << inc3.error().detail;
  EXPECT_TRUE(inc3->reused_segments);

  std::vector<PromptMessage> full3 = full2;
  full3.insert(full3.end(), turn3_append.begin(), turn3_append.end());
  OwnedPromptBuf fresh3_buf;
  auto fresh3 = fresh3_buf.encode(**tok, full3, opts, scratch);
  ASSERT_TRUE(fresh3);
  EXPECT_TRUE(std::ranges::equal(inc3->token_ids, fresh3->token_ids));
}

TEST(TokenizerReviewContractsTest,
     Qwen4PrimaryAndCompatSelectionCoexistOnSamePackage) {
  testing::TempDir dir;
  auto store = ModelStore::open({.model_directory = dir.path(), .limits = {}});
  ASSERT_TRUE(store);

  // Build minimal Qwen4 tiktoken.model (256 raw single-byte tokens) +
  // tokenizer_config.json + tokenizer-compat/{tokenizer.json,
  // tokenizer_config.json, chat_template.jinja}.
  auto base64_byte = [](unsigned char b) {
    static constexpr char kAlphabet[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out(4, '=');
    out[0] = kAlphabet[(b >> 2U) & 0x3FU];
    out[1] = kAlphabet[(b & 0x03U) << 4U];
    return out;
  };
  std::string tiktoken;
  for (std::uint32_t b = 0; b < 256; ++b) {
    tiktoken.append(base64_byte(static_cast<unsigned char>(b)) + " " +
                    std::to_string(b) + "\n");
  }
  const std::string root_cfg = R"({
  "tokenizer_class": "Qwen4Tokenizer",
  "pretokenize_regex": "[\\S\\s]+",
  "added_tokens_decoder": {
    "256": {"content": "<|endoftext|>", "special": true},
    "257": {"content": "<|im_start|>", "special": true},
    "258": {"content": "<|im_end|>", "special": true},
    "259": {"content": "<tool_call>", "special": true},
    "260": {"content": "</tool_call>", "special": true},
    "261": {"content": "<think>", "special": true},
    "262": {"content": "</think>", "special": true}
  }
})";
  const std::string compat_tpl = "{% include 'metallm/qwen4_compat' %}";
  std::string compat_tok_json = make_qwen3_tokenizer_json();
  const std::size_t added_end =
      compat_tok_json.find(R"("content": "</think>")");
  ASSERT_NE(added_end, std::string::npos);
  const std::size_t close_obj = compat_tok_json.find('}', added_end);
  ASSERT_NE(close_obj, std::string::npos);
  compat_tok_json.insert(
      close_obj + 1,
      R"(,{"id": 270, "content": "<tool_call>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},{"id": 271, "content": "</tool_call>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true})");

  auto handle =
      publish_assets(*store, "qwen4-dual-assets",
                     {{"tiktoken.model", FileRole::kTokenizer, tiktoken},
                      {"tokenizer_config.json", FileRole::kTokenizer, root_cfg},
                      {"tokenizer-compat/tokenizer.json", FileRole::kTokenizer,
                       compat_tok_json},
                      {"tokenizer-compat/tokenizer_config.json",
                       FileRole::kTokenizer, root_cfg},
                      {"tokenizer-compat/chat_template.jinja",
                       FileRole::kPromptTemplate, compat_tpl}});
  // Primary (native) has no chat_template_file; compat carries compat template.
  const ResolvedModel model = make_resolved_from_handle(
      handle, "qwen4_moe", TokenizerSpec::Source::kTiktokenCustom, 280, {0, 1},
      {2, 3, 4}, std::nullopt, 256, {258, 256}, std::nullopt, std::nullopt);

  CompileTokenizerOptions prim_opts;
  prim_opts.selection = TokenizerSelection::kPrimary;
  auto primary = PreparedTokenizer::load(*store, model, prim_opts);
  ASSERT_TRUE(primary) << primary.error().detail;

  CompileTokenizerOptions compat_opts;
  compat_opts.selection = TokenizerSelection::kCompatibility;
  auto compat = PreparedTokenizer::load(*store, model, compat_opts);
  ASSERT_TRUE(compat) << compat.error().detail;

  EXPECT_NE((*primary)->derived_id(), (*compat)->derived_id());

  EncodingScratch scratch = (*primary)->create_scratch();
  PromptMessage hello_msg;
  hello_msg.role = MessageRole::kUser;
  hello_msg.content = "Hello";
  const std::array<PromptMessage, 1> msgs = {hello_msg};
  OwnedPromptBuf p_buf;
  auto p_enc = p_buf.encode(**primary, msgs, {}, scratch);
  ASSERT_TRUE(p_enc) << p_enc.error().detail;
  auto p_text = decode_all_str(**primary, p_enc->token_ids);
  ASSERT_TRUE(p_text);
  EXPECT_NE(p_text->find("Reasoning effort is set to high."),
            std::string::npos);

  OwnedPromptBuf c_buf;
  auto c_enc = c_buf.encode(**compat, msgs, {}, scratch);
  ASSERT_TRUE(c_enc) << c_enc.error().detail;
  auto c_text = decode_all_str(**compat, c_enc->token_ids);
  ASSERT_TRUE(c_text);
  EXPECT_NE(c_text->find("Reasoning effort is set to high."),
            std::string::npos);
}

TEST(TokenizerReviewContractsTest,
     CanonicalAllocationFreeEncodeDecodeAndStreamBounds) {
  testing::TempDir dir;
  auto store = ModelStore::open({.model_directory = dir.path(), .limits = {}});
  ASSERT_TRUE(store);
  auto handle = publish_assets(
      *store, "alloc-free-canonical",
      {{"tokenizer.json", FileRole::kTokenizer, make_qwen3_tokenizer_json()},
       {"tokenizer_config.json", FileRole::kTokenizer,
        make_qwen3_tokenizer_config()}});
  const ResolvedModel model = make_resolved_from_handle(
      handle, "qwen3", TokenizerSpec::Source::kTokenizerJson, 280, {0, 1}, {},
      std::nullopt, 265, {267, 265}, 1, "tokenizer_config.json:chat_template");
  auto tok_res = PreparedTokenizer::load(*store, model);
  ASSERT_TRUE(tok_res) << tok_res.error().detail;
  const auto& tok = *tok_res;

  // 1. encode_ordinary / encode_with_specials / decode_all round-trip cleanly,
  // reject undersized caller spans, and bound scratch exhaustion without
  // corrupting subsequent encodes.
  EncodingScratch scratch = tok->create_scratch();
  const std::string sample = "Hello <|im_start|> world! 🚀 €";

  std::vector<std::uint32_t> ord_buf(64, 0);
  auto n_ord = tok->encode_ordinary(sample, scratch, ord_buf);
  ASSERT_TRUE(n_ord) << n_ord.error().detail;
  const auto ord_span = std::span(ord_buf).first(*n_ord);
  // Anti-injection: literal "<|im_start|>" must not become special token 266.
  EXPECT_EQ(std::count(ord_span.begin(), ord_span.end(), 266U), 0);
  EXPECT_EQ(decode_all_str(*tok, ord_span).value(), sample);

  std::vector<std::uint32_t> spec_buf(64, 0);
  auto n_spec = tok->encode_with_specials(sample, scratch, spec_buf);
  ASSERT_TRUE(n_spec) << n_spec.error().detail;
  const auto spec_span = std::span(spec_buf).first(*n_spec);
  EXPECT_EQ(std::count(spec_span.begin(), spec_span.end(), 266U), 1);
  EXPECT_EQ(decode_all_str(*tok, spec_span).value(), sample);

  // Undersized decode_all output span fails cleanly with kLimitExceeded.
  std::array<char, 4> tiny_text{};
  auto dec_over = tok->decode_all(ord_span, tiny_text);
  ASSERT_FALSE(dec_over.has_value());
  EXPECT_EQ(dec_over.error().code, ErrorCode::kLimitExceeded);

  EXPECT_EQ(scratch.backing_bytes(),
            scratch_arena_backing_bytes(scratch.max_scratch_bytes()));
  EXPECT_GT(scratch.backing_bytes(), scratch.max_scratch_bytes());
#ifdef METALLM_DIAGNOSTICS
  EXPECT_GT(scratch.peak_allocated_bytes(), 0U);
  EXPECT_LE(scratch.peak_allocated_bytes(), scratch.max_scratch_bytes());
#else
  EXPECT_EQ(scratch.peak_allocated_bytes(), 0U);
#endif

  // Undersized encode output span fails cleanly with kLimitExceeded.
  std::vector<std::uint32_t> tiny(1, 0);
  auto overflow = tok->encode_ordinary(sample, scratch, tiny);
  ASSERT_FALSE(overflow.has_value());
  EXPECT_EQ(overflow.error().code, ErrorCode::kLimitExceeded);

  // Exhausting a tight contiguous scratch fails cleanly and leaves scratch
  // usable for smaller inputs.
  EncodingScratch tight(EncodingScratch::Config{.max_input_bytes = 64U << 10U,
                                                .max_scratch_bytes = 256});
  auto fail_big = tok->encode_ordinary(std::string(512, 'a'), tight, ord_buf);
  ASSERT_FALSE(fail_big.has_value());
  EXPECT_EQ(fail_big.error().code, ErrorCode::kLimitExceeded);
  tight.clear();
  auto ok_small = tok->encode_ordinary("hi", tight, ord_buf);
  ASSERT_TRUE(ok_small) << ok_small.error().detail;
  EXPECT_GT(*ok_small, 0U);

  // 2. DecodeStream reset + advance + finalize handles UTF-8 splits, stop
  // strings, and preallocated stop bounds.
  auto stream = tok->create_decode_stream(
      DecodeStreamConfig{.max_stop_strings = 4, .max_stop_string_bytes = 32});
  ASSERT_NE(stream, nullptr);
  const std::array<std::string_view, 1> stops{"<STOP>"};
  ASSERT_TRUE(stream->reset(DecodeStreamOptions{
      .skip_special_tokens = true,
      .stop_strings = stops,
      .incomplete_tail_policy = InvalidUtf8Policy::kReplace}));

  const std::string payload = "hi € 🚀 <STX> ok <STOP> trailing";
  auto payload_ids = encode_ordinary_vec(*tok, payload, scratch);
  ASSERT_TRUE(payload_ids);
  std::array<char, 256> step_buf{};
  std::string decoded;
  bool stopped_by_text = false;
  std::string matched_stop;
  for (const std::uint32_t id : *payload_ids) {
    auto step = stream->advance(id, step_buf);
    ASSERT_TRUE(step) << step.error().detail;
    decoded.append(step->emitted_text);
    if (step->stopped_by_text) {
      stopped_by_text = true;
      matched_stop = std::string(step->matched_stop_string);
      break;
    }
  }
  auto tail = stream->finalize(TerminationReason::kStopString, step_buf);
  ASSERT_TRUE(tail);
  decoded.append(step_buf.data(), *tail);
  EXPECT_TRUE(stopped_by_text);
  EXPECT_EQ(matched_stop, "<STOP>");
  EXPECT_EQ(decoded, "hi € 🚀 <STX> ok ");

  // Resetting with a stop string exceeding preallocated byte bound fails.
  const std::string too_long(64, 'x');
  const std::array<std::string_view, 1> bad_stops{too_long};
  auto bad_reset =
      stream->reset(DecodeStreamOptions{.stop_strings = bad_stops});
  ASSERT_FALSE(bad_reset.has_value());
  EXPECT_EQ(bad_reset.error().code, ErrorCode::kLimitExceeded);
}

TEST(DecodeStreamTest,
     CapacityRefusalsPreserveStateForRetryOnAdvanceFinalizeAndSplitUtf8) {
  const testing::TempDir dir;
  auto store = ModelStore::open({.model_directory = dir.path(), .limits = {}});
  ASSERT_TRUE(store);

  auto handle = publish_assets(*store, "qwen3-decode-retry",
                               {{.path = "tokenizer.json",
                                 .role = FileRole::kTokenizer,
                                 .content = make_qwen3_tokenizer_json()},
                                {.path = "tokenizer_config.json",
                                 .role = FileRole::kTokenizer,
                                 .content = make_qwen3_tokenizer_config()}});
  const ResolvedModel model = make_resolved_from_handle(
      handle, "qwen3", TokenizerSpec::Source::kTokenizerJson, 512, {0, 1}, {},
      std::nullopt, 265, {267, 265}, 1, "tokenizer_config.json:chat_template");
  auto tok = PreparedTokenizer::load(*store, model);
  ASSERT_TRUE(tok) << tok.error().detail;

  std::array<char, 2> tiny2{};
  std::array<char, 3> small3{};
  std::array<char, 64> big{};

  // 1. Single multi-char token ("Hello", id 259) refused on 3-byte destination
  // must emit "Hello" once (not "HelloHello") when retried with room.
  {
    auto stream = (*tok)->create_decode_stream();
    ASSERT_TRUE(stream->reset());
    auto first = stream->advance(259, small3);
    ASSERT_FALSE(first.has_value());
    EXPECT_EQ(first.error().code, ErrorCode::kLimitExceeded);

    auto retry = stream->advance(259, big);
    ASSERT_TRUE(retry) << retry.error().detail;
    EXPECT_EQ(retry->emitted_text, "Hello");

    auto tail = stream->finalize(TerminationReason::kEosToken, big);
    ASSERT_TRUE(tail);
    EXPECT_EQ(*tail, 0U);
    EXPECT_TRUE(stream->finalized());
  }

  // 2. Held stop-string prefix ("Hello" held for stop "Hello!") at finalize:
  // kLimitExceeded leaves finalized() false and held text intact for retry.
  {
    const std::array<std::string_view, 1> stops{"Hello!"};
    auto stream = (*tok)->create_decode_stream();
    ASSERT_TRUE(stream->reset(DecodeStreamOptions{.stop_strings = stops}));

    auto held = stream->advance(259, big);
    ASSERT_TRUE(held) << held.error().detail;
    EXPECT_TRUE(held->emitted_text.empty());
    EXPECT_FALSE(held->stopped_by_text);

    auto fail_fin = stream->finalize(TerminationReason::kEosToken, small3);
    ASSERT_FALSE(fail_fin.has_value());
    EXPECT_EQ(fail_fin.error().code, ErrorCode::kLimitExceeded);
    EXPECT_FALSE(stream->finalized());

    auto ok_fin = stream->finalize(TerminationReason::kEosToken, big);
    ASSERT_TRUE(ok_fin) << ok_fin.error().detail;
    EXPECT_EQ(*ok_fin, 5U);
    EXPECT_EQ(std::string_view(big.data(), *ok_fin), "Hello");
    EXPECT_TRUE(stream->finalized());
  }

  // 3. Split 4-byte UTF-8 emoji 🫠 (F0 9F AB A0): refusing the completing 4th
  // byte into a 2-byte buffer preserves the 3 pending raw bytes so retrying the
  // 4th byte with room emits the exact 4-byte emoji once.
  {
    auto stream = (*tok)->create_decode_stream();
    ASSERT_TRUE(stream->reset());
    const std::array<std::uint32_t, 4> emoji = {0xF0, 0x9F, 0xAB, 0xA0};
    for (std::size_t i = 0; i < 3; ++i) {
      auto step = stream->advance(emoji[i], big);
      ASSERT_TRUE(step) << step.error().detail;
      EXPECT_TRUE(step->emitted_text.empty());
    }

    auto fail_last = stream->advance(emoji[3], tiny2);
    ASSERT_FALSE(fail_last.has_value());
    EXPECT_EQ(fail_last.error().code, ErrorCode::kLimitExceeded);

    auto ok_last = stream->advance(emoji[3], big);
    ASSERT_TRUE(ok_last) << ok_last.error().detail;
    EXPECT_EQ(ok_last->emitted_text, "🫠");

    auto tail = stream->finalize(TerminationReason::kEosToken, big);
    ASSERT_TRUE(tail);
    EXPECT_EQ(*tail, 0U);
  }

  // 4. Incomplete trailing UTF-8 at finalize under kReplace: kLimitExceeded on
  // 2-byte buffer leaves pending raw bytes and finalized() false so retry emits
  // U+FFFD once.
  {
    auto stream = (*tok)->create_decode_stream();
    ASSERT_TRUE(stream->reset());
    ASSERT_TRUE(stream->advance(0xF0, big));
    ASSERT_TRUE(stream->advance(0x9F, big));

    auto fail_fin = stream->finalize(TerminationReason::kEosToken, tiny2);
    ASSERT_FALSE(fail_fin.has_value());
    EXPECT_EQ(fail_fin.error().code, ErrorCode::kLimitExceeded);
    EXPECT_FALSE(stream->finalized());

    auto ok_fin = stream->finalize(TerminationReason::kEosToken, big);
    ASSERT_TRUE(ok_fin) << ok_fin.error().detail;
    EXPECT_EQ(*ok_fin, 3U);
    EXPECT_EQ(std::string_view(big.data(), *ok_fin), "\xEF\xBF\xBD");
    EXPECT_TRUE(stream->finalized());
  }
}

}  // namespace
}  // namespace metallm::tokenizer
