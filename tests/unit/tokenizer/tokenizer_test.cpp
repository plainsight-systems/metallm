#include "metallm/tokenizer/tokenizer.hpp"

#include <gtest/gtest.h>
#include <sys/stat.h>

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
  const std::vector<PromptMessage> msgs = {user_msg};
  PromptOptions popts;
  popts.add_generation_prompt = true;
  popts.reasoning_effort = ReasoningEffort::kHigh;
  auto enc = (*tok)->encode_prompt(msgs, popts, scratch);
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
  auto bad_enc = (*tok)->encode_prompt(msgs, bad_opts, scratch);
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
    auto ids = (*tok)->encode_ordinary("Hello", scratch);
    ASSERT_TRUE(ids) << ids.error().detail;
    EXPECT_EQ(*ids, (std::vector<std::uint32_t>{7}));
    auto dec = (*tok)->decode_all(*ids);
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
    auto ids = (*tok)->encode_ordinary("Hello", scratch);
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
    auto ids = (*tok_uni)->encode_ordinary("ab", scratch);
    ASSERT_TRUE(ids) << ids.error().detail;
    EXPECT_EQ(*ids, (std::vector<std::uint32_t>{7}));  // "▁ab"
    auto dec = (*tok_uni)->decode_all(*ids);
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
    auto bpe_ids = (*tok_bpe)->encode_ordinary("ab", scratch);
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

  // 1. Multi-ID 4-byte UTF-8 emoji 🫠 (F0 9F AB A0) split across single-byte
  // tokens: holds incomplete bytes until the 4th byte arrives.
  {
    auto stream = (*tok)->create_decode_stream();
    const std::vector<std::uint32_t> emoji_bytes = {0xF0, 0x9F, 0xAB, 0xA0};
    for (std::size_t i = 0; i < 3; ++i) {
      auto step = stream->advance(emoji_bytes[i]);
      ASSERT_TRUE(step) << step.error().detail;
      EXPECT_TRUE(step->emitted_text.empty());
    }
    auto last = stream->advance(emoji_bytes[3]);
    ASSERT_TRUE(last);
    EXPECT_EQ(last->emitted_text, "🫠");
    auto tail = stream->finalize(TerminationReason::kEosToken);
    ASSERT_TRUE(tail);
    EXPECT_TRUE(tail->empty());
  }

  // 2. Stop string split across tokens ("E" + "N" + "D") + trailing text in
  // same fragment suppressed cleanly.
  {
    DecodeStreamOptions opts;
    opts.stop_strings = {"END"};
    auto stream = (*tok)->create_decode_stream(std::move(opts));
    std::string visible;
    auto s1 = stream->advance(259);  // "Hello"
    ASSERT_TRUE(s1);
    visible.append(s1->emitted_text);
    EXPECT_EQ(visible, "Hello");

    auto s2 = stream->advance(260);  // "EN" -> held as stop prefix!
    ASSERT_TRUE(s2);
    EXPECT_TRUE(s2->emitted_text.empty());
    EXPECT_FALSE(s2->stopped_by_text);

    auto s3 =
        stream->advance(static_cast<std::uint32_t>('D'));  // completes END
    ASSERT_TRUE(s3);
    EXPECT_TRUE(s3->stopped_by_text);
    EXPECT_EQ(s3->matched_stop_string, "END");
    EXPECT_TRUE(s3->emitted_text.empty());
  }

  // 3. False stop-string prefix ("EN") flushes on normal EOS/limit, discarded
  // on cancel.
  {
    DecodeStreamOptions opts;
    opts.stop_strings = {"END"};
    auto s_eos = (*tok)->create_decode_stream(opts);
    ASSERT_TRUE(s_eos->advance(260));  // "EN" held
    auto tail = s_eos->finalize(TerminationReason::kTokenLimit);
    ASSERT_TRUE(tail);
    EXPECT_EQ(*tail, "EN");

    auto s_cancel = (*tok)->create_decode_stream(opts);
    ASSERT_TRUE(s_cancel->advance(260));  // "EN" held
    auto ctail = s_cancel->finalize(TerminationReason::kCancelled);
    ASSERT_TRUE(ctail);
    EXPECT_TRUE(ctail->empty());
  }

  // 4. Incomplete trailing UTF-8 at EOS: U+FFFD under kReplace, kMalformed
  // under kError, empty on cancel.
  {
    DecodeStreamOptions rep;
    rep.incomplete_tail_policy = InvalidUtf8Policy::kReplace;
    auto s_rep = (*tok)->create_decode_stream(rep);
    ASSERT_TRUE(s_rep->advance(0xF0));
    ASSERT_TRUE(s_rep->advance(0x9F));
    auto tail = s_rep->finalize(TerminationReason::kEosToken);
    ASSERT_TRUE(tail);
    EXPECT_EQ(*tail, "\xEF\xBF\xBD");

    DecodeStreamOptions err_opts;
    err_opts.incomplete_tail_policy = InvalidUtf8Policy::kError;
    auto s_err = (*tok)->create_decode_stream(err_opts);
    ASSERT_TRUE(s_err->advance(0xF0));
    auto etail = s_err->finalize(TerminationReason::kEosToken);
    ASSERT_FALSE(etail.has_value());
    EXPECT_EQ(etail.error().code, ErrorCode::kMalformed);
  }

  // 5. Out-of-range ID (>= defined_vocab_size) rejected; bounded output queue
  // enforces max_buffered_output_bytes.
  {
    DecodeStreamOptions bounded;
    bounded.max_buffered_output_bytes = 4;
    auto stream = (*tok)->create_decode_stream(bounded);
    auto bad_id = stream->advance(400);  // < model_vocab (512) but >= 270!
    ASSERT_FALSE(bad_id.has_value());
    EXPECT_EQ(bad_id.error().code, ErrorCode::kInvalidArgument);

    auto overflow = stream->advance(259);  // "Hello" (5 bytes > 4 byte cap)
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

  auto make_msg = [](MessageRole role, std::string content,
                     std::optional<std::string> reasoning = std::nullopt) {
    PromptMessage m;
    m.role = role;
    m.content = std::move(content);
    m.reasoning_content = std::move(reasoning);
    return m;
  };
  const std::vector<PromptMessage> turn1 = {
      make_msg(MessageRole::kSystem, "Hello"),
      make_msg(MessageRole::kUser, "a"),
  };
  auto enc1 = (*tok)->encode_prompt(turn1, opts, scratch);
  ASSERT_TRUE(enc1) << enc1.error().detail;

  const std::vector<PromptMessage> turn2 = {
      make_msg(MessageRole::kSystem, "Hello"),
      make_msg(MessageRole::kUser, "a"),
      make_msg(MessageRole::kAssistant, "b", "thought"),
      make_msg(MessageRole::kUser, "c"),
  };
  auto inc2 = (*tok)->encode_prompt(turn2, opts, scratch, &*enc1);
  ASSERT_TRUE(inc2) << inc2.error().detail;
  auto fresh2 = (*tok)->encode_prompt(turn2, opts, scratch, nullptr);
  ASSERT_TRUE(fresh2) << fresh2.error().detail;
  EXPECT_EQ(inc2->token_ids, fresh2->token_ids);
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
        auto ids = (*tok)->encode_ordinary("Hello 🫠", **lease);
        ASSERT_TRUE(ids.has_value());
        auto dec = (*tok)->decode_all(*ids);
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

  runtime::DeviceCapabilities dev{.name = "TestGPU",
                                  .registry_id = 1,
                                  .apple_families = {9},
                                  .unified_memory = true,
                                  .max_buffer_length = 1ULL << 30U,
                                  .recommended_max_working_set = 1ULL << 30U,
                                  .page_size = 16384};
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
                                .max_batch_tokens = 64},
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
                                .max_batch_tokens = 64},
      ledger, tok_req);
  ASSERT_EQ(a4.status, runtime::Assessment::Status::kEligible);
  if (!a4.estimate) {
    FAIL() << "expected estimate for 4 workers";
    return;
  }

  // Resident mapped tables & runtime bindings are shared ONCE across workers;
  // only scratch, decoder streams and host token history scale with workers.
  const std::uint64_t expected_delta =
      3ULL *
      (tok_req.scratch_bytes_per_encode + tok_req.decoder_bytes_per_stream +
       1024ULL * sizeof(std::uint32_t));
  EXPECT_EQ(a4.estimate->host_overhead_bytes - a1.estimate->host_overhead_bytes,
            expected_delta);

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
  const std::vector<PromptMessage> msgs = {msg};
  auto enc = (*tok)->encode_prompt(msgs, opts, scratch);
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
  const std::vector<PromptMessage> msgs = {hello_msg};
  auto base_enc = (*base_tok)->encode_prompt(msgs, {}, scratch);
  auto alt_enc = (*alt_tok)->encode_prompt(msgs, {}, scratch);
  ASSERT_TRUE(base_enc);
  ASSERT_TRUE(alt_enc);
  EXPECT_NE(base_enc->token_ids, alt_enc->token_ids);
  auto decoded = (*alt_tok)->decode_all(alt_enc->token_ids);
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
  PromptOptions opts;
  opts.tools = {ToolDefinition{
      .name = "get_build",
      .description = "Get build status",
      .parameters_json =
          R"({"type":"object","properties":{"branch":{"type":"string","description":"Git branch"},"a_id":{"type":"integer"}},"required":["branch"]})",
      .raw_json = {}}};

  PromptMessage u_msg;
  u_msg.role = MessageRole::kUser;
  u_msg.content = "What is the build status?";
  PromptMessage a_msg;
  a_msg.role = MessageRole::kAssistant;
  a_msg.tool_calls = {{.id = "c1",
                       .name = "get_build",
                       .arguments_json = R"({"z":"main","a":42})"}};
  PromptMessage t_msg;
  t_msg.role = MessageRole::kTool;
  t_msg.content = "passed";
  t_msg.tool_call_id = "c1";
  t_msg.name = "get_build";
  const std::vector<PromptMessage> passed_msgs = {u_msg, a_msg, t_msg};
  auto passed_enc = (*tok)->encode_prompt(passed_msgs, opts, scratch);
  ASSERT_TRUE(passed_enc) << passed_enc.error().detail;
  auto passed_text = (*tok)->decode_all(passed_enc->token_ids);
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
  auto failed_enc = (*tok)->encode_prompt(failed_msgs, opts, scratch);
  ASSERT_TRUE(failed_enc) << failed_enc.error().detail;
  EXPECT_NE(passed_enc->token_ids, failed_enc->token_ids);

  // Non-object tool arguments must be rejected explicitly.
  auto bad_args_msgs = passed_msgs;
  bad_args_msgs[1].tool_calls[0].arguments_json = R"("not-an-object")";
  auto bad_args = (*tok)->encode_prompt(bad_args_msgs, opts, scratch);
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
  auto orphan_res = (*tok)->encode_prompt(orphan_tool, opts, scratch);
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
  auto big_enc = (*tok)->encode_ordinary(code, scratch);
  ASSERT_TRUE(big_enc) << big_enc.error().detail;
  scratch.clear();
  EXPECT_LE(scratch.allocated_bytes(),
            (*tok)->resources().scratch_bytes_per_encode);

  // A long mixed Unicode input must fit without a per-character offset table.
  const auto mixed = "🛠️ café\n" + code;
  EncodingScratch bounded(
      EncodingScratch::Config{.max_scratch_bytes = 16U << 10U});
  auto unicode_ids = (*tok)->encode_ordinary(mixed, bounded);
  ASSERT_TRUE(unicode_ids) << unicode_ids.error().detail;
  EXPECT_EQ((*tok)->decode_all(*unicode_ids).value(), mixed);
  EXPECT_LE(bounded.allocated_bytes(), bounded.max_scratch_bytes());

  // A tightly bounded scratch rejects oversized allocations with
  // kLimitExceeded and frees oversized buffers back within budget.
  EncodingScratch tight(EncodingScratch::Config{.max_input_bytes = 64U << 10U,
                                                .max_scratch_bytes = 256});
  auto over = (*tok)->encode_ordinary(code, tight);
  ASSERT_FALSE(over.has_value());
  EXPECT_EQ(over.error().code, ErrorCode::kLimitExceeded);
  EXPECT_LE(tight.allocated_bytes(), tight.max_scratch_bytes());

  // 2. Incremental encode_prompt_append matches fresh full encode across
  // normal appends and Qwen3 thinking-strip rewrites.
  auto make_msg = [](MessageRole role, std::string content,
                     std::optional<std::string> reasoning = std::nullopt) {
    PromptMessage m;
    m.role = role;
    m.content = std::move(content);
    m.reasoning_content = std::move(reasoning);
    return m;
  };
  PromptOptions opts;
  opts.enable_thinking = true;
  std::vector<PromptMessage> history = {
      make_msg(MessageRole::kSystem, "Be concise."),
      make_msg(MessageRole::kUser, "Hello"),
  };
  auto enc1 = (*tok)->encode_prompt(history, opts, scratch);
  ASSERT_TRUE(enc1);

  // Append an assistant reply with reasoning + next user turn; prior reasoning
  // must be stripped on the new turn and match fresh encode bit-for-bit.
  const std::vector<PromptMessage> turn2_append = {
      make_msg(MessageRole::kAssistant, "Hello", "internal thought"),
      make_msg(MessageRole::kUser, "and after")};
  auto inc2 =
      (*tok)->encode_prompt_append(*enc1, history, turn2_append, opts, scratch);
  ASSERT_TRUE(inc2) << inc2.error().detail;
  EXPECT_TRUE(inc2->reused_segments);

  std::vector<PromptMessage> full2 = history;
  full2.insert(full2.end(), turn2_append.begin(), turn2_append.end());
  auto fresh2 = (*tok)->encode_prompt(full2, opts, scratch);
  ASSERT_TRUE(fresh2);
  EXPECT_EQ(inc2->token_ids, fresh2->token_ids);

  // Third turn append reuses all earlier segments without revisiting turn 1.
  const std::vector<PromptMessage> turn3_append = {
      make_msg(MessageRole::kAssistant, "END"),
      make_msg(MessageRole::kUser, "Hello")};
  auto inc3 =
      (*tok)->encode_prompt_append(*inc2, full2, turn3_append, opts, scratch);
  ASSERT_TRUE(inc3) << inc3.error().detail;
  EXPECT_TRUE(inc3->reused_segments);

  std::vector<PromptMessage> full3 = full2;
  full3.insert(full3.end(), turn3_append.begin(), turn3_append.end());
  auto fresh3 = (*tok)->encode_prompt(full3, opts, scratch);
  ASSERT_TRUE(fresh3);
  EXPECT_EQ(inc3->token_ids, fresh3->token_ids);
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
  const std::vector<PromptMessage> msgs = {hello_msg};
  auto p_enc = (*primary)->encode_prompt(msgs, {}, scratch);
  ASSERT_TRUE(p_enc) << p_enc.error().detail;
  auto p_text = (*primary)->decode_all(p_enc->token_ids);
  ASSERT_TRUE(p_text);
  EXPECT_NE(p_text->find("Reasoning effort is set to high."),
            std::string::npos);

  auto c_enc = (*compat)->encode_prompt(msgs, {}, scratch);
  ASSERT_TRUE(c_enc) << c_enc.error().detail;
  auto c_text = (*compat)->decode_all(c_enc->token_ids);
  ASSERT_TRUE(c_text);
  EXPECT_NE(c_text->find("Reasoning effort is set to high."),
            std::string::npos);
}

}  // namespace
}  // namespace metallm::tokenizer
