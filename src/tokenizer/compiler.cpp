#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "core/bytes.hpp"
#include "core/checked.hpp"
#include "core/errors.hpp"
#include "core/files.hpp"
#include "core/json.hpp"
#include "core/protobuf.hpp"
#include "core/sha256.hpp"
#include "metallm/tokenizer/tokenizer.hpp"
#include "models/store/store_internal.hpp"
#include "tokenizer/binary_format.hpp"
#include "tokenizer/byte_level.hpp"
#include "tokenizer/tokenizer_internal.hpp"
#include "tokenizer/unicode_regex.hpp"

namespace metallm::tokenizer {

namespace {

constexpr Stage kStage = Stage::kTokenization;
constexpr std::uint64_t kMaxTokenizerSourceBytes = 128ULL << 20U;
constexpr std::uint64_t kMaxJsonValues = 32ULL << 20U;

// Standard Qwen2/Qwen3 pre-tokenization regex fallback for split vocab+merges
// or GGUF gpt2-qwen2 models.
constexpr std::string_view kDefaultQwenRegex =
    "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}|"
    " ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

constexpr std::string_view kDefaultGpt2Regex =
    "'s|'t|'re|'ve|'m|'ll|'d| ?\\p{L}+| ?\\p{N}+| ?[^\\s\\p{L}\\p{N}]+|"
    "\\s+(?!\\S)|\\s+";

std::unexpected<Error> tok_fail(ErrorCode code, std::string detail,
                                std::string artifact = {},
                                std::string file = {}) {
  return std::unexpected(Error{.stage = kStage,
                               .code = code,
                               .retryability = Retryability::kPermanent,
                               .artifact = std::move(artifact),
                               .file = std::move(file),
                               .detail = std::move(detail)});
}

std::string_view basename_of(std::string_view path) noexcept {
  const std::size_t slash = path.rfind('/');
  return slash == std::string_view::npos
             ? path
             : std::string_view(path.data() + slash + 1,
                                path.size() - slash - 1);
}

std::filesystem::path derived_binary_path(const models::ModelStore& store,
                                          std::string_view derived_id) {
  return store.effective_directory() / "derived" / std::string(derived_id) /
         "tokenizer.bin";
}

std::vector<std::uint32_t> selected_file_indices(
    const models::ResolvedModel& model,
    const CompileTokenizerOptions& options) {
  if (options.selection == TokenizerSelection::kCompatibility) {
    return model.tokenizer.compat_file_indices;
  }
  return model.tokenizer.file_indices;
}

// Finds a file index by basename among `indices`, or across all manifest files
// when `fallback_all` is true.
std::optional<std::uint32_t> find_file_by_name(
    const models::ArtifactManifest& manifest,
    std::span<const std::uint32_t> indices, std::string_view base,
    bool fallback_all = false) {
  for (const std::uint32_t idx : indices) {
    if (idx < manifest.files.size() &&
        basename_of(manifest.files[idx].path) == base) {
      return idx;
    }
  }
  if (fallback_all) {
    for (std::size_t i = 0; i < manifest.files.size(); ++i) {
      if (basename_of(manifest.files[i].path) == base) {
        return static_cast<std::uint32_t>(i);
      }
    }
  }
  return std::nullopt;
}

// Base64 decoder for tiktoken.model tokens.
Result<std::string> decode_base64(std::string_view encoded,
                                  const std::string& file) {
  static constexpr std::array<std::int16_t, 256> kDec = [] {
    std::array<std::int16_t, 256> t{};
    t.fill(-1);
    for (std::size_t i = 0; i < 26; ++i) {
      t[static_cast<std::size_t>('A') + i] = static_cast<std::int16_t>(i);
      t[static_cast<std::size_t>('a') + i] = static_cast<std::int16_t>(26 + i);
    }
    for (std::size_t i = 0; i < 10; ++i) {
      t[static_cast<std::size_t>('0') + i] = static_cast<std::int16_t>(52 + i);
    }
    t[static_cast<std::size_t>('+')] = 62;
    t[static_cast<std::size_t>('/')] = 63;
    return t;
  }();

  if (encoded.empty() || encoded.size() % 4 != 0) {
    return tok_fail(ErrorCode::kMalformed, "invalid base64 length in tiktoken",
                    {}, file);
  }
  std::string out;
  out.reserve((encoded.size() / 4) * 3);
  for (std::size_t i = 0; i < encoded.size(); i += 4) {
    const unsigned char c0 = static_cast<unsigned char>(encoded[i]);
    const unsigned char c1 = static_cast<unsigned char>(encoded[i + 1]);
    const unsigned char c2 = static_cast<unsigned char>(encoded[i + 2]);
    const unsigned char c3 = static_cast<unsigned char>(encoded[i + 3]);
    const int v0 = kDec[c0];
    const int v1 = kDec[c1];
    if (v0 < 0 || v1 < 0) {
      return tok_fail(ErrorCode::kMalformed, "invalid base64 character", {},
                      file);
    }
    const bool pad2 = (c2 == '=');
    const bool pad3 = (c3 == '=');
    if (pad2 && !pad3) {
      return tok_fail(ErrorCode::kMalformed, "invalid base64 padding", {},
                      file);
    }
    if ((pad2 || pad3) && i + 4 != encoded.size()) {
      return tok_fail(ErrorCode::kMalformed, "interior base64 padding", {},
                      file);
    }
    const int v2 = pad2 ? 0 : kDec[c2];
    const int v3 = pad3 ? 0 : kDec[c3];
    if ((!pad2 && v2 < 0) || (!pad3 && v3 < 0)) {
      return tok_fail(ErrorCode::kMalformed, "invalid base64 character", {},
                      file);
    }
    const std::uint32_t bits = (static_cast<std::uint32_t>(v0) << 18U) |
                               (static_cast<std::uint32_t>(v1) << 12U) |
                               (static_cast<std::uint32_t>(v2) << 6U) |
                               static_cast<std::uint32_t>(v3);
    out.push_back(static_cast<char>((bits >> 16U) & 0xFFU));
    if (!pad2) {
      out.push_back(static_cast<char>((bits >> 8U) & 0xFFU));
    }
    if (!pad3) {
      out.push_back(static_cast<char>(bits & 0xFFU));
    }
  }
  return out;
}

std::size_t next_power_of_two(std::size_t n) noexcept {
  std::size_t p = 1;
  while (p < n) {
    p <<= 1U;
  }
  return p;
}

// Intermediate representation collected by any source compiler before emitting
// `tokenizer.bin`.
struct CompiledModelIR {
  detail::Algorithm algorithm = detail::Algorithm::kBpeMerges;
  detail::PromptProtocol prompt_protocol = detail::PromptProtocol::kNone;
  std::uint32_t normalizer_flags = 0;
  std::uint32_t pretok_flags = 0;
  std::uint32_t decode_flags = 0;
  std::uint32_t model_flags = 0;
  std::uint64_t model_vocab_size = 0;
  std::uint32_t bos_token = detail::kNoToken;
  std::uint32_t pad_token = detail::kNoToken;
  std::uint32_t unk_token = detail::kNoToken;
  std::vector<std::uint32_t> eos_tokens;
  std::string regex_pattern;
  std::string prompt_meta;

  struct TokenRecord {
    std::string text;
    std::uint32_t flags = detail::token_flags::kUnused;
    float score = 0.0f;
  };
  std::vector<TokenRecord> tokens;
  std::vector<std::pair<std::uint32_t, std::uint32_t>> merges;  // (left, right)
  std::vector<detail::AddedTokenEntry> added_tokens;
  std::array<std::uint32_t, 256> byte_tokens{};

  CompiledModelIR() { byte_tokens.fill(detail::kNoToken); }
};

std::optional<std::uint32_t> lookup_ir_token(const CompiledModelIR& ir,
                                             std::string_view text) {
  for (std::size_t i = 0; i < ir.tokens.size(); ++i) {
    if ((ir.tokens[i].flags & detail::token_flags::kUnused) == 0 &&
        ir.tokens[i].text == text) {
      return static_cast<std::uint32_t>(i);
    }
  }
  return std::nullopt;
}

std::string normalize_newlines(std::string_view text) {
  std::string out;
  out.reserve(text.size());
  for (std::size_t i = 0; i < text.size(); ++i) {
    if (text[i] == '\r' && i + 1 < text.size() && text[i + 1] == '\n') {
      continue;
    }
    out.push_back(text[i]);
  }
  return out;
}

struct ParsedCustomChatML {
  std::string prefix;
  std::string role_prefix;
  std::string mid;
  std::string suffix;
  std::string gen_prompt;
};

// Strictly parses a simple ChatML Jinja template subset:
//   [static_prefix]
//   {% for <var> in messages %} <body using var.role then var.content>
//   {% endfor %}
//   [{% if add_generation_prompt %} <static_gen_prompt> {% endif %}]
// Returns std::nullopt on any unrecognized Jinja tag, filter, variable or
// control flow so unsupported semantics are rejected explicitly rather than
// silently ignored.
std::optional<ParsedCustomChatML> parse_custom_chatml_template(
    std::string_view tpl) {
  std::size_t pos = 0;

  auto skip_ws = [&]() {
    while (pos < tpl.size() && (tpl[pos] == ' ' || tpl[pos] == '\t' ||
                                tpl[pos] == '\n' || tpl[pos] == '\r')) {
      ++pos;
    }
  };

  auto parse_quoted_string = [&](std::string_view expr,
                                 std::size_t& p) -> std::optional<std::string> {
    if (p >= expr.size() || (expr[p] != '\'' && expr[p] != '"')) {
      return std::nullopt;
    }
    const char quote = expr[p++];
    std::string out;
    while (p < expr.size()) {
      const char c = expr[p++];
      if (c == quote) {
        return out;
      }
      if (c == '\\') {
        if (p >= expr.size()) {
          return std::nullopt;
        }
        const char esc = expr[p++];
        switch (esc) {
          case 'n':
            out.push_back('\n');
            break;
          case 'r':
            out.push_back('\r');
            break;
          case 't':
            out.push_back('\t');
            break;
          case '\\':
            out.push_back('\\');
            break;
          case '\'':
            out.push_back('\'');
            break;
          case '"':
            out.push_back('"');
            break;
          default:
            return std::nullopt;
        }
      } else {
        out.push_back(c);
      }
    }
    return std::nullopt;
  };

  // Parses an expression containing only string literals concatenated with '+'
  // or '~'.
  auto parse_static_expr =
      [&](std::string_view expr) -> std::optional<std::string> {
    std::size_t p = 0;
    auto sw = [&]() {
      while (p < expr.size() && (expr[p] == ' ' || expr[p] == '\t' ||
                                 expr[p] == '\n' || expr[p] == '\r')) {
        ++p;
      }
    };
    sw();
    std::string out;
    bool expect_term = true;
    while (p < expr.size()) {
      sw();
      if (p >= expr.size()) {
        break;
      }
      if (!expect_term) {
        if (expr[p] == '+' || expr[p] == '~') {
          ++p;
          expect_term = true;
          continue;
        }
        return std::nullopt;
      }
      auto s = parse_quoted_string(expr, p);
      if (!s) {
        return std::nullopt;
      }
      out.append(*s);
      expect_term = false;
    }
    if (expect_term) {
      return std::nullopt;
    }
    return out;
  };

  // Reads static text and {{ static_expr }} chunks until the next '{%' tag or
  // end of string.
  auto parse_static_chunk = [&]() -> std::optional<std::string> {
    std::string out;
    while (pos < tpl.size()) {
      if (tpl.substr(pos).starts_with("{%")) {
        break;
      }
      if (tpl.substr(pos).starts_with("{{")) {
        std::size_t expr_start = pos + 2;
        if (expr_start < tpl.size() && tpl[expr_start] == '-') {
          ++expr_start;
        }
        const std::size_t close = tpl.find("}}", expr_start);
        if (close == std::string_view::npos) {
          return std::nullopt;
        }
        std::size_t expr_end = close;
        if (expr_end > expr_start && tpl[expr_end - 1] == '-') {
          --expr_end;
        }
        auto val =
            parse_static_expr(tpl.substr(expr_start, expr_end - expr_start));
        if (!val) {
          return std::nullopt;
        }
        out.append(*val);
        pos = close + 2;
        continue;
      }
      if (tpl.substr(pos).starts_with("{#")) {
        const std::size_t close = tpl.find("#}", pos + 2);
        if (close == std::string_view::npos) {
          return std::nullopt;
        }
        pos = close + 2;
        continue;
      }
      out.push_back(tpl[pos++]);
    }
    return out;
  };

  auto read_block_tag = [&]() -> std::optional<std::string_view> {
    if (!tpl.substr(pos).starts_with("{%")) {
      return std::nullopt;
    }
    std::size_t start = pos + 2;
    if (start < tpl.size() && tpl[start] == '-') {
      ++start;
    }
    const std::size_t close = tpl.find("%}", start);
    if (close == std::string_view::npos) {
      return std::nullopt;
    }
    std::size_t end = close;
    if (end > start && tpl[end - 1] == '-') {
      --end;
    }
    while (start < end && (tpl[start] == ' ' || tpl[start] == '\t' ||
                           tpl[start] == '\n' || tpl[start] == '\r')) {
      ++start;
    }
    while (end > start && (tpl[end - 1] == ' ' || tpl[end - 1] == '\t' ||
                           tpl[end - 1] == '\n' || tpl[end - 1] == '\r')) {
      --end;
    }
    pos = close + 2;
    return tpl.substr(start, end - start);
  };

  ParsedCustomChatML out;
  auto leading = parse_static_chunk();
  if (!leading) {
    return std::nullopt;
  }
  out.prefix = std::move(*leading);

  // Expect `for <var> in messages`.
  auto for_tag = read_block_tag();
  if (!for_tag || !for_tag->starts_with("for ")) {
    return std::nullopt;
  }
  std::string_view rest = for_tag->substr(4);
  while (!rest.empty() && rest.front() == ' ') {
    rest.remove_prefix(1);
  }
  const std::size_t sp = rest.find(' ');
  if (sp == std::string_view::npos || sp == 0) {
    return std::nullopt;
  }
  const std::string_view loop_var = rest.substr(0, sp);
  rest.remove_prefix(sp);
  while (!rest.empty() && rest.front() == ' ') {
    rest.remove_prefix(1);
  }
  if (rest != "in messages") {
    return std::nullopt;
  }

  // Parse loop body up to `{% endfor %}`.
  int stage = 0;  // 0 = before role, 1 = between role & content, 2 = after.
  auto append_stage = [&](std::string_view s) {
    if (stage == 0) {
      out.role_prefix.append(s);
    } else if (stage == 1) {
      out.mid.append(s);
    } else {
      out.suffix.append(s);
    }
  };

  auto parse_loop_expr = [&](std::string_view expr) -> bool {
    std::size_t p = 0;
    auto sw = [&]() {
      while (p < expr.size() && (expr[p] == ' ' || expr[p] == '\t' ||
                                 expr[p] == '\n' || expr[p] == '\r')) {
        ++p;
      }
    };
    bool expect_term = true;
    while (p < expr.size()) {
      sw();
      if (p >= expr.size()) {
        break;
      }
      if (!expect_term) {
        if (expr[p] == '+' || expr[p] == '~') {
          ++p;
          expect_term = true;
          continue;
        }
        return false;
      }
      if (expr[p] == '\'' || expr[p] == '"') {
        auto s = parse_quoted_string(expr, p);
        if (!s) {
          return false;
        }
        append_stage(*s);
        expect_term = false;
        continue;
      }
      // Match `<var>.role`, `<var>['role']`, `<var>["role"]`, or content.
      const std::string_view tail = expr.substr(p);
      auto match_field = [&](std::string_view field) -> std::size_t {
        const std::string dot =
            std::string(loop_var) + "." + std::string(field);
        if (tail.starts_with(dot)) {
          return dot.size();
        }
        const std::string sq =
            std::string(loop_var) + "['" + std::string(field) + "']";
        if (tail.starts_with(sq)) {
          return sq.size();
        }
        const std::string dq =
            std::string(loop_var) + "[\"" + std::string(field) + "\"]";
        if (tail.starts_with(dq)) {
          return dq.size();
        }
        return 0;
      };
      if (const std::size_t n = match_field("role"); n > 0) {
        if (stage != 0) {
          return false;
        }
        stage = 1;
        p += n;
        expect_term = false;
        continue;
      }
      if (const std::size_t n = match_field("content"); n > 0) {
        if (stage != 1) {
          return false;
        }
        stage = 2;
        p += n;
        expect_term = false;
        continue;
      }
      return false;
    }
    return !expect_term;
  };

  while (pos < tpl.size()) {
    if (tpl.substr(pos).starts_with("{%")) {
      auto tag = read_block_tag();
      if (!tag || *tag != "endfor") {
        return std::nullopt;
      }
      break;
    }
    if (tpl.substr(pos).starts_with("{{")) {
      std::size_t expr_start = pos + 2;
      if (expr_start < tpl.size() && tpl[expr_start] == '-') {
        ++expr_start;
      }
      const std::size_t close = tpl.find("}}", expr_start);
      if (close == std::string_view::npos) {
        return std::nullopt;
      }
      std::size_t expr_end = close;
      if (expr_end > expr_start && tpl[expr_end - 1] == '-') {
        --expr_end;
      }
      if (!parse_loop_expr(tpl.substr(expr_start, expr_end - expr_start))) {
        return std::nullopt;
      }
      pos = close + 2;
      continue;
    }
    append_stage(tpl.substr(pos, 1));
    ++pos;
  }
  if (stage != 2) {
    return std::nullopt;
  }

  skip_ws();
  if (pos < tpl.size()) {
    auto if_tag = read_block_tag();
    if (!if_tag || *if_tag != "if add_generation_prompt") {
      return std::nullopt;
    }
    auto gen = parse_static_chunk();
    if (!gen) {
      return std::nullopt;
    }
    out.gen_prompt = std::move(*gen);
    auto endif_tag = read_block_tag();
    if (!endif_tag || *endif_tag != "endif") {
      return std::nullopt;
    }
    skip_ws();
  }
  if (pos != tpl.size()) {
    return std::nullopt;
  }
  return out;
}

Result<void> classify_and_validate_prompt(
    const models::ResolvedModel& model, TokenizerSelection selection,
    const CompiledModelIR& ir, const std::optional<std::string>& template_text,
    bool has_explicit_override, detail::PromptProtocol& out_protocol,
    std::uint32_t& io_model_flags, std::string& out_prompt_meta) {
  const std::string& artifact_id = model.artifact.manifest.id.hex;
  if (model.family == "qwen4_moe" &&
      selection == TokenizerSelection::kPrimary && !has_explicit_override &&
      !template_text.has_value()) {
    // Native Qwen4 segment protocol (encoding_qwen4.py).
    for (const std::string_view req :
         {"<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>",
          "</tool_call>"}) {
      if (!lookup_ir_token(ir, req)) {
        return tok_fail(ErrorCode::kInconsistent,
                        "Qwen4 tokenizer is missing required protocol token " +
                            std::string(req),
                        artifact_id);
      }
    }
    out_protocol = detail::PromptProtocol::kQwen4Protocol;
    io_model_flags |= detail::model_flags::kPromptDefaultThinking |
                      detail::model_flags::kPromptDefaultPreserveThinking;
    io_model_flags &= ~detail::model_flags::kPromptFlatTemplateBoundary;
    out_prompt_meta = "qwen4_native_v1";
    return {};
  }

  if (!template_text.has_value() || template_text->empty()) {
    out_protocol = detail::PromptProtocol::kNone;
    return {};
  }

  const std::string norm_tpl = normalize_newlines(*template_text);

  // The native formatters implement specific, complete templates. Compare
  // the LF-normalized source once at compilation. A local template may also
  // explicitly include a built-in by name. Never infer semantics from markers.
  const auto digest =
      internal::to_hex(internal::sha256(internal::as_bytes(norm_tpl)));
  if (norm_tpl == "{% include 'metallm/qwen4_compat' %}" ||
      digest ==
          "fa5c7fb06ab489f810663114f507c0473460162d89721c3b6b85081a1b65da4f") {
    for (const std::string_view req :
         {"<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>",
          "</tool_call>"}) {
      if (!lookup_ir_token(ir, req)) {
        return tok_fail(ErrorCode::kInconsistent,
                        "Qwen4 compatibility tokenizer is missing required "
                        "protocol token " +
                            std::string(req),
                        artifact_id);
      }
    }
    out_protocol = detail::PromptProtocol::kQwen4Protocol;
    io_model_flags |= detail::model_flags::kPromptDefaultThinking |
                      detail::model_flags::kPromptDefaultPreserveThinking |
                      detail::model_flags::kPromptFlatTemplateBoundary;
    out_prompt_meta = "qwen4_compat_jinja_v1";
    return {};
  }

  if (norm_tpl == "{% include 'metallm/gemma4' %}" ||
      digest ==
          "ae53464bf3be25802b3a5b37def7fd89667067d7577049b3b2d74c4d8de4c6d4") {
    for (const std::string_view req :
         {"<|turn>", "<turn|>", "<|channel>", "<channel|>", "<|tool>",
          "<tool|>", "<|tool_call>", "<tool_call|>", "<|tool_response>",
          "<tool_response|>", "<|\"|>"}) {
      if (!lookup_ir_token(ir, req)) {
        return tok_fail(ErrorCode::kInconsistent,
                        "Gemma 4 tokenizer is missing required chat token " +
                            std::string(req),
                        artifact_id);
      }
    }
    out_protocol = detail::PromptProtocol::kGemma4Turn;
    // Gemma 4 template defaults: enable_thinking=false,
    // preserve_thinking=false.
    io_model_flags &= ~(detail::model_flags::kPromptDefaultThinking |
                        detail::model_flags::kPromptDefaultPreserveThinking);
    out_prompt_meta = "gemma4_jinja_v1";
    return {};
  }

  if (norm_tpl == "{% include 'metallm/qwen3' %}" ||
      digest ==
          "a55ee1b1660128b7098723e0abcd92caa0788061051c62d51cbe87d9cf1974d8") {
    for (const std::string_view req :
         {"<|im_start|>", "<|im_end|>", "<think>", "</think>"}) {
      if (!lookup_ir_token(ir, req)) {
        return tok_fail(ErrorCode::kInconsistent,
                        "Qwen3 tokenizer is missing required chat token " +
                            std::string(req),
                        artifact_id);
      }
    }
    out_protocol = detail::PromptProtocol::kQwen3ChatML;
    io_model_flags |= detail::model_flags::kPromptDefaultThinking;
    io_model_flags &= ~detail::model_flags::kPromptDefaultPreserveThinking;
    out_prompt_meta = "qwen3_jinja_v1";
    return {};
  }

  if (const auto custom = parse_custom_chatml_template(norm_tpl)) {
    using internal::JsonValue;
    out_protocol = detail::PromptProtocol::kGenericChatML;
    out_prompt_meta = internal::write_json(JsonValue::make_object({
        {"prefix", JsonValue::make_string(custom->prefix)},
        {"role_prefix", JsonValue::make_string(custom->role_prefix)},
        {"mid", JsonValue::make_string(custom->mid)},
        {"suffix", JsonValue::make_string(custom->suffix)},
        {"gen_prompt", JsonValue::make_string(custom->gen_prompt)},
    }));
    return {};
  }

  return tok_fail(
      ErrorCode::kUnsupported,
      "chat template uses unsupported Jinja syntax or semantics outside the "
      "compiled profiles",
      artifact_id);
}

// Reads a leased file from `lease` into a string up to
// `kMaxTokenizerSourceBytes`.
Result<std::string> read_leased_file(const models::ArtifactHandle& lease,
                                     std::uint32_t file_index) {
  const auto& files = lease.manifest().files;
  if (file_index >= files.size()) {
    return tok_fail(ErrorCode::kInconsistent,
                    "tokenizer file index out of range",
                    lease.manifest().id.hex);
  }
  const std::string& rel = files[file_index].path;
  if (files[file_index].length > kMaxTokenizerSourceBytes) {
    return tok_fail(ErrorCode::kLimitExceeded,
                    "tokenizer asset exceeds size limit",
                    lease.manifest().id.hex, rel);
  }
  auto mapped = lease.map_file(file_index);
  if (!mapped) {
    Error err = mapped.error();
    err.stage = kStage;
    return std::unexpected(std::move(err));
  }
  const auto bytes = mapped->bytes();
  return std::string(reinterpret_cast<const char*>(bytes.data()), bytes.size());
}

Result<internal::JsonValue> parse_json_asset(std::string_view text,
                                             std::string_view file) {
  internal::JsonLimits limits;
  limits.max_bytes = kMaxTokenizerSourceBytes;
  limits.max_values = kMaxJsonValues;
  limits.max_string_bytes = 32ULL << 20U;
  return internal::parse_json(text, limits, kStage, file);
}

Result<void> parse_normalizer_json(const internal::JsonValue* node,
                                   CompiledModelIR& ir,
                                   const std::string& file) {
  if (node == nullptr || node->kind == internal::JsonValue::Kind::kNull) {
    return {};
  }
  if (!node->is_object()) {
    return tok_fail(ErrorCode::kMalformed, "normalizer must be an object", {},
                    file);
  }
  const auto* type =
      node->find("type") ? node->find("type")->as_string() : nullptr;
  if (type == nullptr) {
    return tok_fail(ErrorCode::kMalformed, "normalizer missing type", {}, file);
  }
  if (*type == "NFC") {
    ir.normalizer_flags |= detail::norm_flags::kNfc;
    return {};
  }
  if (*type == "Replace") {
    const auto* pat = node->find("pattern");
    const auto* content =
        node->find("content") ? node->find("content")->as_string() : nullptr;
    const auto* str_pat =
        (pat != nullptr && pat->is_object() && pat->find("String") != nullptr)
            ? pat->find("String")->as_string()
            : nullptr;
    if (str_pat != nullptr && content != nullptr && *str_pat == " " &&
        *content == detail::kMetaspace) {
      ir.normalizer_flags |= detail::norm_flags::kReplaceSpaceWithMetaspace;
      return {};
    }
    return tok_fail(ErrorCode::kUnsupported,
                    "unsupported Replace normalizer pattern/content", {}, file);
  }
  if (*type == "Prepend") {
    const auto* prepend =
        node->find("prepend") ? node->find("prepend")->as_string() : nullptr;
    if (prepend != nullptr && *prepend == detail::kMetaspace) {
      ir.normalizer_flags |= detail::norm_flags::kAddDummyPrefix;
      return {};
    }
    return tok_fail(ErrorCode::kUnsupported,
                    "unsupported Prepend normalizer string", {}, file);
  }
  if (*type == "Sequence") {
    const auto* items = node->find("normalizers");
    if (items == nullptr || !items->is_array()) {
      return tok_fail(ErrorCode::kMalformed,
                      "Sequence normalizer missing normalizers array", {},
                      file);
    }
    for (const auto& item : items->items) {
      if (auto ok = parse_normalizer_json(&item, ir, file); !ok) {
        return ok;
      }
    }
    return {};
  }
  return tok_fail(ErrorCode::kUnsupported,
                  "unsupported tokenizer normalizer type: " + *type, {}, file);
}

Result<void> parse_pretokenizer_json(const internal::JsonValue* node,
                                     CompiledModelIR& ir,
                                     const std::string& file) {
  if (node == nullptr || node->kind == internal::JsonValue::Kind::kNull) {
    return {};
  }
  if (!node->is_object()) {
    return tok_fail(ErrorCode::kMalformed, "pre_tokenizer must be an object",
                    {}, file);
  }
  const auto* type =
      node->find("type") ? node->find("type")->as_string() : nullptr;
  if (type == nullptr) {
    return tok_fail(ErrorCode::kMalformed, "pre_tokenizer missing type", {},
                    file);
  }
  if (*type == "Sequence") {
    const auto* items = node->find("pretokenizers");
    if (items == nullptr || !items->is_array()) {
      return tok_fail(ErrorCode::kMalformed,
                      "Sequence pre_tokenizer missing pretokenizers array", {},
                      file);
    }
    for (const auto& item : items->items) {
      if (auto ok = parse_pretokenizer_json(&item, ir, file); !ok) {
        return ok;
      }
    }
    return {};
  }
  if (*type == "Split") {
    const auto* pat = node->find("pattern");
    const auto* behavior =
        node->find("behavior") ? node->find("behavior")->as_string() : nullptr;
    const bool invert = node->find("invert")
                            ? node->find("invert")->as_bool().value_or(false)
                            : false;
    if (pat == nullptr || !pat->is_object() || behavior == nullptr || invert) {
      return tok_fail(ErrorCode::kUnsupported,
                      "unsupported Split pre_tokenizer configuration", {},
                      file);
    }
    if (const auto* regex =
            pat->find("Regex") ? pat->find("Regex")->as_string() : nullptr) {
      if (*behavior != "Isolated") {
        return tok_fail(ErrorCode::kUnsupported,
                        "unsupported Split regex behavior: " + *behavior, {},
                        file);
      }
      if (!ir.regex_pattern.empty()) {
        return tok_fail(
            ErrorCode::kUnsupported,
            "multiple regex splits in pre_tokenizer are unsupported", {}, file);
      }
      ir.pretok_flags |= detail::pretok_flags::kRegexSplitIsolated;
      ir.regex_pattern = *regex;
      return {};
    }
    if (const auto* str =
            pat->find("String") ? pat->find("String")->as_string() : nullptr) {
      if (*str == " " && *behavior == "MergedWithPrevious") {
        ir.pretok_flags |= detail::pretok_flags::kSplitSpaceMergedPrev;
        return {};
      }
      return tok_fail(ErrorCode::kUnsupported,
                      "unsupported Split string pre_tokenizer", {}, file);
    }
    return tok_fail(ErrorCode::kUnsupported,
                    "unsupported Split pattern variant", {}, file);
  }
  if (*type == "ByteLevel") {
    ir.pretok_flags |= detail::pretok_flags::kByteLevel;
    const bool add_prefix =
        node->find("add_prefix_space")
            ? node->find("add_prefix_space")->as_bool().value_or(false)
            : false;
    if (add_prefix) {
      ir.pretok_flags |= detail::pretok_flags::kByteLevelAddPrefixSpace;
    }
    const bool use_regex =
        node->find("use_regex")
            ? node->find("use_regex")->as_bool().value_or(true)
            : true;
    if (use_regex && ir.regex_pattern.empty()) {
      ir.pretok_flags |= detail::pretok_flags::kRegexSplitIsolated;
      ir.regex_pattern = std::string(kDefaultGpt2Regex);
    }
    return {};
  }
  if (*type == "Metaspace") {
    const auto* rep = node->find("replacement")
                          ? node->find("replacement")->as_string()
                          : nullptr;
    if (rep != nullptr && *rep != detail::kMetaspace) {
      return tok_fail(ErrorCode::kUnsupported,
                      "unsupported Metaspace replacement character", {}, file);
    }
    ir.normalizer_flags |= detail::norm_flags::kReplaceSpaceWithMetaspace;
    const bool prepend_always =
        node->find("prepend_scheme") &&
        node->find("prepend_scheme")->as_string() != nullptr &&
        *node->find("prepend_scheme")->as_string() == "always";
    const bool add_prefix =
        node->find("add_prefix_space")
            ? node->find("add_prefix_space")->as_bool().value_or(false)
            : prepend_always;
    if (add_prefix) {
      ir.normalizer_flags |= detail::norm_flags::kAddDummyPrefix;
    }
    return {};
  }
  return tok_fail(ErrorCode::kUnsupported,
                  "unsupported pre_tokenizer type: " + *type, {}, file);
}

Result<void> parse_decoder_json(const internal::JsonValue* node,
                                CompiledModelIR& ir, const std::string& file) {
  if (node == nullptr || node->kind == internal::JsonValue::Kind::kNull) {
    return {};
  }
  if (!node->is_object()) {
    return tok_fail(ErrorCode::kMalformed, "decoder must be an object", {},
                    file);
  }
  const auto* type =
      node->find("type") ? node->find("type")->as_string() : nullptr;
  if (type == nullptr) {
    return tok_fail(ErrorCode::kMalformed, "decoder missing type", {}, file);
  }
  if (*type == "Sequence") {
    const auto* items = node->find("decoders");
    if (items == nullptr || !items->is_array()) {
      return tok_fail(ErrorCode::kMalformed,
                      "Sequence decoder missing decoders array", {}, file);
    }
    for (const auto& item : items->items) {
      if (auto ok = parse_decoder_json(&item, ir, file); !ok) {
        return ok;
      }
    }
    return {};
  }
  if (*type == "ByteLevel") {
    ir.decode_flags |= detail::decode_flags::kByteLevel;
    return {};
  }
  if (*type == "Replace") {
    const auto* pat = node->find("pattern");
    const auto* content =
        node->find("content") ? node->find("content")->as_string() : nullptr;
    const auto* str_pat =
        (pat != nullptr && pat->is_object() && pat->find("String") != nullptr)
            ? pat->find("String")->as_string()
            : nullptr;
    if (str_pat != nullptr && content != nullptr &&
        *str_pat == detail::kMetaspace && *content == " ") {
      ir.decode_flags |= detail::decode_flags::kReplaceMetaspace;
      return {};
    }
    return tok_fail(ErrorCode::kUnsupported,
                    "unsupported Replace decoder pattern/content", {}, file);
  }
  if (*type == "ByteFallback") {
    ir.decode_flags |= detail::decode_flags::kByteFallback;
    return {};
  }
  if (*type == "Fuse") {
    return {};  // Incremental stream naturally fuses tokens.
  }
  if (*type == "Strip") {
    const auto* content =
        node->find("content") ? node->find("content")->as_string() : nullptr;
    const auto start =
        node->find("start") ? node->find("start")->as_uint64().value_or(0) : 0;
    if (content != nullptr && *content == " " && start == 1) {
      ir.decode_flags |= detail::decode_flags::kStripLeadingSpace;
      return {};
    }
    return tok_fail(ErrorCode::kUnsupported, "unsupported Strip decoder", {},
                    file);
  }
  if (*type == "Metaspace") {
    ir.decode_flags |= detail::decode_flags::kReplaceMetaspace;
    return {};
  }
  return tok_fail(ErrorCode::kUnsupported, "unsupported decoder type: " + *type,
                  {}, file);
}

void populate_byte_tokens(CompiledModelIR& ir) {
  const auto& bl = detail::byte_level_tables();
  std::map<std::string_view, std::uint32_t> vocab_map;
  for (std::size_t i = 0; i < ir.tokens.size(); ++i) {
    if ((ir.tokens[i].flags & detail::token_flags::kUnused) == 0) {
      vocab_map.emplace(ir.tokens[i].text, static_cast<std::uint32_t>(i));
    }
  }
  for (std::uint32_t b = 0; b < 256; ++b) {
    if ((ir.pretok_flags & detail::pretok_flags::kByteLevel) != 0) {
      if (const auto it = vocab_map.find(bl.byte_to_utf8[b]);
          it != vocab_map.end()) {
        ir.byte_tokens[b] = it->second;
      }
    } else if (ir.algorithm == detail::Algorithm::kTiktokenBpe) {
      const char ch = static_cast<char>(b);
      if (const auto it = vocab_map.find(std::string_view(&ch, 1));
          it != vocab_map.end()) {
        ir.byte_tokens[b] = it->second;
      }
    } else {
      char buf[8];
      std::snprintf(buf, sizeof(buf), "<0x%02X>", b);
      if (const auto it = vocab_map.find(buf); it != vocab_map.end()) {
        ir.byte_tokens[b] = it->second;
        ir.tokens[it->second].flags |= detail::token_flags::kByteFallback;
      }
    }
  }
}

Result<void> compile_from_tokenizer_json(const models::ArtifactHandle& lease,
                                         std::uint32_t file_index,
                                         CompiledModelIR& ir,
                                         const std::stop_token& stop) {
  if (stop.stop_requested()) {
    return tok_fail(ErrorCode::kCancelled, "tokenizer compilation cancelled",
                    lease.manifest().id.hex);
  }
  const std::string& file = lease.manifest().files[file_index].path;
  auto text = read_leased_file(lease, file_index);
  if (!text) {
    return std::unexpected(text.error());
  }
  auto root = parse_json_asset(*text, file);
  if (!root) {
    return std::unexpected(root.error());
  }
  if (!root->is_object()) {
    return tok_fail(ErrorCode::kMalformed,
                    "tokenizer.json root must be an object",
                    lease.manifest().id.hex, file);
  }

  if (auto ok = parse_normalizer_json(root->find("normalizer"), ir, file);
      !ok) {
    return ok;
  }
  if (auto ok = parse_pretokenizer_json(root->find("pre_tokenizer"), ir, file);
      !ok) {
    return ok;
  }
  if (auto ok = parse_decoder_json(root->find("decoder"), ir, file); !ok) {
    return ok;
  }

  const auto* model_node = root->find("model");
  if (model_node == nullptr || !model_node->is_object()) {
    return tok_fail(ErrorCode::kMalformed, "tokenizer.json missing model",
                    lease.manifest().id.hex, file);
  }
  const auto* model_type = model_node->find("type")
                               ? model_node->find("type")->as_string()
                               : nullptr;
  if (model_type == nullptr) {
    return tok_fail(ErrorCode::kMalformed, "tokenizer.json model missing type",
                    lease.manifest().id.hex, file);
  }

  std::map<std::string_view, std::uint32_t> vocab_index;
  if (*model_type == "BPE") {
    ir.algorithm = detail::Algorithm::kBpeMerges;
    if (model_node->find("byte_fallback") &&
        model_node->find("byte_fallback")->as_bool().value_or(false)) {
      ir.model_flags |= detail::model_flags::kByteFallback;
    }
    if (model_node->find("fuse_unk") &&
        model_node->find("fuse_unk")->as_bool().value_or(false)) {
      ir.model_flags |= detail::model_flags::kFuseUnk;
    }
    const auto* vocab_node = model_node->find("vocab");
    if (vocab_node == nullptr || !vocab_node->is_object()) {
      return tok_fail(ErrorCode::kMalformed, "BPE model missing vocab object",
                      lease.manifest().id.hex, file);
    }
    std::uint32_t max_id = 0;
    bool any_vocab = false;
    for (const auto& [piece, val] : vocab_node->members) {
      const auto id = val.as_uint64();
      if (!id || *id >= (1ULL << 24U)) {
        return tok_fail(ErrorCode::kMalformed,
                        "invalid vocab token id for piece: " + piece,
                        lease.manifest().id.hex, file);
      }
      max_id = std::max(max_id, static_cast<std::uint32_t>(*id));
      any_vocab = true;
    }
    if (!any_vocab) {
      return tok_fail(ErrorCode::kMalformed, "BPE vocab is empty",
                      lease.manifest().id.hex, file);
    }
    ir.tokens.resize(static_cast<std::size_t>(max_id) + 1);
    for (const auto& [piece, val] : vocab_node->members) {
      const auto id_opt = val.as_uint64();
      if (!id_opt || *id_opt >= ir.tokens.size()) {
        return tok_fail(ErrorCode::kMalformed, "invalid vocab token id",
                        lease.manifest().id.hex, file);
      }
      const auto id = static_cast<std::uint32_t>(*id_opt);
      ir.tokens[id].text = piece;
      ir.tokens[id].flags = 0;
      vocab_index[ir.tokens[id].text] = id;
    }
    if (const auto* unk = model_node->find("unk_token");
        unk != nullptr && unk->is_string()) {
      if (const auto it = vocab_index.find(*unk->as_string());
          it != vocab_index.end()) {
        ir.unk_token = it->second;
      }
    }
    if (const auto* merges_node = model_node->find("merges")) {
      if (!merges_node->is_array()) {
        return tok_fail(ErrorCode::kMalformed, "BPE merges must be an array",
                        lease.manifest().id.hex, file);
      }
      ir.merges.reserve(merges_node->items.size());
      for (const auto& item : merges_node->items) {
        if (stop.stop_requested()) {
          return tok_fail(ErrorCode::kCancelled,
                          "tokenizer compilation cancelled",
                          lease.manifest().id.hex);
        }
        std::string_view left_sv;
        std::string_view right_sv;
        if (item.is_string()) {
          const std::string_view line = *item.as_string();
          const std::size_t sp = line.find(' ');
          if (sp == std::string_view::npos ||
              line.find(' ', sp + 1) != std::string_view::npos) {
            return tok_fail(ErrorCode::kMalformed, "malformed BPE merge string",
                            lease.manifest().id.hex, file);
          }
          left_sv = line.substr(0, sp);
          right_sv = line.substr(sp + 1);
        } else if (item.is_array() && item.items.size() == 2 &&
                   item.items[0].is_string() && item.items[1].is_string()) {
          left_sv = *item.items[0].as_string();
          right_sv = *item.items[1].as_string();
        } else {
          return tok_fail(ErrorCode::kMalformed, "malformed BPE merge entry",
                          lease.manifest().id.hex, file);
        }
        const auto lit = vocab_index.find(left_sv);
        const auto rit = vocab_index.find(right_sv);
        if (lit == vocab_index.end() || rit == vocab_index.end()) {
          continue;  // Ignore merge referencing undefined piece.
        }
        ir.merges.emplace_back(lit->second, rit->second);
      }
    }
  } else if (*model_type == "Unigram") {
    ir.algorithm = detail::Algorithm::kUnigram;
    const auto* vocab_node = model_node->find("vocab");
    if (vocab_node == nullptr || !vocab_node->is_array() ||
        vocab_node->items.empty()) {
      return tok_fail(ErrorCode::kMalformed,
                      "Unigram model missing vocab array",
                      lease.manifest().id.hex, file);
    }
    ir.tokens.resize(vocab_node->items.size());
    for (std::size_t i = 0; i < vocab_node->items.size(); ++i) {
      const auto& item = vocab_node->items[i];
      const auto score_opt = (item.is_array() && item.items.size() == 2)
                                 ? item.items[1].as_double()
                                 : std::nullopt;
      if (!score_opt || !item.items[0].is_string()) {
        return tok_fail(ErrorCode::kMalformed, "malformed Unigram vocab entry",
                        lease.manifest().id.hex, file);
      }
      ir.tokens[i].text = *item.items[0].as_string();
      ir.tokens[i].flags = 0;
      ir.tokens[i].score = static_cast<float>(*score_opt);
    }
    if (const auto* unk = model_node->find("unk_id"); unk != nullptr) {
      if (const auto unk_id = unk->as_uint64();
          unk_id && *unk_id < ir.tokens.size()) {
        ir.unk_token = static_cast<std::uint32_t>(*unk_id);
      }
    }
  } else {
    return tok_fail(ErrorCode::kUnsupported,
                    "unsupported tokenizer.json model type: " + *model_type,
                    lease.manifest().id.hex, file);
  }

  // Overlay added_tokens.
  if (const auto* added_node = root->find("added_tokens")) {
    if (!added_node->is_array()) {
      return tok_fail(ErrorCode::kMalformed, "added_tokens must be an array",
                      lease.manifest().id.hex, file);
    }
    for (const auto& entry : added_node->items) {
      if (!entry.is_object()) {
        return tok_fail(ErrorCode::kMalformed,
                        "added_tokens element must be an object",
                        lease.manifest().id.hex, file);
      }
      const auto id_opt =
          entry.find("id") ? entry.find("id")->as_uint64() : std::nullopt;
      const auto* content =
          entry.find("content") ? entry.find("content")->as_string() : nullptr;
      if (!id_opt || *id_opt >= (1ULL << 24U) || content == nullptr) {
        return tok_fail(ErrorCode::kMalformed, "malformed added_tokens entry",
                        lease.manifest().id.hex, file);
      }
      const auto id = static_cast<std::uint32_t>(*id_opt);
      if (id >= ir.tokens.size()) {
        ir.tokens.resize(static_cast<std::size_t>(id) + 1);
      }
      std::uint32_t flags = detail::token_flags::kAdded;
      if (entry.find("special") &&
          entry.find("special")->as_bool().value_or(false)) {
        flags |= detail::token_flags::kSpecial | detail::token_flags::kControl;
      }
      if (entry.find("lstrip") &&
          entry.find("lstrip")->as_bool().value_or(false)) {
        flags |= detail::token_flags::kLStrip;
      }
      if (entry.find("rstrip") &&
          entry.find("rstrip")->as_bool().value_or(false)) {
        flags |= detail::token_flags::kRStrip;
      }
      if (entry.find("single_word") &&
          entry.find("single_word")->as_bool().value_or(false)) {
        flags |= detail::token_flags::kSingleWord;
      }
      if (entry.find("normalized") &&
          entry.find("normalized")->as_bool().value_or(false)) {
        flags |= detail::token_flags::kNormalized;
      }
      ir.tokens[id].text = *content;
      ir.tokens[id].flags =
          (ir.tokens[id].flags & ~detail::token_flags::kUnused) | flags;
      ir.added_tokens.push_back(
          detail::AddedTokenEntry{.token_id = id, .flags = flags});
    }
  }

  populate_byte_tokens(ir);
  return {};
}

Result<void> compile_from_vocab_and_merges(
    const models::ArtifactHandle& lease, std::uint32_t vocab_idx,
    std::uint32_t merges_idx, const internal::JsonValue* tok_config,
    CompiledModelIR& ir, const std::stop_token& stop) {
  const std::string& vocab_file = lease.manifest().files[vocab_idx].path;
  const std::string& merges_file = lease.manifest().files[merges_idx].path;
  auto vocab_text = read_leased_file(lease, vocab_idx);
  if (!vocab_text) {
    return std::unexpected(vocab_text.error());
  }
  auto vocab_json = parse_json_asset(*vocab_text, vocab_file);
  if (!vocab_json || !vocab_json->is_object()) {
    return tok_fail(ErrorCode::kMalformed, "vocab.json must be a JSON object",
                    lease.manifest().id.hex, vocab_file);
  }
  auto merges_text = read_leased_file(lease, merges_idx);
  if (!merges_text) {
    return std::unexpected(merges_text.error());
  }

  ir.algorithm = detail::Algorithm::kBpeMerges;
  ir.normalizer_flags = detail::norm_flags::kNfc;
  ir.pretok_flags = detail::pretok_flags::kRegexSplitIsolated |
                    detail::pretok_flags::kByteLevel;
  ir.decode_flags = detail::decode_flags::kByteLevel;
  ir.regex_pattern = std::string(kDefaultQwenRegex);
  if (tok_config != nullptr) {
    if (const auto* re_val = tok_config->find("pretokenize_regex");
        re_val != nullptr && re_val->is_string()) {
      ir.regex_pattern = *re_val->as_string();
    }
  }

  std::uint32_t max_id = 0;
  bool any = false;
  for (const auto& [piece, val] : vocab_json->members) {
    const auto id = val.as_uint64();
    if (!id || *id >= (1ULL << 24U)) {
      return tok_fail(ErrorCode::kMalformed, "invalid vocab.json token id",
                      lease.manifest().id.hex, vocab_file);
    }
    max_id = std::max(max_id, static_cast<std::uint32_t>(*id));
    any = true;
  }
  if (!any) {
    return tok_fail(ErrorCode::kMalformed, "vocab.json is empty",
                    lease.manifest().id.hex, vocab_file);
  }
  ir.tokens.resize(static_cast<std::size_t>(max_id) + 1);
  std::map<std::string_view, std::uint32_t> vocab_map;
  for (const auto& [piece, val] : vocab_json->members) {
    const auto id_opt = val.as_uint64();
    if (!id_opt || *id_opt >= ir.tokens.size()) {
      return tok_fail(ErrorCode::kMalformed, "invalid vocab.json token id",
                      lease.manifest().id.hex, vocab_file);
    }
    const auto id = static_cast<std::uint32_t>(*id_opt);
    ir.tokens[id].text = piece;
    ir.tokens[id].flags = 0;
    vocab_map[ir.tokens[id].text] = id;
  }

  // Parse merges.txt line by line.
  std::size_t pos = 0;
  bool first_line = true;
  while (pos < merges_text->size()) {
    if (stop.stop_requested()) {
      return tok_fail(ErrorCode::kCancelled, "tokenizer compilation cancelled",
                      lease.manifest().id.hex);
    }
    std::size_t eol = merges_text->find('\n', pos);
    if (eol == std::string::npos) {
      eol = merges_text->size();
    }
    std::string_view line(merges_text->data() + pos, eol - pos);
    if (!line.empty() && line.back() == '\r') {
      line.remove_suffix(1);
    }
    pos = (eol < merges_text->size()) ? eol + 1 : merges_text->size();
    if (line.empty()) {
      continue;
    }
    if (first_line && line.starts_with("#version:")) {
      first_line = false;
      continue;
    }
    first_line = false;
    const std::size_t sp = line.find(' ');
    if (sp == std::string_view::npos) {
      return tok_fail(ErrorCode::kMalformed, "malformed merges.txt line",
                      lease.manifest().id.hex, merges_file);
    }
    const auto lit = vocab_map.find(line.substr(0, sp));
    const auto rit = vocab_map.find(line.substr(sp + 1));
    if (lit != vocab_map.end() && rit != vocab_map.end()) {
      ir.merges.emplace_back(lit->second, rit->second);
    }
  }

  // Overlay added_tokens_decoder from tokenizer_config.json if present.
  if (tok_config != nullptr) {
    if (const auto* added = tok_config->find("added_tokens_decoder");
        added != nullptr && added->is_object()) {
      for (const auto& [id_str, entry] : added->members) {
        std::uint32_t id = 0;
        const auto [end, ec] =
            std::from_chars(id_str.data(), id_str.data() + id_str.size(), id);
        if (ec != std::errc{} || end != id_str.data() + id_str.size() ||
            !entry.is_object() || entry.find("content") == nullptr ||
            !entry.find("content")->is_string()) {
          continue;
        }
        if (id >= ir.tokens.size()) {
          ir.tokens.resize(static_cast<std::size_t>(id) + 1);
        }
        std::uint32_t flags = detail::token_flags::kAdded;
        if (entry.find("special") &&
            entry.find("special")->as_bool().value_or(false)) {
          flags |=
              detail::token_flags::kSpecial | detail::token_flags::kControl;
        }
        ir.tokens[id].text = *entry.find("content")->as_string();
        ir.tokens[id].flags = flags;
        ir.added_tokens.push_back(
            detail::AddedTokenEntry{.token_id = id, .flags = flags});
      }
    }
  }
  populate_byte_tokens(ir);
  return {};
}

Result<void> compile_from_tiktoken(const models::ArtifactHandle& lease,
                                   std::uint32_t tiktoken_idx,
                                   const internal::JsonValue* tok_config,
                                   CompiledModelIR& ir,
                                   const std::stop_token& stop) {
  const std::string& file = lease.manifest().files[tiktoken_idx].path;
  auto text = read_leased_file(lease, tiktoken_idx);
  if (!text) {
    return std::unexpected(text.error());
  }

  ir.algorithm = detail::Algorithm::kTiktokenBpe;
  ir.normalizer_flags = 0;  // Tiktoken operates on raw UTF-8 without NFC.
  ir.pretok_flags = detail::pretok_flags::kRegexSplitIsolated;
  ir.decode_flags = detail::decode_flags::kRawBytes;

  if (tok_config != nullptr && tok_config->find("pretokenize_regex") &&
      tok_config->find("pretokenize_regex")->is_string()) {
    ir.regex_pattern = *tok_config->find("pretokenize_regex")->as_string();
  } else {
    return tok_fail(ErrorCode::kInconsistent,
                    "tiktoken tokenizer requires pretokenize_regex in "
                    "tokenizer_config.json",
                    lease.manifest().id.hex, file);
  }

  std::vector<std::pair<std::uint32_t, std::string>> entries;
  entries.reserve(250000);
  std::uint32_t max_rank = 0;
  std::size_t pos = 0;
  while (pos < text->size()) {
    if (stop.stop_requested()) {
      return tok_fail(ErrorCode::kCancelled, "tokenizer compilation cancelled",
                      lease.manifest().id.hex);
    }
    std::size_t eol = text->find('\n', pos);
    if (eol == std::string::npos) {
      eol = text->size();
    }
    std::string_view line(text->data() + pos, eol - pos);
    if (!line.empty() && line.back() == '\r') {
      line.remove_suffix(1);
    }
    pos = (eol < text->size()) ? eol + 1 : text->size();
    if (line.empty()) {
      continue;
    }
    const std::size_t sp = line.find(' ');
    if (sp == std::string_view::npos) {
      return tok_fail(ErrorCode::kMalformed, "malformed tiktoken.model line",
                      lease.manifest().id.hex, file);
    }
    std::uint32_t rank = 0;
    const std::string_view rank_sv = line.substr(sp + 1);
    const auto [end, ec] =
        std::from_chars(rank_sv.data(), rank_sv.data() + rank_sv.size(), rank);
    if (ec != std::errc{} || end != rank_sv.data() + rank_sv.size() ||
        rank >= (1U << 24U)) {
      return tok_fail(ErrorCode::kMalformed, "invalid rank in tiktoken.model",
                      lease.manifest().id.hex, file);
    }
    auto bytes = decode_base64(line.substr(0, sp), file);
    if (!bytes) {
      return std::unexpected(bytes.error());
    }
    max_rank = std::max(max_rank, rank);
    entries.emplace_back(rank, std::move(*bytes));
  }
  if (entries.empty()) {
    return tok_fail(ErrorCode::kMalformed, "tiktoken.model is empty",
                    lease.manifest().id.hex, file);
  }
  ir.tokens.resize(static_cast<std::size_t>(max_rank) + 1);
  for (auto& [rank, bytes] : entries) {
    ir.tokens[rank].text = std::move(bytes);
    ir.tokens[rank].flags = 0;
  }

  // Add special/added tokens from tokenizer_config.json added_tokens_decoder.
  if (tok_config != nullptr) {
    if (const auto* added = tok_config->find("added_tokens_decoder");
        added != nullptr && added->is_object()) {
      for (const auto& [id_str, entry] : added->members) {
        std::uint32_t id = 0;
        const auto [end, ec] =
            std::from_chars(id_str.data(), id_str.data() + id_str.size(), id);
        if (ec != std::errc{} || end != id_str.data() + id_str.size() ||
            id >= (1U << 24U) || !entry.is_object()) {
          return tok_fail(ErrorCode::kMalformed,
                          "invalid added_tokens_decoder entry",
                          lease.manifest().id.hex, "tokenizer_config.json");
        }
        const auto* content = entry.find("content")
                                  ? entry.find("content")->as_string()
                                  : nullptr;
        if (content == nullptr) {
          return tok_fail(ErrorCode::kMalformed,
                          "added_tokens_decoder entry missing content",
                          lease.manifest().id.hex, "tokenizer_config.json");
        }
        if (id >= ir.tokens.size()) {
          ir.tokens.resize(static_cast<std::size_t>(id) + 1);
        }
        std::uint32_t flags = detail::token_flags::kAdded;
        if (entry.find("special") &&
            entry.find("special")->as_bool().value_or(false)) {
          flags |=
              detail::token_flags::kSpecial | detail::token_flags::kControl;
        }
        ir.tokens[id].text = *content;
        ir.tokens[id].flags = flags;
        ir.added_tokens.push_back(
            detail::AddedTokenEntry{.token_id = id, .flags = flags});
      }
    }
  }
  populate_byte_tokens(ir);
  return {};
}

Result<void> compile_from_sentencepiece(const models::ArtifactHandle& lease,
                                        std::uint32_t file_index,
                                        CompiledModelIR& ir,
                                        const std::stop_token& stop) {
  const std::string& file = lease.manifest().files[file_index].path;
  auto mapped = lease.map_file(file_index);
  if (!mapped) {
    Error err = mapped.error();
    err.stage = kStage;
    return std::unexpected(std::move(err));
  }
  internal::ProtoReader reader(mapped->bytes(), 0, kStage, file);
  std::uint64_t sp_model_type = 1;  // 1=UNIGRAM, 2=BPE, 3=WORD, 4=CHAR
  bool byte_fallback = false;
  bool add_dummy_prefix = true;
  bool remove_extra_ws = true;
  std::optional<std::uint32_t> sp_unk;
  std::optional<std::uint32_t> sp_bos;
  std::optional<std::uint32_t> sp_eos;
  std::optional<std::uint32_t> sp_pad;

  while (!reader.done()) {
    if (stop.stop_requested()) {
      return tok_fail(ErrorCode::kCancelled, "tokenizer compilation cancelled",
                      lease.manifest().id.hex);
    }
    auto field = reader.next();
    if (!field) {
      return std::unexpected(field.error());
    }
    if (field->number == 1 &&
        field->wire_type == internal::ProtoField::WireType::kLengthDelimited) {
      // SentencePiece message.
      internal::ProtoReader sub = reader.nested(*field);
      CompiledModelIR::TokenRecord rec;
      rec.flags = 0;
      std::uint64_t ptype = 1;  // NORMAL
      while (!sub.done()) {
        auto f = sub.next();
        if (!f) {
          return std::unexpected(f.error());
        }
        if (f->number == 1 &&
            f->wire_type == internal::ProtoField::WireType::kLengthDelimited) {
          rec.text = std::string(f->text());
        } else if (f->number == 2 &&
                   f->wire_type == internal::ProtoField::WireType::kFixed32) {
          const auto bits = static_cast<std::uint32_t>(f->varint);
          std::memcpy(&rec.score, &bits, sizeof(float));
        } else if (f->number == 3 &&
                   f->wire_type == internal::ProtoField::WireType::kVarint) {
          ptype = f->varint;
        }
      }
      const auto id = static_cast<std::uint32_t>(ir.tokens.size());
      if (ptype == 3) {  // CONTROL
        rec.flags |= detail::token_flags::kSpecial |
                     detail::token_flags::kControl |
                     detail::token_flags::kAdded;
        ir.added_tokens.push_back(
            detail::AddedTokenEntry{.token_id = id, .flags = rec.flags});
      } else if (ptype == 4) {  // USER_DEFINED
        rec.flags |= detail::token_flags::kAdded;
        ir.added_tokens.push_back(
            detail::AddedTokenEntry{.token_id = id, .flags = rec.flags});
      } else if (ptype == 5) {  // UNUSED
        rec.flags |= detail::token_flags::kUnused;
      } else if (ptype == 6) {  // BYTE
        rec.flags |= detail::token_flags::kByteFallback;
      }
      ir.tokens.push_back(std::move(rec));
    } else if (field->number == 2 &&
               field->wire_type ==
                   internal::ProtoField::WireType::kLengthDelimited) {
      // TrainerSpec.
      internal::ProtoReader sub = reader.nested(*field);
      while (!sub.done()) {
        auto f = sub.next();
        if (!f) {
          return std::unexpected(f.error());
        }
        if (f->wire_type != internal::ProtoField::WireType::kVarint) {
          continue;
        }
        switch (f->number) {
          case 3:
            sp_model_type = f->varint;
            break;
          case 35:
            byte_fallback = (f->varint != 0);
            break;
          case 40:
            if (static_cast<std::int64_t>(f->varint) >= 0) {
              sp_unk = static_cast<std::uint32_t>(f->varint);
            }
            break;
          case 41:
            if (static_cast<std::int64_t>(f->varint) >= 0) {
              sp_bos = static_cast<std::uint32_t>(f->varint);
            }
            break;
          case 42:
            if (static_cast<std::int64_t>(f->varint) >= 0) {
              sp_eos = static_cast<std::uint32_t>(f->varint);
            }
            break;
          case 43:
            if (static_cast<std::int64_t>(f->varint) >= 0) {
              sp_pad = static_cast<std::uint32_t>(f->varint);
            }
            break;
          default:
            break;
        }
      }
    } else if (field->number == 3 &&
               field->wire_type ==
                   internal::ProtoField::WireType::kLengthDelimited) {
      // NormalizerSpec.
      internal::ProtoReader sub = reader.nested(*field);
      while (!sub.done()) {
        auto f = sub.next();
        if (!f) {
          return std::unexpected(f.error());
        }
        if (f->number == 3 &&
            f->wire_type == internal::ProtoField::WireType::kVarint) {
          add_dummy_prefix = (f->varint != 0);
        } else if (f->number == 4 &&
                   f->wire_type == internal::ProtoField::WireType::kVarint) {
          remove_extra_ws = (f->varint != 0);
        }
      }
    }
  }

  if (ir.tokens.empty()) {
    return tok_fail(ErrorCode::kMalformed, "SentencePiece model has no pieces",
                    lease.manifest().id.hex, file);
  }
  if (sp_model_type == 1) {
    ir.algorithm = detail::Algorithm::kUnigram;
  } else if (sp_model_type == 2) {
    ir.algorithm = detail::Algorithm::kBpeMerges;
    // SentencePiece BPE ranks merges by descending piece score; materialize
    // explicit (left, right) merges for every composite normal piece using the
    // canonical SentencePiece longest-valid-split rule or score-ordered pairs.
    std::map<std::string_view, std::uint32_t> piece_map;
    for (std::size_t i = 0; i < ir.tokens.size(); ++i) {
      if ((ir.tokens[i].flags &
           (detail::token_flags::kUnused | detail::token_flags::kSpecial |
            detail::token_flags::kByteFallback)) == 0) {
        piece_map.emplace(ir.tokens[i].text, static_cast<std::uint32_t>(i));
      }
    }
    struct RankedMerge {
      float score;
      std::uint32_t id;
      std::uint32_t left;
      std::uint32_t right;
    };
    std::vector<RankedMerge> ranked;
    for (std::size_t i = 0; i < ir.tokens.size(); ++i) {
      const auto& tok = ir.tokens[i];
      if ((tok.flags &
           (detail::token_flags::kUnused | detail::token_flags::kSpecial |
            detail::token_flags::kByteFallback)) != 0 ||
          tok.text.size() < 2) {
        continue;
      }
      // Find valid splits of `tok.text` into two existing vocab pieces.
      for (std::size_t split = 1; split < tok.text.size(); ++split) {
        if ((static_cast<unsigned char>(tok.text[split]) & 0xC0U) == 0x80U) {
          continue;  // Mid-UTF-8 codepoint.
        }
        const auto lit =
            piece_map.find(std::string_view(tok.text).substr(0, split));
        const auto rit =
            piece_map.find(std::string_view(tok.text).substr(split));
        if (lit != piece_map.end() && rit != piece_map.end()) {
          ranked.push_back(RankedMerge{.score = tok.score,
                                       .id = static_cast<std::uint32_t>(i),
                                       .left = lit->second,
                                       .right = rit->second});
        }
      }
    }
    std::sort(ranked.begin(), ranked.end(),
              [](const RankedMerge& a, const RankedMerge& b) {
                if (a.score != b.score) {
                  return a.score > b.score;
                }
                return a.id < b.id;
              });
    ir.merges.reserve(ranked.size());
    for (const auto& m : ranked) {
      ir.merges.emplace_back(m.left, m.right);
    }
  } else {
    return tok_fail(ErrorCode::kUnsupported,
                    "unsupported SentencePiece model_type " +
                        std::to_string(sp_model_type) +
                        " (only UNIGRAM and BPE are supported)",
                    lease.manifest().id.hex, file);
  }

  ir.normalizer_flags = detail::norm_flags::kReplaceSpaceWithMetaspace;
  if (add_dummy_prefix) {
    ir.normalizer_flags |= detail::norm_flags::kAddDummyPrefix;
    ir.decode_flags |= detail::decode_flags::kStripLeadingSpace;
  }
  if (remove_extra_ws) {
    ir.normalizer_flags |= detail::norm_flags::kRemoveExtraWhitespaces;
  }
  ir.decode_flags |= detail::decode_flags::kReplaceMetaspace;
  if (byte_fallback) {
    ir.model_flags |= detail::model_flags::kByteFallback;
    ir.decode_flags |= detail::decode_flags::kByteFallback;
  }
  if (sp_unk && *sp_unk < ir.tokens.size()) {
    ir.unk_token = *sp_unk;
  }
  if (ir.bos_token == detail::kNoToken && sp_bos &&
      *sp_bos < ir.tokens.size()) {
    ir.bos_token = *sp_bos;
  }
  if (ir.pad_token == detail::kNoToken && sp_pad &&
      *sp_pad < ir.tokens.size()) {
    ir.pad_token = *sp_pad;
  }
  if (ir.eos_tokens.empty() && sp_eos && *sp_eos < ir.tokens.size()) {
    ir.eos_tokens.push_back(*sp_eos);
  }
  populate_byte_tokens(ir);
  return {};
}

Result<void> compile_from_gguf_metadata(const models::ResolvedModel& model,
                                        CompiledModelIR& ir,
                                        const std::stop_token& stop) {
  const auto& artifact = model.artifact;
  const auto find_meta =
      [&](std::string_view key) -> const models::MetadataEntry* {
    for (const auto& e : artifact.metadata) {
      if (e.key == key) {
        return &e;
      }
    }
    return nullptr;
  };
  const auto* tokens_entry = find_meta("tokenizer.ggml.tokens");
  if (tokens_entry == nullptr) {
    return tok_fail(ErrorCode::kInconsistent,
                    "GGUF artifact missing tokenizer.ggml.tokens",
                    artifact.manifest.id.hex);
  }
  const auto* tokens_arr =
      std::get_if<models::MetadataValue::Array>(&tokens_entry->value.value);
  if (tokens_arr == nullptr || tokens_arr->empty()) {
    return tok_fail(ErrorCode::kMalformed,
                    "GGUF tokenizer.ggml.tokens must be a non-empty array",
                    artifact.manifest.id.hex);
  }

  std::string ggml_model = model.tokenizer.model;
  if (const auto* m = find_meta("tokenizer.ggml.model")) {
    if (const auto* s = std::get_if<std::string>(&m->value.value)) {
      ggml_model = *s;
    }
  }

  ir.tokens.resize(tokens_arr->size());
  std::map<std::string_view, std::uint32_t> vocab_map;
  for (std::size_t i = 0; i < tokens_arr->size(); ++i) {
    const auto* s = std::get_if<std::string>(&(*tokens_arr)[i].value);
    if (s == nullptr) {
      return tok_fail(ErrorCode::kMalformed,
                      "non-string entry in tokenizer.ggml.tokens",
                      artifact.manifest.id.hex);
    }
    ir.tokens[i].text = *s;
    ir.tokens[i].flags = 0;
    vocab_map[ir.tokens[i].text] = static_cast<std::uint32_t>(i);
  }

  // Optional scores array.
  if (const auto* scores_e = find_meta("tokenizer.ggml.scores")) {
    if (const auto* arr =
            std::get_if<models::MetadataValue::Array>(&scores_e->value.value);
        arr != nullptr && arr->size() == ir.tokens.size()) {
      for (std::size_t i = 0; i < arr->size(); ++i) {
        if (const auto* d = std::get_if<double>(&(*arr)[i].value)) {
          ir.tokens[i].score = static_cast<float>(*d);
        }
      }
    }
  }
  // Optional token_type array (GGUF: 1=NORMAL, 2=UNKNOWN, 3=CONTROL,
  // 4=USER_DEFINED, 5=UNUSED, 6=BYTE).
  if (const auto* types_e = find_meta("tokenizer.ggml.token_type")) {
    if (const auto* arr =
            std::get_if<models::MetadataValue::Array>(&types_e->value.value);
        arr != nullptr && arr->size() == ir.tokens.size()) {
      for (std::size_t i = 0; i < arr->size(); ++i) {
        std::uint64_t t = 1;
        if (const auto* u = std::get_if<std::uint64_t>(&(*arr)[i].value)) {
          t = *u;
        } else if (const auto* iv =
                       std::get_if<std::int64_t>(&(*arr)[i].value)) {
          t = static_cast<std::uint64_t>(*iv);
        }
        const auto id = static_cast<std::uint32_t>(i);
        if (t == 3) {
          ir.tokens[i].flags |= detail::token_flags::kSpecial |
                                detail::token_flags::kControl |
                                detail::token_flags::kAdded;
          ir.added_tokens.push_back(detail::AddedTokenEntry{
              .token_id = id, .flags = ir.tokens[i].flags});
        } else if (t == 4) {
          ir.tokens[i].flags |= detail::token_flags::kAdded;
          ir.added_tokens.push_back(detail::AddedTokenEntry{
              .token_id = id, .flags = ir.tokens[i].flags});
        } else if (t == 5) {
          ir.tokens[i].flags |= detail::token_flags::kUnused;
        } else if (t == 6) {
          ir.tokens[i].flags |= detail::token_flags::kByteFallback;
        }
      }
    }
  }

  if (ggml_model == "gpt2") {
    ir.algorithm = detail::Algorithm::kBpeMerges;
    ir.normalizer_flags = detail::norm_flags::kNfc;
    ir.pretok_flags = detail::pretok_flags::kRegexSplitIsolated |
                      detail::pretok_flags::kByteLevel;
    ir.decode_flags = detail::decode_flags::kByteLevel;
    std::string pre = "qwen2";
    if (const auto* pre_e = find_meta("tokenizer.ggml.pre")) {
      if (const auto* s = std::get_if<std::string>(&pre_e->value.value)) {
        pre = *s;
      }
    }
    ir.regex_pattern = (pre == "gpt2") ? std::string(kDefaultGpt2Regex)
                                       : std::string(kDefaultQwenRegex);
    if (const auto* merges_e = find_meta("tokenizer.ggml.merges")) {
      const auto* arr =
          std::get_if<models::MetadataValue::Array>(&merges_e->value.value);
      if (arr == nullptr) {
        return tok_fail(ErrorCode::kMalformed,
                        "GGUF tokenizer.ggml.merges must be an array",
                        artifact.manifest.id.hex);
      }
      ir.merges.reserve(arr->size());
      for (const auto& item : *arr) {
        if (stop.stop_requested()) {
          return tok_fail(ErrorCode::kCancelled,
                          "tokenizer compilation cancelled",
                          artifact.manifest.id.hex);
        }
        const auto* line = std::get_if<std::string>(&item.value);
        if (line == nullptr) {
          return tok_fail(ErrorCode::kMalformed,
                          "non-string entry in tokenizer.ggml.merges",
                          artifact.manifest.id.hex);
        }
        const std::size_t sp = line->find(' ');
        if (sp == std::string::npos) {
          continue;
        }
        const auto lit = vocab_map.find(std::string_view(*line).substr(0, sp));
        const auto rit = vocab_map.find(std::string_view(*line).substr(sp + 1));
        if (lit != vocab_map.end() && rit != vocab_map.end()) {
          ir.merges.emplace_back(lit->second, rit->second);
        }
      }
    }
  } else if (ggml_model == "llama") {
    ir.algorithm = detail::Algorithm::kUnigram;
    ir.normalizer_flags = detail::norm_flags::kReplaceSpaceWithMetaspace |
                          detail::norm_flags::kAddDummyPrefix;
    ir.decode_flags = detail::decode_flags::kReplaceMetaspace |
                      detail::decode_flags::kByteFallback |
                      detail::decode_flags::kStripLeadingSpace;
    ir.model_flags |= detail::model_flags::kByteFallback;
  } else {
    return tok_fail(ErrorCode::kUnsupported,
                    "unsupported GGUF tokenizer.ggml.model: " + ggml_model,
                    artifact.manifest.id.hex);
  }

  if (const auto* unk_e = find_meta("tokenizer.ggml.unknown_token_id")) {
    if (const auto* u = std::get_if<std::uint64_t>(&unk_e->value.value);
        u != nullptr && *u < ir.tokens.size()) {
      ir.unk_token = static_cast<std::uint32_t>(*u);
    }
  }
  populate_byte_tokens(ir);
  return {};
}

// Serializes `ir` into an aligned, self-describing binary `tokenizer.bin`
// buffer and returns the resulting bytes and resource requirements.
Result<std::pair<std::vector<std::byte>, TokenizerResourceRequirements>>
serialize_binary(const CompiledModelIR& ir, std::string_view derived_id) {
  if (derived_id.size() != detail::kDerivedIdHexLen) {
    return tok_fail(ErrorCode::kInvalidArgument,
                    "derived_id must be 64 hex characters");
  }
  if (ir.tokens.empty() || ir.tokens.size() > (1ULL << 24U)) {
    return tok_fail(ErrorCode::kMalformed, "tokenizer vocab size out of range");
  }
  // Validate regex compiles now (during acquisition) so bad regexes fail at
  // compile time rather than at model load time.
  std::uint64_t regex_binding_bytes = 0;
  if ((ir.pretok_flags & detail::pretok_flags::kRegexSplitIsolated) != 0) {
    auto compiled = detail::CompiledRegex::compile(ir.regex_pattern);
    if (!compiled) {
      return std::unexpected(compiled.error());
    }
    regex_binding_bytes = (*compiled)->approx_bytes();
  }

  // Build TokenEntry table and StringPool.
  std::vector<detail::TokenEntry> token_entries(ir.tokens.size());
  std::string string_pool;
  string_pool.reserve(ir.tokens.size() * 8);
  std::size_t active_vocab_count = 0;
  for (std::size_t i = 0; i < ir.tokens.size(); ++i) {
    const auto& rec = ir.tokens[i];
    token_entries[i].str_offset =
        static_cast<std::uint32_t>(string_pool.size());
    token_entries[i].str_length = static_cast<std::uint32_t>(rec.text.size());
    token_entries[i].flags = rec.flags;
    token_entries[i].score = rec.score;
    string_pool.append(rec.text);
    if ((rec.flags & detail::token_flags::kUnused) == 0) {
      ++active_vocab_count;
    }
  }

  // Build flat open-addressing VocabHashTable (load factor <= 0.5).
  const std::size_t vocab_cap =
      next_power_of_two(std::max<std::size_t>(16, active_vocab_count * 2 + 1));
  std::vector<detail::VocabHashSlot> vocab_table(vocab_cap);
  const std::size_t vocab_mask = vocab_cap - 1;
  for (std::size_t i = 0; i < ir.tokens.size(); ++i) {
    if ((ir.tokens[i].flags & detail::token_flags::kUnused) != 0) {
      continue;
    }
    const std::string_view sv = ir.tokens[i].text;
    const std::uint64_t h = detail::hash_bytes(sv);
    std::size_t idx = static_cast<std::size_t>(h) & vocab_mask;
    while (vocab_table[idx].token_id != detail::kNoToken) {
      if (vocab_table[idx].hash == h &&
          ir.tokens[vocab_table[idx].token_id].text == sv) {
        // Keep the first (lower ID) mapping for duplicate pieces, matching
        // standard HF/tiktoken behavior.
        goto next_vocab;
      }
      idx = (idx + 1) & vocab_mask;
    }
    vocab_table[idx] = detail::VocabHashSlot{
        .hash = h, .token_id = static_cast<std::uint32_t>(i), .reserved = 0};
  next_vocab:;
  }

  // Build flat open-addressing MergeHashTable when merges are present.
  std::vector<detail::MergeHashSlot> merge_table;
  bool newline_boundary_safe =
      (ir.algorithm == detail::Algorithm::kBpeMerges && !ir.merges.empty());
  if (!ir.merges.empty()) {
    // Helper to look up merged piece in `vocab_table`.
    auto lookup_vocab =
        [&](std::string_view sv) -> std::optional<std::uint32_t> {
      const std::uint64_t h = detail::hash_bytes(sv);
      std::size_t idx = static_cast<std::size_t>(h) & vocab_mask;
      while (vocab_table[idx].token_id != detail::kNoToken) {
        const std::uint32_t tid = vocab_table[idx].token_id;
        if (vocab_table[idx].hash == h && ir.tokens[tid].text == sv) {
          return tid;
        }
        idx = (idx + 1) & vocab_mask;
      }
      return std::nullopt;
    };

    const std::size_t merge_cap =
        next_power_of_two(std::max<std::size_t>(16, ir.merges.size() * 2 + 1));
    merge_table.resize(merge_cap);
    const std::size_t merge_mask = merge_cap - 1;
    std::string concat;
    for (std::size_t rank = 0; rank < ir.merges.size(); ++rank) {
      const auto [left, right] = ir.merges[rank];
      if (newline_boundary_safe) {
        const std::string_view ls = ir.tokens[left].text;
        const std::string_view rs = ir.tokens[right].text;
        const bool has_nl = (ls.find('\n') != std::string_view::npos) ||
                            (rs.find('\n') != std::string_view::npos);
        if (has_nl) {
          const auto all_nl = [](std::string_view s) noexcept {
            for (const char ch : s) {
              if (ch != '\n') {
                return false;
              }
            }
            return true;
          };
          if (!all_nl(ls) || !all_nl(rs)) {
            newline_boundary_safe = false;
          }
        }
      }
      concat.clear();
      concat.append(ir.tokens[left].text);
      concat.append(ir.tokens[right].text);
      const auto merged = lookup_vocab(concat);
      if (!merged) {
        continue;
      }
      const std::uint64_t key = detail::make_merge_key(left, right);
      std::size_t idx =
          static_cast<std::size_t>(detail::mix64(key)) & merge_mask;
      while (merge_table[idx].pair_key != detail::kEmptyMergeKey) {
        if (merge_table[idx].pair_key == key) {
          goto next_merge;  // Earlier rank wins.
        }
        idx = (idx + 1) & merge_mask;
      }
      merge_table[idx] =
          detail::MergeHashSlot{.pair_key = key,
                                .rank = static_cast<std::uint32_t>(rank),
                                .merged_id = *merged};
    next_merge:;
    }
  }

  // Deduplicate added_tokens by token_id.
  std::vector<detail::AddedTokenEntry> added = ir.added_tokens;
  std::sort(
      added.begin(), added.end(),
      [](const detail::AddedTokenEntry& a, const detail::AddedTokenEntry& b) {
        return a.token_id < b.token_id;
      });
  added.erase(std::unique(added.begin(), added.end(),
                          [](const detail::AddedTokenEntry& a,
                             const detail::AddedTokenEntry& b) {
                            return a.token_id == b.token_id;
                          }),
              added.end());

  // Assemble aligned binary buffer.
  std::vector<std::byte> out(sizeof(detail::BinaryHeader), std::byte{0});
  detail::BinaryHeader hdr{};
  hdr.algorithm = static_cast<std::uint8_t>(ir.algorithm);
  hdr.prompt_protocol = static_cast<std::uint8_t>(ir.prompt_protocol);
  hdr.normalizer_flags = ir.normalizer_flags;
  hdr.pretok_flags = ir.pretok_flags;
  hdr.decode_flags = ir.decode_flags;
  hdr.model_flags = ir.model_flags;
  hdr.defined_vocab_size = static_cast<std::uint32_t>(ir.tokens.size());
  hdr.model_vocab_size = ir.model_vocab_size;
  hdr.bos_token = ir.bos_token;
  hdr.pad_token = ir.pad_token;
  hdr.unk_token = ir.unk_token;
  std::memcpy(hdr.derived_id.data(), derived_id.data(),
              detail::kDerivedIdHexLen);

  auto append_section = [&](detail::SectionKind kind, const void* data,
                            std::size_t bytes, std::uint32_t align) {
    const std::size_t pad = (align - (out.size() % align)) % align;
    out.insert(out.end(), pad, std::byte{0});
    const std::uint64_t offset = out.size();
    if (bytes > 0) {
      const auto* ptr = static_cast<const std::byte*>(data);
      out.insert(out.end(), ptr, ptr + bytes);
    }
    hdr.sections[hdr.section_count++] =
        detail::SectionEntry{.kind = static_cast<std::uint32_t>(kind),
                             .align = align,
                             .offset = offset,
                             .length = bytes};
  };

  append_section(detail::SectionKind::kTokenEntries, token_entries.data(),
                 token_entries.size() * sizeof(detail::TokenEntry), 8);
  append_section(detail::SectionKind::kStringPool, string_pool.data(),
                 string_pool.size(), 8);
  append_section(detail::SectionKind::kVocabHashTable, vocab_table.data(),
                 vocab_table.size() * sizeof(detail::VocabHashSlot), 8);
  if (!merge_table.empty()) {
    append_section(detail::SectionKind::kMergeHashTable, merge_table.data(),
                   merge_table.size() * sizeof(detail::MergeHashSlot), 8);
  }
  if (!added.empty()) {
    append_section(detail::SectionKind::kAddedTokens, added.data(),
                   added.size() * sizeof(detail::AddedTokenEntry), 8);
  }
  if (!ir.regex_pattern.empty()) {
    append_section(detail::SectionKind::kRegexPattern, ir.regex_pattern.data(),
                   ir.regex_pattern.size(), 8);
  }
  append_section(detail::SectionKind::kByteTokenTable, ir.byte_tokens.data(),
                 ir.byte_tokens.size() * sizeof(std::uint32_t), 4);
  if (!ir.eos_tokens.empty()) {
    append_section(detail::SectionKind::kEosTokens, ir.eos_tokens.data(),
                   ir.eos_tokens.size() * sizeof(std::uint32_t), 4);
  }
  if (!ir.prompt_meta.empty()) {
    append_section(detail::SectionKind::kPromptMeta, ir.prompt_meta.data(),
                   ir.prompt_meta.size(), 8);
  }

  // Finalize header size and planner resource accounting.
  if (newline_boundary_safe) {
    hdr.model_flags |= detail::model_flags::kNewlineBoundarySafe;
  }
  hdr.file_size = out.size();
  const std::uint64_t added_index_bytes =
      added.size() * sizeof(PreparedTokenizer::State::SpecialMatcherEntry) +
      256;
  // Realistic per-encode scratch budget aligned with EncodingScratch's
  // enforced bound: regex-split pipelines bound piece lengths tightly and need
  // up to 4 MiB for long code/document spans; non-regex full-piece BPE and
  // Unigram pipelines reserve 8 MiB (newline-safe splitting keeps multi-line
  // inputs well below this ceiling while single-line inputs stay bounded).
  const bool regex_split =
      (ir.pretok_flags & detail::pretok_flags::kRegexSplitIsolated) != 0;
  const std::uint64_t scratch_budget =
      regex_split ? (4ULL << 20U) : (8ULL << 20U);
  TokenizerResourceRequirements req{
      .resident_mapped_bytes = hdr.file_size,
      .runtime_binding_bytes = regex_binding_bytes + added_index_bytes + 4096,
      .scratch_bytes_per_encode = scratch_budget,
      .decoder_bytes_per_stream = 64ULL << 10U,  // Bounded 64 KiB stream queue.
  };
  hdr.resident_mapped_bytes = req.resident_mapped_bytes;
  hdr.runtime_binding_bytes = req.runtime_binding_bytes;
  hdr.scratch_bytes_per_encode = req.scratch_bytes_per_encode;
  hdr.decoder_bytes_per_stream = req.decoder_bytes_per_stream;
  std::memcpy(out.data(), &hdr, sizeof(hdr));
  return std::pair{std::move(out), req};
}

}  // namespace

std::string compute_tokenizer_derived_id(
    const models::ResolvedModel& model,
    const CompileTokenizerOptions& options) {
  using internal::JsonValue;
  const auto indices = selected_file_indices(model, options);

  std::vector<JsonValue> files_json;
  files_json.reserve(indices.size());
  for (const std::uint32_t idx : indices) {
    if (idx < model.artifact.manifest.files.size()) {
      const auto& f = model.artifact.manifest.files[idx];
      files_json.push_back(JsonValue::make_object({
          {"path", JsonValue::make_string(f.path)},
          {"length", JsonValue::make_unsigned(f.length)},
          {"sha256",
           JsonValue::make_string(internal::to_hex(f.content_digest))},
      }));
    }
  }

  std::vector<JsonValue> eos_json;
  eos_json.reserve(model.tokenizer.eos_tokens.size());
  for (const std::uint32_t id : model.tokenizer.eos_tokens) {
    eos_json.push_back(JsonValue::make_unsigned(id));
  }

  std::string template_digest;
  if (options.chat_template_override.has_value()) {
    template_digest = internal::to_hex(
        internal::sha256(internal::as_bytes(*options.chat_template_override)));
  } else if (options.selection == TokenizerSelection::kCompatibility) {
    if (const auto tpl_idx = find_file_by_name(model.artifact.manifest, indices,
                                               "chat_template.jinja")) {
      const auto& tf = model.artifact.manifest.files[*tpl_idx];
      template_digest = tf.path + ":" + internal::to_hex(tf.content_digest);
    }
  } else if (model.tokenizer.chat_template_file &&
             *model.tokenizer.chat_template_file <
                 model.artifact.manifest.files.size()) {
    const auto& tf =
        model.artifact.manifest.files[*model.tokenizer.chat_template_file];
    template_digest = tf.path + ":" + internal::to_hex(tf.content_digest);
    if (model.tokenizer.chat_template_key) {
      template_digest.push_back('#');
      template_digest.append(*model.tokenizer.chat_template_key);
    }
  }

  const std::string canonical = internal::write_json(JsonValue::make_object({
      {"metallm_tokenizer_key", JsonValue::make_unsigned(1)},
      {"format_version", JsonValue::make_unsigned(detail::kFormatVersion)},
      {"compiler_version", JsonValue::make_unsigned(detail::kCompilerVersion)},
      {"family", JsonValue::make_string(model.family)},
      {"source", JsonValue::make_unsigned(
                     static_cast<std::uint64_t>(model.tokenizer.source))},
      {"selection",
       JsonValue::make_unsigned(static_cast<std::uint64_t>(options.selection))},
      {"model_name", JsonValue::make_string(model.tokenizer.model)},
      {"model_vocab_size",
       JsonValue::make_unsigned(model.tokenizer.vocabulary_size)},
      {"bos_token", model.tokenizer.bos_token
                        ? JsonValue::make_unsigned(*model.tokenizer.bos_token)
                        : JsonValue{}},
      {"pad_token", model.tokenizer.pad_token
                        ? JsonValue::make_unsigned(*model.tokenizer.pad_token)
                        : JsonValue{}},
      {"eos_tokens", JsonValue::make_array(std::move(eos_json))},
      {"template", JsonValue::make_string(template_digest)},
      {"files", JsonValue::make_array(std::move(files_json))},
  }));
  return internal::to_hex(internal::sha256(internal::as_bytes(canonical)));
}

TokenizerReadiness inspect_compiled_tokenizer(
    const models::ModelStore& store, const models::ResolvedModel& model,
    const CompileTokenizerOptions& options) {
  const std::string id = compute_tokenizer_derived_id(model, options);
  const std::filesystem::path bin_path = derived_binary_path(store, id);
  std::error_code ec;
  if (!std::filesystem::exists(bin_path, ec)) {
    return TokenizerReadiness{
        .status = TokenizerReadiness::Status::kMissing,
        .derived_id = id,
        .asset = std::nullopt,
        .detail = "compiled tokenizer binary is not present"};
  }
  const auto fd = internal::open_read(bin_path, kStage);
  if (!fd) {
    return TokenizerReadiness{
        .status = TokenizerReadiness::Status::kIncompatible,
        .derived_id = id,
        .asset = std::nullopt,
        .detail = fd.error().detail.str()};
  }
  const auto length = internal::file_length(*fd, kStage, bin_path.string());
  if (!length || *length < sizeof(detail::BinaryHeader)) {
    return TokenizerReadiness{
        .status = TokenizerReadiness::Status::kIncompatible,
        .derived_id = id,
        .asset = std::nullopt,
        .detail = "compiled tokenizer binary is truncated"};
  }
  detail::BinaryHeader hdr{};
  const ssize_t got = ::pread(fd->get(), &hdr, sizeof(hdr), 0);
  if (got != static_cast<ssize_t>(sizeof(hdr))) {
    return TokenizerReadiness{
        .status = TokenizerReadiness::Status::kIncompatible,
        .derived_id = id,
        .asset = std::nullopt,
        .detail = "failed to read compiled tokenizer header"};
  }
  if (hdr.magic != detail::kMagic ||
      hdr.format_version != detail::kFormatVersion ||
      hdr.compiler_version != detail::kCompilerVersion) {
    return TokenizerReadiness{
        .status = TokenizerReadiness::Status::kIncompatible,
        .derived_id = id,
        .asset = std::nullopt,
        .detail = "compiled tokenizer magic or version mismatch"};
  }
  if (hdr.file_size != *length) {
    return TokenizerReadiness{
        .status = TokenizerReadiness::Status::kIncompatible,
        .derived_id = id,
        .asset = std::nullopt,
        .detail = "compiled tokenizer file length mismatch"};
  }
  const std::string_view hdr_id(hdr.derived_id.data(),
                                detail::kDerivedIdHexLen);
  if (hdr_id != id) {
    return TokenizerReadiness{
        .status = TokenizerReadiness::Status::kIncompatible,
        .derived_id = id,
        .asset = std::nullopt,
        .detail = "compiled tokenizer derived identity mismatch"};
  }
  if (hdr.section_count == 0 || hdr.section_count > detail::kMaxSections ||
      hdr.defined_vocab_size == 0) {
    return TokenizerReadiness{
        .status = TokenizerReadiness::Status::kIncompatible,
        .derived_id = id,
        .asset = std::nullopt,
        .detail = "compiled tokenizer header invariants violated"};
  }
  for (std::uint32_t i = 0; i < hdr.section_count; ++i) {
    const auto& sec = hdr.sections[i];
    if (sec.offset < sizeof(detail::BinaryHeader) ||
        !internal::range_within(sec.offset, sec.length, hdr.file_size)) {
      return TokenizerReadiness{
          .status = TokenizerReadiness::Status::kIncompatible,
          .derived_id = id,
          .asset = std::nullopt,
          .detail = "compiled tokenizer section out of bounds"};
    }
  }
  CompiledTokenizerAsset asset{
      .derived_id = id,
      .path = bin_path,
      .resources =
          TokenizerResourceRequirements{
              .resident_mapped_bytes = hdr.resident_mapped_bytes,
              .runtime_binding_bytes = hdr.runtime_binding_bytes,
              .scratch_bytes_per_encode = hdr.scratch_bytes_per_encode,
              .decoder_bytes_per_stream = hdr.decoder_bytes_per_stream},
      .defined_vocab_size = hdr.defined_vocab_size,
      .model_vocab_size = hdr.model_vocab_size};
  return TokenizerReadiness{.status = TokenizerReadiness::Status::kReady,
                            .derived_id = id,
                            .asset = std::move(asset),
                            .detail = {}};
}

Result<CompiledTokenizerAsset> compile_tokenizer(
    const models::ModelStore& store, const models::ResolvedModel& model,
    const CompileTokenizerOptions& options, const std::stop_token& stop) {
  if (stop.stop_requested()) {
    return tok_fail(ErrorCode::kCancelled, "tokenizer compilation cancelled",
                    model.artifact.manifest.id.hex);
  }
  // Fast path: if already valid and published, return without taking a lease.
  if (auto ready = inspect_compiled_tokenizer(store, model, options);
      ready.status == TokenizerReadiness::Status::kReady && ready.asset) {
    return *ready.asset;
  }
  auto lease = store.open_artifact(model.artifact.manifest.id);
  if (!lease) {
    Error err = lease.error();
    err.stage = kStage;
    return std::unexpected(std::move(err));
  }
  return compile_tokenizer(store, *lease, model, options, stop);
}

Result<CompiledTokenizerAsset> compile_tokenizer(
    const models::ModelStore& store, const models::ArtifactHandle& lease,
    const models::ResolvedModel& model, const CompileTokenizerOptions& options,
    const std::stop_token& stop) {
  const std::string& artifact_id = model.artifact.manifest.id.hex;
  if (!(lease.manifest().id == model.artifact.manifest.id)) {
    return tok_fail(ErrorCode::kInvalidArgument,
                    "artifact lease does not match resolved model",
                    artifact_id);
  }
  if (stop.stop_requested()) {
    return tok_fail(ErrorCode::kCancelled, "tokenizer compilation cancelled",
                    artifact_id);
  }

  const auto indices = selected_file_indices(model, options);
  if (options.selection == TokenizerSelection::kCompatibility &&
      indices.empty()) {
    return tok_fail(ErrorCode::kNotFound,
                    "model has no compatibility tokenizer assets", artifact_id);
  }

  const std::string derived_id = compute_tokenizer_derived_id(model, options);
  const std::filesystem::path lock_dir =
      store.effective_directory() / "staging" / "locks";
  std::error_code ec;
  std::filesystem::create_directories(lock_dir, ec);
  if (ec) {
    return tok_fail(
        ErrorCode::kIo,
        "failed to create tokenizer lock directory: " + ec.message(),
        artifact_id);
  }
  const std::filesystem::path lock_path =
      lock_dir / ("tok-" + derived_id + ".lock");
  auto writer_lock = internal::FileLock::acquire(
      lock_path, internal::FileLock::Mode::kExclusive, kStage,
      std::chrono::milliseconds(10), stop);
  if (!writer_lock) {
    return std::unexpected(writer_lock.error());
  }

  // Re-check under the single-writer lock in case another writer finished.
  if (auto ready = inspect_compiled_tokenizer(store, model, options);
      ready.status == TokenizerReadiness::Status::kReady && ready.asset) {
    return *ready.asset;
  }

  // Parse optional tokenizer_config.json for regex, added tokens and template.
  std::optional<internal::JsonValue> tok_config;
  const auto tok_cfg_idx =
      find_file_by_name(lease.manifest(), indices, "tokenizer_config.json",
                        options.selection == TokenizerSelection::kPrimary);
  if (tok_cfg_idx) {
    auto cfg_text = read_leased_file(lease, *tok_cfg_idx);
    if (!cfg_text) {
      return std::unexpected(cfg_text.error());
    }
    auto parsed =
        parse_json_asset(*cfg_text, lease.manifest().files[*tok_cfg_idx].path);
    if (!parsed) {
      return std::unexpected(parsed.error());
    }
    if (!parsed->is_object()) {
      return tok_fail(ErrorCode::kMalformed,
                      "tokenizer_config.json must be an object", artifact_id,
                      lease.manifest().files[*tok_cfg_idx].path);
    }
    tok_config = std::move(*parsed);
  }

  // Initialize IR from resolved TokenizerSpec.
  CompiledModelIR ir;
  ir.model_vocab_size = model.tokenizer.vocabulary_size;
  ir.bos_token = model.tokenizer.bos_token.value_or(detail::kNoToken);
  ir.pad_token = model.tokenizer.pad_token.value_or(detail::kNoToken);
  ir.eos_tokens = model.tokenizer.eos_tokens;

  // Dispatch compiler by selected source payload.
  const auto tok_json_idx =
      find_file_by_name(lease.manifest(), indices, "tokenizer.json");
  const auto vocab_idx =
      find_file_by_name(lease.manifest(), indices, "vocab.json");
  const auto merges_idx =
      find_file_by_name(lease.manifest(), indices, "merges.txt");
  const auto tiktoken_idx =
      find_file_by_name(lease.manifest(), indices, "tiktoken.model");
  const auto sp_idx =
      find_file_by_name(lease.manifest(), indices, "tokenizer.model");

  Result<void> compiled_ok = {};
  if (options.selection == TokenizerSelection::kCompatibility) {
    if (tok_json_idx) {
      compiled_ok = compile_from_tokenizer_json(lease, *tok_json_idx, ir, stop);
    } else if (vocab_idx && merges_idx) {
      compiled_ok = compile_from_vocab_and_merges(
          lease, *vocab_idx, *merges_idx, tok_config ? &*tok_config : nullptr,
          ir, stop);
    } else {
      return tok_fail(ErrorCode::kInconsistent,
                      "compatibility tokenizer assets are incomplete",
                      artifact_id);
    }
  } else {
    switch (model.tokenizer.source) {
      case models::TokenizerSpec::Source::kTokenizerJson:
        if (!tok_json_idx) {
          return tok_fail(ErrorCode::kNotFound,
                          "tokenizer.json missing from artifact", artifact_id);
        }
        compiled_ok =
            compile_from_tokenizer_json(lease, *tok_json_idx, ir, stop);
        break;
      case models::TokenizerSpec::Source::kVocabAndMerges:
        if (!vocab_idx || !merges_idx) {
          return tok_fail(ErrorCode::kNotFound,
                          "vocab.json or merges.txt missing from artifact",
                          artifact_id);
        }
        compiled_ok = compile_from_vocab_and_merges(
            lease, *vocab_idx, *merges_idx, tok_config ? &*tok_config : nullptr,
            ir, stop);
        break;
      case models::TokenizerSpec::Source::kTiktokenCustom:
        if (!tiktoken_idx) {
          return tok_fail(ErrorCode::kNotFound,
                          "tiktoken.model missing from artifact", artifact_id);
        }
        compiled_ok = compile_from_tiktoken(lease, *tiktoken_idx,
                                            tok_config ? &*tok_config : nullptr,
                                            ir, stop);
        break;
      case models::TokenizerSpec::Source::kSentencePiece:
        if (!sp_idx) {
          return tok_fail(ErrorCode::kNotFound,
                          "tokenizer.model missing from artifact", artifact_id);
        }
        compiled_ok = compile_from_sentencepiece(lease, *sp_idx, ir, stop);
        break;
      case models::TokenizerSpec::Source::kGgufMetadata:
        compiled_ok = compile_from_gguf_metadata(model, ir, stop);
        break;
    }
  }
  if (!compiled_ok) {
    return std::unexpected(compiled_ok.error());
  }

  // Extract chat template text (override > chat_template.jinja >
  // tokenizer_config.json > GGUF metadata).
  std::optional<std::string> template_text;
  if (options.chat_template_override.has_value()) {
    template_text = *options.chat_template_override;
  } else if (options.selection == TokenizerSelection::kCompatibility) {
    if (const auto tpl_idx = find_file_by_name(lease.manifest(), indices,
                                               "chat_template.jinja")) {
      auto t = read_leased_file(lease, *tpl_idx);
      if (!t) {
        return std::unexpected(t.error());
      }
      template_text = std::move(*t);
    } else if (tok_config && tok_config->find("chat_template") &&
               tok_config->find("chat_template")->is_string()) {
      template_text = *tok_config->find("chat_template")->as_string();
    }
  } else if (model.tokenizer.chat_template_file) {
    if (model.tokenizer.source ==
            models::TokenizerSpec::Source::kGgufMetadata &&
        model.tokenizer.chat_template_key) {
      for (const auto& e : model.artifact.metadata) {
        if (e.key == *model.tokenizer.chat_template_key) {
          if (const auto* s = std::get_if<std::string>(&e.value.value)) {
            template_text = *s;
          }
          break;
        }
      }
    } else if (!model.tokenizer.chat_template_key) {
      auto t = read_leased_file(lease, *model.tokenizer.chat_template_file);
      if (!t) {
        return std::unexpected(t.error());
      }
      template_text = std::move(*t);
    } else if (tok_config && tok_config->find("chat_template") &&
               tok_config->find("chat_template")->is_string()) {
      template_text = *tok_config->find("chat_template")->as_string();
    }
  }

  if (auto ok = classify_and_validate_prompt(
          model, options.selection, ir, template_text,
          options.chat_template_override.has_value(), ir.prompt_protocol,
          ir.model_flags, ir.prompt_meta);
      !ok) {
    return std::unexpected(ok.error());
  }

  // Resolve BOS/PAD/EOS fallback from tokenizer_config.json if adapter left any
  // absent.
  if (tok_config) {
    auto resolve_tok_field =
        [&](std::string_view key) -> std::optional<std::uint32_t> {
      const auto* v = tok_config->find(key);
      if (v == nullptr) {
        return std::nullopt;
      }
      if (v->is_string()) {
        return lookup_ir_token(ir, *v->as_string());
      }
      if (v->is_object() && v->find("content") &&
          v->find("content")->is_string()) {
        return lookup_ir_token(ir, *v->find("content")->as_string());
      }
      return std::nullopt;
    };
    if (ir.bos_token == detail::kNoToken) {
      if (const auto id = resolve_tok_field("bos_token")) {
        ir.bos_token = *id;
      }
    }
    if (ir.pad_token == detail::kNoToken) {
      if (const auto id = resolve_tok_field("pad_token")) {
        ir.pad_token = *id;
      }
    }
    if (ir.eos_tokens.empty()) {
      if (const auto id = resolve_tok_field("eos_token")) {
        ir.eos_tokens.push_back(*id);
      }
    }
  }

  if (stop.stop_requested()) {
    return tok_fail(ErrorCode::kCancelled, "tokenizer compilation cancelled",
                    artifact_id);
  }

  auto serialized = serialize_binary(ir, derived_id);
  if (!serialized) {
    return std::unexpected(serialized.error());
  }
  const auto& [bytes, resources] = *serialized;

  // Atomic publication into derived/<derived_id>/tokenizer.bin.
  const std::filesystem::path staging_dir =
      store.effective_directory() / "staging";
  const std::filesystem::path dest_dir =
      store.effective_directory() / "derived" / derived_id;
  const std::filesystem::path dest_file = dest_dir / "tokenizer.bin";

  auto tmp = internal::TempFile::create(staging_dir, "tokenizer-", kStage);
  if (!tmp) {
    return std::unexpected(tmp.error());
  }
  if (auto ok =
          internal::write_all(tmp->fd(), bytes, kStage, tmp->path().string());
      !ok) {
    return std::unexpected(ok.error());
  }
  if (stop.stop_requested()) {
    return tok_fail(ErrorCode::kCancelled, "tokenizer compilation cancelled",
                    artifact_id);
  }
  if (auto ok = internal::sync_file(tmp->fd(), kStage, tmp->path().string());
      !ok) {
    return std::unexpected(ok.error());
  }
  tmp->close();

  std::filesystem::create_directories(dest_dir, ec);
  if (ec) {
    return tok_fail(
        ErrorCode::kIo,
        "failed to create derived tokenizer directory: " + ec.message(),
        artifact_id);
  }
  std::filesystem::rename(tmp->path(), dest_file, ec);
  if (ec) {
    return tok_fail(ErrorCode::kIo,
                    "failed to publish compiled tokenizer: " + ec.message(),
                    artifact_id);
  }
  tmp->release();
  if (auto ok = internal::sync_directory(dest_dir, kStage); !ok) {
    return std::unexpected(ok.error());
  }

  return CompiledTokenizerAsset{
      .derived_id = derived_id,
      .path = dest_file,
      .resources = resources,
      .defined_vocab_size = static_cast<std::uint32_t>(ir.tokens.size()),
      .model_vocab_size = ir.model_vocab_size};
}

}  // namespace metallm::tokenizer
