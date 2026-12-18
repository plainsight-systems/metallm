#include <algorithm>
#include <cctype>
#include <cstdint>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "core/errors.hpp"
#include "core/json.hpp"
#include "metallm/tokenizer/tokenizer.hpp"
#include "tokenizer/binary_format.hpp"
#include "tokenizer/prompt_append.hpp"
#include "tokenizer/tokenizer_internal.hpp"

namespace metallm::tokenizer {

namespace {

constexpr Stage kStage = Stage::kTokenization;

struct TextPiece {
  std::string text;
  bool allow_special = false;
};

struct PlannedSegment {
  std::size_t message_start = PromptSegment::kSyntheticIndex;
  std::size_t message_end = PromptSegment::kSyntheticIndex;
  std::uint64_t fingerprint = 0;
  std::vector<TextPiece> pieces;
};

// Zero-copy logical concatenation of committed + appended messages.
struct MessageView {
  std::span<const PromptMessage> head;
  std::span<const PromptMessage> tail;

  std::size_t size() const noexcept { return head.size() + tail.size(); }
  bool empty() const noexcept { return size() == 0; }
  const PromptMessage& operator[](std::size_t idx) const noexcept {
    return idx < head.size() ? head[idx] : tail[idx - head.size()];
  }
};

void hash_mix(std::uint64_t& h, std::uint64_t v) noexcept {
  h ^= detail::mix64(v + 0x9e3779b97f4a7c15ULL);
  h *= 1099511628211ULL;
}

void hash_str(std::uint64_t& h, std::string_view s) noexcept {
  hash_mix(h, s.size());
  hash_mix(h, detail::hash_bytes(s));
}

std::string_view trim_ws(std::string_view s) noexcept {
  auto is_ws = [](char c) noexcept {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' ||
           c == '\f';
  };
  while (!s.empty() && is_ws(s.front())) {
    s.remove_prefix(1);
  }
  while (!s.empty() && is_ws(s.back())) {
    s.remove_suffix(1);
  }
  return s;
}

std::string to_upper_ascii(std::string_view s) {
  std::string out(s);
  for (char& c : out) {
    c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
  }
  return out;
}

std::string_view role_name(MessageRole role) noexcept {
  switch (role) {
    case MessageRole::kSystem:
      return "system";
    case MessageRole::kDeveloper:
      return "developer";
    case MessageRole::kUser:
      return "user";
    case MessageRole::kAssistant:
      return "assistant";
    case MessageRole::kTool:
      return "tool";
  }
  return "user";
}

void add_piece(std::vector<TextPiece>& pieces, std::string text,
               bool allow_special) {
  if (text.empty()) {
    return;
  }
  if (!pieces.empty() && pieces.back().allow_special == allow_special) {
    pieces.back().text.append(text);
  } else {
    pieces.push_back(
        TextPiece{.text = std::move(text), .allow_special = allow_special});
  }
}

void add_control(std::vector<TextPiece>& pieces, std::string_view token) {
  add_piece(pieces, std::string(token), true);
}

void add_ordinary(std::vector<TextPiece>& pieces, std::string_view text) {
  add_piece(pieces, std::string(text), false);
}

// Emits a static template literal by isolating registered special tokens with
// allow_special=true while keeping all adjacent ordinary text coalesced under
// allow_special=false.
void add_template_literal(const PreparedTokenizer::State& state,
                          std::vector<TextPiece>& pieces,
                          std::string_view text) {
  if (text.empty()) {
    return;
  }
  std::size_t pos = 0;
  std::size_t ord_start = 0;
  while (pos < text.size()) {
    const unsigned char first = static_cast<unsigned char>(text[pos]);
    bool matched = false;
    if (state.added_first_byte[first]) {
      const std::string_view rem = text.substr(pos);
      for (const auto& entry : state.all_added_sorted) {
        if ((entry.flags & detail::token_flags::kSpecial) == 0) {
          continue;
        }
        if (rem.starts_with(entry.text)) {
          if (pos > ord_start) {
            add_ordinary(pieces, text.substr(ord_start, pos - ord_start));
          }
          add_control(pieces, entry.text);
          pos += entry.text.size();
          ord_start = pos;
          matched = true;
          break;
        }
      }
    }
    if (!matched) {
      ++pos;
    }
  }
  if (pos > ord_start) {
    add_ordinary(pieces, text.substr(ord_start, pos - ord_start));
  }
}

std::uint64_t fingerprint_pieces(
    std::uint64_t seed, const std::vector<TextPiece>& pieces) noexcept {
  std::uint64_t h = seed;
  for (const auto& p : pieces) {
    hash_mix(h, p.allow_special ? 1ULL : 0ULL);
    hash_str(h, p.text);
  }
  return h;
}

std::string tool_to_json_string(const ToolDefinition& tool) {
  if (!tool.raw_json.empty()) {
    return tool.raw_json;
  }
  using internal::JsonValue;
  std::vector<JsonValue::Member> fn_members;
  fn_members.emplace_back("name", JsonValue::make_string(tool.name));
  if (!tool.description.empty()) {
    fn_members.emplace_back("description",
                            JsonValue::make_string(tool.description));
  }
  if (!tool.parameters_json.empty()) {
    auto parsed = internal::parse_json(
        tool.parameters_json, internal::JsonLimits{}, kStage, "tool_schema");
    if (parsed) {
      fn_members.emplace_back("parameters", std::move(*parsed));
    }
  }
  JsonValue obj = JsonValue::make_object(
      {{"type", JsonValue::make_string("function")},
       {"function", JsonValue::make_object(std::move(fn_members))}});
  return internal::write_json(obj);
}

bool is_qwen3_tool_response_user(const PromptMessage& msg) noexcept {
  return msg.role == MessageRole::kUser &&
         msg.content.starts_with("<tool_response>") &&
         msg.content.ends_with("</tool_response>");
}

// --- Qwen3 ChatML Formatter ------------------------------------------------

Result<std::vector<PlannedSegment>> plan_qwen3_range(
    const MessageView& messages, std::size_t from_msg, bool emit_head,
    const PromptOptions& options, bool default_thinking) {
  const bool enable_thinking =
      options.enable_thinking.value_or(default_thinking);
  std::vector<PlannedSegment> segs;

  const bool first_is_system =
      !messages.empty() && (messages[0].role == MessageRole::kSystem ||
                            messages[0].role == MessageRole::kDeveloper);
  std::size_t start_idx = from_msg;

  if (emit_head && (!options.tools.empty() || first_is_system)) {
    PlannedSegment sys;
    sys.message_start = first_is_system ? 0 : PromptSegment::kSyntheticIndex;
    sys.message_end = first_is_system ? 1 : PromptSegment::kSyntheticIndex;
    add_control(sys.pieces, "<|im_start|>");
    add_ordinary(sys.pieces, "system\n");
    if (first_is_system) {
      add_ordinary(sys.pieces, messages[0].content);
      start_idx = std::max<std::size_t>(start_idx, 1);
    }
    if (!options.tools.empty()) {
      if (first_is_system) {
        add_ordinary(sys.pieces, "\n\n");
      }
      add_ordinary(
          sys.pieces,
          "# Tools\n\nYou may call one or more functions to assist with the "
          "user query.\n\nYou are provided with function signatures within "
          "<tools></tools> XML tags:\n<tools>");
      for (const auto& t : options.tools) {
        add_ordinary(sys.pieces, "\n");
        add_ordinary(sys.pieces, tool_to_json_string(t));
      }
      add_ordinary(
          sys.pieces,
          "\n</tools>\n\nFor each function call, return a json object with "
          "function name and arguments within <tool_call></tool_call> XML "
          "tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": "
          "<args-json-object>}\n</tool_call>");
    }
    add_control(sys.pieces, "<|im_end|>");
    add_ordinary(sys.pieces, "\n");
    sys.fingerprint = fingerprint_pieces(0x51330001ULL, sys.pieces);
    segs.push_back(std::move(sys));
  }

  // Find last non-tool-response user query index by scanning backwards from the
  // tail. When from_msg > 0 we know every message before from_msg is unaffected
  // and only need the last query index at or after (from_msg - 1).
  std::int64_t last_query_index =
      static_cast<std::int64_t>(messages.size()) - 1;
  bool found_multi_step_tool = false;
  const std::size_t scan_floor = from_msg > 0 ? from_msg - 1 : 0;
  for (std::size_t r = messages.size(); r > scan_floor; --r) {
    const std::size_t idx = r - 1;
    const auto& msg = messages[idx];
    if (msg.role == MessageRole::kUser && !is_qwen3_tool_response_user(msg)) {
      last_query_index = static_cast<std::int64_t>(idx);
      found_multi_step_tool = true;
      break;
    }
  }
  if (!found_multi_step_tool) {
    if (from_msg > 0) {
      // No non-tool-response user message in the suffix; the previous user
      // query lies strictly before from_msg, so every suffix assistant is > it.
      last_query_index = static_cast<std::int64_t>(from_msg) - 1;
    } else {
      last_query_index = static_cast<std::int64_t>(messages.size()) - 1;
    }
  }

  std::size_t i = start_idx;
  while (i < messages.size()) {
    const auto& msg = messages[i];
    if (msg.role == MessageRole::kTool) {
      const std::size_t group_start = i;
      PlannedSegment seg;
      add_control(seg.pieces, "<|im_start|>");
      add_ordinary(seg.pieces, "user");
      while (i < messages.size() && messages[i].role == MessageRole::kTool) {
        add_ordinary(seg.pieces, "\n");
        add_control(seg.pieces, "<tool_response>");
        add_ordinary(seg.pieces, "\n");
        add_ordinary(seg.pieces, messages[i].content);
        add_ordinary(seg.pieces, "\n");
        add_control(seg.pieces, "</tool_response>");
        ++i;
      }
      add_control(seg.pieces, "<|im_end|>");
      add_ordinary(seg.pieces, "\n");
      seg.message_start = group_start;
      seg.message_end = i;
      seg.fingerprint = fingerprint_pieces(0x51330002ULL, seg.pieces);
      segs.push_back(std::move(seg));
      continue;
    }

    PlannedSegment seg;
    seg.message_start = i;
    seg.message_end = i + 1;
    if (msg.role == MessageRole::kUser || msg.role == MessageRole::kSystem ||
        msg.role == MessageRole::kDeveloper) {
      const std::string_view r = (msg.role == MessageRole::kDeveloper)
                                     ? "system"
                                     : role_name(msg.role);
      add_control(seg.pieces, "<|im_start|>");
      add_ordinary(seg.pieces, r);
      add_ordinary(seg.pieces, "\n");
      add_ordinary(seg.pieces, msg.content);
      add_control(seg.pieces, "<|im_end|>");
      add_ordinary(seg.pieces, "\n");
    } else if (msg.role == MessageRole::kAssistant) {
      std::string reasoning;
      std::string content = msg.content;
      if (msg.reasoning_content && !msg.reasoning_content->empty()) {
        reasoning = std::string(trim_ws(*msg.reasoning_content));
      } else if (const std::size_t close = content.find("</think>");
                 close != std::string::npos) {
        std::string_view before(content.data(), close);
        if (const std::size_t open = before.find("<think>");
            open != std::string_view::npos) {
          reasoning = std::string(trim_ws(before.substr(open + 7)));
        }
        content =
            std::string(trim_ws(std::string_view(content).substr(close + 8)));
      }
      const bool keep_thinking =
          static_cast<std::int64_t>(i) > last_query_index ||
          (i + 1 == messages.size() && !options.add_generation_prompt);
      add_control(seg.pieces, "<|im_start|>");
      add_ordinary(seg.pieces, "assistant\n");
      if (keep_thinking && !reasoning.empty()) {
        add_control(seg.pieces, "<think>");
        add_ordinary(seg.pieces, "\n");
        add_ordinary(seg.pieces, reasoning);
        add_ordinary(seg.pieces, "\n");
        add_control(seg.pieces, "</think>");
        add_ordinary(seg.pieces, "\n\n");
        content = std::string(trim_ws(content));
      }
      add_ordinary(seg.pieces, content);
      for (std::size_t tc_i = 0; tc_i < msg.tool_calls.size(); ++tc_i) {
        const auto& tc = msg.tool_calls[tc_i];
        if ((tc_i == 0 && !content.empty()) || tc_i > 0) {
          add_ordinary(seg.pieces, "\n");
        }
        add_control(seg.pieces, "<tool_call>");
        add_ordinary(seg.pieces, "\n");
        std::string json_call = "{\"name\": ";
        json_call.append(
            internal::write_json(internal::JsonValue::make_string(tc.name)));
        json_call.append(", \"arguments\": ");
        json_call.append(tc.arguments_json.empty() ? "{}" : tc.arguments_json);
        json_call.push_back('}');
        add_ordinary(seg.pieces, json_call);
        add_ordinary(seg.pieces, "\n");
        add_control(seg.pieces, "</tool_call>");
      }
      add_control(seg.pieces, "<|im_end|>");
      add_ordinary(seg.pieces, "\n");
    }
    seg.fingerprint = fingerprint_pieces(0x51330003ULL, seg.pieces);
    segs.push_back(std::move(seg));
    ++i;
  }

  if (options.add_generation_prompt) {
    PlannedSegment gen;
    gen.message_start = PromptSegment::kSyntheticIndex;
    gen.message_end = PromptSegment::kSyntheticIndex;
    add_control(gen.pieces, "<|im_start|>");
    add_ordinary(gen.pieces, "assistant\n");
    if (!enable_thinking) {
      add_control(gen.pieces, "<think>");
      add_ordinary(gen.pieces, "\n\n");
      add_control(gen.pieces, "</think>");
      add_ordinary(gen.pieces, "\n\n");
    }
    gen.fingerprint = fingerprint_pieces(0x51330004ULL, gen.pieces);
    segs.push_back(std::move(gen));
  }
  return segs;
}

// --- Qwen4 Protocol Formatter (native encoding_qwen4.py + compat Jinja) ----

Result<ReasoningEffort> normalize_qwen4_effort(
    std::optional<bool> enable_thinking, ReasoningEffort effort) {
  if (!enable_thinking.has_value()) {
    return effort == ReasoningEffort::kDefault ? ReasoningEffort::kHigh
                                               : effort;
  }
  if (*enable_thinking == false) {
    if (effort == ReasoningEffort::kDefault ||
        effort == ReasoningEffort::kOff) {
      return ReasoningEffort::kOff;
    }
    return internal::fail(
        kStage, ErrorCode::kInvalidArgument,
        "conflicting Qwen4 thinking settings: enable_thinking=false with "
        "non-off reasoning_effort");
  }
  if (effort == ReasoningEffort::kOff) {
    return internal::fail(
        kStage, ErrorCode::kInvalidArgument,
        "conflicting Qwen4 thinking settings: enable_thinking=true with "
        "reasoning_effort=off");
  }
  return effort == ReasoningEffort::kDefault ? ReasoningEffort::kHigh : effort;
}

std::string_view qwen4_effort_label(ReasoningEffort effort) noexcept {
  switch (effort) {
    case ReasoningEffort::kOff:
      return "off";
    case ReasoningEffort::kLow:
      return "low";
    case ReasoningEffort::kXHigh:
      return "xhigh";
    case ReasoningEffort::kDefault:
    case ReasoningEffort::kHigh:
      return "high";
  }
  return "high";
}

Result<void> append_qwen4_message_pieces(std::vector<TextPiece>& pieces,
                                         const PromptMessage& m,
                                         bool strip_reasoning,
                                         ReasoningEffort effort,
                                         bool flat_boundary) {
  const MessageRole role =
      (m.role == MessageRole::kDeveloper) ? MessageRole::kSystem : m.role;
  auto emit_header = [&](std::string_view rname) {
    if (flat_boundary) {
      add_control(pieces, "<|im_start|>");
      add_ordinary(pieces, rname);
      add_ordinary(pieces, "\n");
    } else {
      add_piece(pieces, "<|im_start|>" + std::string(rname) + "\n", true);
    }
  };
  auto emit_end = [&]() {
    if (flat_boundary) {
      add_control(pieces, "<|im_end|>");
      add_ordinary(pieces, "\n");
    } else {
      add_piece(pieces, "<|im_end|>\n", true);
    }
  };

  if (role == MessageRole::kSystem || role == MessageRole::kUser) {
    emit_header(role_name(role));
    add_ordinary(pieces, m.content);
    emit_end();
    return {};
  }
  if (role == MessageRole::kTool) {
    emit_header("tool");
    add_ordinary(pieces, m.content);
    if (flat_boundary) {
      add_ordinary(pieces, "\n");
      add_control(pieces, "<|im_end|>");
      add_ordinary(pieces, "\n");
    } else {
      add_piece(pieces, "\n<|im_end|>\n", true);
    }
    return {};
  }
  if (role == MessageRole::kAssistant) {
    emit_header("assistant");
    const std::string_view r_trimmed = (!strip_reasoning && m.reasoning_content)
                                           ? trim_ws(*m.reasoning_content)
                                           : std::string_view{};
    add_control(pieces, "<think>");
    if (!(effort == ReasoningEffort::kOff && r_trimmed.empty())) {
      if (!r_trimmed.empty()) {
        add_ordinary(pieces, r_trimmed);
      }
    }
    add_control(pieces, "</think>");
    const std::string_view c_trimmed = trim_ws(m.content);
    if (!c_trimmed.empty()) {
      add_ordinary(pieces, c_trimmed);
    }
    for (const auto& tc : m.tool_calls) {
      if (flat_boundary) {
        add_control(pieces, "<tool_call>");
        add_ordinary(pieces, "\n");
      } else {
        add_piece(pieces, "<tool_call>\n", true);
      }
      std::string body = "<function=" + tc.name + ">\n";
      if (!tc.arguments_json.empty()) {
        auto parsed =
            internal::parse_json(tc.arguments_json, internal::JsonLimits{},
                                 kStage, "tool_call.arguments");
        if (!parsed || !parsed->is_object()) {
          return internal::fail(
              kStage, ErrorCode::kInvalidArgument,
              "Qwen4 tool_call arguments must be a valid JSON object");
        }
        for (const auto& [k, v] : parsed->members) {
          body.append("<parameter=");
          body.append(k);
          body.append(">\n");
          if (v.is_string()) {
            body.append(*v.as_string());
          } else {
            body.append(internal::write_json(v));
          }
          body.append("\n</parameter>\n");
        }
      }
      body.append("</function>\n");
      add_ordinary(pieces, body);
      add_control(pieces, "</tool_call>");
    }
    emit_end();
    return {};
  }
  return {};
}

Result<std::vector<PlannedSegment>> plan_qwen4_range(
    const MessageView& messages, std::size_t from_msg, bool emit_head,
    const PromptOptions& options, bool flat_boundary) {
  auto effort =
      normalize_qwen4_effort(options.enable_thinking, options.reasoning_effort);
  if (!effort) {
    return std::unexpected(effort.error());
  }
  const bool preserve_thinking = options.preserve_thinking.value_or(true);

  std::vector<PlannedSegment> segs;
  segs.reserve((messages.size() - from_msg) + 2);

  if (emit_head) {
    PlannedSegment sys;
    const std::string effort_line = "Reasoning effort is set to " +
                                    std::string(qwen4_effort_label(*effort)) +
                                    ".";
    if (flat_boundary) {
      add_control(sys.pieces, "<|im_start|>");
      add_ordinary(sys.pieces, "system\n");
      add_ordinary(sys.pieces, effort_line);
    } else {
      add_piece(sys.pieces, "<|im_start|>system\n", true);
      add_ordinary(sys.pieces, effort_line);
    }
    if (!options.tools.empty()) {
      if (flat_boundary) {
        add_ordinary(
            sys.pieces,
            "\n\n# Tools\n\nYou may call one or more functions to assist with "
            "the user query.\n\nYou are provided with function signatures "
            "within <tools></tools> XML tags:\n<tools>\n");
        for (const auto& t : options.tools) {
          add_ordinary(sys.pieces, tool_to_json_string(t));
          add_ordinary(sys.pieces, "\n");
        }
        add_ordinary(
            sys.pieces,
            "</tools>\n\nIf you choose to call a function, use exactly this "
            "format:\n");
        add_control(sys.pieces, "<tool_call>");
        add_ordinary(
            sys.pieces,
            "\n<function={function-name}>\n<parameter={parameter-name}>\n"
            "{parameter-value}\n</parameter>\n</function>\n");
        add_control(sys.pieces, "</tool_call>");
      } else {
        add_piece(sys.pieces, "\n\n", true);
        add_piece(
            sys.pieces,
            "# Tools\n\nYou may call one or more functions to assist with the "
            "user query.\n\nYou are provided with function signatures within "
            "<tools></tools> XML tags:\n<tools>\n",
            true);
        for (const auto& t : options.tools) {
          add_ordinary(sys.pieces, tool_to_json_string(t));
          add_piece(sys.pieces, "\n", true);
        }
        add_piece(
            sys.pieces,
            "</tools>\n\nIf you choose to call a function, use exactly this "
            "format:\n<tool_call>\n",
            true);
        add_ordinary(
            sys.pieces,
            "<function={function-name}>\n<parameter={parameter-name}>\n"
            "{parameter-value}\n</parameter>\n</function>\n");
        add_piece(sys.pieces, "</tool_call>", true);
      }
    }
    if (flat_boundary) {
      add_control(sys.pieces, "<|im_end|>");
      add_ordinary(sys.pieces, "\n");
    } else {
      add_piece(sys.pieces, "<|im_end|>\n", true);
    }
    sys.fingerprint = fingerprint_pieces(0x51340001ULL, sys.pieces);
    segs.push_back(std::move(sys));
  }

  // Only needed when preserve_thinking == false: find the last user message at
  // or after from_msg.
  std::int64_t last_user_idx = -1;
  if (!preserve_thinking) {
    for (std::size_t r = messages.size(); r > from_msg; --r) {
      if (messages[r - 1].role == MessageRole::kUser) {
        last_user_idx = static_cast<std::int64_t>(r - 1);
        break;
      }
    }
  }

  // If the suffix begins with a tool message, inspect the nearest preceding
  // assistant message's tool_call IDs (without touching any earlier content)
  // so tool-result runs can be ordered identically to a full encode.
  std::map<std::string, std::size_t> call_pos;
  if (from_msg < messages.size() &&
      messages[from_msg].role == MessageRole::kTool) {
    for (std::size_t r = from_msg; r > 0; --r) {
      if (messages[r - 1].role == MessageRole::kAssistant) {
        const auto& tcs = messages[r - 1].tool_calls;
        for (std::size_t k = 0; k < tcs.size(); ++k) {
          if (!tcs[k].id.empty()) {
            call_pos.emplace(tcs[k].id, k);
          }
        }
        break;
      }
    }
  }

  std::size_t i = from_msg;
  while (i < messages.size()) {
    const auto& m = messages[i];
    if (m.role == MessageRole::kAssistant) {
      call_pos.clear();
      for (std::size_t k = 0; k < m.tool_calls.size(); ++k) {
        if (!m.tool_calls[k].id.empty()) {
          call_pos.emplace(m.tool_calls[k].id, k);
        }
      }
      PlannedSegment seg;
      seg.message_start = i;
      seg.message_end = i + 1;
      const bool strip_reasoning = !preserve_thinking && last_user_idx >= 0 &&
                                   static_cast<std::int64_t>(i) < last_user_idx;
      if (auto ok = append_qwen4_message_pieces(seg.pieces, m, strip_reasoning,
                                                *effort, flat_boundary);
          !ok) {
        return std::unexpected(ok.error());
      }
      seg.fingerprint = fingerprint_pieces(0x51340001ULL, seg.pieces);
      segs.push_back(std::move(seg));
      ++i;
      continue;
    }

    if (m.role == MessageRole::kTool) {
      const std::size_t run_start = i;
      bool all_resolved = true;
      std::vector<std::size_t> order;
      while (i < messages.size() && messages[i].role == MessageRole::kTool) {
        order.push_back(i);
        const auto& tid = messages[i].tool_call_id;
        if (!tid.has_value() || !call_pos.contains(*tid)) {
          all_resolved = false;
        }
        ++i;
      }
      if (all_resolved && order.size() > 1) {
        std::stable_sort(order.begin(), order.end(),
                         [&](std::size_t a, std::size_t b) {
                           return call_pos[*messages[a].tool_call_id] <
                                  call_pos[*messages[b].tool_call_id];
                         });
      }
      // Emit the tool run as one segment [run_start, i) so segment boundaries
      // remain strictly monotonic with respect to input message indices.
      PlannedSegment seg;
      seg.message_start = run_start;
      seg.message_end = i;
      for (const std::size_t idx : order) {
        if (auto ok = append_qwen4_message_pieces(seg.pieces, messages[idx],
                                                  /*strip_reasoning=*/false,
                                                  *effort, flat_boundary);
            !ok) {
          return std::unexpected(ok.error());
        }
      }
      seg.fingerprint = fingerprint_pieces(0x51340003ULL, seg.pieces);
      segs.push_back(std::move(seg));
      continue;
    }

    PlannedSegment seg;
    seg.message_start = i;
    seg.message_end = i + 1;
    if (auto ok = append_qwen4_message_pieces(
            seg.pieces, m, /*strip_reasoning=*/false, *effort, flat_boundary);
        !ok) {
      return std::unexpected(ok.error());
    }
    seg.fingerprint = fingerprint_pieces(0x51340001ULL, seg.pieces);
    segs.push_back(std::move(seg));
    ++i;
  }

  if (options.add_generation_prompt) {
    PlannedSegment gen;
    if (flat_boundary) {
      add_control(gen.pieces, "<|im_start|>");
      add_ordinary(gen.pieces, "assistant\n");
    } else {
      add_piece(gen.pieces, "<|im_start|>assistant\n", true);
    }
    add_control(gen.pieces, "<think>");
    if (*effort == ReasoningEffort::kOff) {
      add_control(gen.pieces, "</think>");
    }
    gen.fingerprint = fingerprint_pieces(0x51340002ULL, gen.pieces);
    segs.push_back(std::move(gen));
  }
  return segs;
}

// --- Gemma 4 Turn Formatter (chat_template.jinja) --------------------------

std::string gemma4_strip_thinking(std::string_view text) {
  std::string out;
  std::size_t pos = 0;
  while (pos < text.size()) {
    const std::size_t close = text.find("<channel|>", pos);
    const std::string_view part = close == std::string_view::npos
                                      ? text.substr(pos)
                                      : text.substr(pos, close - pos);
    if (const std::size_t open = part.find("<|channel>");
        open != std::string_view::npos) {
      out.append(part.substr(0, open));
    } else {
      out.append(part);
    }
    if (close == std::string_view::npos) {
      break;
    }
    pos = close + 10;
  }
  return std::string(trim_ws(out));
}

void gemma4_emit_quoted_string(std::vector<TextPiece>& pieces,
                               std::string_view s) {
  add_control(pieces, "<|\"|>");
  add_ordinary(pieces, s);
  add_control(pieces, "<|\"|>");
}

std::vector<std::size_t> sorted_member_indices(const internal::JsonValue& obj) {
  std::vector<std::size_t> indices(obj.members.size());
  for (std::size_t k = 0; k < indices.size(); ++k) {
    indices[k] = k;
  }
  std::sort(indices.begin(), indices.end(), [&](std::size_t a, std::size_t b) {
    return obj.members[a].first < obj.members[b].first;
  });
  return indices;
}

void gemma4_format_argument(std::vector<TextPiece>& pieces,
                            const internal::JsonValue& val, bool escape_keys) {
  using internal::JsonValue;
  switch (val.kind) {
    case JsonValue::Kind::kNull:
      add_ordinary(pieces, "null");
      return;
    case JsonValue::Kind::kBool:
      add_ordinary(pieces, val.boolean ? "true" : "false");
      return;
    case JsonValue::Kind::kString:
      gemma4_emit_quoted_string(pieces, val.string);
      return;
    case JsonValue::Kind::kObject: {
      add_ordinary(pieces, "{");
      const auto sorted = sorted_member_indices(val);
      for (std::size_t k = 0; k < sorted.size(); ++k) {
        const auto& m = val.members[sorted[k]];
        if (k > 0) {
          add_ordinary(pieces, ",");
        }
        if (escape_keys) {
          gemma4_emit_quoted_string(pieces, m.first);
        } else {
          add_ordinary(pieces, m.first);
        }
        add_ordinary(pieces, ":");
        gemma4_format_argument(pieces, m.second, escape_keys);
      }
      add_ordinary(pieces, "}");
      return;
    }
    case JsonValue::Kind::kArray: {
      add_ordinary(pieces, "[");
      for (std::size_t k = 0; k < val.items.size(); ++k) {
        if (k > 0) {
          add_ordinary(pieces, ",");
        }
        gemma4_format_argument(pieces, val.items[k], escape_keys);
      }
      add_ordinary(pieces, "]");
      return;
    }
    case JsonValue::Kind::kInteger:
    case JsonValue::Kind::kUnsigned:
    case JsonValue::Kind::kDouble:
      add_ordinary(pieces, internal::write_json(val));
      return;
  }
}

bool json_is_truthy(const internal::JsonValue* v) noexcept {
  if (v == nullptr) {
    return false;
  }
  switch (v->kind) {
    case internal::JsonValue::Kind::kNull:
      return false;
    case internal::JsonValue::Kind::kBool:
      return v->boolean;
    case internal::JsonValue::Kind::kString:
      return !v->string.empty();
    case internal::JsonValue::Kind::kArray:
      return !v->items.empty();
    case internal::JsonValue::Kind::kObject:
      return !v->members.empty();
    case internal::JsonValue::Kind::kInteger:
      return v->integer != 0;
    case internal::JsonValue::Kind::kUnsigned:
      return v->unsigned_integer != 0;
    case internal::JsonValue::Kind::kDouble:
      return v->number != 0.0;
  }
  return false;
}

void gemma4_format_parameters(std::vector<TextPiece>& pieces,
                              const internal::JsonValue& properties,
                              bool filter_keys) {
  if (!properties.is_object()) {
    return;
  }
  const auto sorted = sorted_member_indices(properties);
  auto is_standard_key = [](std::string_view k) noexcept {
    return k == "description" || k == "type" || k == "properties" ||
           k == "required" || k == "nullable";
  };

  bool found_first = false;
  for (const std::size_t idx : sorted) {
    const std::string& key = properties.members[idx].first;
    const internal::JsonValue& val = properties.members[idx].second;
    if (filter_keys && is_standard_key(key)) {
      continue;
    }
    if (found_first) {
      add_ordinary(pieces, ",");
    }
    found_first = true;
    add_ordinary(pieces, key);
    add_ordinary(pieces, ":{");
    bool add_comma = false;
    auto maybe_comma = [&]() {
      if (add_comma) {
        add_ordinary(pieces, ",");
      } else {
        add_comma = true;
      }
    };

    const auto* desc = val.is_object() ? val.find("description") : nullptr;
    if (json_is_truthy(desc) && desc->is_string()) {
      add_ordinary(pieces, "description:");
      gemma4_emit_quoted_string(pieces, *desc->as_string());
      add_comma = true;
    }
    const auto* type_v = val.is_object() ? val.find("type") : nullptr;
    const std::string type_upper = (type_v != nullptr && type_v->is_string())
                                       ? to_upper_ascii(*type_v->as_string())
                                       : std::string{};

    if (type_upper == "STRING") {
      if (const auto* en = val.find("enum"); json_is_truthy(en)) {
        maybe_comma();
        add_ordinary(pieces, "enum:");
        gemma4_format_argument(pieces, *en, /*escape_keys=*/true);
      }
    } else if (type_upper == "ARRAY") {
      const auto* items = val.find("items");
      if (items != nullptr && items->is_object() && !items->members.empty()) {
        maybe_comma();
        add_ordinary(pieces, "items:{");
        const auto isorted = sorted_member_indices(*items);
        bool items_first = false;
        for (const std::size_t idx : isorted) {
          const auto& im = items->members[idx];
          if (im.second.kind == internal::JsonValue::Kind::kNull) {
            continue;
          }
          if (items_first) {
            add_ordinary(pieces, ",");
          }
          items_first = true;
          if (im.first == "properties") {
            add_ordinary(pieces, "properties:{");
            if (im.second.is_object()) {
              gemma4_format_parameters(pieces, im.second, false);
            }
            add_ordinary(pieces, "}");
          } else if (im.first == "required" && im.second.is_array()) {
            add_ordinary(pieces, "required:[");
            for (std::size_t r = 0; r < im.second.items.size(); ++r) {
              if (r > 0) {
                add_ordinary(pieces, ",");
              }
              if (im.second.items[r].is_string()) {
                gemma4_emit_quoted_string(pieces,
                                          *im.second.items[r].as_string());
              }
            }
            add_ordinary(pieces, "]");
          } else if (im.first == "type") {
            add_ordinary(pieces, "type:");
            if (im.second.is_string()) {
              gemma4_emit_quoted_string(pieces,
                                        to_upper_ascii(*im.second.as_string()));
            } else if (im.second.is_array()) {
              add_ordinary(pieces, "[");
              for (std::size_t r = 0; r < im.second.items.size(); ++r) {
                if (r > 0) {
                  add_ordinary(pieces, ",");
                }
                if (im.second.items[r].is_string()) {
                  gemma4_emit_quoted_string(
                      pieces, to_upper_ascii(*im.second.items[r].as_string()));
                }
              }
              add_ordinary(pieces, "]");
            }
          } else {
            add_ordinary(pieces, im.first);
            add_ordinary(pieces, ":");
            gemma4_format_argument(pieces, im.second, /*escape_keys=*/true);
          }
        }
        add_ordinary(pieces, "}");
      }
    }

    if (const auto* nullable = val.is_object() ? val.find("nullable") : nullptr;
        json_is_truthy(nullable)) {
      maybe_comma();
      add_ordinary(pieces, "nullable:true");
    }

    if (type_upper == "OBJECT") {
      const auto* props = val.find("properties");
      if (props != nullptr && props->is_object()) {
        maybe_comma();
        add_ordinary(pieces, "properties:{");
        gemma4_format_parameters(pieces, *props, false);
        add_ordinary(pieces, "}");
      } else if (val.is_object()) {
        maybe_comma();
        add_ordinary(pieces, "properties:{");
        gemma4_format_parameters(pieces, val, true);
        add_ordinary(pieces, "}");
      }
      if (const auto* req = val.find("required");
          json_is_truthy(req) && req->is_array()) {
        maybe_comma();
        add_ordinary(pieces, "required:[");
        for (std::size_t r = 0; r < req->items.size(); ++r) {
          if (r > 0) {
            add_ordinary(pieces, ",");
          }
          if (req->items[r].is_string()) {
            gemma4_emit_quoted_string(pieces, *req->items[r].as_string());
          }
        }
        add_ordinary(pieces, "]");
      }
    }

    maybe_comma();
    add_ordinary(pieces, "type:");
    gemma4_emit_quoted_string(pieces, type_upper);
    add_ordinary(pieces, "}");
  }
}

Result<void> gemma4_emit_tool_declaration(std::vector<TextPiece>& pieces,
                                          const ToolDefinition& tool) {
  std::string name = tool.name;
  std::string desc = tool.description;
  std::optional<internal::JsonValue> params_obj;
  std::optional<internal::JsonValue> response_obj;

  if (!tool.raw_json.empty()) {
    auto parsed = internal::parse_json(tool.raw_json, internal::JsonLimits{},
                                       kStage, "tool.raw_json");
    if (!parsed || !parsed->is_object()) {
      return internal::fail(kStage, ErrorCode::kInvalidArgument,
                            "Gemma 4 tool raw_json must be a JSON object");
    }
    const internal::JsonValue* fn = parsed->find("function");
    if (fn == nullptr || !fn->is_object()) {
      fn = &*parsed;
    }
    if (const auto* n = fn->find("name"); n != nullptr && n->is_string()) {
      name = *n->as_string();
    }
    if (const auto* d = fn->find("description");
        d != nullptr && d->is_string()) {
      desc = *d->as_string();
    }
    if (const auto* p = fn->find("parameters");
        p != nullptr && p->is_object()) {
      params_obj = *p;
    }
    if (const auto* r = fn->find("response"); r != nullptr && r->is_object()) {
      response_obj = *r;
    }
  } else if (!tool.parameters_json.empty()) {
    auto parsed =
        internal::parse_json(tool.parameters_json, internal::JsonLimits{},
                             kStage, "tool.parameters_json");
    if (!parsed || !parsed->is_object()) {
      return internal::fail(
          kStage, ErrorCode::kInvalidArgument,
          "Gemma 4 tool parameters_json must be a JSON object");
    }
    params_obj = std::move(*parsed);
  }

  add_control(pieces, "<|tool>");
  add_ordinary(pieces, "declaration:");
  add_ordinary(pieces, name);
  add_ordinary(pieces, "{description:");
  gemma4_emit_quoted_string(pieces, desc);
  if (params_obj && !params_obj->members.empty()) {
    add_ordinary(pieces, ",parameters:{");
    if (const auto* props = params_obj->find("properties");
        json_is_truthy(props) && props->is_object()) {
      add_ordinary(pieces, "properties:{");
      gemma4_format_parameters(pieces, *props, false);
      add_ordinary(pieces, "},");
    }
    if (const auto* req = params_obj->find("required");
        json_is_truthy(req) && req->is_array()) {
      add_ordinary(pieces, "required:[");
      for (std::size_t r = 0; r < req->items.size(); ++r) {
        if (r > 0) {
          add_ordinary(pieces, ",");
        }
        if (req->items[r].is_string()) {
          gemma4_emit_quoted_string(pieces, *req->items[r].as_string());
        }
      }
      add_ordinary(pieces, "],");
    }
    if (const auto* tp = params_obj->find("type");
        json_is_truthy(tp) && tp->is_string()) {
      add_ordinary(pieces, "type:");
      gemma4_emit_quoted_string(pieces, to_upper_ascii(*tp->as_string()));
      add_ordinary(pieces, "}");
    }
  }
  if (response_obj) {
    add_ordinary(pieces, ",response:{");
    if (const auto* rdesc = response_obj->find("description");
        json_is_truthy(rdesc) && rdesc->is_string()) {
      add_ordinary(pieces, "description:");
      gemma4_emit_quoted_string(pieces, *rdesc->as_string());
      add_ordinary(pieces, ",");
    }
    if (const auto* rtp = response_obj->find("type");
        rtp != nullptr && rtp->is_string() &&
        to_upper_ascii(*rtp->as_string()) == "OBJECT") {
      add_ordinary(pieces, "type:");
      gemma4_emit_quoted_string(pieces, "OBJECT");
      add_ordinary(pieces, "}");
    }
  }
  add_ordinary(pieces, "}");
  add_control(pieces, "<tool|>");
  return {};
}

Result<std::vector<PlannedSegment>> plan_gemma4_range(
    const PreparedTokenizer::State& state, const MessageView& messages,
    std::size_t from_msg, bool emit_head, const PromptOptions& options) {
  const bool enable_thinking = options.enable_thinking.value_or(false);
  const bool preserve_thinking = options.preserve_thinking.value_or(false);
  const std::string bos_str =
      (state.header.bos_token != detail::kNoToken)
          ? std::string(state.token_string(state.header.bos_token))
          : "<bos>";

  std::vector<PlannedSegment> segs;
  const bool first_is_system =
      !messages.empty() && (messages[0].role == MessageRole::kSystem ||
                            messages[0].role == MessageRole::kDeveloper);
  std::size_t start_idx = from_msg;

  if (emit_head) {
    PlannedSegment head;
    add_control(head.pieces, bos_str);
    if (enable_thinking || !options.tools.empty() || first_is_system) {
      head.message_start = first_is_system ? 0 : PromptSegment::kSyntheticIndex;
      head.message_end = first_is_system ? 1 : PromptSegment::kSyntheticIndex;
      add_control(head.pieces, "<|turn>");
      add_ordinary(head.pieces, "system\n");
      if (enable_thinking) {
        add_control(head.pieces, "<|think|>");
        add_ordinary(head.pieces, "\n");
      }
      if (first_is_system) {
        add_ordinary(head.pieces, trim_ws(messages[0].content));
        start_idx = std::max<std::size_t>(start_idx, 1);
      }
      for (const auto& t : options.tools) {
        if (auto ok = gemma4_emit_tool_declaration(head.pieces, t); !ok) {
          return std::unexpected(ok.error());
        }
      }
      add_control(head.pieces, "<turn|>");
      add_ordinary(head.pieces, "\n");
    }
    head.fingerprint = fingerprint_pieces(0x47340001ULL, head.pieces);
    segs.push_back(std::move(head));
  }

  // Backward scan to find last_user_idx without scanning unaffected prefix.
  std::int64_t last_user_idx = -1;
  const std::size_t scan_floor = from_msg > 0 ? from_msg - 1 : 0;
  for (std::size_t r = messages.size(); r > scan_floor; --r) {
    if (messages[r - 1].role == MessageRole::kUser) {
      last_user_idx = static_cast<std::int64_t>(r - 1);
      break;
    }
  }
  if (last_user_idx < 0 && from_msg > 0) {
    last_user_idx = static_cast<std::int64_t>(from_msg) - 1;
  }

  // Recover prev_non_tool_role right before start_idx (O(1) backward scan).
  std::optional<MessageRole> prev_non_tool_role;
  for (std::size_t r = start_idx; r > (first_is_system ? 1U : 0U); --r) {
    if (messages[r - 1].role != MessageRole::kTool) {
      prev_non_tool_role = messages[r - 1].role;
      break;
    }
  }

  enum class PrevMsgType : std::uint8_t { kNone, kToolCall, kToolResponse };
  PrevMsgType prev_message_type = PrevMsgType::kNone;

  std::size_t i = start_idx;
  while (i < messages.size()) {
    const auto& msg = messages[i];
    if (msg.role == MessageRole::kTool) {
      return internal::fail(
          kStage, ErrorCode::kInvalidArgument,
          "Gemma 4 tool response message must immediately follow an assistant "
          "message with tool_calls");
    }

    PlannedSegment seg;
    seg.message_start = i;
    const bool is_model = (msg.role == MessageRole::kAssistant);
    const std::string_view role = is_model ? "model" : role_name(msg.role);
    const bool continue_same_model_turn =
        is_model && prev_non_tool_role == MessageRole::kAssistant;
    if (!continue_same_model_turn) {
      add_control(seg.pieces, "<|turn>");
      add_ordinary(seg.pieces, role);
      add_ordinary(seg.pieces, "\n");
    }

    if (is_model) {
      const bool thinking_gate =
          (static_cast<std::int64_t>(i) > last_user_idx) ||
          (preserve_thinking && !msg.tool_calls.empty());
      if (thinking_gate && msg.reasoning_content &&
          !msg.reasoning_content->empty()) {
        add_control(seg.pieces, "<|channel>");
        add_ordinary(seg.pieces, "thought\n");
        add_ordinary(seg.pieces, *msg.reasoning_content);
        add_ordinary(seg.pieces, "\n");
        add_control(seg.pieces, "<channel|>");
      }

      if (!msg.tool_calls.empty()) {
        for (const auto& tc : msg.tool_calls) {
          add_control(seg.pieces, "<|tool_call>");
          add_ordinary(seg.pieces, "call:");
          add_ordinary(seg.pieces, tc.name);
          add_ordinary(seg.pieces, "{");
          if (!tc.arguments_json.empty()) {
            auto parsed =
                internal::parse_json(tc.arguments_json, internal::JsonLimits{},
                                     kStage, "tool_call.arguments");
            if (!parsed || !parsed->is_object()) {
              return internal::fail(
                  kStage, ErrorCode::kInvalidArgument,
                  "Gemma 4 tool_calls[].arguments must be a valid JSON object");
            }
            const auto sorted = sorted_member_indices(*parsed);
            for (std::size_t k = 0; k < sorted.size(); ++k) {
              const auto& m = parsed->members[sorted[k]];
              if (k > 0) {
                add_ordinary(seg.pieces, ",");
              }
              add_ordinary(seg.pieces, m.first);
              add_ordinary(seg.pieces, ":");
              gemma4_format_argument(seg.pieces, m.second,
                                     /*escape_keys=*/false);
            }
          }
          add_ordinary(seg.pieces, "}");
          add_control(seg.pieces, "<tool_call|>");
        }
        prev_message_type = PrevMsgType::kToolCall;
      }

      // Forward-scan consecutive role:tool messages following assistant
      // tool_calls and include them in the same segment [i, end_after_tools).
      bool tr_out = false;
      std::size_t next_i = i + 1;
      if (!msg.tool_calls.empty()) {
        while (next_i < messages.size() &&
               messages[next_i].role == MessageRole::kTool) {
          const auto& follow = messages[next_i];
          std::string tname = follow.name.value_or("unknown");
          if (follow.tool_call_id) {
            for (const auto& tc : msg.tool_calls) {
              if (!tc.id.empty() && tc.id == *follow.tool_call_id) {
                tname = tc.name;
              }
            }
          }
          add_control(seg.pieces, "<|tool_response>");
          add_ordinary(seg.pieces, "response:");
          add_ordinary(seg.pieces, tname);
          add_ordinary(seg.pieces, "{value:");
          gemma4_emit_quoted_string(seg.pieces, follow.content);
          add_ordinary(seg.pieces, "}");
          add_control(seg.pieces, "<tool_response|>");
          tr_out = true;
          prev_message_type = PrevMsgType::kToolResponse;
          ++next_i;
        }
      }

      const std::string stripped = gemma4_strip_thinking(msg.content);
      const bool has_content = !trim_ws(stripped).empty();
      if (!stripped.empty()) {
        add_ordinary(seg.pieces, stripped);
      }

      // Find next non-tool message for turn continuation/closure rules.
      std::optional<MessageRole> next_nt_role;
      for (std::size_t j = next_i; j < messages.size(); ++j) {
        if (messages[j].role != MessageRole::kTool) {
          next_nt_role = messages[j].role;
          break;
        }
      }
      const bool continues_into_next =
          next_nt_role == MessageRole::kAssistant &&
          (msg.tool_calls.empty() || tr_out);

      if (prev_message_type == PrevMsgType::kToolCall && !tr_out) {
        add_control(seg.pieces, "<|tool_response>");
      } else if (continues_into_next) {
        // Turn continues directly into the next assistant message.
      } else if (!(tr_out && !has_content && !next_nt_role.has_value())) {
        add_control(seg.pieces, "<turn|>");
        add_ordinary(seg.pieces, "\n");
      }

      seg.message_end = next_i;
      seg.fingerprint = fingerprint_pieces(0x47340002ULL, seg.pieces);
      segs.push_back(std::move(seg));
      prev_non_tool_role = msg.role;
      i = next_i;
      continue;
    }

    // Non-model (user/system/developer) message.
    add_ordinary(seg.pieces, trim_ws(msg.content));
    add_control(seg.pieces, "<turn|>");
    add_ordinary(seg.pieces, "\n");
    seg.message_end = i + 1;
    seg.fingerprint = fingerprint_pieces(0x47340002ULL, seg.pieces);
    segs.push_back(std::move(seg));
    prev_non_tool_role = msg.role;
    prev_message_type = PrevMsgType::kNone;
    ++i;
  }

  if (options.add_generation_prompt) {
    if (prev_message_type != PrevMsgType::kToolResponse &&
        prev_message_type != PrevMsgType::kToolCall) {
      PlannedSegment gen;
      add_control(gen.pieces, "<|turn>");
      add_ordinary(gen.pieces, "model\n");
      if (!enable_thinking) {
        add_control(gen.pieces, "<|channel>");
        add_ordinary(gen.pieces, "thought\n");
        add_control(gen.pieces, "<channel|>");
      }
      gen.fingerprint = fingerprint_pieces(0x47340003ULL, gen.pieces);
      segs.push_back(std::move(gen));
    } else if (prev_message_type == PrevMsgType::kToolResponse &&
               enable_thinking) {
      PlannedSegment gen;
      add_control(gen.pieces, "<|channel>");
      add_ordinary(gen.pieces, "thought\n");
      gen.fingerprint = fingerprint_pieces(0x47340003ULL, gen.pieces);
      segs.push_back(std::move(gen));
    }
  }
  return segs;
}

// --- Custom Compiled ChatML Formatter --------------------------------------

struct CompiledChatMLMeta {
  std::string prefix;
  std::string role_prefix = "<|im_start|>";
  std::string mid = "\n";
  std::string suffix = "<|im_end|>\n";
  std::string gen_prompt = "<|im_start|>assistant\n";
};

CompiledChatMLMeta parse_chatml_meta(std::string_view prompt_meta) {
  CompiledChatMLMeta meta;
  if (prompt_meta.empty()) {
    return meta;
  }
  auto parsed = internal::parse_json(prompt_meta, internal::JsonLimits{},
                                     kStage, "prompt_meta");
  if (!parsed || !parsed->is_object()) {
    return meta;
  }
  auto read_field = [&](std::string_view key, std::string& dst) {
    if (const auto* v = parsed->find(key); v != nullptr && v->is_string()) {
      dst = *v->as_string();
    }
  };
  read_field("prefix", meta.prefix);
  read_field("role_prefix", meta.role_prefix);
  read_field("mid", meta.mid);
  read_field("suffix", meta.suffix);
  read_field("gen_prompt", meta.gen_prompt);
  return meta;
}

Result<std::vector<PlannedSegment>> plan_generic_chatml_range(
    const PreparedTokenizer::State& state, const MessageView& messages,
    std::size_t from_msg, bool emit_head, const PromptOptions& options) {
  const CompiledChatMLMeta meta = parse_chatml_meta(state.prompt_meta);
  std::vector<PlannedSegment> segs;
  segs.reserve((messages.size() - from_msg) + 2);

  if (emit_head && !meta.prefix.empty()) {
    PlannedSegment head;
    add_template_literal(state, head.pieces, meta.prefix);
    head.fingerprint = fingerprint_pieces(0x434D0000ULL, head.pieces);
    segs.push_back(std::move(head));
  }

  for (std::size_t i = from_msg; i < messages.size(); ++i) {
    PlannedSegment seg;
    seg.message_start = i;
    seg.message_end = i + 1;
    const std::string_view r = messages[i].role == MessageRole::kDeveloper
                                   ? "system"
                                   : role_name(messages[i].role);
    add_template_literal(state, seg.pieces, meta.role_prefix);
    add_ordinary(seg.pieces, r);
    add_template_literal(state, seg.pieces, meta.mid);
    add_ordinary(seg.pieces, messages[i].content);
    add_template_literal(state, seg.pieces, meta.suffix);
    seg.fingerprint = fingerprint_pieces(0x434D0001ULL, seg.pieces);
    segs.push_back(std::move(seg));
  }
  if (options.add_generation_prompt && !meta.gen_prompt.empty()) {
    PlannedSegment gen;
    add_template_literal(state, gen.pieces, meta.gen_prompt);
    gen.fingerprint = fingerprint_pieces(0x434D0002ULL, gen.pieces);
    segs.push_back(std::move(gen));
  }
  return segs;
}

// --- Incremental Suffix Boundary Computation -------------------------------

// Computes the highest message index `B <= committed.size()` guaranteed to be
// unaffected by appending `appended` under `protocol` and `options`, performing
// only an O(suffix) backward scan from `committed.size() - 1`.
std::size_t compute_stable_message_boundary(
    detail::PromptProtocol protocol, const PreparedTokenizer::State& state,
    std::span<const PromptMessage> committed,
    std::span<const PromptMessage> appended, const PromptOptions& options) {
  const std::size_t c = committed.size();
  if (c == 0) {
    return 0;
  }
  switch (protocol) {
    case detail::PromptProtocol::kGenericChatML:
      return c;

    case detail::PromptProtocol::kQwen3ChatML: {
      bool appended_has_query = false;
      for (const auto& m : appended) {
        if (m.role == MessageRole::kUser && !is_qwen3_tool_response_user(m)) {
          appended_has_query = true;
          break;
        }
      }
      std::size_t bound = c;
      if (appended_has_query) {
        // Only assistant messages after the previous user query can flip
        // `keep_thinking` from true to false.
        bool found = false;
        for (std::size_t r = c; r > 0; --r) {
          if (committed[r - 1].role == MessageRole::kUser &&
              !is_qwen3_tool_response_user(committed[r - 1])) {
            bound = r;  // Exclusive end covering committed[r - 1].
            found = true;
            break;
          }
        }
        if (!found) {
          bound = 0;
        }
      } else if (!options.add_generation_prompt && bound > 0 &&
                 committed[bound - 1].role == MessageRole::kAssistant) {
        // Without add_generation_prompt, the previously-last assistant message
        // may lose its `i + 1 == messages.size()` keep_thinking condition.
        --bound;
      }
      // Do not split a trailing consecutive kTool group when appending kTool.
      if (!appended.empty() && appended[0].role == MessageRole::kTool) {
        while (bound > 0 && committed[bound - 1].role == MessageRole::kTool) {
          --bound;
        }
      }
      return bound;
    }

    case detail::PromptProtocol::kQwen4Protocol: {
      const bool preserve_thinking = options.preserve_thinking.value_or(true);
      std::size_t bound = c;
      if (!preserve_thinking) {
        bool appended_has_user = false;
        for (const auto& m : appended) {
          if (m.role == MessageRole::kUser) {
            appended_has_user = true;
            break;
          }
        }
        if (appended_has_user) {
          bool found = false;
          for (std::size_t r = c; r > 0; --r) {
            if (committed[r - 1].role == MessageRole::kUser) {
              bound = r;
              found = true;
              break;
            }
          }
          if (!found) {
            bound = 0;
          }
        }
      }
      if (!appended.empty() && appended[0].role == MessageRole::kTool) {
        while (bound > 0 && committed[bound - 1].role == MessageRole::kTool) {
          --bound;
        }
      }
      return bound;
    }

    case detail::PromptProtocol::kGemma4Turn: {
      bool appended_has_user = false;
      for (const auto& m : appended) {
        if (m.role == MessageRole::kUser) {
          appended_has_user = true;
          break;
        }
      }
      std::size_t bound = c;
      if (appended_has_user) {
        bool found = false;
        for (std::size_t r = c; r > 0; --r) {
          if (committed[r - 1].role == MessageRole::kUser) {
            bound = r;
            found = true;
            break;
          }
        }
        if (!found) {
          bound = 0;
        }
      }
      // If the tail of committed is an assistant message (possibly followed by
      // tool messages), appending kTool or kAssistant or closing a pending
      // tool_response turn can affect that assistant segment's closure/tool
      // responses. Back up over that single trailing assistant+tool unit.
      if (bound > 0) {
        std::size_t p = bound;
        while (p > 0 && committed[p - 1].role == MessageRole::kTool) {
          --p;
        }
        if (p > 0 && committed[p - 1].role == MessageRole::kAssistant) {
          const bool needs_revisit =
              (p < bound) || !committed[p - 1].tool_calls.empty() ||
              (!appended.empty() &&
               (appended[0].role == MessageRole::kAssistant ||
                appended[0].role == MessageRole::kTool));
          if (needs_revisit) {
            bound = p - 1;
          }
        }
      }
      (void)state;
      return bound;
    }

    case detail::PromptProtocol::kNone:
      return 0;
  }
  return 0;
}

bool protocol_has_leading_synthetic_head(detail::PromptProtocol protocol,
                                         const PreparedTokenizer::State& state,
                                         const MessageView& messages,
                                         const PromptOptions& options) {
  const bool first_is_system =
      !messages.empty() && (messages[0].role == MessageRole::kSystem ||
                            messages[0].role == MessageRole::kDeveloper);
  switch (protocol) {
    case detail::PromptProtocol::kQwen4Protocol:
      return true;
    case detail::PromptProtocol::kGemma4Turn:
      return !first_is_system;
    case detail::PromptProtocol::kQwen3ChatML:
      return !options.tools.empty() && !first_is_system;
    case detail::PromptProtocol::kGenericChatML:
      return !parse_chatml_meta(state.prompt_meta).prefix.empty();
    case detail::PromptProtocol::kNone:
      return false;
  }
  return false;
}

Result<std::vector<PlannedSegment>> plan_range(
    detail::PromptProtocol protocol, const PreparedTokenizer::State& state,
    const MessageView& messages, std::size_t from_msg, bool emit_head,
    const PromptOptions& options) {
  switch (protocol) {
    case detail::PromptProtocol::kQwen3ChatML:
      return plan_qwen3_range(
          messages, from_msg, emit_head, options,
          (state.header.model_flags &
           detail::model_flags::kPromptDefaultThinking) != 0);
    case detail::PromptProtocol::kQwen4Protocol:
      return plan_qwen4_range(
          messages, from_msg, emit_head, options,
          (state.header.model_flags &
           detail::model_flags::kPromptFlatTemplateBoundary) != 0);
    case detail::PromptProtocol::kGemma4Turn:
      return plan_gemma4_range(state, messages, from_msg, emit_head, options);
    case detail::PromptProtocol::kGenericChatML:
      return plan_generic_chatml_range(state, messages, from_msg, emit_head,
                                       options);
    case detail::PromptProtocol::kNone:
      break;
  }
  return internal::fail(
      kStage, ErrorCode::kUnsupported,
      "tokenizer has no compiled chat template or prompt protocol");
}

std::size_t common_prefix_length(std::span<const std::uint32_t> a,
                                 std::span<const std::uint32_t> b,
                                 std::size_t start_offset = 0) noexcept {
  const std::size_t limit = std::min(a.size(), b.size());
  std::size_t i = std::min(start_offset, limit);
  while (i < limit && a[i] == b[i]) {
    ++i;
  }
  return i;
}

}  // namespace

Result<detail::PromptAppend> detail::PromptAppend::prepare(
    const PreparedTokenizer& tokenizer, const EncodedPrompt& previous,
    std::span<const PromptMessage> committed_messages,
    std::span<const PromptMessage> appended_messages,
    const PromptOptions& options, EncodingScratch& scratch) {
  const auto& state_ = tokenizer.state_;
  const auto protocol =
      static_cast<detail::PromptProtocol>(state_->header.prompt_protocol);
  if (protocol == detail::PromptProtocol::kNone) {
    return internal::fail(
        kStage, ErrorCode::kUnsupported,
        "tokenizer has no compiled chat template or prompt protocol");
  }

  const MessageView view{.head = committed_messages, .tail = appended_messages};
  const std::size_t stable_bound = compute_stable_message_boundary(
      protocol, *state_, committed_messages, appended_messages, options);

  // Identify the maximal immutable prefix of `previous.segments` covering
  // messages strictly before `stable_bound`, without touching any text in
  // `committed_messages[0..stable_bound)`.
  std::size_t reused_seg_count = 0;
  std::size_t reused_msg_end = 0;
  std::size_t reused_tok_end = 0;
  bool reused_head = false;
  const bool leading_synthetic_head =
      protocol_has_leading_synthetic_head(protocol, *state_, view, options);

  // Segments are ordered and contiguous. Walk back over the generation
  // marker and the changed suffix only.
  if (stable_bound > 0) {
    for (std::size_t k = previous.segments.size(); k > 0; --k) {
      const auto& seg = previous.segments[k - 1];
      if (seg.message_start == PromptSegment::kSyntheticIndex) {
        if (k != 1 || !leading_synthetic_head) continue;
      } else {
        if (seg.message_end > stable_bound) continue;
        reused_msg_end = seg.message_end;
      }
      reused_seg_count = k;
      reused_tok_end = seg.token_offset + seg.token_count;
      reused_head = true;
      break;
    }
  }

  auto suffix = plan_range(protocol, *state_, view, reused_msg_end,
                           !reused_head, options);
  if (!suffix) {
    return std::unexpected(suffix.error());
  }

  EncodedPrompt out;
  out.segments.reserve(suffix->size());
  out.reused_segments = reused_seg_count > 0;

  for (const auto& seg : *suffix) {
    const std::size_t tok_start = out.token_ids.size();
    for (const auto& piece : seg.pieces) {
      if (auto ok = detail::encode_segment_into(*state_, piece.text,
                                                piece.allow_special,
                                                scratch.state(), out.token_ids);
          !ok) {
        return std::unexpected(ok.error());
      }
    }
    out.segments.push_back(
        PromptSegment{.message_start = seg.message_start,
                      .message_end = seg.message_end,
                      .dependency_fingerprint = seg.fingerprint,
                      .token_offset = reused_tok_end + tok_start,
                      .token_count = out.token_ids.size() - tok_start});
  }

  out.reused_prefix_tokens =
      reused_tok_end +
      common_prefix_length(
          std::span(previous.token_ids).subspan(reused_tok_end), out.token_ids);
  return PromptAppend{reused_tok_end, reused_seg_count, std::move(out)};
}

void detail::PromptAppend::apply(EncodedPrompt& target) && {
  const auto replace = [](auto& dest, std::size_t keep, auto& suffix) {
    if (keep == 0 && dest.empty()) {
      dest = std::move(suffix);
      return;
    }
    dest.resize(keep);
    dest.insert(dest.end(), suffix.begin(), suffix.end());
  };
  replace(target.token_ids, keep_tokens, tail.token_ids);
  replace(target.segments, keep_segments, tail.segments);
  target.reused_prefix_tokens = tail.reused_prefix_tokens;
  target.reused_segments = tail.reused_segments;
}

detail::PromptAppend detail::PromptAppend::exchange(EncodedPrompt& target) && {
  PromptAppend undo{keep_tokens, keep_segments, {}};
  auto& old = undo.tail;
  const auto ids = std::span(target.token_ids).subspan(keep_tokens);
  const auto segments = std::span(target.segments).subspan(keep_segments);
  old.token_ids.assign(ids.begin(), ids.end());
  old.segments.assign(segments.begin(), segments.end());
  old.reused_prefix_tokens = target.reused_prefix_tokens;
  old.reused_segments = target.reused_segments;
  std::move(*this).apply(target);
  return undo;
}

Result<EncodedPrompt> PreparedTokenizer::encode_prompt_append(
    const EncodedPrompt& previous,
    std::span<const PromptMessage> committed_messages,
    std::span<const PromptMessage> appended_messages,
    const PromptOptions& options, EncodingScratch& scratch) const {
  auto edit = detail::PromptAppend::prepare(
      *this, previous, committed_messages, appended_messages, options, scratch);
  if (!edit) return std::unexpected(edit.error());
  // Standalone callers own both snapshots. Sessions instead exchange the
  // suffix in their exclusive buffer and retain just the rollback tail.
  EncodedPrompt result;
  const auto prefix = std::span(previous.token_ids).first(edit->keep_tokens);
  const auto segments = std::span(previous.segments).first(edit->keep_segments);
  result.token_ids.reserve(prefix.size() + edit->tail.token_ids.size());
  result.segments.reserve(segments.size() + edit->tail.segments.size());
  result.token_ids.assign(prefix.begin(), prefix.end());
  result.segments.assign(segments.begin(), segments.end());
  std::move(*edit).apply(result);
  return result;
}

Result<EncodedPrompt> PreparedTokenizer::encode_prompt(
    std::span<const PromptMessage> messages, const PromptOptions& options,
    EncodingScratch& scratch, const EncodedPrompt* previous,
    std::span<const PromptMessage> previous_messages,
    const PromptOptions* previous_options) const {
  // Fast incremental suffix path when caller proves an immutable prefix
  // (matching options and shared backing prefix storage).
  if (previous != nullptr && previous_options != nullptr &&
      *previous_options == options && !previous_messages.empty() &&
      previous_messages.size() <= messages.size() &&
      previous_messages.data() == messages.data()) {
    return encode_prompt_append(
        *previous, messages.subspan(0, previous_messages.size()),
        messages.subspan(previous_messages.size()), options, scratch);
  }

  const auto protocol =
      static_cast<detail::PromptProtocol>(state_->header.prompt_protocol);
  const MessageView view{.head = messages, .tail = {}};
  auto planned = plan_range(protocol, *state_, view, /*from_msg=*/0,
                            /*emit_head=*/true, options);
  if (!planned) {
    return std::unexpected(planned.error());
  }

  EncodedPrompt out;
  out.segments.reserve(planned->size());

  bool reusing = (previous != nullptr);
  for (std::size_t k = 0; k < planned->size(); ++k) {
    const auto& seg = (*planned)[k];
    const std::size_t tok_start = out.token_ids.size();
    if (reusing && k < previous->segments.size()) {
      const auto& prev_seg = previous->segments[k];
      if (prev_seg.message_start == seg.message_start &&
          prev_seg.message_end == seg.message_end &&
          prev_seg.dependency_fingerprint == seg.fingerprint &&
          prev_seg.token_offset + prev_seg.token_count <=
              previous->token_ids.size()) {
        out.token_ids.insert(
            out.token_ids.end(),
            previous->token_ids.begin() +
                static_cast<std::ptrdiff_t>(prev_seg.token_offset),
            previous->token_ids.begin() +
                static_cast<std::ptrdiff_t>(prev_seg.token_offset +
                                            prev_seg.token_count));
        out.segments.push_back(
            PromptSegment{.message_start = seg.message_start,
                          .message_end = seg.message_end,
                          .dependency_fingerprint = seg.fingerprint,
                          .token_offset = tok_start,
                          .token_count = prev_seg.token_count});
        out.reused_segments = true;
        continue;
      }
      reusing = false;
    }
    for (const auto& piece : seg.pieces) {
      if (auto ok = detail::encode_segment_into(*state_, piece.text,
                                                piece.allow_special,
                                                scratch.state(), out.token_ids);
          !ok) {
        return std::unexpected(ok.error());
      }
    }
    out.segments.push_back(
        PromptSegment{.message_start = seg.message_start,
                      .message_end = seg.message_end,
                      .dependency_fingerprint = seg.fingerprint,
                      .token_offset = tok_start,
                      .token_count = out.token_ids.size() - tok_start});
  }

  if (previous != nullptr) {
    out.reused_prefix_tokens =
        common_prefix_length(previous->token_ids, out.token_ids);
  }
  return out;
}

}  // namespace metallm::tokenizer
