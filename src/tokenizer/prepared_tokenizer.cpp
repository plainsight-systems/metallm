#include <algorithm>
#include <array>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stop_token>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "core/checked.hpp"
#include "core/errors.hpp"
#include "core/files.hpp"
#include "core/json.hpp"
#include "metallm/tokenizer/tokenizer.hpp"
#include "tokenizer/binary_format.hpp"
#include "tokenizer/byte_level.hpp"
#include "tokenizer/tokenizer_internal.hpp"

namespace metallm::tokenizer {

namespace {

constexpr Stage kStage = Stage::kTokenization;

bool is_power_of_two(std::size_t n) noexcept {
  return n != 0 && (n & (n - 1)) == 0;
}

bool is_ascii_alnum(char c) noexcept {
  const unsigned char u = static_cast<unsigned char>(c);
  return (u >= 'a' && u <= 'z') || (u >= 'A' && u <= 'Z') ||
         (u >= '0' && u <= '9') || u == '_';
}

bool is_ascii_space(char c) noexcept {
  return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' ||
         c == '\f';
}

// Applies normalizer flags to `input`, writing into `out`.
Result<void> apply_normalizer(const PreparedTokenizer::State& state,
                              std::string_view input, std::pmr::string& out) {
  const std::uint32_t nf = state.header.normalizer_flags;
  out.clear();
  if (input.empty()) {
    return {};
  }
  if (nf == 0) {
    out.assign(input.data(), input.size());
    return {};
  }

  std::string_view cur = input;
  std::pmr::string nfc_tmp(out.get_allocator());
  if (nf == detail::norm_flags::kNfc) {
    return detail::normalize_nfc(input, out);
  }
  if ((nf & detail::norm_flags::kNfc) != 0) {
    if (auto ok = detail::normalize_nfc(input, nfc_tmp); !ok) {
      return ok;
    }
    cur = nfc_tmp;
  }

  if ((nf & (detail::norm_flags::kReplaceSpaceWithMetaspace |
             detail::norm_flags::kAddDummyPrefix |
             detail::norm_flags::kRemoveExtraWhitespaces)) == 0) {
    out.assign(cur.data(), cur.size());
    return {};
  }

  out.reserve(cur.size() + 16);
  std::size_t start = 0;
  std::size_t end = cur.size();
  if ((nf & detail::norm_flags::kRemoveExtraWhitespaces) != 0) {
    while (start < end && cur[start] == ' ') {
      ++start;
    }
    while (end > start && cur[end - 1] == ' ') {
      --end;
    }
  }
  if ((nf & detail::norm_flags::kAddDummyPrefix) != 0 && start < end) {
    out.append(detail::kMetaspace);
  }
  bool prev_space = false;
  for (std::size_t i = start; i < end; ++i) {
    if (cur[i] == ' ' &&
        (nf & detail::norm_flags::kReplaceSpaceWithMetaspace) != 0) {
      if ((nf & detail::norm_flags::kRemoveExtraWhitespaces) != 0 &&
          prev_space) {
        continue;
      }
      out.append(detail::kMetaspace);
      prev_space = true;
    } else {
      out.push_back(cur[i]);
      prev_space = false;
    }
  }
  return {};
}

Result<void> output_limit_error() {
  return internal::fail_static(
      kStage, ErrorCode::kLimitExceeded,
      "encoded token count exceeds output buffer capacity");
}

// Encodes one pre-tokenized piece using HF/GGUF/SentencePiece merge-table BPE.
Result<void> encode_bpe_merges_piece(const PreparedTokenizer::State& state,
                                     std::string_view piece,
                                     EncodingScratch::State& scratch,
                                     detail::TokenSink& out_ids) {
  if (piece.empty()) {
    return {};
  }
  auto& nodes = scratch.bpe_nodes;
  auto& heap = scratch.merge_heap;
  nodes.clear();
  heap.clear();

  const bool byte_fallback =
      (state.header.model_flags & detail::model_flags::kByteFallback) != 0;
  const bool fuse_unk =
      (state.header.model_flags & detail::model_flags::kFuseUnk) != 0;
  const std::uint32_t unk_id = state.header.unk_token;

  // Split piece into initial UTF-8 codepoint tokens (or byte-fallback tokens).
  std::size_t pos = 0;
  bool last_was_unk = false;
  while (pos < piece.size()) {
    std::size_t clen = detail::utf8_char_len(piece, pos);
    if (clen == 0) {
      clen = 1;
    }
    const std::string_view ch = piece.substr(pos, clen);
    if (const auto id = state.lookup_vocab(ch)) {
      nodes.push_back(EncodingScratch::State::BpeNode{
          .token_id = *id,
          .byte_start = static_cast<std::uint32_t>(pos),
          .byte_len = static_cast<std::uint32_t>(clen),
          .prev = static_cast<std::int32_t>(nodes.size()) - 1,
          .next = static_cast<std::int32_t>(nodes.size()) + 1,
          .version = 0,
          .alive = true});
      last_was_unk = false;
    } else if (byte_fallback) {
      for (std::size_t b = 0; b < clen; ++b) {
        const unsigned char byte = static_cast<unsigned char>(piece[pos + b]);
        const std::uint32_t bid = state.byte_tokens[byte];
        if (bid == detail::kNoToken) {
          return internal::fail(
              kStage, ErrorCode::kInconsistent,
              "byte fallback token missing for byte " + std::to_string(byte));
        }
        nodes.push_back(EncodingScratch::State::BpeNode{
            .token_id = bid,
            .byte_start = static_cast<std::uint32_t>(pos + b),
            .byte_len = 1,
            .prev = static_cast<std::int32_t>(nodes.size()) - 1,
            .next = static_cast<std::int32_t>(nodes.size()) + 1,
            .version = 0,
            .alive = true});
      }
      last_was_unk = false;
    } else if (unk_id != detail::kNoToken) {
      if (!fuse_unk || !last_was_unk) {
        nodes.push_back(EncodingScratch::State::BpeNode{
            .token_id = unk_id,
            .byte_start = static_cast<std::uint32_t>(pos),
            .byte_len = static_cast<std::uint32_t>(clen),
            .prev = static_cast<std::int32_t>(nodes.size()) - 1,
            .next = static_cast<std::int32_t>(nodes.size()) + 1,
            .version = 0,
            .alive = true});
      }
      last_was_unk = true;
    } else {
      return internal::fail(
          kStage, ErrorCode::kMalformed,
          "character not in vocabulary and no byte fallback or unk_token");
    }
    pos += clen;
  }

  if (nodes.empty()) {
    return {};
  }
  nodes.back().next = -1;
  if (nodes.size() == 1) {
    if (!out_ids.push(nodes[0].token_id)) {
      return output_limit_error();
    }
    return {};
  }

  // Min-heap comparator: lowest rank first; leftmost index breaks ties.
  auto cmp = [](const EncodingScratch::State::MergeCandidate& a,
                const EncodingScratch::State::MergeCandidate& b) noexcept {
    if (a.rank != b.rank) {
      return a.rank > b.rank;
    }
    return a.left_idx > b.left_idx;
  };

  auto try_push = [&](std::int32_t left_idx) {
    if (left_idx < 0) {
      return;
    }
    const auto& left = nodes[static_cast<std::size_t>(left_idx)];
    if (!left.alive || left.next < 0) {
      return;
    }
    const auto& right = nodes[static_cast<std::size_t>(left.next)];
    if (!right.alive) {
      return;
    }
    if (const auto m = state.lookup_merge(left.token_id, right.token_id)) {
      heap.push_back(
          EncodingScratch::State::MergeCandidate{.rank = m->first,
                                                 .left_idx = left_idx,
                                                 .left_ver = left.version,
                                                 .right_ver = right.version,
                                                 .merged_id = m->second});
      std::push_heap(heap.begin(), heap.end(), cmp);
    }
  };

  for (std::int32_t i = 0; i + 1 < static_cast<std::int32_t>(nodes.size());
       ++i) {
    try_push(i);
  }

  while (!heap.empty()) {
    std::pop_heap(heap.begin(), heap.end(), cmp);
    const auto cand = heap.back();
    heap.pop_back();
    auto& left = nodes[static_cast<std::size_t>(cand.left_idx)];
    if (!left.alive || left.version != cand.left_ver || left.next < 0) {
      continue;
    }
    const std::int32_t right_idx = left.next;
    auto& right = nodes[static_cast<std::size_t>(right_idx)];
    if (!right.alive || right.version != cand.right_ver) {
      continue;
    }
    // Apply merge: absorb `right` into `left`.
    left.token_id = cand.merged_id;
    left.byte_len += right.byte_len;
    left.version += 1;
    left.next = right.next;
    right.alive = false;
    right.version += 1;
    if (left.next >= 0) {
      nodes[static_cast<std::size_t>(left.next)].prev = cand.left_idx;
    }
    try_push(left.prev);
    try_push(cand.left_idx);
  }

  for (std::int32_t idx = 0; idx >= 0;
       idx = nodes[static_cast<std::size_t>(idx)].next) {
    if (!out_ids.push(nodes[static_cast<std::size_t>(idx)].token_id)) {
      return output_limit_error();
    }
  }
  return {};
}

// Encodes one pre-tokenized piece using Tiktoken raw-byte BPE (ranks = base
// vocab token IDs).
Result<void> encode_tiktoken_piece(const PreparedTokenizer::State& state,
                                   std::string_view piece,
                                   EncodingScratch::State& scratch,
                                   detail::TokenSink& out_ids) {
  if (piece.empty()) {
    return {};
  }
  // Exact tiktoken fast path: whole piece lookup in mergeable ranks.
  if (const auto direct = state.lookup_vocab(piece)) {
    if ((state.tokens[*direct].flags & detail::token_flags::kSpecial) == 0) {
      if (!out_ids.push(*direct)) {
        return output_limit_error();
      }
      return {};
    }
  }
  if (piece.size() == 1) {
    const std::uint32_t bid =
        state.byte_tokens[static_cast<unsigned char>(piece[0])];
    if (bid == detail::kNoToken) {
      return internal::fail(kStage, ErrorCode::kInconsistent,
                            "tiktoken byte token missing");
    }
    if (!out_ids.push(bid)) {
      return output_limit_error();
    }
    return {};
  }

  auto& nodes = scratch.bpe_nodes;
  auto& heap = scratch.merge_heap;
  nodes.clear();
  heap.clear();
  nodes.reserve(piece.size());

  for (std::size_t i = 0; i < piece.size(); ++i) {
    const std::uint32_t bid =
        state.byte_tokens[static_cast<unsigned char>(piece[i])];
    if (bid == detail::kNoToken) {
      return internal::fail(kStage, ErrorCode::kInconsistent,
                            "tiktoken byte token missing");
    }
    nodes.push_back(EncodingScratch::State::BpeNode{
        .token_id = bid,
        .byte_start = static_cast<std::uint32_t>(i),
        .byte_len = 1,
        .prev = static_cast<std::int32_t>(i) - 1,
        .next = static_cast<std::int32_t>(i) + 1,
        .version = 0,
        .alive = true});
  }
  nodes.back().next = -1;

  auto cmp = [](const EncodingScratch::State::MergeCandidate& a,
                const EncodingScratch::State::MergeCandidate& b) noexcept {
    if (a.rank != b.rank) {
      return a.rank > b.rank;
    }
    return a.left_idx > b.left_idx;
  };

  auto try_push = [&](std::int32_t left_idx) {
    if (left_idx < 0) {
      return;
    }
    const auto& left = nodes[static_cast<std::size_t>(left_idx)];
    if (!left.alive || left.next < 0) {
      return;
    }
    const auto& right = nodes[static_cast<std::size_t>(left.next)];
    if (!right.alive) {
      return;
    }
    const std::string_view merged_text =
        piece.substr(left.byte_start, left.byte_len + right.byte_len);
    if (const auto id = state.lookup_vocab(merged_text)) {
      if ((state.tokens[*id].flags & detail::token_flags::kSpecial) == 0) {
        heap.push_back(
            EncodingScratch::State::MergeCandidate{.rank = *id,
                                                   .left_idx = left_idx,
                                                   .left_ver = left.version,
                                                   .right_ver = right.version,
                                                   .merged_id = *id});
        std::push_heap(heap.begin(), heap.end(), cmp);
      }
    }
  };

  for (std::int32_t i = 0; i + 1 < static_cast<std::int32_t>(nodes.size());
       ++i) {
    try_push(i);
  }

  while (!heap.empty()) {
    std::pop_heap(heap.begin(), heap.end(), cmp);
    const auto cand = heap.back();
    heap.pop_back();
    auto& left = nodes[static_cast<std::size_t>(cand.left_idx)];
    if (!left.alive || left.version != cand.left_ver || left.next < 0) {
      continue;
    }
    const std::int32_t right_idx = left.next;
    auto& right = nodes[static_cast<std::size_t>(right_idx)];
    if (!right.alive || right.version != cand.right_ver) {
      continue;
    }
    left.token_id = cand.merged_id;
    left.byte_len += right.byte_len;
    left.version += 1;
    left.next = right.next;
    right.alive = false;
    right.version += 1;
    if (left.next >= 0) {
      nodes[static_cast<std::size_t>(left.next)].prev = cand.left_idx;
    }
    try_push(left.prev);
    try_push(cand.left_idx);
  }

  for (std::int32_t idx = 0; idx >= 0;
       idx = nodes[static_cast<std::size_t>(idx)].next) {
    if (!out_ids.push(nodes[static_cast<std::size_t>(idx)].token_id)) {
      return output_limit_error();
    }
  }
  return {};
}

// Encodes one normalized piece using SentencePiece/HF Unigram Viterbi DP.
Result<void> encode_unigram_piece(const PreparedTokenizer::State& state,
                                  std::string_view piece,
                                  EncodingScratch::State& scratch,
                                  detail::TokenSink& out_ids) {
  if (piece.empty()) {
    return {};
  }
  const std::size_t n = piece.size();
  const double kNegInf = -std::numeric_limits<double>::infinity();
  auto& dp_score = scratch.dp_score;
  auto& dp_prev = scratch.dp_prev;
  auto& dp_token = scratch.dp_token;
  dp_score.assign(n + 1, kNegInf);
  dp_prev.assign(n + 1, -1);
  dp_token.assign(n + 1, detail::kNoToken);
  dp_score[0] = 0.0;

  const bool byte_fallback =
      (state.header.model_flags & detail::model_flags::kByteFallback) != 0;
  constexpr std::size_t kMaxTokenBytes = 64;

  for (std::size_t i = 0; i < n; ++i) {
    if (dp_score[i] == kNegInf) {
      continue;
    }
    std::size_t clen = detail::utf8_char_len(piece, i);
    if (clen == 0) {
      clen = 1;
    }
    bool matched_any = false;
    const std::size_t max_end = std::min(n, i + kMaxTokenBytes);
    std::size_t end = i;
    while (end < max_end) {
      std::size_t step = detail::utf8_char_len(piece, end);
      if (step == 0) {
        step = 1;
      }
      end += step;
      if (end > max_end) {
        break;
      }
      if (const auto id = state.lookup_vocab(piece.substr(i, end - i))) {
        const auto flags = state.tokens[*id].flags;
        if ((flags &
             (detail::token_flags::kSpecial | detail::token_flags::kUnused |
              detail::token_flags::kByteFallback)) == 0) {
          const double cand =
              dp_score[i] + static_cast<double>(state.tokens[*id].score);
          if (cand > dp_score[end]) {
            dp_score[end] = cand;
            dp_prev[end] = static_cast<std::int32_t>(i);
            dp_token[end] = *id;
          }
          matched_any = true;
        }
      }
    }
    if (!matched_any) {
      const double unk_score = dp_score[i] - 100.0;
      if (unk_score > dp_score[i + clen]) {
        dp_score[i + clen] = unk_score;
        dp_prev[i + clen] = static_cast<std::int32_t>(i);
        dp_token[i + clen] = detail::kNoToken;  // Signal byte fallback / unk.
      }
    }
  }

  // Backtrack segments.
  std::pmr::vector<std::pair<std::size_t, std::size_t>> spans{&scratch.budget};
  std::pmr::vector<std::uint32_t> chosen{&scratch.budget};
  std::int32_t cur = static_cast<std::int32_t>(n);
  while (cur > 0) {
    const std::int32_t prev = dp_prev[static_cast<std::size_t>(cur)];
    if (prev < 0) {
      return internal::fail(kStage, ErrorCode::kMalformed,
                            "Unigram Viterbi failed to segment piece");
    }
    spans.emplace_back(static_cast<std::size_t>(prev),
                       static_cast<std::size_t>(cur));
    chosen.push_back(dp_token[static_cast<std::size_t>(cur)]);
    cur = prev;
  }
  for (std::size_t k = chosen.size(); k > 0; --k) {
    const std::uint32_t tid = chosen[k - 1];
    if (tid != detail::kNoToken) {
      if (!out_ids.push(tid)) {
        return output_limit_error();
      }
      continue;
    }
    const auto [s, e] = spans[k - 1];
    if (byte_fallback) {
      for (std::size_t b = s; b < e; ++b) {
        const std::uint32_t bid =
            state.byte_tokens[static_cast<unsigned char>(piece[b])];
        if (bid == detail::kNoToken) {
          return internal::fail(kStage, ErrorCode::kInconsistent,
                                "Unigram byte fallback token missing");
        }
        if (!out_ids.push(bid)) {
          return output_limit_error();
        }
      }
    } else if (state.header.unk_token != detail::kNoToken) {
      if (!out_ids.push(state.header.unk_token)) {
        return output_limit_error();
      }
    } else {
      return internal::fail(kStage, ErrorCode::kMalformed,
                            "Unigram unknown piece without unk_token");
    }
  }
  return {};
}

Result<void> scratch_limit_error() {
  return internal::fail_static(kStage, ErrorCode::kLimitExceeded,
                               "encoding scratch budget exceeded");
}

Result<void> encode_piece_core(const PreparedTokenizer::State& state,
                               std::string_view piece,
                               EncodingScratch::State& scratch,
                               detail::TokenSink& out_ids) {
  try {
    std::string_view input = piece;
    if ((state.header.pretok_flags & detail::pretok_flags::kByteLevel) != 0) {
      detail::byte_level_encode(piece, scratch.piece_buf);
      input = scratch.piece_buf;
    }
    const auto alg = static_cast<detail::Algorithm>(state.header.algorithm);
    switch (alg) {
      case detail::Algorithm::kBpeMerges:
        return encode_bpe_merges_piece(state, input, scratch, out_ids);
      case detail::Algorithm::kTiktokenBpe:
        return encode_tiktoken_piece(state, input, scratch, out_ids);
      case detail::Algorithm::kUnigram:
        return encode_unigram_piece(state, input, scratch, out_ids);
    }
    return internal::fail(kStage, ErrorCode::kUnsupported,
                          "unsupported tokenizer algorithm");
  } catch (const ScratchBudget::Exhausted&) {
    // Stop here so a bounded allocation never unwinds through Foundation.
    return scratch_limit_error();
  }
}

// Encodes a non-regex BPE piece, splitting at verified merge-free '\n' <->
// non-'\n' transitions when kNewlineBoundarySafe was proven at compile time.
Result<void> encode_non_regex_piece(const PreparedTokenizer::State& state,
                                    std::string_view piece,
                                    EncodingScratch::State& scratch,
                                    detail::TokenSink& out_ids) {
  if ((state.header.model_flags & detail::model_flags::kNewlineBoundarySafe) ==
          0 ||
      piece.empty()) {
    return encode_piece_core(state, piece, scratch, out_ids);
  }
  std::size_t pos = 0;
  while (pos < piece.size()) {
    const bool is_nl = (piece[pos] == '\n');
    std::size_t end = pos + 1;
    while (end < piece.size() && (piece[end] == '\n') == is_nl) {
      ++end;
    }
    if (auto ok = encode_piece_core(state, piece.substr(pos, end - pos),
                                    scratch, out_ids);
        !ok) {
      return ok;
    }
    pos = end;
  }
  return {};
}

Result<void> encode_ordinary_span(const PreparedTokenizer::State& state,
                                  std::string_view text,
                                  EncodingScratch::State& scratch,
                                  detail::TokenSink& out_ids) {
  if (text.empty()) {
    return {};
  }
  if (text.size() > scratch.max_input_bytes) {
    return internal::fail_static(kStage, ErrorCode::kLimitExceeded,
                                 "input text length exceeds encoding scratch "
                                 "limit");
  }
  try {
    if (auto ok = apply_normalizer(state, text, scratch.norm_buf); !ok) {
      return ok;
    }
  } catch (const ScratchBudget::Exhausted&) {
    return scratch_limit_error();
  }
  const std::string_view normalized = scratch.norm_buf;
  if (normalized.empty()) {
    return {};
  }

  const std::uint32_t pf = state.header.pretok_flags;
  if ((pf & detail::pretok_flags::kRegexSplitIsolated) != 0 &&
      state.regex != nullptr) {
    return state.regex->for_each_piece(normalized, [&](std::string_view piece) {
      return encode_piece_core(state, piece, scratch, out_ids);
    });
  }

  if ((pf & detail::pretok_flags::kSplitSpaceMergedPrev) != 0) {
    std::size_t start = 0;
    while (start < normalized.size()) {
      const std::size_t sp = normalized.find(' ', start);
      if (sp == std::string_view::npos) {
        return encode_non_regex_piece(state, normalized.substr(start), scratch,
                                      out_ids);
      }
      const std::size_t end = sp + 1;
      if (auto ok = encode_non_regex_piece(
              state, normalized.substr(start, end - start), scratch, out_ids);
          !ok) {
        return ok;
      }
      start = end;
    }
    return {};
  }

  return encode_non_regex_piece(state, normalized, scratch, out_ids);
}

}  // namespace

namespace detail {

Result<std::unique_ptr<PreparedTokenizer::State>> bind_mapped_tokenizer(
    std::shared_ptr<const internal::MappedFile> mapping,
    const std::string& file_label,
    std::optional<std::string_view> expected_derived_id) {
  const auto bad = [&](std::string msg) {
    return internal::fail(kStage, ErrorCode::kMalformed, std::move(msg),
                          file_label);
  };
  const auto bytes = mapping->bytes();
  if (bytes.size() < sizeof(BinaryHeader)) {
    return bad("compiled tokenizer binary is smaller than header");
  }
  auto st = std::make_unique<PreparedTokenizer::State>();
  st->mapping = std::move(mapping);
  std::memcpy(&st->header, bytes.data(), sizeof(BinaryHeader));

  const auto& h = st->header;
  if (h.magic != kMagic) {
    return bad("invalid compiled tokenizer magic");
  }
  if (h.format_version != kFormatVersion ||
      h.compiler_version != kCompilerVersion) {
    return bad("incompatible compiled tokenizer version");
  }
  if (h.file_size != bytes.size()) {
    return bad("compiled tokenizer file_size does not match file length");
  }
  st->derived_id.assign(h.derived_id.data(), kDerivedIdHexLen);
  if (expected_derived_id && st->derived_id != *expected_derived_id) {
    return bad("compiled tokenizer derived identity mismatch");
  }
  if (h.defined_vocab_size == 0 || h.section_count == 0 ||
      h.section_count > kMaxSections) {
    return bad("compiled tokenizer header counts out of range");
  }
  if (h.algorithm < 1 || h.algorithm > 3) {
    return bad("unknown tokenizer algorithm code");
  }

  st->resources = TokenizerResourceRequirements{
      .resident_mapped_bytes = h.resident_mapped_bytes,
      .runtime_binding_bytes = h.runtime_binding_bytes,
      .scratch_bytes_per_encode = h.scratch_bytes_per_encode,
      .decoder_bytes_per_stream = h.decoder_bytes_per_stream};

  // Validate and bind every section as read-only spans into `bytes`.
  const std::byte* base = bytes.data();
  for (std::uint32_t i = 0; i < h.section_count; ++i) {
    const auto& sec = h.sections[i];
    if (sec.offset < sizeof(BinaryHeader) ||
        !internal::range_within(sec.offset, sec.length, bytes.size())) {
      return bad("section lies outside compiled tokenizer file");
    }
    if (sec.align == 0 || !is_power_of_two(sec.align) ||
        (sec.offset % sec.align) != 0) {
      return bad("section alignment invalid");
    }
    const std::byte* ptr = base + sec.offset;
    switch (static_cast<SectionKind>(sec.kind)) {
      case SectionKind::kTokenEntries:
        if (sec.length != static_cast<std::uint64_t>(h.defined_vocab_size) *
                              sizeof(TokenEntry)) {
          return bad("token entries section length mismatch");
        }
        st->tokens = std::span<const TokenEntry>(
            reinterpret_cast<const TokenEntry*>(ptr), h.defined_vocab_size);
        break;
      case SectionKind::kStringPool:
        st->string_pool =
            std::string_view(reinterpret_cast<const char*>(ptr),
                             static_cast<std::size_t>(sec.length));
        break;
      case SectionKind::kVocabHashTable:
        if (sec.length == 0 || (sec.length % sizeof(VocabHashSlot)) != 0) {
          return bad("vocab hash table section length invalid");
        }
        st->vocab_table = std::span<const VocabHashSlot>(
            reinterpret_cast<const VocabHashSlot*>(ptr),
            static_cast<std::size_t>(sec.length / sizeof(VocabHashSlot)));
        if (!is_power_of_two(st->vocab_table.size())) {
          return bad("vocab hash table capacity must be power of two");
        }
        break;
      case SectionKind::kMergeHashTable:
        if ((sec.length % sizeof(MergeHashSlot)) != 0) {
          return bad("merge hash table section length invalid");
        }
        if (sec.length > 0) {
          st->merge_table = std::span<const MergeHashSlot>(
              reinterpret_cast<const MergeHashSlot*>(ptr),
              static_cast<std::size_t>(sec.length / sizeof(MergeHashSlot)));
          if (!is_power_of_two(st->merge_table.size())) {
            return bad("merge hash table capacity must be power of two");
          }
        }
        break;
      case SectionKind::kAddedTokens:
        if ((sec.length % sizeof(AddedTokenEntry)) != 0) {
          return bad("added tokens section length invalid");
        }
        st->added_tokens = std::span<const AddedTokenEntry>(
            reinterpret_cast<const AddedTokenEntry*>(ptr),
            static_cast<std::size_t>(sec.length / sizeof(AddedTokenEntry)));
        break;
      case SectionKind::kRegexPattern:
        st->regex_pattern =
            std::string_view(reinterpret_cast<const char*>(ptr),
                             static_cast<std::size_t>(sec.length));
        break;
      case SectionKind::kByteTokenTable:
        if (sec.length != 256 * sizeof(std::uint32_t)) {
          return bad("byte token table section must have 256 entries");
        }
        st->byte_tokens = std::span<const std::uint32_t>(
            reinterpret_cast<const std::uint32_t*>(ptr), 256);
        break;
      case SectionKind::kEosTokens:
        if ((sec.length % sizeof(std::uint32_t)) != 0) {
          return bad("eos tokens section length invalid");
        }
        st->eos_tokens = std::span<const std::uint32_t>(
            reinterpret_cast<const std::uint32_t*>(ptr),
            static_cast<std::size_t>(sec.length / sizeof(std::uint32_t)));
        break;
      case SectionKind::kPromptMeta:
        st->prompt_meta =
            std::string_view(reinterpret_cast<const char*>(ptr),
                             static_cast<std::size_t>(sec.length));
        break;
      default:
        return bad("unknown section kind in compiled tokenizer");
    }
  }

  if (st->tokens.empty() || st->vocab_table.empty() ||
      st->byte_tokens.size() != 256) {
    return bad("required sections missing in compiled tokenizer");
  }

  // Validate string bounds and table indices once on load (SL.con.3).
  for (const auto& tok : st->tokens) {
    if (!internal::range_within(tok.str_offset, tok.str_length,
                                st->string_pool.size())) {
      return bad("token string range out of string pool bounds");
    }
  }
  for (const auto& slot : st->vocab_table) {
    if (slot.token_id != kNoToken && slot.token_id >= h.defined_vocab_size) {
      return bad("vocab hash slot token_id out of bounds");
    }
  }
  for (const auto& slot : st->merge_table) {
    if (slot.pair_key != kEmptyMergeKey &&
        slot.merged_id >= h.defined_vocab_size) {
      return bad("merge hash slot merged_id out of bounds");
    }
  }
  for (const std::uint32_t bid : st->byte_tokens) {
    if (bid != kNoToken && bid >= h.defined_vocab_size) {
      return bad("byte token ID out of bounds");
    }
  }
  for (const std::uint32_t eid : st->eos_tokens) {
    if (eid >= h.defined_vocab_size) {
      return bad("EOS token ID out of bounds");
    }
  }

  // Build small added-token longest-match acceleration table.
  st->all_added_sorted.reserve(st->added_tokens.size());
  for (const auto& entry : st->added_tokens) {
    if (entry.token_id >= h.defined_vocab_size) {
      return bad("added token ID out of bounds");
    }
    const std::string_view sv = st->token_string(entry.token_id);
    if (sv.empty()) {
      continue;
    }
    st->added_first_byte[static_cast<unsigned char>(sv[0])] = true;
    st->max_added_len = std::max(st->max_added_len, sv.size());
    st->all_added_sorted.push_back(
        PreparedTokenizer::State::SpecialMatcherEntry{
            .text = sv, .token_id = entry.token_id, .flags = entry.flags});
  }
  std::sort(st->all_added_sorted.begin(), st->all_added_sorted.end(),
            [](const auto& a, const auto& b) {
              if (a.text.size() != b.text.size()) {
                return a.text.size() > b.text.size();
              }
              return a.token_id < b.token_id;
            });

  // Compile process-local regex once on load.
  if ((h.pretok_flags & pretok_flags::kRegexSplitIsolated) != 0) {
    if (st->regex_pattern.empty()) {
      return bad("regex pre-tokenizer flag set without regex pattern");
    }
    auto re = CompiledRegex::compile(st->regex_pattern);
    if (!re) {
      return std::unexpected(re.error());
    }
    st->regex = std::move(*re);
  }

  // Pre-parse GenericChatML metadata once on load (avoids per-turn JSON parse).
  if (!st->prompt_meta.empty()) {
    if (auto parsed = internal::parse_json(
            st->prompt_meta, internal::JsonLimits{}, kStage, "prompt_meta");
        parsed && parsed->is_object()) {
      auto read_field = [&](std::string_view key, std::string& dst) {
        if (const auto* v = parsed->find(key); v != nullptr && v->is_string()) {
          dst = *v->as_string();
        }
      };
      read_field("prefix", st->chatml_meta.prefix);
      read_field("role_prefix", st->chatml_meta.role_prefix);
      read_field("mid", st->chatml_meta.mid);
      read_field("suffix", st->chatml_meta.suffix);
      read_field("gen_prompt", st->chatml_meta.gen_prompt);
    }
  }

  // Pre-compute worst-case decoded UTF-8 bytes per token (including potential
  // 3-byte U+FFFD replacement for raw/invalid bytes) for admission-time commit
  // capacity reservation.
  {
    const std::uint32_t dflags = h.decode_flags;
    std::string raw_buf;
    std::size_t max_skip = 1;
    std::size_t max_with = 1;
    for (std::uint32_t id = 0; id < h.defined_vocab_size; ++id) {
      const auto& tok = st->tokens[id];
      if ((tok.flags & token_flags::kUnused) != 0) {
        continue;
      }
      const bool is_special = (tok.flags & token_flags::kSpecial) != 0;
      const std::string_view piece = st->token_string(id);
      const bool raw_append = is_special ||
                              (tok.flags & token_flags::kAdded) != 0 ||
                              (dflags & decode_flags::kRawBytes) != 0;
      raw_buf.clear();
      if (!raw_append && (dflags & decode_flags::kByteLevel) != 0) {
        byte_level_decode(piece, raw_buf);
      } else if (!raw_append && (dflags & decode_flags::kByteFallback) != 0 &&
                 (tok.flags & token_flags::kByteFallback) != 0) {
        if (const auto b = parse_byte_fallback_token(piece)) {
          raw_buf.push_back(static_cast<char>(*b));
        } else {
          raw_buf.assign(piece.data(), piece.size());
        }
      } else {
        raw_buf.assign(piece.data(), piece.size());
      }
      // Upper bound on valid UTF-8 emitted bytes: valid scalar keeps its byte
      // length; any invalid or incomplete byte can emit at most 3 bytes
      // (U+FFFD).
      std::size_t emitted_bound = 0;
      std::size_t pos = 0;
      while (pos < raw_buf.size()) {
        const std::size_t len = utf8_char_len(raw_buf, pos);
        if (len > 0) {
          emitted_bound += len;
          pos += len;
        } else {
          emitted_bound += 3;
          ++pos;
        }
      }
      max_with = std::max(max_with, emitted_bound);
      if (!is_special) {
        max_skip = std::max(max_skip, emitted_bound);
      }
    }
    st->max_decoded_bytes_skip_special = max_skip;
    st->max_decoded_bytes_with_special = max_with;
  }

  return st;
}

Result<void> encode_segment_into(const PreparedTokenizer::State& state,
                                 std::string_view text, bool allow_special,
                                 EncodingScratch::State& scratch,
                                 TokenSink& out_ids) {
  if (text.empty()) {
    return {};
  }
  if (!allow_special || state.all_added_sorted.empty()) {
    return encode_ordinary_span(state, text, scratch, out_ids);
  }

  std::size_t ordinary_start = 0;
  std::size_t pos = 0;
  while (pos < text.size()) {
    if (!state.added_first_byte[static_cast<unsigned char>(text[pos])]) {
      ++pos;
      continue;
    }
    const PreparedTokenizer::State::SpecialMatcherEntry* matched = nullptr;
    for (const auto& cand : state.all_added_sorted) {
      if (text.size() - pos < cand.text.size()) {
        continue;
      }
      if (text.substr(pos, cand.text.size()) != cand.text) {
        continue;
      }
      if ((cand.flags & token_flags::kSingleWord) != 0) {
        const bool left_word = pos > 0 && is_ascii_alnum(text[pos - 1]);
        const bool right_word = (pos + cand.text.size() < text.size()) &&
                                is_ascii_alnum(text[pos + cand.text.size()]);
        if (left_word || right_word) {
          continue;
        }
      }
      matched = &cand;
      break;
    }
    if (matched == nullptr) {
      ++pos;
      continue;
    }

    std::size_t match_start = pos;
    std::size_t match_end = pos + matched->text.size();
    if ((matched->flags & token_flags::kLStrip) != 0) {
      while (match_start > ordinary_start &&
             is_ascii_space(text[match_start - 1])) {
        --match_start;
      }
    }
    if ((matched->flags & token_flags::kRStrip) != 0) {
      while (match_end < text.size() && is_ascii_space(text[match_end])) {
        ++match_end;
      }
    }
    if (match_start > ordinary_start) {
      if (auto ok = encode_ordinary_span(
              state, text.substr(ordinary_start, match_start - ordinary_start),
              scratch, out_ids);
          !ok) {
        return ok;
      }
    }
    if (!out_ids.push(matched->token_id)) {
      return output_limit_error();
    }
    pos = match_end;
    ordinary_start = match_end;
  }

  if (ordinary_start < text.size()) {
    if (auto ok = encode_ordinary_span(state, text.substr(ordinary_start),
                                       scratch, out_ids);
        !ok) {
      return ok;
    }
  }
  return {};
}

}  // namespace detail

// --- EncodingScratch & EncodingScratchPool ---------------------------------

std::size_t scratch_arena_backing_bytes(
    std::size_t logical_scratch_bytes) noexcept {
  return ScratchBudget::backing_bytes_for(logical_scratch_bytes);
}

EncodingScratch::EncodingScratch(std::size_t max_input_bytes)
    : EncodingScratch(Config{.max_input_bytes = max_input_bytes,
                             .max_scratch_bytes = kDefaultMaxScratchBytes}) {}

EncodingScratch::EncodingScratch(Config config)
    : state_(std::make_unique<State>(config)) {}

EncodingScratch::EncodingScratch(EncodingScratch&&) noexcept = default;
EncodingScratch& EncodingScratch::operator=(EncodingScratch&&) noexcept =
    default;
EncodingScratch::~EncodingScratch() = default;

std::size_t EncodingScratch::max_input_bytes() const {
  return state_ ? state_->max_input_bytes : 0;
}

std::size_t EncodingScratch::max_scratch_bytes() const {
  return state_ ? state_->max_scratch_bytes : 0;
}

std::size_t EncodingScratch::backing_bytes() const {
  return state_ ? state_->budget.backing_bytes() : 0;
}

std::uint64_t EncodingScratch::allocated_bytes() const {
  return state_ ? state_->allocated_bytes() : 0;
}

std::uint64_t EncodingScratch::peak_allocated_bytes() const {
#ifdef METALLM_DIAGNOSTICS
  return state_ ? state_->peak_allocated_bytes() : 0;
#else
  return 0;
#endif
}

void EncodingScratch::clear() noexcept {
  if (!state_) {
    return;
  }
  state_->norm_buf.clear();
  state_->piece_buf.clear();
  state_->bpe_nodes.clear();
  state_->merge_heap.clear();
  state_->dp_score.clear();
  state_->dp_prev.clear();
  state_->dp_token.clear();
}

struct EncodingScratchPool::Lease::PoolState {
  std::size_t max_concurrent = 0;
  std::size_t max_input_bytes = EncodingScratch::kDefaultMaxInputBytes;
  std::size_t max_scratch_bytes = EncodingScratch::kDefaultMaxScratchBytes;
  mutable std::mutex mutex;
  std::condition_variable_any cv;
  // Pre-allocated slot array (guarded by mutex); returning a slot writes into
  // an existing element and never throws.
  std::vector<std::unique_ptr<EncodingScratch>> slots;
  std::size_t free_count = 0;
#ifdef METALLM_DIAGNOSTICS
  std::size_t peak_in_use = 0;
  std::uint64_t peak_scratch_bytes = 0;
#endif

  void return_slot(std::unique_ptr<EncodingScratch> scratch) noexcept {
    if (!scratch) {
      return;
    }
#ifdef METALLM_DIAGNOSTICS
    const std::uint64_t slot_peak = scratch->peak_allocated_bytes();
#endif
    scratch->clear();
    {
      const std::scoped_lock lock(mutex);
#ifdef METALLM_DIAGNOSTICS
      if (slot_peak > peak_scratch_bytes) {
        peak_scratch_bytes = slot_peak;
      }
#endif
      if (free_count < slots.size()) {
        slots[free_count++] = std::move(scratch);
      }
    }
    cv.notify_one();
  }
};

EncodingScratchPool::Lease::Lease(std::shared_ptr<PoolState> pool,
                                  std::unique_ptr<EncodingScratch> scratch)
    : pool_(std::move(pool)), scratch_(std::move(scratch)) {}

EncodingScratchPool::Lease::Lease(Lease&& other) noexcept = default;

EncodingScratchPool::Lease& EncodingScratchPool::Lease::operator=(
    Lease&& other) noexcept {
  if (this != &other) {
    if (pool_ && scratch_) {
      pool_->return_slot(std::move(scratch_));
    }
    pool_ = std::move(other.pool_);
    scratch_ = std::move(other.scratch_);
  }
  return *this;
}

EncodingScratchPool::Lease::~Lease() {
  if (pool_ && scratch_) {
    pool_->return_slot(std::move(scratch_));
  }
}

EncodingScratchPool::EncodingScratchPool(Config config)
    : state_(std::make_shared<Lease::PoolState>()) {
  const std::size_t count = std::max<std::size_t>(1, config.max_concurrent);
  state_->max_concurrent = count;
  state_->max_input_bytes = config.max_input_bytes;
  state_->max_scratch_bytes = config.max_scratch_bytes;
  state_->slots.reserve(count);
  for (std::size_t i = 0; i < count; ++i) {
    state_->slots.push_back(
        std::make_unique<EncodingScratch>(EncodingScratch::Config{
            .max_input_bytes = config.max_input_bytes,
            .max_scratch_bytes = config.max_scratch_bytes}));
  }
  state_->free_count = count;
}

std::size_t EncodingScratchPool::max_concurrent() const {
  return state_->max_concurrent;
}

std::size_t EncodingScratchPool::available() const {
  const std::scoped_lock lock(state_->mutex);
  return state_->free_count;
}

std::size_t EncodingScratchPool::peak_in_use() const {
#ifdef METALLM_DIAGNOSTICS
  const std::scoped_lock lock(state_->mutex);
  return state_->peak_in_use;
#else
  return 0;
#endif
}

std::uint64_t EncodingScratchPool::peak_scratch_bytes() const {
#ifdef METALLM_DIAGNOSTICS
  const std::scoped_lock lock(state_->mutex);
  std::uint64_t peak = state_->peak_scratch_bytes;
  for (std::size_t i = 0; i < state_->free_count; ++i) {
    if (state_->slots[i]) {
      peak = std::max(peak, state_->slots[i]->peak_allocated_bytes());
    }
  }
  return peak;
#else
  return 0;
#endif
}

Result<EncodingScratchPool::Lease> EncodingScratchPool::acquire(
    const std::stop_token& stop) const {
  std::unique_lock lock(state_->mutex);
  const bool ok =
      state_->cv.wait(lock, stop, [&] { return state_->free_count > 0; });
  if (!ok) {
    return internal::fail_static(kStage, ErrorCode::kCancelled,
                                 "scratch acquisition cancelled");
  }
  auto scratch = std::move(state_->slots[--state_->free_count]);
#ifdef METALLM_DIAGNOSTICS
  const std::size_t in_use = state_->max_concurrent - state_->free_count;
  if (in_use > state_->peak_in_use) {
    state_->peak_in_use = in_use;
  }
#endif
  return Lease(state_, std::move(scratch));
}

Result<EncodingScratchPool::Lease> EncodingScratchPool::try_acquire() const {
  const std::scoped_lock lock(state_->mutex);
  if (state_->free_count == 0) {
    return internal::fail_static(kStage, ErrorCode::kBusy,
                                 "all encoding scratch slots are busy",
                                 Retryability::kTransient);
  }
  auto scratch = std::move(state_->slots[--state_->free_count]);
#ifdef METALLM_DIAGNOSTICS
  const std::size_t in_use = state_->max_concurrent - state_->free_count;
  if (in_use > state_->peak_in_use) {
    state_->peak_in_use = in_use;
  }
#endif
  return Lease(state_, std::move(scratch));
}

// --- PreparedTokenizer -----------------------------------------------------

PreparedTokenizer::PreparedTokenizer(std::unique_ptr<State> state)
    : state_(std::move(state)) {}

PreparedTokenizer::~PreparedTokenizer() = default;

Result<std::shared_ptr<const PreparedTokenizer>>
PreparedTokenizer::load_compiled(const std::filesystem::path& compiled_path) {
  auto mapped =
      internal::MappedFile::map(compiled_path, kStage, compiled_path.string());
  if (!mapped) {
    return std::unexpected(mapped.error());
  }
  auto state =
      detail::bind_mapped_tokenizer(std::move(*mapped), compiled_path.string());
  if (!state) {
    return std::unexpected(state.error());
  }
  return std::make_shared<const PreparedTokenizer>(std::move(*state));
}

Result<std::shared_ptr<const PreparedTokenizer>> PreparedTokenizer::load(
    const models::ModelStore& store, const models::ResolvedModel& model,
    const CompileTokenizerOptions& options, const std::stop_token& stop) {
  if (stop.stop_requested()) {
    return internal::fail(kStage, ErrorCode::kCancelled,
                          "tokenizer load cancelled");
  }
  const std::string derived_id = compute_tokenizer_derived_id(model, options);
  const std::filesystem::path bin_path =
      store.effective_directory() / "derived" / derived_id / "tokenizer.bin";

  // Try mapping and fully validating an existing derived binary first.
  std::error_code ec;
  if (std::filesystem::exists(bin_path, ec)) {
    if (auto mapped =
            internal::MappedFile::map(bin_path, kStage, bin_path.string())) {
      if (auto bound = detail::bind_mapped_tokenizer(
              std::move(*mapped), bin_path.string(), derived_id)) {
        return std::make_shared<const PreparedTokenizer>(std::move(*bound));
      }
    }
    // Existing binary is corrupt or incompatible: remove before local rebuild
    // so compile_tokenizer does not short-circuit on a corrupt file.
    std::filesystem::remove(bin_path, ec);
  }

  // Rebuild locally from leased source assets.
  auto compiled = compile_tokenizer(store, model, options, stop);
  if (!compiled) {
    return std::unexpected(compiled.error());
  }
  auto mapped = internal::MappedFile::map(compiled->path, kStage,
                                          compiled->path.string());
  if (!mapped) {
    return std::unexpected(mapped.error());
  }
  auto bound = detail::bind_mapped_tokenizer(
      std::move(*mapped), compiled->path.string(), derived_id);
  if (!bound) {
    return std::unexpected(bound.error());
  }
  return std::make_shared<const PreparedTokenizer>(std::move(*bound));
}

std::string_view PreparedTokenizer::derived_id() const {
  return state_->derived_id;
}

const TokenizerResourceRequirements& PreparedTokenizer::resources() const {
  return state_->resources;
}

std::uint32_t PreparedTokenizer::defined_vocab_size() const {
  return state_->header.defined_vocab_size;
}

std::uint64_t PreparedTokenizer::model_vocab_size() const {
  return state_->header.model_vocab_size;
}

std::optional<std::uint32_t> PreparedTokenizer::bos_token() const {
  return state_->header.bos_token == detail::kNoToken
             ? std::nullopt
             : std::optional<std::uint32_t>(state_->header.bos_token);
}

std::optional<std::uint32_t> PreparedTokenizer::pad_token() const {
  return state_->header.pad_token == detail::kNoToken
             ? std::nullopt
             : std::optional<std::uint32_t>(state_->header.pad_token);
}

std::span<const std::uint32_t> PreparedTokenizer::eos_tokens() const {
  return state_->eos_tokens;
}

bool PreparedTokenizer::is_special_token(std::uint32_t id) const {
  if (id >= state_->tokens.size()) {
    return false;
  }
  return (state_->tokens[id].flags & detail::token_flags::kSpecial) != 0;
}

std::optional<std::uint32_t> PreparedTokenizer::token_id(
    std::string_view token) const {
  return state_->lookup_vocab(token);
}

std::size_t PreparedTokenizer::max_decoded_bytes_per_token(
    bool skip_special_tokens) const noexcept {
  return skip_special_tokens ? state_->max_decoded_bytes_skip_special
                             : state_->max_decoded_bytes_with_special;
}

Result<std::size_t> PreparedTokenizer::encode_ordinary(
    std::string_view text, EncodingScratch& scratch,
    std::span<std::uint32_t> out_ids, bool add_bos) const {
  auto sink = detail::TokenSink::from_span(out_ids);
  if (add_bos && state_->header.bos_token != detail::kNoToken) {
    if (!sink.push(state_->header.bos_token)) {
      return std::unexpected(output_limit_error().error());
    }
  }
  if (auto ok = detail::encode_segment_into(*state_, text,
                                            /*allow_special=*/false,
                                            scratch.state(), sink);
      !ok) {
    return std::unexpected(ok.error());
  }
  return sink.count;
}

Result<std::size_t> PreparedTokenizer::encode_with_specials(
    std::string_view text, EncodingScratch& scratch,
    std::span<std::uint32_t> out_ids, bool add_bos) const {
  auto sink = detail::TokenSink::from_span(out_ids);
  if (add_bos && state_->header.bos_token != detail::kNoToken) {
    if (!sink.push(state_->header.bos_token)) {
      return std::unexpected(output_limit_error().error());
    }
  }
  if (auto ok = detail::encode_segment_into(*state_, text,
                                            /*allow_special=*/true,
                                            scratch.state(), sink);
      !ok) {
    return std::unexpected(ok.error());
  }
  return sink.count;
}

EncodingScratch PreparedTokenizer::create_scratch() const {
  return EncodingScratch(EncodingScratch::Config{
      .max_input_bytes = EncodingScratch::kDefaultMaxInputBytes,
      .max_scratch_bytes = static_cast<std::size_t>(
          state_->resources.scratch_bytes_per_encode)});
}

}  // namespace metallm::tokenizer
