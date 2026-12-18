#ifndef METALLM_SRC_TOKENIZER_BINARY_FORMAT_HPP_
#define METALLM_SRC_TOKENIZER_BINARY_FORMAT_HPP_

#include <array>
#include <cstdint>
#include <cstring>
#include <string_view>

namespace metallm::tokenizer::detail {

inline constexpr std::array<char, 8> kMagic = {'M', 'L', 'L', 'M',
                                               'T', 'K', '0', '1'};
inline constexpr std::uint32_t kFormatVersion = 1;
inline constexpr std::uint32_t kCompilerVersion = 3;
inline constexpr std::uint32_t kNoToken = 0xFFFFFFFFU;
inline constexpr std::uint64_t kEmptyMergeKey = 0xFFFFFFFFFFFFFFFFULL;
inline constexpr std::size_t kDerivedIdHexLen = 64;
inline constexpr std::size_t kMaxSections = 12;

enum class Algorithm : std::uint8_t {
  kBpeMerges = 1,    // HF / GGUF / SentencePiece BPE with explicit merge table.
  kTiktokenBpe = 2,  // Raw-byte BPE ranked directly by vocab token ID.
  kUnigram = 3,      // SentencePiece / HF Unigram Viterbi DP.
};

enum class PromptProtocol : std::uint8_t {
  kNone = 0,
  kQwen3ChatML = 1,
  kQwen4Protocol = 2,
  kGemma4Turn = 3,
  kGenericChatML = 4,
};

// Bit flags in BinaryHeader::normalizer_flags.
namespace norm_flags {
inline constexpr std::uint32_t kNfc = 1U << 0U;
inline constexpr std::uint32_t kReplaceSpaceWithMetaspace = 1U << 1U;
inline constexpr std::uint32_t kAddDummyPrefix = 1U << 2U;
inline constexpr std::uint32_t kRemoveExtraWhitespaces = 1U << 3U;
}  // namespace norm_flags

// Bit flags in BinaryHeader::pretok_flags.
namespace pretok_flags {
inline constexpr std::uint32_t kRegexSplitIsolated = 1U << 0U;
inline constexpr std::uint32_t kByteLevel = 1U << 1U;
inline constexpr std::uint32_t kByteLevelAddPrefixSpace = 1U << 2U;
inline constexpr std::uint32_t kSplitSpaceMergedPrev = 1U << 3U;
}  // namespace pretok_flags

// Bit flags in BinaryHeader::decode_flags.
namespace decode_flags {
inline constexpr std::uint32_t kByteLevel = 1U << 0U;
inline constexpr std::uint32_t kReplaceMetaspace = 1U << 1U;
inline constexpr std::uint32_t kByteFallback = 1U << 2U;
inline constexpr std::uint32_t kStripLeadingSpace = 1U << 3U;
inline constexpr std::uint32_t kRawBytes = 1U << 4U;  // Tiktoken raw bytes.
}  // namespace decode_flags

// Bit flags in TokenEntry::flags.
namespace token_flags {
inline constexpr std::uint32_t kSpecial = 1U << 0U;
inline constexpr std::uint32_t kAdded = 1U << 1U;
inline constexpr std::uint32_t kControl = 1U << 2U;
inline constexpr std::uint32_t kByteFallback = 1U << 3U;
inline constexpr std::uint32_t kLStrip = 1U << 4U;
inline constexpr std::uint32_t kRStrip = 1U << 5U;
inline constexpr std::uint32_t kSingleWord = 1U << 6U;
inline constexpr std::uint32_t kNormalized = 1U << 7U;
inline constexpr std::uint32_t kUnused = 1U << 8U;
}  // namespace token_flags

// Bit flags in BinaryHeader::model_flags.
namespace model_flags {
inline constexpr std::uint32_t kByteFallback = 1U << 0U;
inline constexpr std::uint32_t kFuseUnk = 1U << 1U;
inline constexpr std::uint32_t kAddBosDefault = 1U << 2U;
inline constexpr std::uint32_t kPromptDefaultThinking = 1U << 3U;
inline constexpr std::uint32_t kPromptDefaultPreserveThinking = 1U << 4U;
// Verified at compile time: no BPE merge combines '\n' with a non-'\n' byte,
// so splitting a non-regex BPE piece at '\n' <-> non-'\n' transitions is
// strictly parity-preserving while keeping scratch bounded on multi-line text.
inline constexpr std::uint32_t kNewlineBoundarySafe = 1U << 5U;
// Set when a Qwen4 prompt protocol comes from a flat Jinja template (such as
// tokenizer-compat/chat_template.jinja) rather than the native segment encoder.
inline constexpr std::uint32_t kPromptFlatTemplateBoundary = 1U << 6U;
}  // namespace model_flags

enum class SectionKind : std::uint8_t {
  kNone = 0,
  kTokenEntries = 1,
  kStringPool = 2,
  kVocabHashTable = 3,
  kMergeHashTable = 4,
  kAddedTokens = 5,
  kRegexPattern = 6,
  kByteTokenTable = 7,
  kEosTokens = 8,
  kPromptMeta = 9,
};

struct alignas(8) SectionEntry {
  std::uint32_t kind = 0;
  std::uint32_t align = 8;
  std::uint64_t offset = 0;
  std::uint64_t length = 0;
};
static_assert(sizeof(SectionEntry) == 24);

struct alignas(8) BinaryHeader {
  std::array<char, 8> magic = kMagic;
  std::uint32_t format_version = kFormatVersion;
  std::uint32_t compiler_version = kCompilerVersion;
  std::uint8_t algorithm = 0;
  std::uint8_t prompt_protocol = 0;
  std::uint16_t reserved0 = 0;
  std::uint32_t normalizer_flags = 0;
  std::uint32_t pretok_flags = 0;
  std::uint32_t decode_flags = 0;
  std::uint32_t model_flags = 0;
  std::uint32_t defined_vocab_size = 0;
  std::uint64_t model_vocab_size = 0;
  std::uint32_t bos_token = kNoToken;
  std::uint32_t pad_token = kNoToken;
  std::uint32_t unk_token = kNoToken;
  std::uint32_t section_count = 0;
  std::uint64_t file_size = 0;
  std::uint64_t resident_mapped_bytes = 0;
  std::uint64_t runtime_binding_bytes = 0;
  std::uint64_t scratch_bytes_per_encode = 0;
  std::uint64_t decoder_bytes_per_stream = 0;
  std::array<char, kDerivedIdHexLen> derived_id{};
  std::array<SectionEntry, kMaxSections> sections{};
};
static_assert(std::is_trivially_copyable_v<BinaryHeader>);

struct alignas(8) TokenEntry {
  std::uint32_t str_offset = 0;
  std::uint32_t str_length = 0;
  std::uint32_t flags = 0;
  float score = 0.0f;
};
static_assert(sizeof(TokenEntry) == 16);
static_assert(std::is_trivially_copyable_v<TokenEntry>);

struct alignas(8) VocabHashSlot {
  std::uint64_t hash = 0;
  std::uint32_t token_id = kNoToken;
  std::uint32_t reserved = 0;
};
static_assert(sizeof(VocabHashSlot) == 16);
static_assert(std::is_trivially_copyable_v<VocabHashSlot>);

struct alignas(8) MergeHashSlot {
  std::uint64_t pair_key = kEmptyMergeKey;
  std::uint32_t rank = 0;
  std::uint32_t merged_id = kNoToken;
};
static_assert(sizeof(MergeHashSlot) == 16);
static_assert(std::is_trivially_copyable_v<MergeHashSlot>);

struct alignas(8) AddedTokenEntry {
  std::uint32_t token_id = kNoToken;
  std::uint32_t flags = 0;
};
static_assert(sizeof(AddedTokenEntry) == 8);
static_assert(std::is_trivially_copyable_v<AddedTokenEntry>);

// SplitMix64 mixer (CDSA.1) for power-of-two open addressing.
inline std::uint64_t mix64(std::uint64_t x) noexcept {
  x ^= x >> 30U;
  x *= 0xbf58476d1ce4e5b9ULL;
  x ^= x >> 27U;
  x *= 0x94d049bb133111ebULL;
  x ^= x >> 31U;
  return x;
}

inline std::uint64_t hash_bytes(std::string_view sv) noexcept {
  std::uint64_t h = 14695981039346656037ULL;
  for (const char ch : sv) {
    h ^= static_cast<std::uint64_t>(static_cast<unsigned char>(ch));
    h *= 1099511628211ULL;
  }
  return mix64(h);
}

inline std::uint64_t make_merge_key(std::uint32_t left,
                                    std::uint32_t right) noexcept {
  return (static_cast<std::uint64_t>(left) << 32U) |
         static_cast<std::uint64_t>(right);
}

}  // namespace metallm::tokenizer::detail

#endif  // METALLM_SRC_TOKENIZER_BINARY_FORMAT_HPP_
