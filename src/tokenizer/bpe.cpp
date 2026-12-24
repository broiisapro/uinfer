#include <uinfer/error.h>
#include <uinfer/tokenizer.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <optional>
#include <queue>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "internal.h"

namespace uinfer::tokenizer_detail {

namespace {

// The exact Qwen2/GPT-2 split pattern stored in the pinned tokenizer.json.
constexpr std::string_view kQwenSplitPattern =
    R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)";

[[noreturn]] void Fail(std::string message) {
  throw Error("uinfer::Tokenizer::from_file: " + std::move(message));
}

const nlohmann::json& RequireMember(const nlohmann::json& object, const char* key,
                                    const char* what) {
  if (!object.is_object()) Fail(std::string(what) + " is not an object");
  const auto it = object.find(key);
  if (it == object.end()) Fail(std::string(what) + " has no \"" + key + "\"");
  return *it;
}

bool OptionalBool(const nlohmann::json& object, const char* key, bool fallback) {
  const auto it = object.find(key);
  if (it == object.end() || it->is_null()) return fallback;
  if (!it->is_boolean()) Fail(std::string("model.") + key + " is not a boolean");
  return it->get<bool>();
}

std::string OptionalString(const nlohmann::json& object, const char* key) {
  const auto it = object.find(key);
  if (it == object.end() || it->is_null()) return {};
  if (!it->is_string()) Fail(std::string("model.") + key + " is not a string");
  return it->get<std::string>();
}

std::string JoinPairKey(std::string_view left, std::string_view right) {
  std::string key;
  key.reserve(left.size() + right.size() + 1);
  key.append(left);
  key.push_back('\x1f');
  key.append(right);
  return key;
}

}  // namespace

std::optional<std::int32_t> MergeRanks::find(std::string_view left, std::string_view right) const {
  const auto it = pair_rank.find(JoinPairKey(left, right));
  if (it == pair_rank.end()) return std::nullopt;
  return it->second;
}

void MergeRanks::add(std::string_view left, std::string_view right, std::int32_t rank) {
  pair_rank.emplace(JoinPairKey(left, right), rank);
}

namespace {

// A symbol is a slice of the word. Merged symbols leave the list, but keep their
// place in the vector with length 0.
struct Symbol {
  std::size_t begin = 0;
  std::size_t length = 0;
  std::ptrdiff_t previous = -1;
  std::ptrdiff_t next = -1;
};

// The merge of the symbol at `left` with its neighbour, as it was when queued.
struct Merge {
  std::int32_t rank = 0;
  std::ptrdiff_t left = 0;
  std::size_t left_length = 0;
  std::size_t right_length = 0;

  // For a queue whose top is the lowest rank, and the leftmost of equal ones.
  bool operator<(const Merge& other) const {
    return std::tie(rank, left) > std::tie(other.rank, other.left);
  }
};

}  // namespace

// Always applies the leftmost merge of the lowest rank. The queue makes that
// n log n for a word of n characters.
std::vector<std::int32_t> bpe_tokenize(const VocabIndex& vocab, const MergeRanks& merges,
                                       std::string_view mapped_word) {
  std::vector<Symbol> symbols;
  symbols.reserve(mapped_word.size());
  std::size_t pos = 0;
  while (pos < mapped_word.size()) {
    std::uint32_t codepoint = 0;
    const auto length = decode_codepoint(mapped_word, pos, codepoint);
    const auto index = static_cast<std::ptrdiff_t>(symbols.size());
    symbols.push_back({pos, length, index - 1, index + 1});
    pos += length;
  }
  if (!symbols.empty()) symbols.back().next = -1;

  const auto at = [&symbols](std::ptrdiff_t index) -> Symbol& {
    return symbols[static_cast<std::size_t>(index)];
  };
  const auto text = [mapped_word](const Symbol& symbol) {
    return mapped_word.substr(symbol.begin, symbol.length);
  };
  std::priority_queue<Merge> queue;
  const auto queue_merge = [&](std::ptrdiff_t left) {
    if (left < 0 || at(left).next < 0) return;
    const Symbol& first = at(left);
    const Symbol& second = at(first.next);
    if (const auto rank = merges.find(text(first), text(second))) {
      queue.push({*rank, left, first.length, second.length});
    }
  };
  for (std::size_t index = 0; index + 1 < symbols.size(); ++index) {
    queue_merge(static_cast<std::ptrdiff_t>(index));
  }

  while (!queue.empty()) {
    const Merge merge = queue.top();
    queue.pop();
    Symbol& left = at(merge.left);
    // Symbols only grow or go, so equal lengths mean that the pair is unchanged.
    if (left.length != merge.left_length || left.next < 0 ||
        at(left.next).length != merge.right_length) {
      continue;
    }
    Symbol& right = at(left.next);
    left.length += right.length;
    left.next = right.next;
    right.length = 0;
    if (left.next >= 0) at(left.next).previous = merge.left;
    queue_merge(left.previous);
    queue_merge(merge.left);
  }

  std::vector<std::int32_t> ids;
  for (std::ptrdiff_t index = symbols.empty() ? -1 : 0; index >= 0; index = at(index).next) {
    const std::string symbol(text(at(index)));
    const auto it = vocab.token_to_id.find(symbol);
    if (it == vocab.token_to_id.end()) {
      throw Error("uinfer::Tokenizer: BPE produced a symbol outside the vocabulary: \"" + symbol +
                  "\"");
    }
    ids.push_back(it->second);
  }
  return ids;
}

}  // namespace uinfer::tokenizer_detail

namespace uinfer {

using tokenizer_detail::AddedToken;
using tokenizer_detail::Fail;
using tokenizer_detail::kQwenSplitPattern;
using tokenizer_detail::MergeRanks;
using tokenizer_detail::OptionalBool;
using tokenizer_detail::OptionalString;
using tokenizer_detail::RequireMember;
using tokenizer_detail::VocabIndex;

namespace {

nlohmann::json ParseTokenizerJson(const std::filesystem::path& path) {
  std::ifstream input(path, std::ios::binary);
  if (!input) {
    throw Error("uinfer::Tokenizer::from_file: cannot open " + path.string());
  }
  try {
    return nlohmann::json::parse(input);
  } catch (const nlohmann::json::parse_error& error) {
    throw Error("uinfer::Tokenizer::from_file: malformed JSON in " + path.string() + ": " +
                error.what());
  }
}

void ValidateNormalizer(const nlohmann::json& root) {
  const auto& normalizer = RequireMember(root, "normalizer", "tokenizer.json");
  if (!normalizer.is_object() || normalizer.value("type", "") != "NFC") {
    Fail("normalizer is not NFC");
  }
}

void ValidatePreTokenizer(const nlohmann::json& root) {
  const auto& sequence = RequireMember(root, "pre_tokenizer", "tokenizer.json");
  if (!sequence.is_object() || sequence.value("type", "") != "Sequence") {
    Fail("pre_tokenizer is not a Sequence");
  }
  const auto& parts = RequireMember(sequence, "pretokenizers", "pre_tokenizer");
  if (!parts.is_array() || parts.size() < 2) {
    Fail("pre_tokenizer sequence does not have Split + ByteLevel");
  }
  const auto& split = parts[0];
  if (!split.is_object() || split.value("type", "") != "Split") {
    Fail("pre_tokenizer[0] is not Split");
  }
  if (split.value("behavior", "Remove") != "Isolated" || split.value("invert", false)) {
    Fail("pre_tokenizer[0] behavior is not Isolated");
  }
  const auto& pattern = RequireMember(split, "pattern", "pre_tokenizer[0]");
  if (!pattern.is_object() || pattern.value("Regex", "") != kQwenSplitPattern) {
    Fail("pre_tokenizer[0] pattern is not the Qwen2 split regex");
  }
  const auto& byte_level = parts[1];
  if (!byte_level.is_object() || byte_level.value("type", "") != "ByteLevel") {
    Fail("pre_tokenizer[1] is not ByteLevel");
  }
  if (byte_level.value("use_regex", true) || byte_level.value("add_prefix_space", false)) {
    Fail("pre_tokenizer[1] must be ByteLevel(use_regex=false, add_prefix_space=false)");
  }
}

void ValidateModel(const nlohmann::json& model) {
  if (!model.is_object() || model.value("type", "") != "BPE") {
    Fail("model is not a BPE model");
  }
  if (!OptionalString(model, "continuing_subword_prefix").empty()) {
    Fail("model.continuing_subword_prefix is not supported");
  }
  if (!OptionalString(model, "end_of_word_suffix").empty()) {
    Fail("model.end_of_word_suffix is not supported");
  }
  if (model.contains("unk_token") && !model["unk_token"].is_null()) {
    Fail("model.unk_token is not supported");
  }
  if (OptionalBool(model, "byte_fallback", false)) {
    Fail("model.byte_fallback is not supported");
  }
  if (OptionalBool(model, "fuse_unk", false)) {
    Fail("model.fuse_unk is not supported");
  }
  const auto dropout = model.find("dropout");
  if (dropout != model.end() && !dropout->is_null() &&
      (!dropout->is_number() || dropout->get<double>() != 0.0)) {
    Fail("model.dropout is not supported");
  }
}

// Every id needs a place in a table, so one huge id in a small file would take
// gigabytes. Real files number their entries without gaps.
std::int64_t IdLimit(const nlohmann::json& root, const nlohmann::json& model) {
  constexpr std::size_t kLargestGap = 65'536;
  std::size_t entries = RequireMember(model, "vocab", "model").size();
  if (const auto added = root.find("added_tokens"); added != root.end()) {
    entries += added->size();
  }
  return static_cast<std::int64_t>(
      std::min<std::size_t>(entries + kLargestGap, std::numeric_limits<std::int32_t>::max()));
}

std::int32_t ParseId(const nlohmann::json& value, std::int64_t limit, const std::string& where) {
  if (!value.is_number_integer()) Fail(where + " has a non-integer id");
  // Above the range of int64 it wraps around to a negative number.
  const auto id = value.get<std::int64_t>();
  if (id < 0) Fail(where + " has a negative or too large id");
  if (id >= limit) {
    Fail(where + " has the id " + std::to_string(id) + ", far above its number of entries");
  }
  return static_cast<std::int32_t>(id);
}

void LoadVocab(const nlohmann::json& model, std::int64_t id_limit, VocabIndex& vocab) {
  const auto& vocab_json = RequireMember(model, "vocab", "model");
  if (!vocab_json.is_object()) Fail("model.vocab is not an object");
  std::int32_t max_id = -1;
  for (auto it = vocab_json.begin(); it != vocab_json.end(); ++it) {
    max_id = std::max(max_id, ParseId(it.value(), id_limit, "model.vocab"));
  }
  vocab.id_to_token.assign(static_cast<std::size_t>(max_id) + 1, std::string{});
  for (auto it = vocab_json.begin(); it != vocab_json.end(); ++it) {
    const std::int32_t id = ParseId(it.value(), id_limit, "model.vocab");
    vocab.id_to_token[static_cast<std::size_t>(id)] = it.key();
    vocab.token_to_id.emplace(it.key(), id);
  }
}

void LoadMerges(const nlohmann::json& model, MergeRanks& merges) {
  const auto& merges_json = RequireMember(model, "merges", "model");
  if (!merges_json.is_array()) Fail("model.merges is not an array");
  std::int32_t rank = 0;
  for (const auto& entry : merges_json) {
    std::string left;
    std::string right;
    if (entry.is_string()) {
      const std::string merge = entry.get<std::string>();
      const auto separator = merge.find(' ');
      if (separator == std::string::npos || separator + 1 == merge.size()) {
        Fail("model.merges has a malformed string entry");
      }
      left = merge.substr(0, separator);
      right = merge.substr(separator + 1);
      if (right.find(' ') != std::string::npos) {
        Fail("model.merges has a malformed string entry");
      }
    } else if (entry.is_array() && entry.size() == 2 && entry[0].is_string() &&
               entry[1].is_string()) {
      left = entry[0].get<std::string>();
      right = entry[1].get<std::string>();
      if (left.empty() || right.empty()) Fail("model.merges has an empty pair member");
    } else {
      Fail("model.merges has an entry that is neither a string nor a pair");
    }
    merges.add(left, right, rank++);
  }
}

void LoadAddedTokens(const nlohmann::json& root, std::int64_t id_limit, VocabIndex& vocab,
                     std::vector<AddedToken>& added,
                     std::unordered_map<std::string, std::int32_t>& added_to_id) {
  const auto it = root.find("added_tokens");
  if (it == root.end()) return;
  if (!it->is_array()) Fail("added_tokens is not an array");
  for (const auto& entry : *it) {
    if (!entry.is_object()) Fail("added_tokens has a non-object entry");
    AddedToken token;
    const auto& id = RequireMember(entry, "id", "added_tokens entry");
    const auto& content = RequireMember(entry, "content", "added_tokens entry");
    if (!content.is_string()) Fail("added_tokens entry has a bad content");
    token.id = ParseId(id, id_limit, "added_tokens");
    token.content = content.get<std::string>();
    token.special = entry.value("special", false);
    if (token.content.empty()) Fail("added_tokens entry is invalid");
    if (static_cast<std::size_t>(token.id) >= vocab.id_to_token.size()) {
      vocab.id_to_token.resize(static_cast<std::size_t>(token.id) + 1);
    }
    vocab.id_to_token[static_cast<std::size_t>(token.id)] = token.content;
    added_to_id.emplace(token.content, token.id);
    added.push_back(std::move(token));
  }
  std::stable_sort(added.begin(), added.end(), [](const AddedToken& left, const AddedToken& right) {
    return left.content.size() > right.content.size();
  });
}

}  // namespace

Tokenizer::Tokenizer(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Tokenizer::Tokenizer(Tokenizer&&) noexcept = default;
Tokenizer& Tokenizer::operator=(Tokenizer&&) noexcept = default;
Tokenizer::~Tokenizer() = default;

Tokenizer Tokenizer::from_file(const std::filesystem::path& tokenizer_json) {
  try {
    const nlohmann::json root = ParseTokenizerJson(tokenizer_json);
    if (!root.is_object()) Fail("tokenizer.json is not an object");

    ValidateNormalizer(root);
    ValidatePreTokenizer(root);

    const auto& model = RequireMember(root, "model", "tokenizer.json");
    ValidateModel(model);

    auto impl = std::make_unique<Impl>();
    const std::int64_t id_limit = IdLimit(root, model);
    LoadVocab(model, id_limit, impl->vocab);
    LoadMerges(model, impl->merges);
    LoadAddedTokens(root, id_limit, impl->vocab, impl->added, impl->added_to_id);
    return Tokenizer(std::move(impl));
  } catch (const nlohmann::json::exception& error) {
    // Type mismatches (`value()`, `get()`) count as malformed input too.
    throw Error("uinfer::Tokenizer::from_file: malformed " + tokenizer_json.string() + ": " +
                error.what());
  }
}

std::optional<int32_t> Tokenizer::special_id(std::string_view token) const {
  const auto it = impl_->added_to_id.find(std::string(token));
  if (it == impl_->added_to_id.end()) return std::nullopt;
  return it->second;
}

}  // namespace uinfer
