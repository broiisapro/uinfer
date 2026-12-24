#include <gtest/gtest.h>

#include <chrono>
#include <cstdint>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include <uinfer/error.h>

#include "../../src/tokenizer/internal.h"

namespace {

using uinfer::tokenizer_detail::bpe_tokenize;
using uinfer::tokenizer_detail::MergeRanks;
using uinfer::tokenizer_detail::VocabIndex;

// Builds a tiny BPE vocabulary: every character of `chars`, then the tokens in
// `extra`. Ids are assigned in construction order.
VocabIndex MakeVocab(std::string_view chars, const std::vector<std::string>& extra) {
  VocabIndex vocab;
  for (const char ch : chars) {
    const std::string token(1, ch);
    vocab.token_to_id.emplace(token, static_cast<std::int32_t>(vocab.id_to_token.size()));
    vocab.id_to_token.push_back(token);
  }
  for (const auto& token : extra) {
    vocab.token_to_id.emplace(token, static_cast<std::int32_t>(vocab.id_to_token.size()));
    vocab.id_to_token.push_back(token);
  }
  return vocab;
}

std::vector<std::int32_t> EncodeWith(std::string_view chars, const std::vector<std::string>& extra,
                                     const std::vector<std::pair<std::string, std::string>>& merges,
                                     std::string_view word) {
  const VocabIndex vocab = MakeVocab(chars, extra);
  MergeRanks ranks;
  std::int32_t rank = 0;
  for (const auto& [left, right] : merges) ranks.add(left, right, rank++);
  return bpe_tokenize(vocab, ranks, word);
}

// The definition of BPE without any shortcut: again and again, the leftmost pair
// of the lowest rank becomes one symbol.
std::vector<std::string> MergeOneByOne(const MergeRanks& ranks, const std::string& word) {
  std::vector<std::string> symbols;
  for (const char ch : word) symbols.emplace_back(1, ch);
  while (true) {
    std::int32_t best = std::numeric_limits<std::int32_t>::max();
    std::size_t place = 0;
    for (std::size_t i = 0; i + 1 < symbols.size(); ++i) {
      const auto rank = ranks.find(symbols[i], symbols[i + 1]);
      if (rank.has_value() && *rank < best) {
        best = *rank;
        place = i;
      }
    }
    if (best == std::numeric_limits<std::int32_t>::max()) return symbols;
    symbols[place] += symbols[place + 1];
    symbols.erase(symbols.begin() + static_cast<std::ptrdiff_t>(place) + 1);
  }
}

}  // namespace

TEST(Tokenizer, BpeWithoutMergesIsSingleCharacters) {
  EXPECT_EQ(EncodeWith("abc", {}, {}, "abc"), (std::vector<std::int32_t>{0, 1, 2}));
  EXPECT_EQ(EncodeWith("abc", {}, {}, "a"), (std::vector<std::int32_t>{0}));
  EXPECT_EQ(EncodeWith("abc", {}, {}, ""), (std::vector<std::int32_t>{}));
}

TEST(Tokenizer, BpeAppliesMergesByRank) {
  EXPECT_EQ(EncodeWith("abc", {"ab", "bc", "abc"}, {{"a", "b"}, {"b", "c"}, {"ab", "c"}}, "abc"),
            (std::vector<std::int32_t>{5}));
  EXPECT_EQ(EncodeWith("abc", {"ab"}, {{"a", "b"}}, "abc"), (std::vector<std::int32_t>{3, 2}));
  EXPECT_EQ(EncodeWith("abc", {"bc"}, {{"b", "c"}}, "abc"), (std::vector<std::int32_t>{0, 3}));
}

TEST(Tokenizer, BpePrefersTheLowestRankPair) {
  // "b c" has rank 0, "a b" rank 1: the lowest rank wins even though it is
  // not the leftmost pair, so the word becomes ["a", "bc"].
  EXPECT_EQ(EncodeWith("abc", {"ab", "bc"}, {{"b", "c"}, {"a", "b"}}, "abc"),
            (std::vector<std::int32_t>{0, 4}));
}

TEST(Tokenizer, BpeMergesCreatedByEarlierMerges) {
  // "ab c" is rank 0 but only applies after "a b" (rank 1) created "ab".
  const auto ids = EncodeWith("abc", {"ab", "abc"}, {{"ab", "c"}, {"a", "b"}}, "abc");
  ASSERT_EQ(ids.size(), 1u);
  EXPECT_EQ(ids[0], 4);
}

TEST(Tokenizer, BpeMergesAllOccurrencesOfTheBestPair) {
  EXPECT_EQ(EncodeWith("ab", {"ab", "abab"}, {{"a", "b"}, {"ab", "ab"}}, "abab"),
            (std::vector<std::int32_t>{3}));
}

TEST(Tokenizer, BpeThrowsOnSymbolOutsideTheVocabulary) {
  const auto vocab = MakeVocab("a", {});
  const MergeRanks ranks;
  EXPECT_THROW(bpe_tokenize(vocab, ranks, "ab"), uinfer::Error);
}

TEST(Tokenizer, BpeMatchesMergingOneByOne) {
  std::mt19937 random(7);
  const auto below = [&random](std::size_t n) { return random() % n; };
  for (int round = 0; round < 200; ++round) {
    // Merges in any order, not only the order in which training finds them.
    std::vector<std::string> tokens = {"a", "b", "c"};
    MergeRanks ranks;
    for (std::int32_t rank = 0; rank < 40; ++rank) {
      const std::string left = tokens[below(tokens.size())];
      const std::string right = tokens[below(tokens.size())];
      ranks.add(left, right, static_cast<std::int32_t>(below(1000)) * 40 + rank);
      tokens.push_back(left + right);
    }
    VocabIndex vocab;
    for (const std::string& token : tokens) {
      if (vocab.token_to_id.emplace(token, static_cast<std::int32_t>(vocab.id_to_token.size()))
              .second) {
        vocab.id_to_token.push_back(token);
      }
    }
    std::string word;
    for (std::size_t i = below(60); i > 0; --i) word += "abc"[below(3)];
    std::vector<std::string> merged;
    for (const std::int32_t id : bpe_tokenize(vocab, ranks, word)) {
      merged.push_back(vocab.id_to_token[static_cast<std::size_t>(id)]);
    }
    ASSERT_EQ(merged, MergeOneByOne(ranks, word)) << "round " << round << ", word " << word;
  }
}

TEST(Tokenizer, BpeOfALongWordIsFast) {
  // 200,000 characters take well under a second, and hours when every merge
  // reads the whole word again.
  std::string word;
  std::mt19937 random(7);
  while (word.size() < 200'000) word += "ab"[random() % 2];
  const auto start = std::chrono::steady_clock::now();
  const auto ids = EncodeWith("ab", {"ab", "aba", "abb", "bab"},
                              {{"a", "b"}, {"ab", "a"}, {"ab", "b"}, {"b", "ab"}}, word);
  EXPECT_LT(std::chrono::steady_clock::now() - start, std::chrono::seconds(20));
  EXPECT_LT(ids.size(), word.size());
}
