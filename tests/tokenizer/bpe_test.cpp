#include <gtest/gtest.h>

#include <cstdint>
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
