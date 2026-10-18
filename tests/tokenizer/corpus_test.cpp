#include <gtest/gtest.h>

#include "test_util.h"

TEST(Tokenizer, GoldenCorpusExact) { tokenizer_test::CheckCorpusExact("tokenizer/golden.jsonl"); }

TEST(Tokenizer, FuzzCorpusExact) { tokenizer_test::CheckCorpusExact("tokenizer/fuzz.jsonl"); }
