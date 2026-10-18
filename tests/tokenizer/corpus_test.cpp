#include <gtest/gtest.h>

#include <cstdlib>
#include <iostream>

#include "test_util.h"

TEST(Tokenizer, GoldenCorpusExact) { tokenizer_test::CheckCorpusExact("tokenizer/golden.jsonl"); }

TEST(Tokenizer, FuzzCorpusExact) { tokenizer_test::CheckCorpusExact("tokenizer/fuzz.jsonl"); }

// Optional robustness harness: point UINFER_TOKENIZER_EXTRA_CORPUS at a JSONL
// corpus (for example one produced locally with --fuzz --seed 8 --n 20000) to
// run the same exactness check outside CI. Without the variable the test only
// reports that it was not run.
TEST(Tokenizer, ExtraFuzzCorpusExactFromEnv) {
  const char* path = std::getenv("UINFER_TOKENIZER_EXTRA_CORPUS");
  if (path == nullptr || *path == '\0') {
    std::cout << "[  note  ] UINFER_TOKENIZER_EXTRA_CORPUS is not set; "
                 "extra fuzz corpus not checked\n";
    return;
  }
  tokenizer_test::CheckCorpusFileExact(path);
}
