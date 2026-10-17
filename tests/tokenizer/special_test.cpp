#include <gtest/gtest.h>

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "test_util.h"

namespace {

using tokenizer_test::SharedTokenizer;

}  // namespace

TEST(Tokenizer, SpecialIdsMatch) {
  const auto& tokenizer = SharedTokenizer();
  const std::vector<std::pair<std::string, std::int32_t>> expected = {
      {"<|endoftext|>", 151643},        {"<|im_start|>", 151644},       {"<|im_end|>", 151645},
      {"<|object_ref_start|>", 151646}, {"<|object_ref_end|>", 151647}, {"<|box_start|>", 151648},
      {"<|box_end|>", 151649},          {"<|quad_start|>", 151650},     {"<|quad_end|>", 151651},
      {"<|vision_start|>", 151652},     {"<|vision_end|>", 151653},     {"<|vision_pad|>", 151654},
      {"<|image_pad|>", 151655},        {"<|video_pad|>", 151656},      {"<tool_call>", 151657},
      {"</tool_call>", 151658},         {"<|fim_prefix|>", 151659},     {"<|fim_middle|>", 151660},
      {"<|fim_suffix|>", 151661},       {"<|fim_pad|>", 151662},        {"<|repo_name|>", 151663},
      {"<|file_sep|>", 151664},
  };
  for (const auto& [content, id] : expected) {
    const auto found = tokenizer.special_id(content);
    ASSERT_TRUE(found.has_value()) << content;
    EXPECT_EQ(*found, id) << content;
    EXPECT_EQ(tokenizer.encode(content), (std::vector<std::int32_t>{id})) << content;
  }
  EXPECT_EQ(*tokenizer.special_id("<|endoftext|>"), 151643);
  EXPECT_EQ(*tokenizer.special_id("<|im_start|>"), 151644);
  EXPECT_EQ(*tokenizer.special_id("<|im_end|>"), 151645);
  EXPECT_FALSE(tokenizer.special_id("hello").has_value());
  EXPECT_FALSE(tokenizer.special_id("<|not_a_token|>").has_value());
  EXPECT_FALSE(tokenizer.special_id("").has_value());
}

TEST(Tokenizer, EncodeMatchesReferenceIds) {
  const auto& tokenizer = SharedTokenizer();
  EXPECT_EQ(tokenizer.encode(""), (std::vector<std::int32_t>{}));
  EXPECT_EQ(tokenizer.encode("hello world"), (std::vector<std::int32_t>{14990, 1879}));
  EXPECT_EQ(tokenizer.encode("DON'T"), (std::vector<std::int32_t>{84641, 17323}));
  EXPECT_EQ(tokenizer.encode("2026"), (std::vector<std::int32_t>{17, 15, 17, 21}));
  EXPECT_EQ(tokenizer.encode("a   b"), (std::vector<std::int32_t>{64, 256, 293}));
  EXPECT_EQ(tokenizer.encode("x  \n"), (std::vector<std::int32_t>{87, 2303}));
  EXPECT_EQ(tokenizer.encode("abc<|endoftext|>def"),
            (std::vector<std::int32_t>{13683, 151643, 750}));
}
