#include <uinfer/tokenizer.h>

#include <cstdint>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include <uinfer/error.h>

static_assert(!std::is_copy_constructible_v<uinfer::Tokenizer>);
static_assert(std::is_move_constructible_v<uinfer::Tokenizer>);
static_assert(std::is_same_v<decltype(std::declval<const uinfer::Tokenizer&>().encode("x")),
                             std::vector<int32_t>>);
static_assert(std::is_same_v<decltype(std::declval<const uinfer::Tokenizer&>().special_id("x")),
                             std::optional<int32_t>>);
static_assert(std::is_same_v<decltype(std::declval<uinfer::Tokenizer::StreamDecoder&>().push(0)),
                             std::string>);
static_assert(std::is_same_v<decltype(std::declval<uinfer::Tokenizer::StreamDecoder&>().flush()),
                             std::string>);

TEST(Contract, Tokenizer) {
  EXPECT_THROW(uinfer::Tokenizer::from_file("contract-missing-tokenizer.json"), uinfer::Error);
}
