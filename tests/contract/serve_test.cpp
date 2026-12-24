#include <uinfer/serve.h>

#include <string>
#include <type_traits>

#include <gtest/gtest.h>

static_assert(std::is_same_v<decltype(&uinfer::serve),
                             int (*)(const uinfer::ServeOptions&, uinfer::Qwen2Model&,
                                     const uinfer::Tokenizer&, std::string)>);

TEST(Contract, ServeOptionsAreLocalByDefault) {
  const uinfer::ServeOptions options;
  EXPECT_EQ(options.host, "127.0.0.1");
  EXPECT_EQ(options.port, 8080);
  EXPECT_EQ(options.max_batch, 8);
  EXPECT_EQ(options.max_seq, uinfer::LoadOptions{}.max_seq);
  EXPECT_EQ(options.kv_blocks, 0);
}
