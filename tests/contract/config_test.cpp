#include <uinfer/config.h>

#include <gtest/gtest.h>

#include <uinfer/error.h>

TEST(Contract, Config) {
  const uinfer::ModelConfig empty;
  EXPECT_EQ(empty.hidden, 0);
  EXPECT_EQ(empty.n_kv_heads, 0);
  EXPECT_FALSE(empty.tied_embeddings);

  uinfer::ModelConfig qwen;
  qwen.hidden = 896;
  qwen.intermediate = 4864;
  qwen.n_layers = 24;
  qwen.n_heads = 14;
  qwen.n_kv_heads = 2;
  qwen.head_dim = 64;
  qwen.vocab = 151936;
  qwen.max_pos = 32768;
  qwen.rms_eps = 1e-6f;
  qwen.rope_theta = 1e6;
  qwen.tied_embeddings = true;
  EXPECT_EQ(qwen.n_kv_groups(), 7);

  EXPECT_THROW(uinfer::ModelConfig::from_json("contract-missing-config.json"), uinfer::Error);
}
