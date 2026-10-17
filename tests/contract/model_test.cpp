#include <uinfer/model.h>

#include <gtest/gtest.h>

#include <uinfer/error.h>

TEST(Contract, Model) {
  const uinfer::LoadOptions options;
  EXPECT_EQ(options.backend, uinfer::Backend::Auto);
  EXPECT_EQ(options.quant, uinfer::LoadOptions::Quant::F32);
  EXPECT_EQ(options.threads, 0);
  EXPECT_EQ(options.max_seq, 2048);

  const uinfer::Weights weights;
  EXPECT_FALSE(weights.is_q8);
  EXPECT_TRUE(weights.layers.empty());

  const uinfer::LayerWeights layer;
  EXPECT_TRUE(layer.wq.empty());

  EXPECT_THROW(uinfer::Qwen2Model::load("contract-missing-model-dir", options), uinfer::Error);
}
