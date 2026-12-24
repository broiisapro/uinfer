#include <uinfer/model.h>

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include <uinfer/error.h>

static_assert(
    std::is_same_v<decltype(&uinfer::Qwen2Model::forward_paged),
                   void (uinfer::Qwen2Model::*)(std::span<const int32_t>, int, uinfer::PagedKVPool&,
                                                uinfer::BlockTable&, std::span<float>, bool)>);
static_assert(std::is_same_v<decltype(&uinfer::Qwen2Model::forward_batch),
                             void (uinfer::Qwen2Model::*)(std::span<const uinfer::BatchItem>,
                                                          uinfer::PagedKVPool&, std::span<float>)>);

static_assert(std::is_same_v<decltype(&uinfer::Qwen2Model::forward_hidden),
                             void (uinfer::Qwen2Model::*)(std::span<const int32_t>, int,
                                                          uinfer::KVCache&, std::span<float>)>);
static_assert(std::is_same_v<decltype(&uinfer::Qwen2Model::forward_embeddings),
                             void (uinfer::Qwen2Model::*)(std::span<const float>, int,
                                                          uinfer::KVCache&, std::span<float>)>);

static_assert(std::is_same_v<decltype(&uinfer::Qwen2Model::max_positions),
                             int (uinfer::Qwen2Model::*)() const>);

TEST(Contract, BatchItemDefaults) {
  const uinfer::BatchItem item;
  EXPECT_EQ(item.token, 0);
  EXPECT_EQ(item.pos, 0);
  EXPECT_EQ(item.table, nullptr);
}

TEST(Contract, Model) {
  const uinfer::LoadOptions options;
  EXPECT_EQ(options.backend, uinfer::Backend::Auto);
  EXPECT_EQ(options.quant, uinfer::LoadOptions::Quant::F32);
  EXPECT_EQ(options.threads, 0);
  EXPECT_EQ(options.efficiency_threads, 0);
  EXPECT_EQ(options.schedule, uinfer::Schedule::Static);
  EXPECT_EQ(options.max_seq, 2048);
  EXPECT_TRUE(options.tensor_prefix.empty());

  const uinfer::Weights weights;
  EXPECT_FALSE(weights.is_q8);
  EXPECT_TRUE(weights.has_output_layer);
  EXPECT_EQ(weights.quant, uinfer::LoadOptions::Quant::F32);
  EXPECT_TRUE(weights.q4_embed.q.empty());
  EXPECT_TRUE(weights.bf_embed.w.empty());
  EXPECT_TRUE(weights.layers.empty());

  const uinfer::LayerWeights layer;
  EXPECT_TRUE(layer.wq.empty());
  for (const uinfer::Q4Matrix* matrix : {&layer.q4_wq, &layer.q4_wk, &layer.q4_wv, &layer.q4_wo,
                                         &layer.q4_gate, &layer.q4_up, &layer.q4_down}) {
    EXPECT_TRUE(matrix->q.empty());
  }
  for (const uinfer::BF16Matrix* matrix : {&layer.bf_wq, &layer.bf_wk, &layer.bf_wv, &layer.bf_wo,
                                           &layer.bf_gate, &layer.bf_up, &layer.bf_down}) {
    EXPECT_TRUE(matrix->w.empty());
  }

  EXPECT_THROW(uinfer::Qwen2Model::load("contract-missing-model-dir", options), uinfer::Error);
}

TEST(Contract, QuantNamesConvertBothWays) {
  using Quant = uinfer::LoadOptions::Quant;
  const std::vector<std::pair<Quant, std::string>> names = {
      {Quant::F32, "f32"},          {Quant::Int8, "int8"},        {Quant::Int8Dot, "int8-dot"},
      {Quant::Int8G32, "int8-g32"}, {Quant::Int8G64, "int8-g64"}, {Quant::Int8G128, "int8-g128"},
      {Quant::Bf16, "bf16"},        {Quant::Int4, "int4"},        {Quant::Int4Rtn, "int4-rtn"},
  };
  for (const auto& [quant, name] : names) {
    EXPECT_EQ(uinfer::quant_name(quant), name);
    EXPECT_EQ(uinfer::parse_quant(name), std::optional<Quant>(quant)) << name;
  }
  for (const char* name : {"", "INT8", "int8 ", "int8-g16", "int8_dot", "q8", "unknown"}) {
    EXPECT_EQ(uinfer::parse_quant(name), std::nullopt) << name;
  }
}
