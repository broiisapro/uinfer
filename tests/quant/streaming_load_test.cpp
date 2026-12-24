// The int8 loader converts and quantizes a tensor in blocks of rows. These tests
// load a matrix that needs several blocks and compare it with the same matrix
// quantized in one piece.

#include <uinfer/model.h>

#include <gtest/gtest.h>

#include <bit>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

#include <uinfer/quant.h>
#include <uinfer/safetensors.h>

#include "../io/test_temp_dir.h"

namespace {

// 16 columns of BF16 are 32 bytes per row, so a 4 MiB source block holds 131,072
// rows (65,536 for F32). This row count gives two full blocks and a short third
// one for BF16, and four full blocks and a short fifth one for F32.
constexpr int kCols = 16;
constexpr int kRows = 2 * 131072 + 777;

uinfer::ModelConfig SmallConfig() {
  uinfer::ModelConfig config;
  config.hidden = kCols;
  config.intermediate = 8;
  config.n_layers = 1;
  config.n_heads = 2;
  config.n_kv_heads = 1;
  config.head_dim = kCols / 2;
  config.vocab = kRows;
  config.max_pos = 32;
  config.rms_eps = 1e-6f;
  config.rope_theta = 10000.0;
  config.tied_embeddings = true;
  return config;
}

// Exactly representable in BF16, and different from row to row in both the codes
// and the scale, so a block written to the wrong place can't go unnoticed.
std::vector<float> EmbeddingValues() {
  std::vector<float> values(static_cast<size_t>(kRows) * kCols);
  uint32_t state = 0x9E3779B9u;
  for (float& value : values) {
    state = state * 1664525u + 1013904223u;
    // Sign and 7 mantissa bits from the generator, exponent between 2^-8 and 2^7.
    const uint32_t bits =
        (state & 0x80000000u) | ((119u + ((state >> 8) & 15u)) << 23) | (state & 0x007F0000u);
    value = std::bit_cast<float>(bits);
  }
  return values;
}

void AppendU16(std::string& out, uint32_t value) {
  out.push_back(static_cast<char>(value & 0xFFu));
  out.push_back(static_cast<char>((value >> 8) & 0xFFu));
}

std::string Encode(const std::vector<float>& values, bool bf16) {
  std::string bytes;
  bytes.reserve(values.size() * (bf16 ? 2 : 4));
  for (const float value : values) {
    const uint32_t bits = std::bit_cast<uint32_t>(value);
    if (!bf16) {
      AppendU16(bytes, bits & 0xFFFFu);
    }
    AppendU16(bytes, bits >> 16);
  }
  return bytes;
}

void WriteCheckpoint(const std::filesystem::path& path, const std::vector<float>& embedding,
                     bool bf16) {
  const std::string layer = "model.layers.0.";
  const std::vector<std::pair<std::string, std::vector<int>>> small = {
      {"model.norm.weight", {kCols}},
      {layer + "input_layernorm.weight", {kCols}},
      {layer + "self_attn.q_proj.weight", {kCols, kCols}},
      {layer + "self_attn.q_proj.bias", {kCols}},
      {layer + "self_attn.k_proj.weight", {kCols / 2, kCols}},
      {layer + "self_attn.k_proj.bias", {kCols / 2}},
      {layer + "self_attn.v_proj.weight", {kCols / 2, kCols}},
      {layer + "self_attn.v_proj.bias", {kCols / 2}},
      {layer + "self_attn.o_proj.weight", {kCols, kCols}},
      {layer + "post_attention_layernorm.weight", {kCols}},
      {layer + "mlp.gate_proj.weight", {8, kCols}},
      {layer + "mlp.up_proj.weight", {8, kCols}},
      {layer + "mlp.down_proj.weight", {kCols, 8}},
  };

  std::string header = "{";
  std::string data;
  const auto add = [&](const std::string& name, const std::vector<int>& shape,
                       const std::vector<float>& values) {
    const size_t begin = data.size();
    data += Encode(values, bf16);
    std::string dims;
    for (const int dim : shape) {
      dims += (dims.empty() ? "" : ",") + std::to_string(dim);
    }
    header += std::string(header.size() > 1 ? "," : "") + "\"" + name + "\":{\"dtype\":\"" +
              (bf16 ? "BF16" : "F32") + "\",\"shape\":[" + dims + "],\"data_offsets\":[" +
              std::to_string(begin) + "," + std::to_string(data.size()) + "]}";
  };
  for (const auto& [name, shape] : small) {
    size_t count = 1;
    for (const int dim : shape) {
      count *= static_cast<size_t>(dim);
    }
    add(name, shape, std::vector<float>(count, 0.5f));
  }
  add("model.embed_tokens.weight", {kRows, kCols}, embedding);
  header += "}";
  header.resize((header.size() + 7) / 8 * 8, ' ');

  std::ofstream stream(path, std::ios::binary);
  uint64_t length = header.size();
  for (int i = 0; i < 8; ++i) {
    stream.put(static_cast<char>((length >> (8 * i)) & 0xFFu));
  }
  stream << header << data;
  stream.close();
  ASSERT_TRUE(stream) << path;
}

class StreamingInt8Load : public ::testing::TestWithParam<bool> {};

}  // namespace

TEST_P(StreamingInt8Load, SeveralBlocksEqualOnePiece) {
  const uinfer_test::TempDir dir;
  const std::filesystem::path path = dir.path() / "model.safetensors";
  const std::vector<float> embedding = EmbeddingValues();
  ASSERT_NO_FATAL_FAILURE(WriteCheckpoint(path, embedding, GetParam()));

  const uinfer::SafetensorsFile file = uinfer::SafetensorsFile::open(path);
  const uinfer::Weights loaded = uinfer::Weights::from_safetensors(file, SmallConfig(), true);
  const uinfer::Q8Matrix whole = uinfer::quantize_rows_q8(embedding.data(), kRows, kCols);

  ASSERT_EQ(loaded.q_embed.rows, kRows);
  ASSERT_EQ(loaded.q_embed.cols, kCols);
  // Not EXPECT_EQ on the vectors: a mismatch would print millions of values.
  EXPECT_TRUE(loaded.q_embed.q == whole.q);
  EXPECT_TRUE(loaded.q_embed.scale == whole.scale);
}

INSTANTIATE_TEST_SUITE_P(SourceType, StreamingInt8Load, ::testing::Values(true, false),
                         [](const ::testing::TestParamInfo<bool>& param_info) {
                           return param_info.param ? "bf16" : "f32";
                         });
