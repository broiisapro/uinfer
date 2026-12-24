#include <uinfer/format.h>

#include <unistd.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <type_traits>
#include <vector>

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <uinfer/error.h>
#include <uinfer/quant.h>

static_assert(std::is_same_v<decltype(&uinfer::write_uinfer),
                             void (*)(const std::filesystem::path&, const uinfer::Weights&,
                                      uinfer::LoadOptions::Quant)>);
static_assert(std::is_same_v<decltype(&uinfer::read_uinfer),
                             uinfer::Weights (*)(const std::filesystem::path&)>);

// These values are in every file already written, so they can never change.
TEST(Contract, UinferFileConstants) {
  static_assert(sizeof(uinfer::kUinferMagic) == 4);
  EXPECT_EQ(std::string(uinfer::kUinferMagic, sizeof(uinfer::kUinferMagic)), "UINF");
  EXPECT_EQ(uinfer::kUinferVersion, 1u);
  EXPECT_EQ(uinfer::kUinferAlignment, 64u);
}

namespace {

using Quant = uinfer::LoadOptions::Quant;

constexpr int kGroup = 32;
constexpr int kVocab = 5;

std::vector<float> Ramp(int rows, int cols) {
  std::vector<float> values(static_cast<size_t>(rows) * static_cast<size_t>(cols));
  for (size_t i = 0; i < values.size(); ++i) {
    values[i] = static_cast<float>(static_cast<int>(i * 37 % 101) - 50) / 64.0f;
  }
  return values;
}

// One layer with int4 linears; the caller adds the embedding.
uinfer::Weights Int4Linears() {
  uinfer::Weights weights;
  uinfer::ModelConfig& config = weights.config;
  config.vocab = kVocab;
  config.hidden = 64;
  config.n_layers = 1;
  config.n_heads = 2;
  config.n_kv_heads = 1;
  config.head_dim = 32;
  config.intermediate = 96;
  config.max_pos = 16;
  config.rope_theta = 10000.0;
  config.rms_eps = 1e-6f;
  config.tied_embeddings = true;
  weights.quant = Quant::Int4;
  weights.final_norm.assign(64, 1.0f);
  uinfer::LayerWeights layer;
  layer.attn_norm.assign(64, 1.0f);
  layer.mlp_norm.assign(64, 1.0f);
  layer.bq.assign(64, 0.5f);
  layer.bk.assign(32, 0.5f);
  layer.bv.assign(32, 0.5f);
  const auto int4 = [](int rows, int cols) {
    return uinfer::quantize_rows_q4_rtn(Ramp(rows, cols).data(), rows, cols, kGroup);
  };
  layer.q4_wq = int4(64, 64);
  layer.q4_wk = int4(32, 64);
  layer.q4_wv = int4(32, 64);
  layer.q4_wo = int4(64, 64);
  layer.q4_gate = int4(96, 64);
  layer.q4_up = int4(96, 64);
  layer.q4_down = int4(64, 96);
  weights.layers.push_back(std::move(layer));
  return weights;
}

// Removes the file again, whatever happens.
struct TempFile {
  std::filesystem::path path = std::filesystem::temp_directory_path() /
                               ("uinfer_format_contract_" + std::to_string(::getpid()) + ".uinfer");
  ~TempFile() {
    std::error_code ignored;
    std::filesystem::remove(path, ignored);
  }
};

// The header entry of the embedding.
nlohmann::json EmbeddingEntry(const std::filesystem::path& path) {
  std::ifstream file(path, std::ios::binary);
  uint32_t start[3] = {};
  file.read(reinterpret_cast<char*>(start), sizeof(start));
  std::string header(start[2], '\0');
  file.read(header.data(), static_cast<std::streamsize>(header.size()));
  const nlohmann::json parsed = nlohmann::json::parse(header);
  for (const nlohmann::json& tensor : parsed.at("tensors")) {
    if (tensor.at("name") == "model.embed_tokens.weight") {
      return tensor;
    }
  }
  return {};
}

}  // namespace

TEST(Contract, UinferInt4FileWithInt4Embedding) {
  const TempFile file;
  uinfer::Weights weights = Int4Linears();
  weights.q4_embed = uinfer::quantize_rows_q4_rtn(Ramp(kVocab, 64).data(), kVocab, 64, kGroup);
  uinfer::write_uinfer(file.path, weights, Quant::Int4);

  const nlohmann::json entry = EmbeddingEntry(file.path);
  EXPECT_EQ(entry.at("kind"), "q4_group");
  EXPECT_EQ(entry.at("group"), kGroup);

  const uinfer::Weights read = uinfer::read_uinfer(file.path);
  EXPECT_EQ(read.quant, Quant::Int4);
  EXPECT_FALSE(read.is_q8);
  EXPECT_TRUE(read.q_embed.q.empty());
  EXPECT_EQ(read.q4_embed.q, weights.q4_embed.q);
  EXPECT_EQ(read.q4_embed.scale_f16, weights.q4_embed.scale_f16);
  EXPECT_EQ(read.layers.at(0).q4_down.q, weights.layers[0].q4_down.q);
}

TEST(Contract, UinferInt4FileWithInt8Embedding) {
  const TempFile file;
  uinfer::Weights weights = Int4Linears();
  weights.q_embed = uinfer::quantize_rows_q8(Ramp(kVocab, 64).data(), kVocab, 64);
  uinfer::write_uinfer(file.path, weights, Quant::Int4);

  const nlohmann::json entry = EmbeddingEntry(file.path);
  EXPECT_EQ(entry.at("kind"), "q8_row");
  EXPECT_EQ(entry.at("group"), 0);

  const uinfer::Weights read = uinfer::read_uinfer(file.path);
  EXPECT_EQ(read.quant, Quant::Int4);
  EXPECT_FALSE(read.is_q8);
  EXPECT_TRUE(read.q4_embed.q.empty());
  EXPECT_EQ(read.q_embed.q, weights.q_embed.q);
  EXPECT_EQ(read.q_embed.scale, weights.q_embed.scale);
  EXPECT_EQ(read.q_embed.group, 0);
  EXPECT_EQ(read.layers.at(0).q4_down.q, weights.layers[0].q4_down.q);
}

TEST(Contract, UinferInt4FileNeedsExactlyOneEmbedding) {
  const TempFile file;
  uinfer::Weights weights = Int4Linears();
  EXPECT_THROW(uinfer::write_uinfer(file.path, weights, Quant::Int4), uinfer::Error);
  weights.q_embed = uinfer::quantize_rows_q8(Ramp(kVocab, 64).data(), kVocab, 64);
  weights.q4_embed = uinfer::quantize_rows_q4_rtn(Ramp(kVocab, 64).data(), kVocab, 64, kGroup);
  EXPECT_THROW(uinfer::write_uinfer(file.path, weights, Quant::Int4), uinfer::Error);
  EXPECT_FALSE(std::filesystem::exists(file.path));
}
