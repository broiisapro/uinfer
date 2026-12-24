#include "fixture.h"

#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "../../src/model/weight_matrix.h"
#include "npy_reader.h"

namespace uinfer::test {
namespace {

constexpr int kHidden = 64;
constexpr int kIntermediate = 128;
constexpr int kLayers = 2;
constexpr int kHeads = 4;
constexpr int kKvHeads = 2;
constexpr int kHeadDim = 16;
constexpr int kVocab = 512;
constexpr int kMaxPos = 512;
constexpr float kRmsEps = 1e-6f;
constexpr double kRopeTheta = 1e6;

ModelConfig TinyConfig() {
  ModelConfig config;
  config.hidden = kHidden;
  config.intermediate = kIntermediate;
  config.n_layers = kLayers;
  config.n_heads = kHeads;
  config.n_kv_heads = kKvHeads;
  config.head_dim = kHeadDim;
  config.vocab = kVocab;
  config.max_pos = kMaxPos;
  config.rms_eps = kRmsEps;
  config.rope_theta = kRopeTheta;
  config.tied_embeddings = true;
  return config;
}

std::vector<float> LoadTensor(const std::string& tensor_name) {
  return ReadNpyF32(TinyFixturePath("npy/" + tensor_name + ".npy")).data;
}

std::vector<int32_t> ToIds(const std::vector<int64_t>& values) {
  std::vector<int32_t> ids;
  ids.reserve(values.size());
  for (const int64_t value : values) {
    ids.push_back(static_cast<int32_t>(value));
  }
  return ids;
}

std::vector<float> Random(std::mt19937& generator, int64_t count, float scale) {
  std::normal_distribution<float> normal(0.0f, scale);
  std::vector<float> values(static_cast<size_t>(count));
  for (float& value : values) {
    value = normal(generator);
  }
  return values;
}

}  // namespace

std::filesystem::path TinyFixturePath(const std::string& relative) {
  return std::filesystem::path(UINFER_FIXTURES_DIR) / "tiny-qwen2" / relative;
}

TinyFixture LoadTinyFixture() {
  TinyFixture fixture;
  fixture.weights.config = TinyConfig();
  fixture.weights.embed = LoadTensor("model.embed_tokens.weight");
  fixture.weights.final_norm = LoadTensor("model.norm.weight");
  fixture.weights.layers.resize(kLayers);
  for (int layer = 0; layer < kLayers; ++layer) {
    const std::string prefix = "model.layers." + std::to_string(layer) + ".";
    LayerWeights& lw = fixture.weights.layers[static_cast<size_t>(layer)];
    lw.attn_norm = LoadTensor(prefix + "input_layernorm.weight");
    lw.mlp_norm = LoadTensor(prefix + "post_attention_layernorm.weight");
    lw.wq = LoadTensor(prefix + "self_attn.q_proj.weight");
    lw.bq = LoadTensor(prefix + "self_attn.q_proj.bias");
    lw.wk = LoadTensor(prefix + "self_attn.k_proj.weight");
    lw.bk = LoadTensor(prefix + "self_attn.k_proj.bias");
    lw.wv = LoadTensor(prefix + "self_attn.v_proj.weight");
    lw.bv = LoadTensor(prefix + "self_attn.v_proj.bias");
    lw.wo = LoadTensor(prefix + "self_attn.o_proj.weight");
    lw.w_gate = LoadTensor(prefix + "mlp.gate_proj.weight");
    lw.w_up = LoadTensor(prefix + "mlp.up_proj.weight");
    lw.w_down = LoadTensor(prefix + "mlp.down_proj.weight");
  }

  std::ifstream in(TinyFixturePath("golden_ids.json"));
  if (!in) {
    throw std::runtime_error("cannot open golden_ids.json");
  }
  nlohmann::json golden;
  in >> golden;
  for (const auto& prompt : golden.at("prompts")) {
    fixture.prompts.push_back(ToIds(prompt.at("ids").get<std::vector<int64_t>>()));
    fixture.greedy.push_back(ToIds(prompt.at("greedy32").get<std::vector<int64_t>>()));
    fixture.offsets.push_back(prompt.at("offset").get<int64_t>());
    fixture.lengths.push_back(prompt.at("length").get<int64_t>());
  }
  return fixture;
}

std::vector<float> LoadGoldenLogits() {
  return ReadNpyF32(TinyFixturePath("golden_logits.npy")).data;
}

std::vector<float> LoadGoldenHidden() {
  return ReadNpyF32(TinyFixturePath("golden_hidden.npy")).data;
}

Weights WideWeights() {
  std::mt19937 generator(20240607);
  uinfer::Weights weights;
  ModelConfig& config = weights.config;
  config.hidden = 128;
  config.intermediate = 256;
  config.n_layers = 2;
  config.n_heads = 4;
  config.n_kv_heads = 2;
  config.head_dim = 32;
  config.vocab = 97;
  config.max_pos = 64;
  config.rms_eps = 1e-6f;
  config.rope_theta = 1e6;
  config.tied_embeddings = true;
  weights.layers.resize(2);
  *detail::EmbeddingSlot(weights).f32 = Random(generator, 97 * 128, 0.5f);
  weights.final_norm.assign(128, 1.0f);
  for (int layer = 0; layer < 2; ++layer) {
    LayerWeights& lw = weights.layers[static_cast<size_t>(layer)];
    lw.attn_norm.assign(128, 1.0f);
    lw.mlp_norm.assign(128, 0.9f);
    lw.bq = Random(generator, 128, 0.1f);
    lw.bk = Random(generator, 64, 0.1f);
    lw.bv = Random(generator, 64, 0.1f);
    for (const detail::MatrixSlot& slot : detail::LayerSlots(weights, layer)) {
      *slot.f32 = Random(generator, static_cast<int64_t>(slot.rows) * slot.cols, 0.08f);
    }
  }
  return weights;
}

}  // namespace uinfer::test
