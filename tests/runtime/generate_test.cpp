#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <regex>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <uinfer/error.h>
#include <uinfer/kv_cache.h>
#include <uinfer/model.h>

#include "../../src/runtime/generate_internal.h"
#include "../model/npy_reader.h"

namespace {

constexpr int kHidden = 64;
constexpr int kIntermediate = 128;
constexpr int kLayers = 2;
constexpr int kHeads = 4;
constexpr int kKvHeads = 2;
constexpr int kHeadDim = 16;
constexpr int kVocab = 512;

uinfer::ModelConfig TinyConfig() {
  uinfer::ModelConfig config;
  config.hidden = kHidden;
  config.intermediate = kIntermediate;
  config.n_layers = kLayers;
  config.n_heads = kHeads;
  config.n_kv_heads = kKvHeads;
  config.head_dim = kHeadDim;
  config.vocab = kVocab;
  config.max_pos = 512;
  config.rms_eps = 1e-6f;
  config.rope_theta = 1e6;
  config.tied_embeddings = true;
  return config;
}

std::filesystem::path TinyPath(const std::string& relative) {
  return std::filesystem::path(UINFER_FIXTURES_DIR) / "tiny-qwen2" / relative;
}

std::vector<float> LoadTensor(const std::string& name) {
  return uinfer::test::ReadNpyF32(TinyPath("npy/" + name + ".npy")).data;
}

uinfer::Weights LoadTinyWeights() {
  uinfer::Weights weights;
  weights.config = TinyConfig();
  weights.embed = LoadTensor("model.embed_tokens.weight");
  weights.final_norm = LoadTensor("model.norm.weight");
  weights.layers.resize(kLayers);
  for (int layer = 0; layer < kLayers; ++layer) {
    const std::string prefix = "model.layers." + std::to_string(layer) + ".";
    uinfer::LayerWeights& lw = weights.layers[static_cast<size_t>(layer)];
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
  return weights;
}

struct GoldenPrompt {
  std::vector<int32_t> ids;
  std::vector<int32_t> greedy;
};

GoldenPrompt LoadFirstGoldenPrompt() {
  std::ifstream input(TinyPath("golden_ids.json"));
  if (!input) {
    throw std::runtime_error("cannot open golden_ids.json");
  }
  nlohmann::json document;
  input >> document;
  const nlohmann::json& prompt = document.at("prompts").at(0);
  return {prompt.at("ids").get<std::vector<int32_t>>(),
          prompt.at("greedy32").get<std::vector<int32_t>>()};
}

std::unique_ptr<uinfer::Qwen2Model> MakeModel(uinfer::Backend backend, int threads) {
  uinfer::LoadOptions options;
  options.backend = backend;
  options.threads = threads;
  options.max_seq = 512;
  return uinfer::Qwen2Model::from_weights(LoadTinyWeights(), options);
}

uinfer::GenerateOptions GreedyOptions(int max_new_tokens) {
  uinfer::GenerateOptions options;
  options.max_new_tokens = max_new_tokens;
  options.sampler = {.temperature = 0.0f, .top_p = 1.0f, .seed = 0};
  return options;
}

}  // namespace

TEST(Generate, StopsAtEos) {
  const GoldenPrompt prompt = LoadFirstGoldenPrompt();
  ASSERT_GT(prompt.greedy.size(), 17u);
  // The tiny fixture's greedy stream repeats one id for its first 17 tokens,
  // so stop on the first token that differs from that run.
  const int32_t stop = prompt.greedy[17];
  ASSERT_NE(stop, prompt.greedy[0]);
  std::unique_ptr<uinfer::Qwen2Model> model = MakeModel(uinfer::Backend::Ref, 1);
  uinfer::KVCache cache(model->config(), 512);

  uinfer::GenerateOptions options = GreedyOptions(32);
  options.stop_ids = {stop};
  const uinfer::GenerateResult result = uinfer::Generate(*model, cache, prompt.ids, options);

  ASSERT_EQ(result.ids.size(), 18u);
  EXPECT_EQ(result.ids.back(), stop);
  EXPECT_EQ(result.ids, std::vector<int32_t>(prompt.greedy.begin(), prompt.greedy.begin() + 18));
  EXPECT_EQ(cache.size(), static_cast<int>(prompt.ids.size() + result.ids.size() - 1));
}

TEST(Generate, MaxNewTokensCaps) {
  const GoldenPrompt prompt = LoadFirstGoldenPrompt();
  std::unique_ptr<uinfer::Qwen2Model> model = MakeModel(uinfer::Backend::Ref, 1);
  uinfer::KVCache cache(model->config(), 512);
  const uinfer::GenerateResult result =
      uinfer::Generate(*model, cache, prompt.ids, GreedyOptions(3));
  EXPECT_EQ(result.ids.size(), 3u);
  EXPECT_EQ(result.ids, std::vector<int32_t>(prompt.greedy.begin(), prompt.greedy.begin() + 3));
  EXPECT_EQ(result.prompt_tokens, static_cast<int>(prompt.ids.size()));
}

TEST(Generate, MaxSeqOverflowErrors) {
  const GoldenPrompt prompt = LoadFirstGoldenPrompt();
  std::unique_ptr<uinfer::Qwen2Model> model = MakeModel(uinfer::Backend::Ref, 1);

  uinfer::KVCache too_small(model->config(), 8);
  EXPECT_THROW(uinfer::Generate(*model, too_small, prompt.ids, GreedyOptions(1)), uinfer::Error);

  uinfer::KVCache short_decode(model->config(), 8);
  const std::vector<int32_t> short_prompt(prompt.ids.begin(), prompt.ids.begin() + 4);
  EXPECT_THROW(uinfer::Generate(*model, short_decode, short_prompt, GreedyOptions(6)),
               uinfer::Error);

  uinfer::KVCache exact(model->config(), 8);
  EXPECT_NO_THROW(uinfer::Generate(*model, exact, short_prompt, GreedyOptions(5)));
  EXPECT_EQ(exact.size(), 8);
}

TEST(Generate, SummaryLineFormat) {
  uinfer::GenerateResult result;
  result.prompt_tokens = 16;
  result.ids = {7, 8, 9};
  result.prefill_seconds = 0.5;
  result.decode_seconds = 0.25;
  const std::string line = uinfer::FormatSummaryLine(result, "ref", "f32", 4);
  EXPECT_EQ(line,
            "[uinfer] prompt=16 tok (32.0 tok/s) gen=3 tok (8.0 tok/s) backend=ref quant=f32 "
            "threads=4");

  const std::regex pattern(
      R"(^\[uinfer\] prompt=\d+ tok \(\d+\.\d tok/s\) gen=\d+ tok \(\d+\.\d tok/s\) backend=[a-z0-9]+ quant=(f32|int8) threads=\d+$)");
  EXPECT_TRUE(std::regex_match(line, pattern));
}

TEST(Generate, CapturesStepLogits) {
  const GoldenPrompt prompt = LoadFirstGoldenPrompt();
  std::unique_ptr<uinfer::Qwen2Model> model = MakeModel(uinfer::Backend::Ref, 4);
  uinfer::KVCache cache(model->config(), 512);
  uinfer::GenerateOptions options = GreedyOptions(4);
  std::vector<std::vector<float>> logits;
  options.logits = &logits;
  const uinfer::GenerateResult result = uinfer::Generate(*model, cache, prompt.ids, options);
  ASSERT_EQ(logits.size(), result.ids.size());
  for (const std::vector<float>& row : logits) {
    EXPECT_EQ(row.size(), static_cast<size_t>(kVocab));
  }
}
