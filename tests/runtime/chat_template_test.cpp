#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <uinfer/kv_cache.h>
#include <uinfer/model.h>
#include <uinfer/tokenizer.h>

#include "../../src/runtime/chat_internal.h"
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

std::filesystem::path FixturePath(const std::string& relative) {
  return std::filesystem::path(UINFER_FIXTURES_DIR) / relative;
}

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

std::vector<float> LoadTensor(const std::string& name) {
  return uinfer::test::ReadNpyF32(FixturePath("tiny-qwen2/npy/" + name + ".npy")).data;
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

const uinfer::Tokenizer& SharedTokenizer() {
  static const uinfer::Tokenizer tokenizer =
      uinfer::Tokenizer::from_file(FixturePath("qwen2.5-tokenizer/tokenizer.json"));
  return tokenizer;
}

std::vector<int32_t> FirstGoldenPromptIds() {
  std::ifstream input(FixturePath("tiny-qwen2/golden_ids.json"));
  if (!input) {
    throw std::runtime_error("cannot open golden_ids.json");
  }
  nlohmann::json document;
  input >> document;
  return document.at("prompts").at(0).at("ids").get<std::vector<int32_t>>();
}

}  // namespace

TEST(Chat, TemplateMatchesHF) {
  std::ifstream input(FixturePath("chat/chat_golden.json"));
  ASSERT_TRUE(input) << "missing tests/fixtures/chat/chat_golden.json";
  nlohmann::json golden;
  input >> golden;
  ASSERT_TRUE(golden.at("conversations").is_array());
  ASSERT_FALSE(golden.at("conversations").empty());

  for (const auto& conversation : golden.at("conversations")) {
    std::vector<uinfer::ChatMessage> messages;
    for (const auto& message : conversation.at("messages")) {
      messages.push_back(
          {message.at("role").get<std::string>(), message.at("content").get<std::string>()});
    }
    const std::vector<int32_t> expected = conversation.at("ids").get<std::vector<int32_t>>();
    const std::string prompt = uinfer::BuildChatPrompt(messages);
    const std::vector<int32_t> got = SharedTokenizer().encode(prompt);
    EXPECT_EQ(got, expected) << conversation.at("name").get<std::string>();
  }
}

TEST(Chat, DefaultSystemPrompt) {
  const std::vector<uinfer::ChatMessage> messages = {{"user", "Hi"}};
  EXPECT_EQ(uinfer::BuildChatPrompt(messages),
            "<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a "
            "helpful assistant.<|im_end|>\n"
            "<|im_start|>user\nHi<|im_end|>\n"
            "<|im_start|>assistant\n");
  EXPECT_EQ(uinfer::BuildChatTurnPrompt("Again"),
            "<|im_start|>user\nAgain<|im_end|>\n<|im_start|>assistant\n");
}

TEST(Chat, ClosingTokensFollowTheLastGeneratedToken) {
  uinfer::LoadOptions load;
  load.backend = uinfer::Backend::Ref;
  load.threads = 1;
  load.max_seq = 512;
  const std::vector<int32_t> ids = {1, 2, 3, 4};
  uinfer::GenerateOptions options;
  options.max_new_tokens = 2;
  options.sampler = {.temperature = 0.0f, .top_p = 1.0f, .seed = 0};

  std::unique_ptr<uinfer::Qwen2Model> plain_model =
      uinfer::Qwen2Model::from_weights(LoadTinyWeights(), load);
  uinfer::KVCache plain_cache(plain_model->config(), 512);
  const uinfer::ChatTurnResult plain =
      uinfer::RunChatTurn(*plain_model, plain_cache, ids, {}, options);
  ASSERT_EQ(plain.generation.ids.size(), 2u);
  // The stop-limited answer owns its last token, so the cache holds the whole
  // prompt plus both generated tokens.
  EXPECT_EQ(plain_cache.size(), static_cast<int>(ids.size() + plain.generation.ids.size()));

  std::unique_ptr<uinfer::Qwen2Model> closed_model =
      uinfer::Qwen2Model::from_weights(LoadTinyWeights(), load);
  uinfer::KVCache closed_cache(closed_model->config(), 512);
  const std::vector<int32_t> closing = {77, 78};
  const uinfer::ChatTurnResult closed =
      uinfer::RunChatTurn(*closed_model, closed_cache, ids, closing, options);
  EXPECT_EQ(closed.generation.ids, plain.generation.ids);
  EXPECT_EQ(closed_cache.size(), plain_cache.size() + static_cast<int>(closing.size()));
}

TEST(Chat, StopTokenIsFedOnceAsPartOfTheClosing) {
  uinfer::LoadOptions load;
  load.backend = uinfer::Backend::Ref;
  load.threads = 1;
  load.max_seq = 512;
  const std::vector<int32_t> ids = FirstGoldenPromptIds();

  uinfer::GenerateOptions open;
  open.max_new_tokens = 32;
  open.sampler = {.temperature = 0.0f, .top_p = 1.0f, .seed = 0};
  std::unique_ptr<uinfer::Qwen2Model> learned_model =
      uinfer::Qwen2Model::from_weights(LoadTinyWeights(), load);
  uinfer::KVCache learned_cache(learned_model->config(), 512);
  const uinfer::ChatTurnResult learned =
      uinfer::RunChatTurn(*learned_model, learned_cache, ids, {}, open);
  ASSERT_EQ(learned.generation.ids.size(), 32u);
  size_t stop_index = 1;
  while (stop_index < learned.generation.ids.size() &&
         learned.generation.ids[stop_index] == learned.generation.ids[0]) {
    ++stop_index;
  }
  ASSERT_LT(stop_index, learned.generation.ids.size());
  const int32_t stop = learned.generation.ids[stop_index];

  uinfer::GenerateOptions stopped = open;
  stopped.stop_ids = {stop};
  std::unique_ptr<uinfer::Qwen2Model> stopped_model =
      uinfer::Qwen2Model::from_weights(LoadTinyWeights(), load);
  uinfer::KVCache stopped_cache(stopped_model->config(), 512);
  const std::vector<int32_t> closing = {stop, 78};
  const uinfer::ChatTurnResult result =
      uinfer::RunChatTurn(*stopped_model, stopped_cache, ids, closing, stopped);
  ASSERT_EQ(result.generation.ids.size(), stop_index + 1);
  ASSERT_EQ(result.generation.ids.back(), stop);
  // The tokens before the stop were fed during decode, then the closing
  // sequence; the stop token itself appears exactly once.
  EXPECT_EQ(stopped_cache.size(), static_cast<int>(ids.size() + stop_index + closing.size()));
}

TEST(Chat, MultiTurnReusesKv) {
  uinfer::LoadOptions load;
  load.backend = uinfer::Backend::Ref;
  load.threads = 1;
  load.max_seq = 512;
  std::unique_ptr<uinfer::Qwen2Model> model =
      uinfer::Qwen2Model::from_weights(LoadTinyWeights(), load);
  uinfer::KVCache cache(model->config(), 512);

  uinfer::GenerateOptions options;
  options.max_new_tokens = 2;
  options.sampler = {.temperature = 0.0f, .top_p = 1.0f, .seed = 0};

  const std::vector<int32_t> first_ids = {1, 2, 3, 4};
  const std::vector<int32_t> second_ids = {5, 6};
  const std::vector<int32_t> closing;
  const uinfer::ChatTurnResult first =
      uinfer::RunChatTurn(*model, cache, first_ids, closing, options);
  EXPECT_EQ(first.prefill_tokens, 4);
  EXPECT_EQ(first.generation.prompt_tokens, 4);
  const int after_first = static_cast<int>(first_ids.size() + first.generation.ids.size());
  EXPECT_EQ(cache.size(), after_first);

  const uinfer::ChatTurnResult second =
      uinfer::RunChatTurn(*model, cache, second_ids, closing, options);
  EXPECT_EQ(second.prefill_tokens, 2);
  EXPECT_EQ(second.generation.prompt_tokens, 2);
  EXPECT_EQ(cache.size(),
            after_first + static_cast<int>(second_ids.size() + second.generation.ids.size()));
}
