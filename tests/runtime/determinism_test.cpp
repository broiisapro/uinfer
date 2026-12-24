#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <uinfer/kernels.h>
#include <uinfer/kv_cache.h>
#include <uinfer/model.h>

#include "../../src/runtime/generate_internal.h"
#include "../model/npy_reader.h"
#include "../thresholds.h"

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

std::vector<int32_t> FirstPromptIds() {
  std::ifstream input(TinyPath("golden_ids.json"));
  if (!input) {
    throw std::runtime_error("cannot open golden_ids.json");
  }
  nlohmann::json document;
  input >> document;
  return document.at("prompts").at(0).at("ids").get<std::vector<int32_t>>();
}

struct Run {
  std::vector<int32_t> ids;
  std::vector<std::vector<float>> logits;
};

Run GenerateOnce(uinfer::Backend backend, int threads,
                 std::unique_ptr<uinfer::Qwen2Model>* reused) {
  std::unique_ptr<uinfer::Qwen2Model> owned;
  uinfer::Qwen2Model* model = nullptr;
  if (reused != nullptr && *reused != nullptr) {
    model = reused->get();
  } else {
    uinfer::LoadOptions options;
    options.backend = backend;
    options.threads = threads;
    options.max_seq = 512;
    owned = uinfer::Qwen2Model::from_weights(LoadTinyWeights(), options);
    if (reused != nullptr) {
      *reused = std::move(owned);
      model = reused->get();
    } else {
      model = owned.get();
    }
  }

  uinfer::KVCache cache(model->config(), 512);
  uinfer::GenerateOptions options;
  options.max_new_tokens = 8;
  options.sampler = {.temperature = 0.0f, .top_p = 1.0f, .seed = 1234};
  Run run;
  options.logits = &run.logits;
  const uinfer::GenerateResult result = uinfer::Generate(*model, cache, FirstPromptIds(), options);
  run.ids = result.ids;
  return run;
}

double MaxAbsDiff(const std::vector<std::vector<float>>& a,
                  const std::vector<std::vector<float>>& b) {
  if (a.size() != b.size()) {
    return std::numeric_limits<double>::infinity();
  }
  double worst = 0.0;
  for (size_t row = 0; row < a.size(); ++row) {
    if (a[row].size() != b[row].size()) {
      return std::numeric_limits<double>::infinity();
    }
    for (size_t index = 0; index < a[row].size(); ++index) {
      worst = std::max(worst, std::fabs(static_cast<double>(a[row][index]) -
                                        static_cast<double>(b[row][index])));
    }
  }
  return worst;
}

bool BitIdentical(const std::vector<std::vector<float>>& a,
                  const std::vector<std::vector<float>>& b) {
  if (a.size() != b.size()) {
    return false;
  }
  for (size_t row = 0; row < a.size(); ++row) {
    if (a[row].size() != b[row].size()) {
      return false;
    }
    if (!a[row].empty() &&
        std::memcmp(a[row].data(), b[row].data(), a[row].size() * sizeof(float)) != 0) {
      return false;
    }
  }
  return true;
}

void CheckSameOutputTwice(uinfer::Backend backend) {
  const Run first = GenerateOnce(backend, 1, nullptr);
  const Run second = GenerateOnce(backend, 1, nullptr);
  EXPECT_EQ(first.ids, second.ids) << uinfer::backend_name(backend);
  EXPECT_EQ(first.logits.size(), second.logits.size());

  if (backend == uinfer::Backend::Ref) {
    EXPECT_TRUE(BitIdentical(first.logits, second.logits)) << uinfer::backend_name(backend);
  } else {
    EXPECT_LE(MaxAbsDiff(first.logits, second.logits),
              uinfer::thresholds::DETERMINISM_NEON_LOGITS_TOL)
        << uinfer::backend_name(backend);
  }

  std::unique_ptr<uinfer::Qwen2Model> reused;
  const Run third = GenerateOnce(backend, 1, &reused);
  const Run fourth = GenerateOnce(backend, 1, &reused);
  EXPECT_EQ(third.ids, fourth.ids) << uinfer::backend_name(backend);
  if (backend == uinfer::Backend::Ref) {
    EXPECT_TRUE(BitIdentical(third.logits, fourth.logits)) << uinfer::backend_name(backend);
  } else {
    EXPECT_LE(MaxAbsDiff(third.logits, fourth.logits),
              uinfer::thresholds::DETERMINISM_NEON_LOGITS_TOL)
        << uinfer::backend_name(backend);
  }

  const Run single_thread = GenerateOnce(backend, 1, nullptr);
  const Run four_threads = GenerateOnce(backend, 4, nullptr);
  EXPECT_EQ(single_thread.ids, four_threads.ids) << uinfer::backend_name(backend);
  if (backend == uinfer::Backend::Ref) {
    EXPECT_TRUE(BitIdentical(single_thread.logits, four_threads.logits))
        << uinfer::backend_name(backend);
  } else {
    EXPECT_LE(MaxAbsDiff(single_thread.logits, four_threads.logits),
              uinfer::thresholds::DETERMINISM_NEON_LOGITS_TOL)
        << uinfer::backend_name(backend);
  }
}

}  // namespace

// Every kernel splits output rows only, so the split must not change one bit,
// whichever threads run it and in whatever order.
TEST(Determinism, EveryThreadMixGivesIdenticalLogits) {
  const std::vector<int32_t> prompt = FirstPromptIds();
  for (const uinfer::Backend backend :
       {uinfer::Backend::Ref, uinfer::Backend::Neon, uinfer::Backend::Avx2}) {
    if (uinfer::kernels_for(backend) == nullptr) {
      continue;
    }
    for (const auto quant : {uinfer::LoadOptions::Quant::F32, uinfer::LoadOptions::Quant::Int8}) {
      std::vector<std::vector<float>> expected;
      for (const uinfer::ThreadPoolOptions& mix : {
               uinfer::ThreadPoolOptions{1, 0, uinfer::Schedule::Static},
               uinfer::ThreadPoolOptions{4, 0, uinfer::Schedule::Static},
               uinfer::ThreadPoolOptions{4, 0, uinfer::Schedule::Dynamic},
               uinfer::ThreadPoolOptions{1, 2, uinfer::Schedule::Dynamic},
               uinfer::ThreadPoolOptions{4, 6, uinfer::Schedule::Static},
               uinfer::ThreadPoolOptions{4, 6, uinfer::Schedule::Dynamic},
           }) {
        uinfer::LoadOptions options;
        options.backend = backend;
        options.quant = quant;
        options.threads = mix.threads;
        options.efficiency_threads = mix.efficiency_threads;
        options.schedule = mix.schedule;
        const auto model = uinfer::Qwen2Model::from_weights(LoadTinyWeights(), options);
        ASSERT_EQ(model->pool().size(), mix.threads + mix.efficiency_threads);
        ASSERT_EQ(model->pool().schedule(), mix.schedule);
        // One prompt pass (matrix products) and one step (matrix times vector).
        uinfer::KVCache cache(model->config(), 512);
        std::vector<std::vector<float>> logits(2);
        logits[0].resize(prompt.size() * kVocab);
        logits[1].resize(kVocab);
        model->forward(prompt, 0, cache, logits[0], true);
        const std::vector<int32_t> next = {prompt.front()};
        model->forward(next, static_cast<int>(prompt.size()), cache, logits[1]);
        if (expected.empty()) {
          expected = logits;
        }
        EXPECT_TRUE(BitIdentical(logits, expected))
            << uinfer::backend_name(backend) << " threads=" << mix.threads << "+"
            << mix.efficiency_threads
            << (mix.schedule == uinfer::Schedule::Dynamic ? " dynamic" : " static");
      }
    }
  }
}

TEST(Determinism, SameOutputTwice) {
  CheckSameOutputTwice(uinfer::Backend::Ref);
  if (uinfer::kernels_for(uinfer::Backend::Neon) != nullptr) {
    CheckSameOutputTwice(uinfer::Backend::Neon);
  }
  if (uinfer::kernels_for(uinfer::Backend::Avx2) != nullptr) {
    CheckSameOutputTwice(uinfer::Backend::Avx2);
  }
}
