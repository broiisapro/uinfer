#include <uinfer/model.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <functional>
#include <string>
#include <utility>
#include <vector>

#include <uinfer/error.h>
#include <uinfer/kernels.h>
#include <uinfer/kv_cache.h>

#include "../../src/model/qwen2_internal.h"
#include "../thresholds.h"
#include "fixture.h"

namespace {

int Argmax(const std::vector<float>& values) {
  int best = 0;
  for (int i = 1; i < static_cast<int>(values.size()); ++i) {
    if (values[static_cast<size_t>(i)] > values[static_cast<size_t>(best)]) {
      best = i;
    }
  }
  return best;
}

double MaxAbsDiff(const std::vector<float>& actual, const std::vector<float>& expected,
                  size_t actual_offset, size_t expected_offset, size_t count) {
  double max_diff = 0.0;
  for (size_t i = 0; i < count; ++i) {
    max_diff = std::max(max_diff, std::fabs(static_cast<double>(actual[actual_offset + i]) -
                                            static_cast<double>(expected[expected_offset + i])));
  }
  return max_diff;
}

std::string CaptureErrorMessage(const std::function<void()>& fn) {
  try {
    fn();
  } catch (const uinfer::Error& error) {
    return error.what();
  }
  return {};
}

struct BackendCase {
  uinfer::Backend backend;
  int threads;
};

std::vector<BackendCase> AvailableBackendCases() {
  std::vector<BackendCase> cases{{uinfer::Backend::Ref, 1}, {uinfer::Backend::Ref, 4}};
  for (const uinfer::Backend backend :
       {uinfer::Backend::Neon, uinfer::Backend::Accelerate, uinfer::Backend::Avx2}) {
    if (uinfer::kernels_for(backend) != nullptr) {
      cases.push_back({backend, 4});
    }
  }
  return cases;
}

class Qwen2 : public ::testing::TestWithParam<BackendCase> {};

INSTANTIATE_TEST_SUITE_P(CompiledBackends, Qwen2, ::testing::ValuesIn(AvailableBackendCases()),
                         [](const ::testing::TestParamInfo<BackendCase>& info) {
                           return std::string(uinfer::backend_name(info.param.backend)) + "_t" +
                                  std::to_string(info.param.threads);
                         });

}  // namespace

TEST_P(Qwen2, TinyLogitsMatchGolden) {
  uinfer::test::TinyFixture fixture = uinfer::test::LoadTinyFixture();
  const int vocab = fixture.weights.config.vocab;
  const std::vector<float> golden = uinfer::test::LoadGoldenLogits();

  uinfer::LoadOptions options;
  options.backend = GetParam().backend;
  options.threads = GetParam().threads;
  options.max_seq = 512;
  std::unique_ptr<uinfer::Qwen2Model> model =
      uinfer::Qwen2Model::from_weights(std::move(fixture.weights), options);
  ASSERT_NE(model, nullptr);
  EXPECT_EQ(model->pool().size(), GetParam().threads);

  double max_diff = 0.0;
  double max_abs_golden = 0.0;
  for (size_t prompt = 0; prompt < fixture.prompts.size(); ++prompt) {
    const std::vector<int32_t>& ids = fixture.prompts[prompt];
    uinfer::KVCache cache(model->config(), 512);
    std::vector<float> logits(ids.size() * static_cast<size_t>(vocab));
    model->forward(ids, 0, cache, logits, true);
    EXPECT_EQ(cache.size(), static_cast<int>(ids.size()));
    const size_t expected_offset =
        static_cast<size_t>(fixture.offsets[prompt]) * static_cast<size_t>(vocab);
    for (size_t i = 0; i < logits.size(); ++i) {
      max_diff = std::max(max_diff, std::fabs(static_cast<double>(logits[i]) -
                                              static_cast<double>(golden[expected_offset + i])));
      max_abs_golden =
          std::max(max_abs_golden, std::fabs(static_cast<double>(golden[expected_offset + i])));
    }
  }
  std::printf(
      "[uinfer] Qwen2.TinyLogitsMatchGolden backend=%s threads=%d max|delta|=%.3e "
      "max|golden|=%.3e\n",
      uinfer::backend_name(GetParam().backend), GetParam().threads, max_diff, max_abs_golden);
  EXPECT_LE(max_diff, uinfer::thresholds::TINY_LOGITS_MAX_ABS);
}

TEST_P(Qwen2, LoadTinyFixtureMatchesGolden) {
  uinfer::test::TinyFixture fixture = uinfer::test::LoadTinyFixture();
  const int vocab = fixture.weights.config.vocab;
  const std::vector<float> golden = uinfer::test::LoadGoldenLogits();

  uinfer::LoadOptions options;
  options.backend = GetParam().backend;
  options.threads = GetParam().threads;
  options.max_seq = 512;
  std::unique_ptr<uinfer::Qwen2Model> model =
      uinfer::Qwen2Model::load(uinfer::test::TinyFixturePath(""), options);
  ASSERT_NE(model, nullptr);
  EXPECT_EQ(model->pool().size(), GetParam().threads);

  double max_diff = 0.0;
  for (size_t prompt = 0; prompt < fixture.prompts.size(); ++prompt) {
    const std::vector<int32_t>& ids = fixture.prompts[prompt];
    uinfer::KVCache cache(model->config(), 512);
    std::vector<float> logits(ids.size() * static_cast<size_t>(vocab));
    model->forward(ids, 0, cache, logits, true);
    const size_t expected_offset =
        static_cast<size_t>(fixture.offsets[prompt]) * static_cast<size_t>(vocab);
    max_diff = std::max(max_diff, MaxAbsDiff(logits, golden, 0, expected_offset, logits.size()));
  }
  std::printf("[uinfer] Qwen2.LoadTinyFixtureMatchesGolden backend=%s threads=%d max|delta|=%.3e\n",
              uinfer::backend_name(GetParam().backend), GetParam().threads, max_diff);
  EXPECT_LE(max_diff, uinfer::thresholds::TINY_LOGITS_MAX_ABS);
}

TEST(Qwen2, MissingTensorListed) {
  const std::filesystem::path dir =
      std::filesystem::path(UINFER_FIXTURES_DIR) / "model" / "missing-tensor";
  uinfer::LoadOptions options;
  options.max_seq = 512;
  const std::string message = CaptureErrorMessage([&] { uinfer::Qwen2Model::load(dir, options); });
  ASSERT_FALSE(message.empty());
  EXPECT_NE(message.find("missing tensors"), std::string::npos) << message;
  EXPECT_NE(message.find("model.layers.1.mlp.up_proj.weight"), std::string::npos) << message;
}

TEST(Qwen2, UnexpectedTensorListed) {
  const std::filesystem::path dir =
      std::filesystem::path(UINFER_FIXTURES_DIR) / "model" / "unexpected-tensor";
  uinfer::LoadOptions options;
  options.max_seq = 512;
  const std::string message = CaptureErrorMessage([&] { uinfer::Qwen2Model::load(dir, options); });
  ASSERT_FALSE(message.empty());
  EXPECT_NE(message.find("unexpected tensors"), std::string::npos) << message;
  EXPECT_NE(message.find("model.layers.0.extra.weight"), std::string::npos) << message;
}

TEST(Qwen2, TensorErrorsListEveryNameSorted) {
  const std::filesystem::path dir =
      std::filesystem::path(UINFER_FIXTURES_DIR) / "model" / "unexpected-tensor";
  uinfer::ModelConfig config = uinfer::ModelConfig::from_json(dir / "config.json");
  config.n_layers = 3;
  uinfer::SafetensorsFile file = uinfer::SafetensorsFile::open(dir / "model.safetensors");
  const std::string message =
      CaptureErrorMessage([&] { uinfer::Weights::from_safetensors(file, config, false); });
  ASSERT_FALSE(message.empty());
  EXPECT_NE(message.find("model.layers.2.input_layernorm.weight"), std::string::npos) << message;
  EXPECT_NE(message.find("model.layers.2.mlp.down_proj.weight"), std::string::npos) << message;
  EXPECT_NE(message.find("model.layers.0.extra.weight"), std::string::npos) << message;
  const size_t first = message.find("model.layers.2.input_layernorm.weight");
  const size_t second = message.find("model.layers.2.mlp.down_proj.weight");
  EXPECT_LT(first, second) << message;
}

TEST(Qwen2, LoadRejectsUnavailableBackend) {
  for (const uinfer::Backend backend :
       {uinfer::Backend::Neon, uinfer::Backend::Accelerate, uinfer::Backend::Avx2}) {
    if (uinfer::kernels_for(backend) != nullptr) {
      continue;
    }
    uinfer::LoadOptions options;
    options.backend = backend;
    options.max_seq = 512;
    const std::string message = CaptureErrorMessage(
        [&] { uinfer::Qwen2Model::load(uinfer::test::TinyFixturePath(""), options); });
    ASSERT_FALSE(message.empty());
    EXPECT_NE(message.find(uinfer::backend_name(backend)), std::string::npos) << message;
    return;
  }
  GTEST_SKIP() << "every backend is available in this build";
}

TEST(Qwen2, LoadRejectsBadOptions) {
  uinfer::LoadOptions options;
  options.threads = -1;
  options.max_seq = 512;
  EXPECT_THROW(uinfer::Qwen2Model::load(uinfer::test::TinyFixturePath(""), options), uinfer::Error);

  options = uinfer::LoadOptions{};
  options.max_seq = 0;
  EXPECT_THROW(uinfer::Qwen2Model::load(uinfer::test::TinyFixturePath(""), options), uinfer::Error);

  options = uinfer::LoadOptions{};
  EXPECT_THROW(uinfer::Qwen2Model::load(uinfer::test::TinyFixturePath("does-not-exist"), options),
               uinfer::Error);
}

TEST(KVCache, IncrementalDecodeMatchesFullSequence) {
  uinfer::test::TinyFixture fixture = uinfer::test::LoadTinyFixture();
  const int vocab = fixture.weights.config.vocab;
  const std::vector<int32_t> ids(fixture.prompts[1].begin(), fixture.prompts[1].begin() + 32);

  uinfer::LoadOptions options;
  options.backend = uinfer::Backend::Ref;
  options.threads = 1;
  options.max_seq = 512;
  std::unique_ptr<uinfer::Qwen2Model> model =
      uinfer::Qwen2Model::from_weights(std::move(fixture.weights), options);

  uinfer::KVCache one_shot_cache(model->config(), 512);
  std::vector<float> one_shot(ids.size() * static_cast<size_t>(vocab));
  model->forward(ids, 0, one_shot_cache, one_shot, true);

  uinfer::KVCache incremental_cache(model->config(), 512);
  std::vector<float> step(static_cast<size_t>(vocab));
  model->forward(std::span<const int32_t>(ids.data(), 10), 0, incremental_cache, step, false);
  EXPECT_EQ(incremental_cache.size(), 10);

  double max_diff = 0.0;
  for (int pos = 10; pos < 32; ++pos) {
    model->forward(std::span<const int32_t>(ids.data() + pos, 1), pos, incremental_cache, step,
                   false);
    EXPECT_EQ(incremental_cache.size(), pos + 1);
    const size_t expected_offset = static_cast<size_t>(pos) * static_cast<size_t>(vocab);
    for (int k = 0; k < vocab; ++k) {
      const double expected =
          static_cast<double>(one_shot[expected_offset + static_cast<size_t>(k)]);
      const double diff = std::fabs(static_cast<double>(step[static_cast<size_t>(k)]) - expected);
      max_diff = std::max(max_diff, diff);
      EXPECT_LE(diff, uinfer::thresholds::KV_INCREMENTAL_TINY_REL_TOL *
                          std::max(1.0, std::fabs(expected)))
          << "pos " << pos << " element " << k;
    }
  }
  std::printf("[uinfer] KVCache.IncrementalDecodeMatchesFullSequence max|delta|=%.3e\n", max_diff);
}

TEST(Qwen2, TinyHiddenStatesMatch) {
  uinfer::test::TinyFixture fixture = uinfer::test::LoadTinyFixture();
  const uinfer::ModelConfig config = fixture.weights.config;
  const std::vector<float> golden = uinfer::test::LoadGoldenHidden();
  const int hidden = config.hidden;
  const int64_t total = fixture.total_positions();

  uinfer::LoadOptions options;
  options.backend = uinfer::Backend::Ref;
  options.threads = 1;
  options.max_seq = 512;
  std::shared_ptr<uinfer::detail::ForwardState> state =
      uinfer::detail::BuildForwardState(std::move(fixture.weights), options);

  double max_diff = 0.0;
  for (size_t prompt = 0; prompt < fixture.prompts.size(); ++prompt) {
    const std::vector<int32_t>& ids = fixture.prompts[prompt];
    const int64_t length = static_cast<int64_t>(ids.size());
    const int64_t offset = fixture.offsets[prompt];
    uinfer::KVCache cache(config, 512);
    std::vector<float> logits(ids.size() * static_cast<size_t>(config.vocab));
    std::vector<float> captured;
    uinfer::detail::RunForward(*state, ids, 0, cache, logits, true, &captured);
    ASSERT_EQ(captured.size(), static_cast<size_t>((config.n_layers + 1) * length * hidden));
    for (int layer = 0; layer <= config.n_layers; ++layer) {
      for (int64_t i = 0; i < length; ++i) {
        const size_t captured_offset =
            static_cast<size_t>((static_cast<int64_t>(layer) * length + i) * hidden);
        const size_t golden_offset =
            static_cast<size_t>((static_cast<int64_t>(layer) * total + offset + i) * hidden);
        max_diff = std::max(max_diff, MaxAbsDiff(captured, golden, captured_offset, golden_offset,
                                                 static_cast<size_t>(hidden)));
      }
    }
  }
  std::printf("[uinfer] Qwen2.TinyHiddenStatesMatch max|delta|=%.3e\n", max_diff);
  EXPECT_LE(max_diff, uinfer::thresholds::TINY_HIDDEN_MAX_ABS);
}

TEST(Qwen2, TinyGreedyMatchesGolden) {
  uinfer::test::TinyFixture fixture = uinfer::test::LoadTinyFixture();
  const int vocab = fixture.weights.config.vocab;

  uinfer::LoadOptions options;
  options.backend = uinfer::Backend::Ref;
  options.threads = 1;
  options.max_seq = 512;
  std::unique_ptr<uinfer::Qwen2Model> model =
      uinfer::Qwen2Model::from_weights(std::move(fixture.weights), options);

  for (size_t prompt = 0; prompt < fixture.prompts.size(); ++prompt) {
    const std::vector<int32_t>& ids = fixture.prompts[prompt];
    uinfer::KVCache cache(model->config(), 512);
    std::vector<float> logits(static_cast<size_t>(vocab));
    model->forward(ids, 0, cache, logits, false);
    for (size_t step = 0; step < fixture.greedy[prompt].size(); ++step) {
      const int32_t next = Argmax(logits);
      EXPECT_EQ(next, fixture.greedy[prompt][step]) << "prompt " << prompt << " step " << step;
      model->forward(std::span<const int32_t>(&next, 1), static_cast<int>(ids.size() + step), cache,
                     logits, false);
    }
  }
}

TEST(Qwen2, QkvBiasApplied) {
  uinfer::test::TinyFixture fixture = uinfer::test::LoadTinyFixture();
  const int vocab = fixture.weights.config.vocab;
  const std::vector<float> golden = uinfer::test::LoadGoldenLogits();
  const std::vector<int32_t>& ids = fixture.prompts[0];
  const size_t count = ids.size() * static_cast<size_t>(vocab);

  uinfer::LoadOptions options;
  options.backend = uinfer::Backend::Ref;
  options.threads = 1;
  options.max_seq = 512;

  std::unique_ptr<uinfer::Qwen2Model> with_bias =
      uinfer::Qwen2Model::from_weights(fixture.weights, options);
  uinfer::KVCache cache_with_bias(with_bias->config(), 512);
  std::vector<float> logits_with_bias(count);
  with_bias->forward(ids, 0, cache_with_bias, logits_with_bias, true);
  const double with_bias_diff = MaxAbsDiff(logits_with_bias, golden, 0, 0, count);
  EXPECT_LE(with_bias_diff, uinfer::thresholds::TINY_LOGITS_MAX_ABS);

  for (uinfer::LayerWeights& layer : fixture.weights.layers) {
    std::fill(layer.bq.begin(), layer.bq.end(), 0.0f);
    std::fill(layer.bk.begin(), layer.bk.end(), 0.0f);
    std::fill(layer.bv.begin(), layer.bv.end(), 0.0f);
  }
  std::unique_ptr<uinfer::Qwen2Model> without_bias =
      uinfer::Qwen2Model::from_weights(std::move(fixture.weights), options);
  uinfer::KVCache cache_without_bias(without_bias->config(), 512);
  std::vector<float> logits_without_bias(count);
  without_bias->forward(ids, 0, cache_without_bias, logits_without_bias, true);
  const double without_bias_diff = MaxAbsDiff(logits_without_bias, golden, 0, 0, count);
  std::printf("[uinfer] Qwen2.QkvBiasApplied with=%.3e without=%.3e\n", with_bias_diff,
              without_bias_diff);
  EXPECT_GT(without_bias_diff, uinfer::thresholds::TINY_LOGITS_MAX_ABS);
}

TEST(Qwen2, TiedEmbeddingLmHead) {
  uinfer::test::TinyFixture fixture = uinfer::test::LoadTinyFixture();
  const uinfer::ModelConfig config = fixture.weights.config;
  ASSERT_TRUE(config.tied_embeddings);
  const std::vector<float> embed = fixture.weights.embed;
  ASSERT_EQ(embed.size(), static_cast<size_t>(config.vocab) * config.hidden);

  uinfer::LoadOptions options;
  options.backend = uinfer::Backend::Ref;
  options.threads = 1;
  options.max_seq = 512;
  std::shared_ptr<uinfer::detail::ForwardState> state =
      uinfer::detail::BuildForwardState(std::move(fixture.weights), options);

  const std::vector<int32_t>& ids = fixture.prompts[0];
  uinfer::KVCache cache(config, 512);
  std::vector<float> logits(ids.size() * static_cast<size_t>(config.vocab));
  std::vector<float> captured;
  uinfer::detail::RunForward(*state, ids, 0, cache, logits, true, &captured);

  const uinfer::KernelTable* ref = uinfer::kernels_for(uinfer::Backend::Ref);
  ASSERT_NE(ref, nullptr);
  uinfer::ThreadPool pool(1);
  const size_t block = static_cast<size_t>(ids.size()) * config.hidden;
  std::vector<float> expected(static_cast<size_t>(config.vocab));
  double max_diff = 0.0;
  for (size_t i = 0; i < ids.size(); ++i) {
    const float* final_hidden =
        captured.data() + static_cast<size_t>(config.n_layers) * block + i * config.hidden;
    ref->gemv_f32(embed.data(), final_hidden, nullptr, expected.data(), config.vocab, config.hidden,
                  pool);
    max_diff = std::max(max_diff, MaxAbsDiff(logits, expected, i * config.vocab, 0,
                                             static_cast<size_t>(config.vocab)));
  }
  std::printf("[uinfer] Qwen2.TiedEmbeddingLmHead max|delta|=%.3e\n", max_diff);
  EXPECT_LE(max_diff, 1e-6);
}

TEST(Qwen2, RejectsInvalidWeightsAndOptions) {
  uinfer::test::TinyFixture fixture = uinfer::test::LoadTinyFixture();

  uinfer::LoadOptions options;
  options.backend = uinfer::Backend::Ref;
  options.max_seq = 512;

  uinfer::Weights broken = fixture.weights;
  broken.embed.pop_back();
  EXPECT_THROW(uinfer::Qwen2Model::from_weights(std::move(broken), options), uinfer::Error);

  broken = fixture.weights;
  broken.layers[0].wq.pop_back();
  EXPECT_THROW(uinfer::Qwen2Model::from_weights(std::move(broken), options), uinfer::Error);

  uinfer::LoadOptions bad = options;
  bad.threads = -1;
  EXPECT_THROW(uinfer::Qwen2Model::from_weights(fixture.weights, bad), uinfer::Error);

  bad = options;
  bad.max_seq = 0;
  EXPECT_THROW(uinfer::Qwen2Model::from_weights(fixture.weights, bad), uinfer::Error);

  bad = options;
  bad.quant = uinfer::LoadOptions::Quant::Int8;
  EXPECT_THROW(uinfer::Qwen2Model::from_weights(fixture.weights, bad), uinfer::Error);

  uinfer::Weights q8 = fixture.weights;
  q8.is_q8 = true;
  EXPECT_THROW(uinfer::Qwen2Model::from_weights(std::move(q8), options), uinfer::Error);

  uinfer::Weights empty;
  EXPECT_THROW(uinfer::Qwen2Model::from_weights(std::move(empty), options), uinfer::Error);

  std::unique_ptr<uinfer::Qwen2Model> model =
      uinfer::Qwen2Model::from_weights(std::move(fixture.weights), options);
  uinfer::KVCache cache(model->config(), 512);
  std::vector<float> logits(static_cast<size_t>(model->config().vocab));
  const std::vector<int32_t> ids = {0};
  EXPECT_THROW(model->forward({}, 0, cache, logits, false), uinfer::Error);
  EXPECT_THROW(model->forward(ids, -1, cache, logits, false), uinfer::Error);
  EXPECT_THROW(model->forward(ids, 512, cache, logits, false), uinfer::Error);
  EXPECT_THROW(model->forward(std::vector<int32_t>{999}, 0, cache, logits, false), uinfer::Error);
  std::vector<float> short_logits(7);
  EXPECT_THROW(model->forward(ids, 0, cache, short_logits, false), uinfer::Error);
}
