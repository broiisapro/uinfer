#include <uinfer/model.h>

#include <gtest/gtest.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include <uinfer/error.h>
#include <uinfer/kernels.h>
#include <uinfer/kv_cache.h>
#include <uinfer/safetensors.h>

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

void ExpectQ8Equal(const uinfer::Q8Matrix& expected, const uinfer::Q8Matrix& actual,
                   const std::string& name) {
  EXPECT_EQ(actual.rows, expected.rows) << name;
  EXPECT_EQ(actual.cols, expected.cols) << name;
  EXPECT_EQ(actual.group, expected.group) << name;
  EXPECT_TRUE(actual.scale == expected.scale) << name;
  EXPECT_TRUE(actual.q == expected.q) << name;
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

// The tiny checkpoint after `edit` changed its header and data.
template <typename Edit>
std::filesystem::path WriteEditedCheckpoint(const std::filesystem::path& folder, Edit&& edit) {
  std::ifstream input(uinfer::test::TinyFixturePath("model.safetensors"), std::ios::binary);
  uint64_t size = 0;
  input.read(reinterpret_cast<char*>(&size), sizeof(size));
  std::string text(size, ' ');
  input.read(text.data(), static_cast<std::streamsize>(size));
  std::string data{std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
  nlohmann::json header = nlohmann::json::parse(text);
  edit(header, data);
  text = header.dump();
  text.resize((text.size() + 7) / 8 * 8, ' ');
  size = text.size();
  std::filesystem::create_directories(folder);
  const std::filesystem::path path = folder / "model.safetensors";
  std::ofstream output(path, std::ios::binary);
  output.write(reinterpret_cast<const char*>(&size), sizeof(size));
  output << text << data;
  return path;
}

class EditedCheckpoint : public testing::Test {
 protected:
  void SetUp() override {
    std::string pattern =
        (std::filesystem::temp_directory_path() / "uinfer_edited_XXXXXX").string();
    ASSERT_NE(::mkdtemp(pattern.data()), nullptr);
    folder_ = pattern;
  }
  void TearDown() override {
    std::error_code ignored;
    std::filesystem::remove_all(folder_, ignored);
  }
  std::filesystem::path folder_;
  uinfer::ModelConfig config_ =
      uinfer::ModelConfig::from_json(uinfer::test::TinyFixturePath("config.json"));
};

TEST_F(EditedCheckpoint, SeparateOutputMatrixIsNotTheEmbedding) {
  std::vector<float> head(static_cast<size_t>(config_.vocab) * config_.hidden);
  for (size_t i = 0; i < head.size(); ++i) {
    head[i] = 0.001f * static_cast<float>(i % 997);
  }
  const auto path = WriteEditedCheckpoint(folder_, [&](nlohmann::json& header, std::string& data) {
    const size_t begin = data.size();
    data.append(reinterpret_cast<const char*>(head.data()), head.size() * sizeof(float));
    header["lm_head.weight"] = {{"dtype", "F32"},
                                {"shape", {config_.vocab, config_.hidden}},
                                {"data_offsets", {begin, data.size()}}};
  });
  const uinfer::SafetensorsFile file = uinfer::SafetensorsFile::open(path);
  config_.tied_embeddings = false;
  EXPECT_EQ(uinfer::Weights::from_safetensors(file, config_, false).embed, head);
  // With one matrix for both, the second one is a mistake.
  config_.tied_embeddings = true;
  EXPECT_THROW(uinfer::Weights::from_safetensors(file, config_, false), uinfer::Error);
}

TEST_F(EditedCheckpoint, TensorsOfAnotherShapeAreNamed) {
  for (const std::string name : {"model.layers.1.mlp.up_proj.weight", "model.norm.weight"}) {
    const auto path = WriteEditedCheckpoint(folder_, [&](nlohmann::json& header, std::string&) {
      nlohmann::json& shape = header.at(name).at("shape");
      // As many elements as before, so that only the shape is wrong.
      shape = shape.size() == 2 ? nlohmann::json{shape[1], shape[0]} : nlohmann::json{1, shape[0]};
    });
    const uinfer::SafetensorsFile file = uinfer::SafetensorsFile::open(path);
    for (const bool quantize : {false, true}) {
      const std::string message =
          CaptureErrorMessage([&] { uinfer::Weights::from_safetensors(file, config_, quantize); });
      EXPECT_NE(message.find("'" + name + "' has shape"), std::string::npos) << message;
    }
  }
}

// Both would read or write past the end of a buffer.
TEST(Qwen2, ForwardRefusesPositionsAndCachesItHasNoRoomFor) {
  uinfer::LoadOptions options;
  options.backend = uinfer::Backend::Ref;
  options.threads = 1;
  const auto model = uinfer::Qwen2Model::load(uinfer::test::TinyFixturePath(""), options);
  const uinfer::ModelConfig& config = model->config();
  std::vector<float> logits(static_cast<size_t>(config.vocab));
  const std::vector<int32_t> tokens = {1, 2, 3};
  uinfer::KVCache longer(config, config.max_pos + 8);
  longer.set_size(config.max_pos - 2);
  EXPECT_THROW(model->forward(tokens, longer.size(), longer, logits), uinfer::Error);
  EXPECT_EQ(longer.size(), config.max_pos - 2);
  EXPECT_NO_THROW(model->forward(std::span(tokens).first(2), config.max_pos - 2, longer, logits));

  for (int uinfer::ModelConfig::* field :
       {&uinfer::ModelConfig::n_layers, &uinfer::ModelConfig::n_kv_heads,
        &uinfer::ModelConfig::head_dim}) {
    uinfer::ModelConfig other = config;
    other.*field /= 2;
    uinfer::KVCache cache(other, 16);
    EXPECT_THROW(model->forward(tokens, 0, cache, logits), uinfer::Error);
    EXPECT_EQ(cache.size(), 0);
  }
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

TEST(Qwen2, Int8LoadMatchesInMemoryQuantize) {
  const std::filesystem::path dir = uinfer::test::TinyFixturePath("");
  uinfer::SafetensorsFile file = uinfer::SafetensorsFile::open(dir / "model.safetensors");
  const uinfer::ModelConfig config = uinfer::ModelConfig::from_json(dir / "config.json");
  uinfer::Weights f32 = uinfer::Weights::from_safetensors(file, config, false);
  uinfer::Weights loaded = uinfer::Weights::from_safetensors(file, config, true);
  ASSERT_TRUE(loaded.is_q8);
  ASSERT_TRUE(loaded.embed.empty());
  ASSERT_TRUE(loaded.layers[0].wq.empty());
  EXPECT_FALSE(loaded.layers[0].bq.empty());
  EXPECT_FALSE(loaded.final_norm.empty());

  f32.quantize_q8();
  ASSERT_TRUE(f32.is_q8);
  ASSERT_TRUE(f32.embed.empty());
  ExpectQ8Equal(f32.q_embed, loaded.q_embed, "embed");
  ASSERT_EQ(f32.layers.size(), loaded.layers.size());
  for (size_t layer = 0; layer < f32.layers.size(); ++layer) {
    const std::string prefix = "layer " + std::to_string(layer) + " ";
    const uinfer::LayerWeights& expected = f32.layers[layer];
    const uinfer::LayerWeights& actual = loaded.layers[layer];
    ExpectQ8Equal(expected.q_wq, actual.q_wq, prefix + "q");
    ExpectQ8Equal(expected.q_wk, actual.q_wk, prefix + "k");
    ExpectQ8Equal(expected.q_wv, actual.q_wv, prefix + "v");
    ExpectQ8Equal(expected.q_wo, actual.q_wo, prefix + "o");
    ExpectQ8Equal(expected.q_gate, actual.q_gate, prefix + "gate");
    ExpectQ8Equal(expected.q_up, actual.q_up, prefix + "up");
    ExpectQ8Equal(expected.q_down, actual.q_down, prefix + "down");
    EXPECT_TRUE(expected.attn_norm == actual.attn_norm) << prefix;
    EXPECT_TRUE(expected.bq == actual.bq) << prefix;
  }
}

TEST(Qwen2, Int8TinyCloseToF32) {
  const std::filesystem::path dir = uinfer::test::TinyFixturePath("");
  const uinfer::test::TinyFixture fixture = uinfer::test::LoadTinyFixture();
  const int vocab = fixture.weights.config.vocab;

  uinfer::LoadOptions f32_options;
  f32_options.backend = uinfer::Backend::Ref;
  f32_options.threads = 1;
  f32_options.max_seq = 512;
  uinfer::LoadOptions int8_options = f32_options;
  int8_options.quant = uinfer::LoadOptions::Quant::Int8;

  std::unique_ptr<uinfer::Qwen2Model> f32_model = uinfer::Qwen2Model::load(dir, f32_options);
  std::unique_ptr<uinfer::Qwen2Model> int8_model = uinfer::Qwen2Model::load(dir, int8_options);

  int64_t agree = 0;
  int64_t total = 0;
  double max_diff = 0.0;
  for (const std::vector<int32_t>& ids : fixture.prompts) {
    uinfer::KVCache f32_cache(f32_model->config(), 512);
    uinfer::KVCache int8_cache(int8_model->config(), 512);
    std::vector<float> f32_logits(ids.size() * static_cast<size_t>(vocab));
    std::vector<float> int8_logits(ids.size() * static_cast<size_t>(vocab));
    f32_model->forward(ids, 0, f32_cache, f32_logits, true);
    int8_model->forward(ids, 0, int8_cache, int8_logits, true);
    for (size_t position = 0; position < ids.size(); ++position) {
      const size_t offset = position * static_cast<size_t>(vocab);
      const auto f32_row = std::span<const float>(f32_logits).subspan(offset, vocab);
      const auto int8_row = std::span<const float>(int8_logits).subspan(offset, vocab);
      agree += Argmax(std::vector<float>(f32_row.begin(), f32_row.end())) ==
               Argmax(std::vector<float>(int8_row.begin(), int8_row.end()));
      ++total;
      for (int k = 0; k < vocab; ++k) {
        max_diff = std::max(max_diff, std::fabs(static_cast<double>(int8_row[k]) -
                                                static_cast<double>(f32_row[k])));
      }
    }
  }
  const double agreement = 100.0 * static_cast<double>(agree) / static_cast<double>(total);
  std::printf("[uinfer] Qwen2.Int8TinyCloseToF32 max|delta|=%.3e top1_vs_f32=%.2f%%\n", max_diff,
              agreement);
  EXPECT_GE(agreement, uinfer::thresholds::INT8_TOP1_VS_F32_PCT);
}

TEST(Qwen2, Int8ForwardSameAcrossBackends) {
  std::vector<uinfer::Backend> backends{uinfer::Backend::Ref};
  for (const uinfer::Backend backend : {uinfer::Backend::Neon, uinfer::Backend::Avx2}) {
    const uinfer::KernelTable* table = uinfer::kernels_for(backend);
    if (table != nullptr && table->gemv_q8 != nullptr && table->gemm_q8 != nullptr) {
      backends.push_back(backend);
    }
  }
  if (backends.size() < 2) {
    GTEST_SKIP() << "no second backend with q8 kernels";
  }

  const std::filesystem::path dir = uinfer::test::TinyFixturePath("");
  const uinfer::test::TinyFixture fixture = uinfer::test::LoadTinyFixture();
  const int vocab = fixture.weights.config.vocab;

  uinfer::LoadOptions reference_options;
  reference_options.backend = uinfer::Backend::Ref;
  reference_options.quant = uinfer::LoadOptions::Quant::Int8;
  reference_options.threads = 1;
  reference_options.max_seq = 512;
  std::unique_ptr<uinfer::Qwen2Model> reference = uinfer::Qwen2Model::load(dir, reference_options);

  for (const uinfer::Backend backend : backends) {
    if (backend == uinfer::Backend::Ref) {
      continue;
    }
    uinfer::LoadOptions options = reference_options;
    options.backend = backend;
    std::unique_ptr<uinfer::Qwen2Model> model = uinfer::Qwen2Model::load(dir, options);
    double max_scaled_diff = 0.0;
    double worst_abs_diff = 0.0;
    for (const std::vector<int32_t>& ids : fixture.prompts) {
      uinfer::KVCache reference_cache(reference->config(), 512);
      uinfer::KVCache cache(model->config(), 512);
      std::vector<float> expected(ids.size() * static_cast<size_t>(vocab));
      std::vector<float> actual(ids.size() * static_cast<size_t>(vocab));
      reference->forward(ids, 0, reference_cache, expected, true);
      model->forward(ids, 0, cache, actual, true);
      for (size_t i = 0; i < expected.size(); ++i) {
        const double diff =
            std::fabs(static_cast<double>(actual[i]) - static_cast<double>(expected[i]));
        const double scale = std::max(1.0, std::fabs(static_cast<double>(expected[i])));
        max_scaled_diff = std::max(max_scaled_diff, diff / scale);
        worst_abs_diff = std::max(worst_abs_diff, diff);
      }
    }
    std::printf(
        "[uinfer] Qwen2.Int8ForwardSameAcrossBackends ref_vs_%s max_abs=%.3e "
        "max_rel=%.3e\n",
        uinfer::backend_name(backend), worst_abs_diff, max_scaled_diff);
    EXPECT_LE(max_scaled_diff, uinfer::thresholds::INT8_KERNEL_REL_TOL);
  }
}

TEST(Qwen2, RejectsAccelerateInt8) {
  const uinfer::KernelTable* accelerate = uinfer::kernels_for(uinfer::Backend::Accelerate);
  if (accelerate == nullptr || (accelerate->gemv_q8 != nullptr && accelerate->gemm_q8 != nullptr)) {
    GTEST_SKIP() << "accelerate is unavailable or has q8 kernels";
  }
  uinfer::LoadOptions options;
  options.backend = uinfer::Backend::Accelerate;
  options.quant = uinfer::LoadOptions::Quant::Int8;
  options.max_seq = 512;
  const std::string message = CaptureErrorMessage(
      [&] { uinfer::Qwen2Model::load(uinfer::test::TinyFixturePath(""), options); });
  ASSERT_FALSE(message.empty());
  EXPECT_NE(message.find("accelerate"), std::string::npos) << message;
  EXPECT_NE(message.find("int8"), std::string::npos) << message;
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

  uinfer::LoadOptions int8 = options;
  int8.quant = uinfer::LoadOptions::Quant::Int8;
  EXPECT_NE(uinfer::Qwen2Model::from_weights(fixture.weights, int8), nullptr);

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
