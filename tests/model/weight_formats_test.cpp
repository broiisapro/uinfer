// Every weight format through the loader and the forward pass. The reference
// kernels compute with the dequantized weights, so each format must agree, up to
// f32 rounding, with an f32 model that holds those weights.

#include <uinfer/model.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <limits>
#include <memory>
#include <random>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include <uinfer/error.h>
#include <uinfer/kernels.h>
#include <uinfer/kv_cache.h>
#include <uinfer/quant.h>

#include "../../src/model/weight_format.h"
#include "../../src/model/weight_matrix.h"
#include "fixture.h"

namespace {

using Quant = uinfer::LoadOptions::Quant;
using uinfer::detail::MatrixSlot;

constexpr int kPrompt = 21;

std::vector<float> Random(std::mt19937& generator, int64_t count, float scale) {
  std::normal_distribution<float> normal(0.0f, scale);
  std::vector<float> values(static_cast<size_t>(count));
  for (float& value : values) {
    value = normal(generator);
  }
  return values;
}

// A random model whose matrices all have a multiple of 128 columns, which the
// tiny fixture (64 wide) does not.
uinfer::Weights WideWeights() {
  std::mt19937 generator(20240607);
  uinfer::Weights weights;
  uinfer::ModelConfig& config = weights.config;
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
  *uinfer::detail::EmbeddingSlot(weights).f32 = Random(generator, 97 * 128, 0.5f);
  weights.final_norm.assign(128, 1.0f);
  for (int layer = 0; layer < 2; ++layer) {
    uinfer::LayerWeights& lw = weights.layers[static_cast<size_t>(layer)];
    lw.attn_norm.assign(128, 1.0f);
    lw.mlp_norm.assign(128, 0.9f);
    lw.bq = Random(generator, 128, 0.1f);
    lw.bk = Random(generator, 64, 0.1f);
    lw.bv = Random(generator, 64, 0.1f);
    for (const MatrixSlot& slot : uinfer::detail::LayerSlots(weights, layer)) {
      *slot.f32 = Random(generator, static_cast<int64_t>(slot.rows) * slot.cols, 0.08f);
    }
  }
  return weights;
}

std::vector<MatrixSlot> AllSlots(uinfer::Weights& weights) {
  std::vector<MatrixSlot> slots = {uinfer::detail::EmbeddingSlot(weights)};
  for (int layer = 0; layer < weights.config.n_layers; ++layer) {
    for (MatrixSlot& slot : uinfer::detail::LayerSlots(weights, layer)) {
      slots.push_back(std::move(slot));
    }
  }
  return slots;
}

// The f32 weights that `weights` stands for once stored as `quant`.
uinfer::Weights Dequantized(uinfer::Weights weights, Quant quant) {
  uinfer::Weights stored = weights;
  uinfer::detail::ConvertWeights(stored, quant);
  const std::vector<MatrixSlot> from = AllSlots(stored);
  const std::vector<MatrixSlot> to = AllSlots(weights);
  for (size_t i = 0; i < from.size(); ++i) {
    const size_t cols = static_cast<size_t>(from[i].cols);
    for (int row = 0; row < from[i].rows; ++row) {
      float* out = to[i].f32->data() + static_cast<size_t>(row) * cols;
      if (quant == Quant::Bf16) {
        uinfer::bf16_to_f32(from[i].bf16->w.data() + static_cast<size_t>(row) * cols, out, cols);
      } else if (!from[i].q4->q.empty()) {  // The embedding of Int4Rtn is int8.
        uinfer::dequantize_row_q4(from[i].q4->view(), row, out);
      } else {
        uinfer::dequantize_row_q8(from[i].q8->view(), row, out);
      }
    }
  }
  return weights;
}

struct Logits {
  std::vector<float> prompt;
  std::vector<float> step;
};

Logits LogitsOf(uinfer::Weights weights, Quant quant, int threads = 1) {
  uinfer::LoadOptions options;
  options.backend = uinfer::Backend::Ref;
  options.quant = quant;
  options.threads = threads;
  const auto model = uinfer::Qwen2Model::from_weights(std::move(weights), options);
  const int vocab = model->config().vocab;
  std::vector<int32_t> tokens(kPrompt);
  for (int i = 0; i < kPrompt; ++i) {
    tokens[static_cast<size_t>(i)] = (i * 29 + 3) % vocab;
  }
  uinfer::KVCache cache(model->config(), kPrompt + 1);
  Logits logits;
  logits.prompt.resize(static_cast<size_t>(kPrompt) * vocab);
  logits.step.resize(static_cast<size_t>(vocab));
  model->forward(tokens, 0, cache, logits.prompt, true);
  model->forward(std::span<const int32_t>(tokens).first(1), kPrompt, cache, logits.step);
  return logits;
}

bool SameBits(const std::vector<float>& a, const std::vector<float>& b) {
  return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

bool SameBits(const Logits& a, const Logits& b) {
  return SameBits(a.prompt, b.prompt) && SameBits(a.step, b.step);
}

double RelativeError(const std::vector<float>& actual, const std::vector<float>& expected) {
  double difference = 0.0;
  double norm = 0.0;
  for (size_t i = 0; i < expected.size(); ++i) {
    difference += std::pow(static_cast<double>(actual[i]) - expected[i], 2);
    norm += std::pow(static_cast<double>(expected[i]), 2);
  }
  return std::sqrt(difference / norm);
}

template <class F>
std::string ErrorOf(F&& call) {
  try {
    call();
  } catch (const uinfer::Error& error) {
    return error.what();
  }
  return {};
}

const Quant kComputed[] = {Quant::Int8,     Quant::Int8Dot, Quant::Int8G32, Quant::Int8G64,
                           Quant::Int8G128, Quant::Bf16,    Quant::Int4Rtn};

}  // namespace

TEST(WeightFormats, MatchTheF32ModelWithTheirDequantizedWeights) {
  // Rounding only: a compiler may fuse the multiply and add in one reference
  // loop and not in another, so the last bits can differ.
  constexpr double kRounding = 1e-5;
  const uinfer::Weights wide = WideWeights();
  const Logits original = LogitsOf(wide, Quant::F32);
  for (const Quant quant : kComputed) {
    if (quant == Quant::Int8Dot) {
      continue;  // Rounds the activations too; see the next test.
    }
    const Logits stored = LogitsOf(wide, quant);
    const Logits expected = LogitsOf(Dequantized(wide, quant), Quant::F32);
    EXPECT_LE(RelativeError(stored.prompt, expected.prompt), kRounding)
        << uinfer::quant_name(quant);
    EXPECT_LE(RelativeError(stored.step, expected.step), kRounding) << uinfer::quant_name(quant);
    // Shows that the limit can tell the formats' own rounding apart.
    EXPECT_GT(RelativeError(stored.prompt, original.prompt), 100 * kRounding)
        << uinfer::quant_name(quant);
  }
}

TEST(WeightFormats, ErrorAgainstF32StaysWithinTheFormatsLimit) {
  // Relative error of all logits against the f32 model, for random weights. The
  // limits are about twice what the reference kernels give.
  const uinfer::Weights wide = WideWeights();
  const Logits f32 = LogitsOf(wide, Quant::F32);
  const std::pair<Quant, double> limits[] = {
      {Quant::Int8, 0.03},    {Quant::Int8Dot, 0.05},  {Quant::Int8G32, 0.03},
      {Quant::Int8G64, 0.03}, {Quant::Int8G128, 0.03}, {Quant::Bf16, 0.01},
      {Quant::Int4Rtn, 0.6},
  };
  for (const auto& [quant, limit] : limits) {
    const Logits logits = LogitsOf(wide, quant);
    const double error =
        std::max(RelativeError(logits.prompt, f32.prompt), RelativeError(logits.step, f32.step));
    std::printf("[uinfer] WeightFormats %s relative_error=%.5f\n", uinfer::quant_name(quant),
                error);
    EXPECT_GT(error, 0.0) << uinfer::quant_name(quant);
    EXPECT_LE(error, limit) << uinfer::quant_name(quant);
  }
}

TEST(WeightFormats, IdenticalForOneAndFourThreads) {
  const uinfer::Weights wide = WideWeights();
  for (const Quant quant : kComputed) {
    EXPECT_TRUE(SameBits(LogitsOf(wide, quant, 1), LogitsOf(wide, quant, 4)))
        << uinfer::quant_name(quant);
  }
}

// One token at a time uses the matrix-vector kernels and its own rounding of
// each input row; it must agree with the whole prompt at once.
TEST(WeightFormats, OneTokenAtATimeMatchesTheWholePrompt) {
  for (const Quant quant : kComputed) {
    uinfer::LoadOptions options;
    options.backend = uinfer::Backend::Ref;
    options.quant = quant;
    options.threads = 1;
    const auto model = uinfer::Qwen2Model::from_weights(WideWeights(), options);
    const size_t vocab = static_cast<size_t>(model->config().vocab);
    const std::vector<int32_t> tokens = {5, 80, 13, 13, 42, 7, 0, 96, 31};
    uinfer::KVCache whole(model->config(), 16);
    uinfer::KVCache single(model->config(), 16);
    std::vector<float> expected(tokens.size() * vocab);
    model->forward(tokens, 0, whole, expected, true);
    for (size_t i = 0; i < tokens.size(); ++i) {
      std::vector<float> logits(vocab);
      model->forward(std::span<const int32_t>(tokens).subspan(i, 1), static_cast<int>(i), single,
                     logits);
      const std::vector<float> row(expected.begin() + static_cast<std::ptrdiff_t>(i * vocab),
                                   expected.begin() + static_cast<std::ptrdiff_t>((i + 1) * vocab));
      EXPECT_TRUE(SameBits(logits, row)) << uinfer::quant_name(quant) << " token " << i;
    }
  }
}

// The loader converts blocks of rows from the file; the result must be what
// converting whole matrices in memory gives.
TEST(WeightFormats, LoadingFromAFolderMatchesConvertingInMemory) {
  const std::filesystem::path dir = uinfer::test::TinyFixturePath("");
  for (const Quant quant :
       {Quant::F32, Quant::Int8, Quant::Int8Dot, Quant::Int8G32, Quant::Int8G64, Quant::Bf16}) {
    uinfer::Weights loaded = uinfer::detail::LoadWeights(dir, quant);
    EXPECT_EQ(loaded.quant, quant);
    EXPECT_TRUE(SameBits(LogitsOf(std::move(loaded), quant),
                         LogitsOf(uinfer::test::LoadTinyFixture().weights, quant)))
        << uinfer::quant_name(quant);
  }
}

TEST(WeightFormats, GroupsThatDoNotFitAreNamed) {
  const std::filesystem::path dir = uinfer::test::TinyFixturePath("");
  for (const Quant quant : {Quant::Int8G128, Quant::Int4Rtn}) {
    const std::string message = ErrorOf([&] { uinfer::detail::LoadWeights(dir, quant); });
    EXPECT_NE(message.find("64 columns"), std::string::npos) << message;
    EXPECT_NE(message.find("groups of 128"), std::string::npos) << message;
    EXPECT_NE(message.find(uinfer::quant_name(quant)), std::string::npos) << message;
  }
}

TEST(WeightFormats, StoredWeightsAreOnlyUsedAsWhatTheyAre) {
  uinfer::Weights int8 = WideWeights();
  uinfer::detail::ConvertWeights(int8, Quant::Int8);
  // Same storage, other kernels.
  EXPECT_TRUE(SameBits(LogitsOf(int8, Quant::Int8Dot), LogitsOf(WideWeights(), Quant::Int8Dot)));
  for (const Quant quant : {Quant::F32, Quant::Int8G32, Quant::Bf16, Quant::Int4Rtn}) {
    const std::string message = ErrorOf([&] { LogitsOf(int8, quant); });
    EXPECT_NE(message.find("int8 weights cannot be used as"), std::string::npos) << message;
  }

  // Int4 weights cannot be computed, but ready ones run.
  EXPECT_NE(ErrorOf([] { LogitsOf(WideWeights(), Quant::Int4); }).find("int4"), std::string::npos);
  uinfer::Weights int4 = WideWeights();
  uinfer::detail::ConvertWeights(int4, Quant::Int4Rtn);
  int4.quant = Quant::Int4;
  EXPECT_TRUE(SameBits(LogitsOf(int4, Quant::Int4), LogitsOf(WideWeights(), Quant::Int4Rtn)));

  // Damaged or doubled storage is refused.
  uinfer::Weights damaged = int8;
  damaged.layers[1].q_down.scale.pop_back();
  EXPECT_THROW(LogitsOf(damaged, Quant::Int8), uinfer::Error);
  damaged = int8;
  damaged.layers[0].wq.assign(128 * 128, 0.0f);
  EXPECT_THROW(LogitsOf(damaged, Quant::Int8), uinfer::Error);
  damaged = int8;
  damaged.is_q8 = false;
  EXPECT_THROW(LogitsOf(damaged, Quant::Int8), uinfer::Error);
}

// Int4 linears come with an int8 or an int4 embedding, whichever is filled.
TEST(WeightFormats, Int4RunsWithEitherEmbedding) {
  const uinfer::Weights wide = WideWeights();
  uinfer::Weights int8_embedding = wide;
  uinfer::detail::ConvertWeights(int8_embedding, Quant::Int4Rtn);
  EXPECT_FALSE(int8_embedding.q_embed.q.empty());
  EXPECT_EQ(int8_embedding.q_embed.group, 0);
  EXPECT_TRUE(int8_embedding.q4_embed.q.empty());
  EXPECT_FALSE(int8_embedding.is_q8);

  uinfer::Weights int4_embedding = int8_embedding;
  int4_embedding.q_embed = {};
  uinfer::Weights source = wide;
  const MatrixSlot from = uinfer::detail::EmbeddingSlot(source);
  uinfer::detail::PrepareSlot(uinfer::detail::EmbeddingSlot(int4_embedding), Quant::Int4Rtn);
  uinfer::detail::StoreRows(uinfer::detail::EmbeddingSlot(int4_embedding), Quant::Int4Rtn,
                            from.f32->data(), 0, from.rows);

  // The f32 model with the same linears and this embedding.
  const auto expected = [&](const uinfer::Weights& stored) {
    uinfer::Weights f32 = Dequantized(wide, Quant::Int4Rtn);
    for (int row = 0; row < f32.config.vocab; ++row) {
      float* out = f32.embed.data() + static_cast<size_t>(row) * f32.config.hidden;
      if (stored.q4_embed.q.empty()) {
        uinfer::dequantize_row_q8(stored.q_embed.view(), row, out);
      } else {
        uinfer::dequantize_row_q4(stored.q4_embed.view(), row, out);
      }
    }
    return LogitsOf(std::move(f32), Quant::F32);
  };
  for (const uinfer::Weights& stored : {int8_embedding, int4_embedding}) {
    const Logits logits = LogitsOf(stored, Quant::Int4Rtn);
    const Logits f32 = expected(stored);
    EXPECT_LE(RelativeError(logits.prompt, f32.prompt), 1e-5);
    EXPECT_LE(RelativeError(logits.step, f32.step), 1e-5);
  }
  EXPECT_GT(RelativeError(expected(int4_embedding).prompt, expected(int8_embedding).prompt), 1e-3);

  // Both, neither, or int8 in groups.
  uinfer::Weights damaged = int8_embedding;
  damaged.q4_embed = int4_embedding.q4_embed;
  EXPECT_NE(ErrorOf([&] { LogitsOf(damaged, Quant::Int4Rtn); }).find("embed_tokens"),
            std::string::npos);
  damaged = int8_embedding;
  damaged.q_embed = {};
  EXPECT_NE(ErrorOf([&] { LogitsOf(damaged, Quant::Int4Rtn); }).find("embed_tokens"),
            std::string::npos);
  damaged = int8_embedding;
  uinfer::detail::PrepareSlot(uinfer::detail::EmbeddingSlot(damaged), Quant::Int8G32);
  EXPECT_NE(ErrorOf([&] { LogitsOf(damaged, Quant::Int4Rtn); }).find("embed_tokens"),
            std::string::npos);
}

TEST(WeightFormats, ValuesThatAreNotFiniteAreRefused) {
  for (const float value :
       {std::numeric_limits<float>::quiet_NaN(), -std::numeric_limits<float>::infinity()}) {
    for (const Quant quant : kComputed) {
      if (quant == Quant::Bf16) {
        continue;  // Stores them.
      }
      uinfer::Weights weights = WideWeights();
      weights.layers[1].w_up[777] = value;
      const std::string message = ErrorOf([&] { LogitsOf(std::move(weights), quant); });
      EXPECT_NE(message.find("model.layers.1.mlp.up_proj.weight"), std::string::npos) << message;
      EXPECT_NE(message.find("not a finite number"), std::string::npos) << message;
    }
  }
  // The largest and smallest numbers are fine.
  uinfer::Weights weights = WideWeights();
  weights.layers[1].w_up[777] = std::numeric_limits<float>::max();
  weights.layers[1].w_up[778] = std::numeric_limits<float>::denorm_min();
  EXPECT_NO_THROW(uinfer::detail::ConvertWeights(weights, Quant::Int8));
}

TEST(WeightFormats, LimitsAreCheckedBeforeTheFirstPass) {
  uinfer::KernelTable only_int4 = *uinfer::kernels_for(uinfer::Backend::Ref);
  only_int4.gemv_q8 = nullptr;
  EXPECT_TRUE(uinfer::detail::SupportsQuant(only_int4, Quant::Int4));
  EXPECT_FALSE(uinfer::detail::SupportsQuant(only_int4, Quant::Int4Rtn));  // Int8 embedding.

  std::vector<float> f32;
  uinfer::Q8Matrix q8;
  uinfer::Q4Matrix q4;
  uinfer::BF16Matrix bf16;
  const auto linear = [&](int cols, Quant quant) {
    return uinfer::detail::MakeLinear({"wide", 1, cols, &f32, &q8, &q4, &bf16}, quant);
  };
  EXPECT_NO_THROW(linear(133'144, Quant::Int8Dot));
  EXPECT_NO_THROW(linear(133'145, Quant::Int8));
  EXPECT_NE(ErrorOf([&] { linear(133'145, Quant::Int8Dot); }).find("at most 133144"),
            std::string::npos);
}

TEST(WeightFormats, EveryBackendRunsWhatItClaims) {
  const Logits expected = LogitsOf(WideWeights(), Quant::F32);
  for (const uinfer::Backend backend :
       {uinfer::Backend::Neon, uinfer::Backend::Avx2, uinfer::Backend::Accelerate}) {
    const uinfer::KernelTable* table = uinfer::kernels_for(backend);
    if (table == nullptr) {
      continue;
    }
    for (const Quant quant : kComputed) {
      uinfer::LoadOptions options;
      options.backend = backend;
      options.quant = quant;
      options.threads = 2;
      if (!uinfer::detail::SupportsQuant(*table, quant)) {
        const std::string message =
            ErrorOf([&] { uinfer::Qwen2Model::from_weights(WideWeights(), options); });
        EXPECT_NE(message.find(table->name), std::string::npos) << message;
        EXPECT_NE(message.find(uinfer::quant_name(quant)), std::string::npos) << message;
        continue;
      }
      const auto model = uinfer::Qwen2Model::from_weights(WideWeights(), options);
      const Logits reference = LogitsOf(WideWeights(), quant);
      const std::vector<int32_t> token = {3};
      uinfer::KVCache cache(model->config(), 4);
      std::vector<float> logits(static_cast<size_t>(model->config().vocab));
      model->forward(token, 0, cache, logits);
      // The first prompt token is also 3, so its row is the reference.
      const std::vector<float> row(
          reference.prompt.begin(),
          reference.prompt.begin() + static_cast<std::ptrdiff_t>(logits.size()));
      EXPECT_LE(RelativeError(logits, row), 0.02)
          << table->name << " " << uinfer::quant_name(quant);
    }
  }
}
