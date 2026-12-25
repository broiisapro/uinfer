#include "spec_test_util.h"

#include <cmath>
#include <limits>
#include <numbers>
#include <utility>

#include <uinfer/kv_cache.h>
#include <uinfer/rng.h>

#include "../../src/runtime/generate_internal.h"

namespace uinfer::test {
namespace {

double Normal(Rng& rng) {
  const double radius = std::sqrt(-2.0 * std::log(1.0 - rng.next_double()));
  return radius * std::cos(2.0 * std::numbers::pi * rng.next_double());
}

std::vector<float> RandomVector(int64_t size, double scale, Rng& rng) {
  std::vector<float> values(static_cast<size_t>(size));
  for (float& value : values) {
    value = static_cast<float>(scale * Normal(rng));
  }
  return values;
}

}  // namespace

Weights Perturbed(Weights weights, double scale, uint64_t seed) {
  Rng rng(seed);
  const auto add_noise = [&](std::vector<float>& values) {
    for (float& value : values) {
      value *= static_cast<float>(1.0 + scale * Normal(rng));
    }
  };
  add_noise(weights.embed);
  for (LayerWeights& layer : weights.layers) {
    for (std::vector<float>* matrix :
         {&layer.wq, &layer.wk, &layer.wv, &layer.wo, &layer.w_gate, &layer.w_up, &layer.w_down}) {
      add_noise(*matrix);
    }
  }
  return weights;
}

Weights ToyWeights(uint64_t seed) {
  Rng rng(seed);
  Weights weights;
  ModelConfig& config = weights.config;
  config.hidden = 8;
  config.intermediate = 16;
  config.n_layers = 1;
  config.n_heads = 2;
  config.n_kv_heads = 1;
  config.head_dim = 4;
  config.vocab = 8;
  config.max_pos = 32;
  config.rms_eps = 1e-6f;
  config.rope_theta = 10000.0;
  config.tied_embeddings = true;

  weights.embed = RandomVector(config.vocab * config.hidden, 0.4, rng);
  weights.final_norm.assign(static_cast<size_t>(config.hidden), 1.0f);
  LayerWeights layer;
  layer.attn_norm.assign(static_cast<size_t>(config.hidden), 1.0f);
  layer.mlp_norm = layer.attn_norm;
  layer.wq = RandomVector(config.hidden * config.hidden, 0.5, rng);
  layer.wk = RandomVector(config.head_dim * config.hidden, 0.5, rng);
  layer.wv = RandomVector(config.head_dim * config.hidden, 0.5, rng);
  layer.wo = RandomVector(config.hidden * config.hidden, 0.5, rng);
  layer.bq = RandomVector(config.hidden, 0.1, rng);
  layer.bk = RandomVector(config.head_dim, 0.1, rng);
  layer.bv = RandomVector(config.head_dim, 0.1, rng);
  layer.w_gate = RandomVector(config.intermediate * config.hidden, 0.5, rng);
  layer.w_up = RandomVector(config.intermediate * config.hidden, 0.5, rng);
  layer.w_down = RandomVector(config.hidden * config.intermediate, 0.5, rng);
  weights.layers.push_back(std::move(layer));
  return weights;
}

std::unique_ptr<Qwen2Model> RefModel(Weights weights) {
  LoadOptions options;
  options.backend = Backend::Ref;
  options.threads = 1;
  return Qwen2Model::from_weights(std::move(weights), options);
}

std::vector<int32_t> TargetGreedy(Qwen2Model& model, std::span<const int32_t> prompt, int n_new) {
  KVCache cache(model.config(), static_cast<int>(prompt.size()) + n_new);
  GenerateOptions options;
  options.max_new_tokens = n_new;
  return Generate(model, cache, prompt, options).ids;
}

double ChiSquare(std::span<const int64_t> counts, std::span<const double> probabilities) {
  double total = 0.0;
  for (const int64_t count : counts) {
    total += static_cast<double>(count);
  }
  double statistic = 0.0;
  for (size_t cell = 0; cell < counts.size(); ++cell) {
    const double expected = total * probabilities[cell];
    if (expected <= 0.0) {
      if (counts[cell] != 0) {
        return std::numeric_limits<double>::infinity();
      }
      continue;
    }
    const double difference = static_cast<double>(counts[cell]) - expected;
    statistic += difference * difference / expected;
  }
  return statistic;
}

}  // namespace uinfer::test
