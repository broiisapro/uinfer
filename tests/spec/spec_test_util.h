#pragma once

// Helpers shared by the speculative decoding tests: seeded weight noise, toy
// models, target-only references and the chi-square statistic.

#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include <uinfer/model.h>
#include <uinfer/sampler.h>

namespace uinfer::test {

/// `weights` with every embedding and projection element multiplied by
/// 1 + scale * g, where g is a seeded standard normal draw.
Weights Perturbed(Weights weights, double scale, uint64_t seed);

/// Random one-layer model with 8 tokens and 32 positions, small enough to run
/// hundreds of thousands of forward passes.
Weights ToyWeights(uint64_t seed);

/// A `ref` backend model with one thread.
std::unique_ptr<Qwen2Model> RefModel(Weights weights);

/// Target-only greedy continuation, one token per forward pass.
std::vector<int32_t> TargetGreedy(Qwen2Model& model, std::span<const int32_t> prompt, int n_new);

/// Pearson chi-square of `counts` against `probabilities`. A count in a cell
/// of probability 0 gives infinity.
double ChiSquare(std::span<const int64_t> counts, std::span<const double> probabilities);

}  // namespace uinfer::test
