#pragma once

// Test-only loader for the committed tiny Qwen2 fixture. It builds a
// `uinfer::Weights` from `tests/fixtures/tiny-qwen2/npy/*.npy` with the small
// local `.npy` reader so the model tests do not depend on the production
// loader. The config values mirror `tests/fixtures/tiny-qwen2/config.json`.

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

#include <uinfer/model.h>

namespace uinfer::test {

struct TinyFixture {
  Weights weights;
  std::vector<std::vector<int32_t>> prompts;
  std::vector<std::vector<int32_t>> greedy;
  std::vector<int64_t> offsets;
  std::vector<int64_t> lengths;

  int64_t total_positions() const {
    int64_t total = 0;
    for (const int64_t length : lengths) {
      total += length;
    }
    return total;
  }
};

/// Loads every fixture tensor, the prompt ids and the greedy continuations.
TinyFixture LoadTinyFixture();

/// A random two-layer f32 model whose matrices all have a multiple of 128
/// columns, so that every scale group fits; the tiny fixture is 64 wide.
Weights WideWeights();

/// Float32 path of one fixture file under `tests/fixtures/tiny-qwen2/`.
std::filesystem::path TinyFixturePath(const std::string& relative);

/// `golden_logits.npy`: `[total_positions, vocab]`, all prompts concatenated.
std::vector<float> LoadGoldenLogits();

/// `golden_hidden.npy`: `[n_layers + 1, total_positions, hidden]`; the last
/// entry is the post-final-norm hidden state.
std::vector<float> LoadGoldenHidden();

}  // namespace uinfer::test
