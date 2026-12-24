// The matrices the model joins at load, against multiplying the parts one by
// one. Everything downstream only sees these outputs.

#include <algorithm>
#include <cmath>
#include <random>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include <uinfer/error.h>
#include <uinfer/kernels.h>
#include <uinfer/model.h>
#include <uinfer/threadpool.h>

#include "../../src/model/weight_format.h"
#include "../../src/model/weight_matrix.h"
#include "fixture.h"

namespace {

using Quant = uinfer::LoadOptions::Quant;
using uinfer::detail::InputBuffer;
using uinfer::detail::Linear;
using uinfer::detail::LinearInput;
using uinfer::detail::MatrixSlot;

constexpr double kLimit = 1e-5;
constexpr float kEps = 1e-6f;

std::vector<float> RandomRows(int n, int cols) {
  std::mt19937 generator(7);
  std::normal_distribution<float> normal;
  std::vector<float> values(static_cast<size_t>(n) * cols);
  for (float& value : values) {
    value = normal(generator);
  }
  return values;
}

std::vector<const uinfer::KernelTable*> Tables() {
  std::vector<const uinfer::KernelTable*> tables;
  for (const uinfer::Backend backend : {uinfer::Backend::Ref, uinfer::Backend::Neon,
                                        uinfer::Backend::Avx2, uinfer::Backend::Accelerate}) {
    if (const uinfer::KernelTable* table = uinfer::kernels_for(backend)) {
      tables.push_back(table);
    }
  }
  return tables;
}

size_t StoredBytes(const MatrixSlot& slot) {
  return slot.f32->capacity() * sizeof(float) + slot.q8->q.capacity() +
         slot.q8->scale.capacity() * sizeof(float) + slot.q4->q.capacity() +
         (slot.q4->scale_f16.capacity() + slot.bf16->w.capacity()) * sizeof(uint16_t);
}

// Multiplies `parts` (indices into LayerSlots) one by one and stacked, for every
// format, backend and both kernel shapes, and compares the outputs.
void ExpectStackedMatchesParts(const std::vector<size_t>& parts, const std::vector<float>* biases) {
  int compared = 0;
  for (const uinfer::KernelTable* kernels : Tables()) {
    for (const Quant quant : uinfer::detail::AllQuants()) {
      if (quant == Quant::Int4 || !uinfer::detail::SupportsQuant(*kernels, quant)) {
        continue;  // Int4 is stored like int4-rtn but cannot be computed here.
      }
      const std::string what = std::string(kernels->name) + " " + uinfer::quant_name(quant);
      uinfer::Weights weights = uinfer::test::WideWeights();
      uinfer::detail::ConvertWeights(weights, quant);
      const std::vector<MatrixSlot> all = uinfer::detail::LayerSlots(weights, 0);
      std::vector<MatrixSlot> slots;
      int rows = 0;
      size_t bytes = 0;
      for (const size_t part : parts) {
        slots.push_back(all[part]);
        rows += all[part].rows;
        bytes += StoredBytes(all[part]);
      }
      const int cols = slots[0].cols;
      uinfer::ThreadPool pool(2);

      for (const int n : {1, 5}) {
        const std::vector<float> x = RandomRows(n, cols);
        InputBuffer buffer;
        const LinearInput input =
            uinfer::detail::PrepareInput(*kernels, quant, x.data(), n, cols, buffer);
        // Row i of the expected output is row i of every part, one after the other.
        std::vector<float> expected(static_cast<size_t>(n) * rows);
        int first = 0;
        for (const MatrixSlot& slot : slots) {
          std::vector<float> y(static_cast<size_t>(n) * slot.rows);
          uinfer::detail::Multiply(*kernels, uinfer::detail::MakeLinear(slot, quant), input,
                                   biases == nullptr ? nullptr : biases->data() + first, y.data(),
                                   n, pool);
          for (int i = 0; i < n; ++i) {
            std::copy_n(y.begin() + static_cast<std::ptrdiff_t>(i) * slot.rows, slot.rows,
                        expected.begin() + static_cast<std::ptrdiff_t>(i) * rows + first);
          }
          first += slot.rows;
        }

        // Stacking empties the parts, so it works on a copy.
        uinfer::Weights copy = weights;
        const std::vector<MatrixSlot> copied = uinfer::detail::LayerSlots(copy, 0);
        std::vector<MatrixSlot> movable;
        for (const size_t part : parts) {
          movable.push_back(copied[part]);
        }
        uinfer::detail::MatrixStorage storage;
        const MatrixSlot stacked = uinfer::detail::StackRows("stacked", movable, quant, storage);
        ASSERT_EQ(stacked.rows, rows) << what;
        std::vector<float> actual(expected.size());
        uinfer::detail::Multiply(*kernels, uinfer::detail::MakeLinear(stacked, quant), input,
                                 biases == nullptr ? nullptr : biases->data(), actual.data(), n,
                                 pool);
        double worst = 0.0;
        double largest = 0.0;
        for (size_t i = 0; i < actual.size(); ++i) {
          worst = std::max(worst, std::fabs(static_cast<double>(actual[i]) - expected[i]));
          largest = std::max(largest, std::fabs(static_cast<double>(expected[i])));
        }
        EXPECT_LE(worst, kLimit) << what << " n=" << n;
        EXPECT_GT(largest, 0.1) << what << " n=" << n;

        // No second copy of the weights is left.
        for (const MatrixSlot& part : movable) {
          EXPECT_EQ(StoredBytes(part), 0u) << what << " " << part.name;
        }
        EXPECT_EQ(StoredBytes(stacked), bytes) << what;
        ++compared;
      }
    }
  }
  EXPECT_GE(compared, 4);
}

}  // namespace

TEST(Fused, QkvMatchesUnfused) {
  const uinfer::Weights weights = uinfer::test::WideWeights();
  std::vector<float> biases;
  for (const std::vector<float>* bias :
       {&weights.layers[0].bq, &weights.layers[0].bk, &weights.layers[0].bv}) {
    biases.insert(biases.end(), bias->begin(), bias->end());
  }
  ExpectStackedMatchesParts({0, 1, 2}, &biases);
}

TEST(Fused, GateUpMatchesUnfused) { ExpectStackedMatchesParts({4, 5}, nullptr); }

TEST(Fused, PartsThatDoNotFitAreRefused) {
  // wo is 128 wide like the others here, w_down is 256 wide.
  uinfer::Weights weights = uinfer::test::WideWeights();
  std::vector<MatrixSlot> slots = uinfer::detail::LayerSlots(weights, 0);
  uinfer::detail::MatrixStorage storage;
  EXPECT_THROW(uinfer::detail::StackRows("x", {slots[0], slots[6]}, Quant::F32, storage),
               uinfer::Error);
  // Same width, different scale groups.
  uinfer::detail::ConvertWeights(weights, Quant::Int8G32);
  *slots[1].q8 = uinfer::quantize_rows_q8(uinfer::test::WideWeights().layers[0].wk.data(),
                                          slots[1].rows, slots[1].cols, 64);
  EXPECT_THROW(uinfer::detail::StackRows("x", {slots[0], slots[1]}, Quant::Int8G32, storage),
               uinfer::Error);
}

// Norm and rounding in one kernel call, against the two calls it replaces. A
// backend other than ref may round a value to the neighbouring step.
TEST(Fused, RmsNormQuantMatchesUnfused) {
  constexpr int kRows = 5;
  uinfer::Weights weights = uinfer::test::WideWeights();
  const std::vector<float> norm = weights.layers[0].mlp_norm;
  const int cols = weights.config.hidden;
  uinfer::detail::ConvertWeights(weights, Quant::Int8Dot);
  const MatrixSlot slot = uinfer::detail::LayerSlots(weights, 0)[4];
  const Linear linear = uinfer::detail::MakeLinear(slot, Quant::Int8Dot);
  const std::vector<float> x = RandomRows(kRows, cols);
  uinfer::ThreadPool pool(2);

  int compared = 0;
  for (const uinfer::KernelTable* kernels : Tables()) {
    if (!uinfer::detail::SupportsQuant(*kernels, Quant::Int8Dot) ||
        kernels->rmsnorm_quant_q8 == nullptr) {
      continue;
    }
    uinfer::KernelTable separate = *kernels;
    separate.rmsnorm_quant_q8 = nullptr;
    std::vector<std::vector<float>> outputs;
    std::vector<std::vector<int8_t>> rounded;
    for (const uinfer::KernelTable* table :
         {kernels, static_cast<const uinfer::KernelTable*>(&separate)}) {
      InputBuffer buffer;
      std::vector<float> xn(x.size());
      const LinearInput input =
          uinfer::detail::ReserveInput(Quant::Int8Dot, xn.data(), kRows, cols, buffer);
      for (int row = 0; row < kRows; ++row) {
        uinfer::detail::PrepareNormalizedRow(*table, Quant::Int8Dot, x.data(), norm.data(), kEps,
                                             row, cols, xn.data(), buffer);
      }
      outputs.emplace_back(static_cast<size_t>(kRows) * slot.rows);
      uinfer::detail::Multiply(*table, linear, input, nullptr, outputs.back().data(), kRows, pool);
      rounded.push_back(buffer.xq);
    }
    for (size_t i = 0; i < rounded[0].size(); ++i) {
      ASSERT_LE(std::abs(rounded[0][i] - rounded[1][i]), 1) << kernels->name << " " << i;
    }
    if (kernels == uinfer::kernels_for(uinfer::Backend::Ref)) {
      for (size_t i = 0; i < outputs[0].size(); ++i) {
        ASSERT_NEAR(outputs[0][i], outputs[1][i], kLimit) << i;
      }
    }
    ++compared;
  }
  EXPECT_GE(compared, 1);
}
