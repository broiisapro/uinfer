#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "uinfer/kernels.h"
#include "uinfer/model.h"
#include "uinfer/quant.h"
#include "uinfer/tensor.h"
#include "uinfer/threadpool.h"

namespace uinfer::detail {

/// The places in Weights where one linear layer (or the embedding) can be
/// stored, with its tensor name and shape. Exactly one of them is filled.
struct MatrixSlot {
  std::string name;
  int rows = 0;
  int cols = 0;
  std::vector<float>* f32 = nullptr;
  Q8Matrix* q8 = nullptr;
  Q4Matrix* q4 = nullptr;
  BF16Matrix* bf16 = nullptr;
};

/// The slot of the embedding (or separate output) matrix.
MatrixSlot EmbeddingSlot(Weights& weights);

/// The seven slots of one layer, in the order wq, wk, wv, wo, w_gate, w_up,
/// w_down. `weights.layers` must already hold that layer.
std::vector<MatrixSlot> LayerSlots(Weights& weights, int layer);

/// Columns per scale of a format: 0 for one scale per row or none.
int ScaleGroup(LoadOptions::Quant quant);

/// The format an embedding gets when it is quantized for `quant`: int8 for
/// Int4Rtn, otherwise the format of the linears.
LoadOptions::Quant EmbeddingTarget(LoadOptions::Quant quant);

/// The format `weights` hold their embedding in. Int4 weights may have it in int8;
/// which one it is depends only on what is filled.
LoadOptions::Quant EmbeddingQuant(const Weights& weights);

/// Whether `quant` is stored in the q_* members.
bool IsInt8Storage(LoadOptions::Quant quant);

/// Makes room for the whole matrix in the storage of `quant`. Throws Error when
/// the shape does not fit the format.
void PrepareSlot(const MatrixSlot& slot, LoadOptions::Quant quant);

/// Converts `count` rows of f32 values and stores them from row `first` on.
/// Every row is converted on its own, so the result does not depend on how a
/// matrix is cut into calls.
void StoreRows(const MatrixSlot& slot, LoadOptions::Quant quant, const float* values, int first,
               int count);

/// Throws Error unless the matrix is stored as `quant` with the right size, and
/// not in any other place as well.
void CheckSlot(const MatrixSlot& slot, LoadOptions::Quant quant);

/// Converts f32 weights in memory to `quant`, one matrix at a time, and frees
/// the f32 values of each. Throws Error for Int4, which cannot be computed.
void ConvertWeights(Weights& weights, LoadOptions::Quant quant);

/// Weights::from_safetensors for any format but Int4. `tensor_prefix` is
/// LoadOptions::tensor_prefix.
Weights WeightsFromSafetensors(const SafetensorsFile& file, const ModelConfig& config,
                               LoadOptions::Quant quant, const std::string& tensor_prefix = {});

/// Storage for one matrix in any format.
struct MatrixStorage {
  std::vector<float> f32;
  Q8Matrix q8;
  Q4Matrix q4;
  BF16Matrix bf16;

  MatrixSlot slot(std::string name, int rows, int cols);
};

/// Moves the rows of `parts` into `out`, one matrix below the other, and
/// returns its slot. Each part is freed once its rows are copied, so the
/// weights exist twice for one part at most. The parts must be stored as
/// `quant`; throws Error when their columns or scale groups differ.
MatrixSlot StackRows(std::string name, const std::vector<MatrixSlot>& parts,
                     LoadOptions::Quant quant, MatrixStorage& out);

/// A stored matrix, ready to multiply. Borrows from the Weights.
struct Linear {
  LoadOptions::Quant quant = LoadOptions::Quant::F32;
  int rows = 0;
  int cols = 0;
  const float* f32 = nullptr;
  QMatrix8 q8;
  QMatrix4 q4;
  QMatrixBF16 bf16;
};

Linear MakeLinear(const MatrixSlot& slot, LoadOptions::Quant quant);

/// `n` input rows, as f32 and, for Int8Dot, also quantized.
struct LinearInput {
  const float* x = nullptr;
  const int8_t* xq = nullptr;
  const float* scales = nullptr;
};

/// Reusable memory for the quantized input rows.
struct InputBuffer {
  std::vector<int8_t> xq;
  std::vector<float> scales;
};

/// The input `x [n, cols]` of one or more matrices, with room in `buffer` for the
/// form that the format needs. Before it is used, every row has to go through
/// PrepareRow or PrepareNormalizedRow, in any order and on any thread. Valid
/// until the next call with the same buffer.
LinearInput ReserveInput(LoadOptions::Quant quant, const float* x, int n, int cols,
                         InputBuffer& buffer);

/// Fills the buffer for one row of `x`. Only Int8Dot has something to do.
void PrepareRow(const KernelTable& kernels, LoadOptions::Quant quant, const float* x, int row,
                int cols, InputBuffer& buffer);

/// RMSNorm with weight `norm` of one row of `x`, then PrepareRow of the result.
/// For Int8Dot both happen in one kernel call when the backend has it, and `xn`
/// is left untouched; otherwise the row of `xn` gets the normalized values.
void PrepareNormalizedRow(const KernelTable& kernels, LoadOptions::Quant quant, const float* x,
                          const float* norm, float eps, int row, int cols, float* xn,
                          InputBuffer& buffer);

/// ReserveInput and PrepareRow for all rows, on the calling thread.
LinearInput PrepareInput(const KernelTable& kernels, LoadOptions::Quant quant, const float* x,
                         int n, int cols, InputBuffer& buffer);

/// y[n, rows] = x[n, cols] * W^T + bias, with the kernel for one row or several.
void Multiply(const KernelTable& kernels, const Linear& w, const LinearInput& input,
              const float* bias, float* y, int n, ThreadPool& pool);

/// Writes row `row` to `out` as f32.
void CopyRow(const Linear& w, int row, float* out);

}  // namespace uinfer::detail
