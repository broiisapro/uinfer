#include "weight_matrix.h"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <utility>

#include <uinfer/error.h>

#if defined(__APPLE__) || defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace uinfer::detail {
namespace {

using Quant = LoadOptions::Quant;

// From kernels.h: more columns could overflow the sums of the int8 dot products.
constexpr int kMaxInt8DotCols = 133144;

size_t Elements(int rows, int cols) { return static_cast<size_t>(rows) * cols; }

// Frees `buffer` and gives its pages back to the system at once. The allocator
// keeps large freed blocks for later, so moving a model's matrices one by one
// would otherwise need memory for most of them twice.
template <class T>
void FreeNow(std::vector<T>& buffer) {
#if defined(__APPLE__) || defined(__linux__)
  // Only whole pages inside the buffer: its contents are no longer needed, and
  // nothing else lies on them.
  const uintptr_t page = static_cast<uintptr_t>(::sysconf(_SC_PAGESIZE));
  const uintptr_t start = reinterpret_cast<uintptr_t>(buffer.data());
  const uintptr_t first = (start + page - 1) / page * page;
  const uintptr_t last = (start + buffer.capacity() * sizeof(T)) / page * page;
  if (last > first) {
#if defined(__APPLE__)
    constexpr int kAdvice = MADV_FREE_REUSABLE;
#else
    constexpr int kAdvice = MADV_DONTNEED;
#endif
    // Only saves memory, so a failure doesn't matter.
    (void)::madvise(reinterpret_cast<void*>(first), last - first, kAdvice);
  }
#endif
  std::vector<T>().swap(buffer);
}

// Without branches, so that it costs little for a whole model.
bool AllFinite(std::span<const float> values) {
  uint32_t found = 0;
  for (const float value : values) {
    constexpr uint32_t kExponent = 0x7f800000;
    found |= static_cast<uint32_t>((std::bit_cast<uint32_t>(value) & kExponent) == kExponent);
  }
  return found == 0;
}

[[noreturn]] void ThrowNotStoredAs(const MatrixSlot& slot, Quant quant) {
  throw Error("Qwen2Model: " + slot.name + " is not stored as a " + std::to_string(slot.rows) +
              "x" + std::to_string(slot.cols) + " " + quant_name(quant) + " matrix");
}

}  // namespace

MatrixSlot EmbeddingSlot(Weights& weights) {
  const bool is_input = weights.config.tied_embeddings || !weights.has_output_layer;
  return {is_input ? "model.embed_tokens.weight" : "lm_head.weight",
          weights.config.vocab,
          weights.config.hidden,
          &weights.embed,
          &weights.q_embed,
          &weights.q4_embed,
          &weights.bf_embed};
}

std::vector<MatrixSlot> LayerSlots(Weights& weights, int layer) {
  const ModelConfig& config = weights.config;
  LayerWeights& lw = weights.layers.at(static_cast<size_t>(layer));
  const std::string prefix = "model.layers." + std::to_string(layer) + ".";
  const int hidden = config.hidden;
  const int intermediate = config.intermediate;
  const int q_dim = config.n_heads * config.head_dim;
  const int kv_dim = config.n_kv_heads * config.head_dim;
  return {
      {prefix + "self_attn.q_proj.weight", q_dim, hidden, &lw.wq, &lw.q_wq, &lw.q4_wq, &lw.bf_wq},
      {prefix + "self_attn.k_proj.weight", kv_dim, hidden, &lw.wk, &lw.q_wk, &lw.q4_wk, &lw.bf_wk},
      {prefix + "self_attn.v_proj.weight", kv_dim, hidden, &lw.wv, &lw.q_wv, &lw.q4_wv, &lw.bf_wv},
      {prefix + "self_attn.o_proj.weight", hidden, q_dim, &lw.wo, &lw.q_wo, &lw.q4_wo, &lw.bf_wo},
      {prefix + "mlp.gate_proj.weight", intermediate, hidden, &lw.w_gate, &lw.q_gate, &lw.q4_gate,
       &lw.bf_gate},
      {prefix + "mlp.up_proj.weight", intermediate, hidden, &lw.w_up, &lw.q_up, &lw.q4_up,
       &lw.bf_up},
      {prefix + "mlp.down_proj.weight", hidden, intermediate, &lw.w_down, &lw.q_down, &lw.q4_down,
       &lw.bf_down},
  };
}

int ScaleGroup(Quant quant) {
  switch (quant) {
    case Quant::Int8G32:
      return 32;
    case Quant::Int8G64:
      return 64;
    case Quant::Int8G128:
    case Quant::Int4Rtn:
      return 128;
    case Quant::F32:
    case Quant::Int8:
    case Quant::Int8Dot:
    case Quant::Bf16:
    case Quant::Int4:  // Whatever the file says.
      return 0;
  }
  return 0;
}

Quant EmbeddingTarget(Quant quant) { return quant == Quant::Int4Rtn ? Quant::Int8 : quant; }

Quant EmbeddingQuant(const Weights& weights) {
  const bool int4 = weights.quant == Quant::Int4 || weights.quant == Quant::Int4Rtn;
  // With both filled, the check for int4 finds the second one.
  const bool int8_embedding = !weights.q_embed.q.empty() && weights.q4_embed.q.empty();
  return int4 && int8_embedding ? Quant::Int8 : weights.quant;
}

bool IsInt8Storage(Quant quant) {
  return quant == Quant::Int8 || quant == Quant::Int8Dot || quant == Quant::Int8G32 ||
         quant == Quant::Int8G64 || quant == Quant::Int8G128;
}

void PrepareSlot(const MatrixSlot& slot, Quant quant) {
  const int group = ScaleGroup(quant);
  if (group != 0 && slot.cols % group != 0) {
    throw Error("Qwen2Model: " + slot.name + " has " + std::to_string(slot.cols) +
                " columns, which " + quant_name(quant) + " cannot cut into groups of " +
                std::to_string(group));
  }
  const size_t elements = Elements(slot.rows, slot.cols);
  const size_t scales = group == 0 ? static_cast<size_t>(slot.rows) : elements / group;
  if (quant == Quant::F32) {
    slot.f32->assign(elements, 0.0f);
  } else if (IsInt8Storage(quant)) {
    *slot.q8 = Q8Matrix{};
    slot.q8->q.assign(elements, 0);
    slot.q8->scale.assign(scales, 0.0f);
    slot.q8->rows = slot.rows;
    slot.q8->cols = slot.cols;
    slot.q8->group = group;
  } else if (quant == Quant::Bf16) {
    *slot.bf16 = BF16Matrix{};
    slot.bf16->w.assign(elements, 0);
    slot.bf16->rows = slot.rows;
    slot.bf16->cols = slot.cols;
  } else if (quant == Quant::Int4Rtn) {
    *slot.q4 = Q4Matrix{};
    slot.q4->q.assign(elements / 2, 0);
    slot.q4->scale_f16.assign(scales, 0);
    slot.q4->rows = slot.rows;
    slot.q4->cols = slot.cols;
    slot.q4->group = group;
  } else {
    throw Error(std::string("Qwen2Model: ") + quant_name(quant) +
                " weights cannot be computed from f32 weights");
  }
}

void StoreRows(const MatrixSlot& slot, Quant quant, const float* values, int first, int count) {
  const auto put = [first](const auto& from, auto& to, size_t per_row) {
    std::copy(from.begin(), from.end(), to.begin() + static_cast<std::ptrdiff_t>(first * per_row));
  };
  const size_t cols = static_cast<size_t>(slot.cols);
  const int group = ScaleGroup(quant);
  const size_t scales_per_row = group == 0 ? 1 : cols / static_cast<size_t>(group);
  // f32 and bf16 pass such a value on, and it shows in the result. Rounded to an
  // integer it would look like any other.
  if (quant != Quant::F32 && quant != Quant::Bf16 &&
      !AllFinite({values, Elements(count, slot.cols)})) {
    throw Error("Qwen2Model: " + slot.name + " has a value that is not a finite number, which " +
                quant_name(quant) + " cannot store");
  }
  if (quant == Quant::F32) {
    std::copy(values, values + Elements(count, slot.cols),
              slot.f32->begin() + static_cast<std::ptrdiff_t>(first * cols));
  } else if (IsInt8Storage(quant)) {
    const Q8Matrix block = quantize_rows_q8(values, count, slot.cols, group);
    put(block.q, slot.q8->q, cols);
    put(block.scale, slot.q8->scale, scales_per_row);
  } else if (quant == Quant::Bf16) {
    put(to_bf16_matrix(values, count, slot.cols).w, slot.bf16->w, cols);
  } else {
    const Q4Matrix block = quantize_rows_q4_rtn(values, count, slot.cols, group);
    put(block.q, slot.q4->q, cols / 2);
    put(block.scale_f16, slot.q4->scale_f16, scales_per_row);
  }
}

void CheckSlot(const MatrixSlot& slot, Quant quant) {
  const size_t elements = Elements(slot.rows, slot.cols);
  const bool wants_q4 = quant == Quant::Int4 || quant == Quant::Int4Rtn;
  if (quant == Quant::F32 && slot.f32->size() != elements) {
    throw Error("Qwen2Model: " + slot.name + " has " + std::to_string(slot.f32->size()) +
                " elements, expected " + std::to_string(elements));
  }
  if ((quant != Quant::F32 && !slot.f32->empty()) ||
      (!IsInt8Storage(quant) && !slot.q8->q.empty()) || (!wants_q4 && !slot.q4->q.empty()) ||
      (quant != Quant::Bf16 && !slot.bf16->w.empty())) {
    throw Error("Qwen2Model: " + slot.name + " must be stored only as " + quant_name(quant));
  }
  if (IsInt8Storage(quant)) {
    const Q8Matrix& m = *slot.q8;
    const int group = ScaleGroup(quant);
    const size_t scales = group == 0 ? static_cast<size_t>(slot.rows) : elements / group;
    if (m.rows != slot.rows || m.cols != slot.cols || m.group != group ||
        (group != 0 && m.cols % group != 0) || m.q.size() != elements || m.scale.size() != scales) {
      ThrowNotStoredAs(slot, quant);
    }
  } else if (quant == Quant::Bf16) {
    const BF16Matrix& m = *slot.bf16;
    if (m.rows != slot.rows || m.cols != slot.cols || m.w.size() != elements) {
      ThrowNotStoredAs(slot, quant);
    }
  } else if (wants_q4) {
    const Q4Matrix& m = *slot.q4;
    if (m.rows != slot.rows || m.cols != slot.cols ||
        (m.group != 32 && m.group != 64 && m.group != 128) || m.cols % m.group != 0 ||
        m.q.size() != elements / 2 || m.scale_f16.size() != elements / m.group) {
      ThrowNotStoredAs(slot, quant);
    }
  }
}

void ConvertWeights(Weights& weights, Quant quant) {
  if (static_cast<int>(weights.layers.size()) != weights.config.n_layers) {
    throw Error("Qwen2Model: expected " + std::to_string(weights.config.n_layers) +
                " layers, got " + std::to_string(weights.layers.size()));
  }
  const auto convert = [](const MatrixSlot& slot, Quant target) {
    CheckSlot(slot, Quant::F32);
    if (target == Quant::F32) {
      return;
    }
    PrepareSlot(slot, target);
    StoreRows(slot, target, slot.f32->data(), 0, slot.rows);
    FreeNow(*slot.f32);
  };
  convert(EmbeddingSlot(weights), EmbeddingTarget(quant));
  for (int layer = 0; layer < weights.config.n_layers; ++layer) {
    for (const MatrixSlot& slot : LayerSlots(weights, layer)) {
      convert(slot, quant);
    }
  }
  weights.quant = quant;
  weights.is_q8 = IsInt8Storage(quant);
}

MatrixSlot MatrixStorage::slot(std::string name, int rows, int cols) {
  return {std::move(name), rows, cols, &f32, &q8, &q4, &bf16};
}

MatrixSlot StackRows(std::string name, const std::vector<MatrixSlot>& parts, Quant quant,
                     MatrixStorage& out) {
  const bool is_int8 = IsInt8Storage(quant);
  const bool is_int4 = quant == Quant::Int4 || quant == Quant::Int4Rtn;
  const auto group = [&](const MatrixSlot& part) {
    return is_int8 ? part.q8->group : is_int4 ? part.q4->group : 0;
  };
  int rows = 0;
  for (const MatrixSlot& part : parts) {
    CheckSlot(part, quant);
    if (part.cols != parts.front().cols || group(part) != group(parts.front())) {
      throw Error("Qwen2Model: " + part.name + " and " + parts.front().name +
                  " must have the same number of columns and the same scale groups");
    }
    rows += part.rows;
  }
  const int cols = parts.front().cols;
  const size_t elements = Elements(rows, cols);
  // Appends one buffer to `to`, whose final size is known, and frees it.
  const auto append = [](auto& to, auto& from, size_t final_size) {
    to.reserve(final_size);
    to.insert(to.end(), from.begin(), from.end());
    FreeNow(from);
  };

  out = MatrixStorage{};
  for (const MatrixSlot& part : parts) {
    if (is_int8) {
      const size_t scales = part.q8->scale.size() / static_cast<size_t>(part.rows);
      out.q8.rows = rows;
      out.q8.cols = cols;
      out.q8.group = part.q8->group;
      append(out.q8.q, part.q8->q, elements);
      append(out.q8.scale, part.q8->scale, scales * static_cast<size_t>(rows));
    } else if (is_int4) {
      const size_t scales = part.q4->scale_f16.size() / static_cast<size_t>(part.rows);
      out.q4.rows = rows;
      out.q4.cols = cols;
      out.q4.group = part.q4->group;
      append(out.q4.q, part.q4->q, elements / 2);
      append(out.q4.scale_f16, part.q4->scale_f16, scales * static_cast<size_t>(rows));
    } else if (quant == Quant::Bf16) {
      out.bf16.rows = rows;
      out.bf16.cols = cols;
      append(out.bf16.w, part.bf16->w, elements);
    } else {
      append(out.f32, *part.f32, elements);
    }
  }
  return out.slot(std::move(name), rows, cols);
}

Linear MakeLinear(const MatrixSlot& slot, Quant quant) {
  if (quant == Quant::Int8Dot && slot.cols > kMaxInt8DotCols) {
    throw Error("Qwen2Model: " + slot.name + " has " + std::to_string(slot.cols) +
                " columns, and int8-dot takes at most " + std::to_string(kMaxInt8DotCols));
  }
  Linear linear;
  linear.quant = quant;
  linear.rows = slot.rows;
  linear.cols = slot.cols;
  linear.f32 = slot.f32->data();
  linear.q8 = slot.q8->view();
  linear.q4 = slot.q4->view();
  linear.bf16 = slot.bf16->view();
  return linear;
}

LinearInput ReserveInput(Quant quant, const float* x, int n, int cols, InputBuffer& buffer) {
  if (quant != Quant::Int8Dot) {
    return {.x = x};
  }
  buffer.xq.resize(Elements(n, cols));
  buffer.scales.resize(static_cast<size_t>(n));
  return {.x = x, .xq = buffer.xq.data(), .scales = buffer.scales.data()};
}

void PrepareRow(const KernelTable& kernels, Quant quant, const float* x, int row, int cols,
                InputBuffer& buffer) {
  if (quant == Quant::Int8Dot) {
    const size_t offset = Elements(row, cols);
    kernels.quantize_act_q8(x + offset, cols, buffer.xq.data() + offset,
                            &buffer.scales[static_cast<size_t>(row)]);
  }
}

void PrepareNormalizedRow(const KernelTable& kernels, Quant quant, const float* x,
                          const float* norm, float eps, int row, int cols, float* xn,
                          InputBuffer& buffer) {
  const size_t offset = Elements(row, cols);
  if (quant == Quant::Int8Dot && kernels.rmsnorm_quant_q8 != nullptr) {
    kernels.rmsnorm_quant_q8(x + offset, norm, eps, cols, buffer.xq.data() + offset,
                             &buffer.scales[static_cast<size_t>(row)]);
    return;
  }
  kernels.rmsnorm(x + offset, norm, xn + offset, cols, eps);
  PrepareRow(kernels, quant, xn, row, cols, buffer);
}

LinearInput PrepareInput(const KernelTable& kernels, Quant quant, const float* x, int n, int cols,
                         InputBuffer& buffer) {
  const LinearInput input = ReserveInput(quant, x, n, cols, buffer);
  for (int row = 0; row < n; ++row) {
    PrepareRow(kernels, quant, x, row, cols, buffer);
  }
  return input;
}

void Multiply(const KernelTable& kernels, const Linear& w, const LinearInput& input,
              const float* bias, float* y, int n, ThreadPool& pool) {
  switch (w.quant) {
    case Quant::F32:
      if (n == 1) {
        kernels.gemv_f32(w.f32, input.x, bias, y, w.rows, w.cols, pool);
      } else {
        kernels.gemm_f32(input.x, w.f32, bias, y, n, w.rows, w.cols, pool);
      }
      return;
    case Quant::Int8:
      if (n == 1) {
        kernels.gemv_q8(w.q8, input.x, bias, y, pool);
      } else {
        kernels.gemm_q8(input.x, w.q8, bias, y, n, pool);
      }
      return;
    case Quant::Int8Dot:
      if (n == 1) {
        kernels.gemv_q8_dot(w.q8, input.xq, input.scales[0], bias, y, pool);
      } else {
        kernels.gemm_q8_dot(input.xq, input.scales, w.q8, bias, y, n, pool);
      }
      return;
    case Quant::Int8G32:
    case Quant::Int8G64:
    case Quant::Int8G128:
      if (n == 1) {
        kernels.gemv_q8g(w.q8, input.x, bias, y, pool);
      } else {
        kernels.gemm_q8g(input.x, w.q8, bias, y, n, pool);
      }
      return;
    case Quant::Bf16:
      if (n == 1) {
        kernels.gemv_bf16(w.bf16, input.x, bias, y, pool);
      } else {
        kernels.gemm_bf16(input.x, w.bf16, bias, y, n, pool);
      }
      return;
    case Quant::Int4:
    case Quant::Int4Rtn:
      if (n == 1) {
        kernels.gemv_q4(w.q4, input.x, bias, y, pool);
      } else {
        kernels.gemm_q4(input.x, w.q4, bias, y, n, pool);
      }
      return;
  }
}

void CopyRow(const Linear& w, int row, float* out) {
  const size_t offset = Elements(row, w.cols);
  switch (w.quant) {
    case Quant::F32:
      std::copy(w.f32 + offset, w.f32 + offset + w.cols, out);
      return;
    case Quant::Int8:
    case Quant::Int8Dot:
    case Quant::Int8G32:
    case Quant::Int8G64:
    case Quant::Int8G128:
      dequantize_row_q8(w.q8, row, out);
      return;
    case Quant::Bf16:
      bf16_to_f32(w.bf16.w + offset, out, static_cast<size_t>(w.cols));
      return;
    case Quant::Int4:
    case Quant::Int4Rtn:
      dequantize_row_q4(w.q4, row, out);
      return;
  }
}

}  // namespace uinfer::detail
