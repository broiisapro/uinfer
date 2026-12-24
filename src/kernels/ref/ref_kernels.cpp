#include <uinfer/error.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <string>

#include "../backends.h"

namespace uinfer {
namespace {

constexpr int64_t kRowGrain = 16;

void RefGemvF32(const float* w, const float* x, const float* bias, float* y, int m, int k,
                ThreadPool& pool) {
  pool.parallel_for(0, m, kRowGrain, [&](int64_t begin, int64_t end) {
    for (int64_t r = begin; r < end; ++r) {
      const float* row = w + r * k;
      float acc = 0.0f;
      for (int j = 0; j < k; ++j) {
        acc += row[j] * x[j];
      }
      if (bias != nullptr) {
        acc += bias[r];
      }
      y[r] = acc;
    }
  });
}

void RefGemmF32(const float* x, const float* w, const float* bias, float* y, int n, int m, int k,
                ThreadPool& pool) {
  pool.parallel_for(0, m, kRowGrain, [&](int64_t begin, int64_t end) {
    for (int64_t r = begin; r < end; ++r) {
      const float* row = w + r * k;
      for (int i = 0; i < n; ++i) {
        const float* xi = x + static_cast<int64_t>(i) * k;
        float acc = 0.0f;
        for (int j = 0; j < k; ++j) {
          acc += row[j] * xi[j];
        }
        if (bias != nullptr) {
          acc += bias[r];
        }
        y[static_cast<int64_t>(i) * m + r] = acc;
      }
    }
  });
}

void RefGemvQ8(const QMatrix8& w, const float* x, const float* bias, float* y, ThreadPool& pool) {
  if (w.group != 0) {
    throw Error("not implemented: uinfer::gemv_q8 with group != 0 (Phase 2)");
  }
  pool.parallel_for(0, w.rows, kRowGrain, [&](int64_t begin, int64_t end) {
    for (int64_t r = begin; r < end; ++r) {
      const int8_t* row = w.q + r * w.cols;
      const float scale = w.scale[r];
      float acc = 0.0f;
      for (int j = 0; j < w.cols; ++j) {
        acc += static_cast<float>(row[j]) * scale * x[j];
      }
      if (bias != nullptr) {
        acc += bias[r];
      }
      y[r] = acc;
    }
  });
}

void RefGemmQ8(const float* x, const QMatrix8& w, const float* bias, float* y, int n,
               ThreadPool& pool) {
  if (w.group != 0) {
    throw Error("not implemented: uinfer::gemm_q8 with group != 0 (Phase 2)");
  }
  pool.parallel_for(0, w.rows, kRowGrain, [&](int64_t begin, int64_t end) {
    for (int64_t r = begin; r < end; ++r) {
      const int8_t* row = w.q + r * w.cols;
      const float scale = w.scale[r];
      for (int i = 0; i < n; ++i) {
        const float* xi = x + static_cast<int64_t>(i) * w.cols;
        float acc = 0.0f;
        for (int j = 0; j < w.cols; ++j) {
          acc += static_cast<float>(row[j]) * scale * xi[j];
        }
        if (bias != nullptr) {
          acc += bias[r];
        }
        y[static_cast<int64_t>(i) * w.rows + r] = acc;
      }
    }
  });
}

// The factor every element is multiplied by: 1 / sqrt(mean(x^2) + eps).
float RmsNormFactor(const float* x, int n, float eps) {
  double sum_squares = 0.0;
  for (int i = 0; i < n; ++i) {
    sum_squares += static_cast<double>(x[i]) * static_cast<double>(x[i]);
  }
  return static_cast<float>(1.0 / std::sqrt(sum_squares / n + eps));
}

void RefRmsNorm(const float* x, const float* w, float* y, int n, float eps) {
  if (n < 1) {
    throw Error("rmsnorm: n must be >= 1, got " + std::to_string(n));
  }
  const float factor = RmsNormFactor(x, n, eps);
  for (int i = 0; i < n; ++i) {
    y[i] = x[i] * factor * w[i];
  }
}

void RefRope(float* v, int n_heads, int head_dim, int pos, const float* cos, const float* sin) {
  (void)pos;
  const int half = head_dim / 2;
  for (int h = 0; h < n_heads; ++h) {
    float* head = v + static_cast<int64_t>(h) * head_dim;
    for (int i = 0; i < half; ++i) {
      const float v0 = head[i];
      const float v1 = head[i + half];
      head[i] = v0 * cos[i] - v1 * sin[i];
      head[i + half] = v1 * cos[i] + v0 * sin[i];
    }
  }
}

void RefSoftmax(float* x, int n) {
  if (n < 1) {
    throw Error("softmax: n must be >= 1, got " + std::to_string(n));
  }
  const float max_value = *std::max_element(x, x + n);
  double sum = 0.0;
  for (int i = 0; i < n; ++i) {
    x[i] = std::exp(x[i] - max_value);
    sum += static_cast<double>(x[i]);
  }
  const float inv_sum = static_cast<float>(1.0 / sum);
  for (int i = 0; i < n; ++i) {
    x[i] *= inv_sum;
  }
}

void RefSiluMul(const float* gate, const float* up, float* out, int n) {
  for (int i = 0; i < n; ++i) {
    out[i] = gate[i] / (1.0f + std::exp(-gate[i])) * up[i];
  }
}

float RefDot(const float* a, const float* b, int n) {
  if (n < 0) {
    throw Error("dot: n must be >= 0, got " + std::to_string(n));
  }
  float acc = 0.0f;
  for (int i = 0; i < n; ++i) {
    acc += a[i] * b[i];
  }
  return acc;
}

void RefAxpy(float a, const float* x, float* y, int n) {
  if (n < 0) {
    throw Error("axpy: n must be >= 0, got " + std::to_string(n));
  }
  for (int i = 0; i < n; ++i) {
    y[i] += a * x[i];
  }
}

// Largest column count for which cols * 127 * 127 fits in int32.
constexpr int kMaxDotCols = 133144;

void CheckGroup(const char* kernel, int group, int cols) {
  if ((group != 32 && group != 64 && group != 128) || cols % group != 0) {
    throw Error(std::string(kernel) + ": group must be 32, 64 or 128 and divide cols, got group=" +
                std::to_string(group) + " cols=" + std::to_string(cols));
  }
}

void CheckDotMatrix(const char* kernel, const QMatrix8& w) {
  if (w.group != 0) {
    throw Error(std::string(kernel) +
                ": needs one scale per row (group 0), got group=" + std::to_string(w.group));
  }
  if (w.cols > kMaxDotCols) {
    throw Error(std::string(kernel) + ": cols must be <= " + std::to_string(kMaxDotCols) +
                " so that the sum fits in int32, got " + std::to_string(w.cols));
  }
}

// Every matrix kernel with f32 activations computes the same thing: for each
// output row r and token i, sum_j weight(r, j) * x[i, j] in f32 with j going up,
// then the bias. `weight` returns the f32 value of one element.
template <class Weight>
void AccumulateRows(const float* x, int rows, int cols, const float* bias, float* y, int n,
                    ThreadPool& pool, const Weight& weight) {
  pool.parallel_for(0, rows, kRowGrain, [&](int64_t begin, int64_t end) {
    for (int64_t r = begin; r < end; ++r) {
      for (int i = 0; i < n; ++i) {
        const float* xi = x + static_cast<int64_t>(i) * cols;
        float acc = 0.0f;
        for (int j = 0; j < cols; ++j) {
          acc += weight(r, j) * xi[j];
        }
        if (bias != nullptr) {
          acc += bias[r];
        }
        y[static_cast<int64_t>(i) * rows + r] = acc;
      }
    }
  });
}

// Symmetric int8 with one scale for the n values `value(0)` to `value(n - 1)`.
template <class Value>
void QuantizeValues(int n, int8_t* q, float* scale, const Value& value) {
  float max_abs = 0.0f;
  for (int i = 0; i < n; ++i) {
    max_abs = std::max(max_abs, std::fabs(value(i)));
  }
  const float s = max_abs / 127.0f;
  *scale = s;
  for (int i = 0; i < n; ++i) {
    // std::round rounds half away from zero. A subnormal scale is itself
    // rounded, so the quotient can leave the range and has to be clamped.
    q[i] = s == 0.0f ? int8_t{0}
                     : static_cast<int8_t>(std::clamp(std::round(value(i) / s), -127.0f, 127.0f));
  }
}

void RefQuantizeActQ8(const float* x, int n, int8_t* q, float* scale) {
  if (n < 0) {
    throw Error("quantize_act_q8: n must be >= 0, got " + std::to_string(n));
  }
  QuantizeValues(n, q, scale, [&](int i) { return x[i]; });
}

void RefGemmQ8Dot(const int8_t* xq, const float* x_scales, const QMatrix8& w, const float* bias,
                  float* y, int n, ThreadPool& pool) {
  CheckDotMatrix("gemm_q8_dot", w);
  pool.parallel_for(0, w.rows, kRowGrain, [&](int64_t begin, int64_t end) {
    for (int64_t r = begin; r < end; ++r) {
      const int8_t* row = w.q + r * w.cols;
      for (int i = 0; i < n; ++i) {
        const int8_t* xi = xq + static_cast<int64_t>(i) * w.cols;
        int32_t sum = 0;
        for (int j = 0; j < w.cols; ++j) {
          sum += static_cast<int32_t>(row[j]) * static_cast<int32_t>(xi[j]);
        }
        float value = w.scale[r] * x_scales[i] * static_cast<float>(sum);
        if (bias != nullptr) {
          value += bias[r];
        }
        y[static_cast<int64_t>(i) * w.rows + r] = value;
      }
    }
  });
}

void RefGemvQ8Dot(const QMatrix8& w, const int8_t* xq, float x_scale, const float* bias, float* y,
                  ThreadPool& pool) {
  CheckDotMatrix("gemv_q8_dot", w);
  RefGemmQ8Dot(xq, &x_scale, w, bias, y, 1, pool);
}

void RefGemmQ8G(const float* x, const QMatrix8& w, const float* bias, float* y, int n,
                ThreadPool& pool) {
  CheckGroup("gemm_q8g", w.group, w.cols);
  const int groups = w.cols / w.group;
  AccumulateRows(x, w.rows, w.cols, bias, y, n, pool, [&](int64_t r, int j) {
    return static_cast<float>(w.q[r * w.cols + j]) * w.scale[r * groups + j / w.group];
  });
}

void RefGemvQ8G(const QMatrix8& w, const float* x, const float* bias, float* y, ThreadPool& pool) {
  CheckGroup("gemv_q8g", w.group, w.cols);
  RefGemmQ8G(x, w, bias, y, 1, pool);
}

void RefGemmBf16(const float* x, const QMatrixBF16& w, const float* bias, float* y, int n,
                 ThreadPool& pool) {
  AccumulateRows(x, w.rows, w.cols, bias, y, n, pool, [&](int64_t r, int j) {
    return std::bit_cast<float>(static_cast<uint32_t>(w.w[r * w.cols + j]) << 16);
  });
}

void RefGemvBf16(const QMatrixBF16& w, const float* x, const float* bias, float* y,
                 ThreadPool& pool) {
  RefGemmBf16(x, w, bias, y, 1, pool);
}

void RefGemmQ4(const float* x, const QMatrix4& w, const float* bias, float* y, int n,
               ThreadPool& pool) {
  CheckGroup("gemm_q4", w.group, w.cols);
  const int groups = w.cols / w.group;
  const int row_bytes = w.cols / 2;
  AccumulateRows(x, w.rows, w.cols, bias, y, n, pool, [&](int64_t r, int j) {
    const int byte = w.q[r * row_bytes + j / 2];
    const int half = j % 2 == 0 ? byte & 0x0F : byte >> 4;
    return static_cast<float>(half - 8) * f16_to_f32(w.scale_f16[r * groups + j / w.group]);
  });
}

void RefGemvQ4(const QMatrix4& w, const float* x, const float* bias, float* y, ThreadPool& pool) {
  CheckGroup("gemv_q4", w.group, w.cols);
  RefGemmQ4(x, w, bias, y, 1, pool);
}

void RefRmsNormQuantQ8(const float* x, const float* w, float eps, int n, int8_t* q, float* scale) {
  if (n < 1) {
    throw Error("rmsnorm_quant_q8: n must be >= 1, got " + std::to_string(n));
  }
  // The normalized values are computed twice instead of being stored, so that
  // no kernel allocates memory.
  if (std::all_of(x, x + n, [](float value) { return value == 0.0f; })) {
    // With eps == 0 the factor would be infinite, and 0 times infinity is NaN.
    *scale = 0.0f;
    std::fill_n(q, n, int8_t{0});
    return;
  }
  const float factor = RmsNormFactor(x, n, eps);
  QuantizeValues(n, q, scale, [&](int i) { return x[i] * factor * w[i]; });
}

}  // namespace

const KernelTable& ref_kernels() {
  static const KernelTable table{
      .name = "ref",
      .gemv_f32 = RefGemvF32,
      .gemm_f32 = RefGemmF32,
      .gemv_q8 = RefGemvQ8,
      .gemm_q8 = RefGemmQ8,
      .rmsnorm = RefRmsNorm,
      .rope = RefRope,
      .softmax = RefSoftmax,
      .silu_mul = RefSiluMul,
      .dot = RefDot,
      .axpy = RefAxpy,
      .quantize_act_q8 = RefQuantizeActQ8,
      .gemv_q8_dot = RefGemvQ8Dot,
      .gemm_q8_dot = RefGemmQ8Dot,
      .gemv_q8g = RefGemvQ8G,
      .gemm_q8g = RefGemmQ8G,
      .gemv_bf16 = RefGemvBf16,
      .gemm_bf16 = RefGemmBf16,
      .gemv_q4 = RefGemvQ4,
      .gemm_q4 = RefGemmQ4,
      .rmsnorm_quant_q8 = RefRmsNormQuantQ8,
  };
  return table;
}

}  // namespace uinfer
