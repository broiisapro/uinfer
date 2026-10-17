#include <uinfer/error.h>

#include <algorithm>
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

void RefRmsNorm(const float* x, const float* w, float* y, int n, float eps) {
  if (n < 1) {
    throw Error("rmsnorm: n must be >= 1, got " + std::to_string(n));
  }
  double sum_squares = 0.0;
  for (int i = 0; i < n; ++i) {
    sum_squares += static_cast<double>(x[i]) * static_cast<double>(x[i]);
  }
  const float scale = static_cast<float>(1.0 / std::sqrt(sum_squares / n + eps));
  for (int i = 0; i < n; ++i) {
    y[i] = x[i] * scale * w[i];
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

}  // namespace

const KernelTable& ref_kernels() {
  static const KernelTable table{
      "ref",   RefGemvF32, RefGemmF32, RefGemvQ8, RefGemmQ8, RefRmsNorm,
      RefRope, RefSoftmax, RefSiluMul, RefDot,    RefAxpy,
  };
  return table;
}

}  // namespace uinfer
