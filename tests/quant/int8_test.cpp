#include <uinfer/quant.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include <uinfer/error.h>
#include <uinfer/npy.h>

#include "../io/test_temp_dir.h"
#include "../thresholds.h"

namespace {

std::filesystem::path Fixture(const std::string& name) {
  return std::filesystem::path(UINFER_FIXTURES_DIR) / "quant" / name;
}

// Minimal reader for the committed int8 `.npy` expectations (read_npy_f32
// only accepts float32).
std::vector<int8_t> ReadI8Npy(const std::filesystem::path& path) {
  std::ifstream stream(path, std::ios::binary);
  if (!stream) {
    throw std::runtime_error("cannot open " + path.string());
  }
  char magic[6] = {};
  char version[2] = {};
  stream.read(magic, sizeof(magic));
  stream.read(version, sizeof(version));
  if (!stream || std::memcmp(magic, "\x93NUMPY", sizeof(magic)) != 0 || version[0] != 1) {
    throw std::runtime_error(path.string() + ": not a v1 .npy file");
  }
  unsigned char length_bytes[2] = {};
  stream.read(reinterpret_cast<char*>(length_bytes), sizeof(length_bytes));
  const size_t header_len =
      static_cast<size_t>(length_bytes[0]) | (static_cast<size_t>(length_bytes[1]) << 8);
  std::string header(header_len, '\0');
  stream.read(header.data(), static_cast<std::streamsize>(header.size()));
  if (!stream || header.find("'|i1'") == std::string::npos) {
    throw std::runtime_error(path.string() + ": expected an int8 array");
  }
  return std::vector<int8_t>{std::istreambuf_iterator<char>(stream),
                             std::istreambuf_iterator<char>()};
}

void ExpectQuantizeError(int rows, int cols, int group, const char* needle) {
  try {
    const uinfer::Q8Matrix matrix = uinfer::quantize_rows_q8(nullptr, rows, cols, group);
    FAIL() << "expected uinfer::Error, got rows=" << matrix.rows;
  } catch (const uinfer::Error& error) {
    EXPECT_NE(std::string(error.what()).find(needle), std::string::npos) << error.what();
  }
}

std::vector<float> PerColumnDequantize(const std::vector<float>& w, int rows, int cols) {
  std::vector<float> out(w.size(), 0.0f);
  for (int j = 0; j < cols; ++j) {
    float max_abs = 0.0f;
    for (int r = 0; r < rows; ++r) {
      max_abs = std::max(max_abs, std::fabs(w[static_cast<size_t>(r) * cols + j]));
    }
    const float scale = max_abs / 127.0f;
    for (int r = 0; r < rows; ++r) {
      const size_t index = static_cast<size_t>(r) * cols + j;
      out[index] = scale == 0.0f ? 0.0f : std::round(w[index] / scale) * scale;
    }
  }
  return out;
}

float RowRelativeError(const std::vector<float>& dequantized, const std::vector<float>& w, int cols,
                       int row) {
  float max_error = 0.0f;
  float max_magnitude = 0.0f;
  for (int j = 0; j < cols; ++j) {
    const size_t index = static_cast<size_t>(row) * cols + j;
    max_error = std::max(max_error, std::fabs(dequantized[index] - w[index]));
    max_magnitude = std::max(max_magnitude, std::fabs(w[index]));
  }
  return max_magnitude == 0.0f ? 0.0f : max_error / max_magnitude;
}

}  // namespace

TEST(Int8, MatchesNumpyReference) {
  const std::vector<std::pair<const char*, const char*>> cases = {
      {"mixed", "w_mixed.npy"},
      {"random", "w_random.npy"},
  };
  for (const auto& [name, w_file] : cases) {
    SCOPED_TRACE(name);
    const uinfer::NpyF32 w = uinfer::read_npy_f32(Fixture(w_file));
    ASSERT_EQ(w.shape.size(), 2u);
    const int rows = static_cast<int>(w.shape[0]);
    const int cols = static_cast<int>(w.shape[1]);

    const uinfer::Q8Matrix matrix = uinfer::quantize_rows_q8(w.data.data(), rows, cols);
    EXPECT_EQ(matrix.rows, rows);
    EXPECT_EQ(matrix.cols, cols);
    EXPECT_EQ(matrix.q.size(), w.data.size());
    EXPECT_EQ(matrix.scale.size(), static_cast<size_t>(rows));

    const uinfer::NpyF32 expected_scale =
        uinfer::read_npy_f32(Fixture(std::string("scale_") + name + ".npy"));
    ASSERT_EQ(expected_scale.data.size(), static_cast<size_t>(rows));
    for (int r = 0; r < rows; ++r) {
      // Bit-exact scale comparison.
      EXPECT_EQ(std::bit_cast<uint32_t>(matrix.scale[static_cast<size_t>(r)]),
                std::bit_cast<uint32_t>(expected_scale.data[static_cast<size_t>(r)]))
          << "row " << r;
    }

    const std::vector<int8_t> expected_q = ReadI8Npy(Fixture(std::string("q_") + name + ".npy"));
    ASSERT_EQ(expected_q.size(), matrix.q.size());
    EXPECT_EQ(matrix.q, expected_q);
  }
}

TEST(Int8, PerOutputChannelScaleOrientation) {
  constexpr int kRows = 2;
  constexpr int kCols = 64;
  std::vector<float> w(static_cast<size_t>(kRows) * kCols);
  for (int j = 0; j < kCols; ++j) {
    w[static_cast<size_t>(j)] = 10000.0f + static_cast<float>(j);
    w[kCols + static_cast<size_t>(j)] = 1.0f + 0.5f * static_cast<float>(j % 3);
  }

  const uinfer::Q8Matrix matrix = uinfer::quantize_rows_q8(w.data(), kRows, kCols);
  std::vector<float> dequantized(w.size(), 0.0f);
  for (int r = 0; r < kRows; ++r) {
    uinfer::dequantize_row_q8(matrix.view(), r,
                              dequantized.data() + static_cast<size_t>(r) * kCols);
  }

  // Per-output-row scales: both rows keep the error below the gate.
  EXPECT_LT(RowRelativeError(dequantized, w, kCols, 0), uinfer::thresholds::INT8_ROW_REL_ERR);
  EXPECT_LT(RowRelativeError(dequantized, w, kCols, 1), uinfer::thresholds::INT8_ROW_REL_ERR);

  // The per-column variant (provided here) uses a scale dominated by the
  // large row and must fail the same check on the small row.
  const std::vector<float> per_column = PerColumnDequantize(w, kRows, kCols);
  EXPECT_LT(RowRelativeError(per_column, w, kCols, 0), uinfer::thresholds::INT8_ROW_REL_ERR);
  EXPECT_GT(RowRelativeError(per_column, w, kCols, 1), uinfer::thresholds::INT8_ROW_REL_ERR);
}

TEST(Int8, RoundTripError) {
  const uinfer::NpyF32 w = uinfer::read_npy_f32(Fixture("w_mixed.npy"));
  ASSERT_EQ(w.shape, (std::vector<int64_t>{7, 8}));
  const int rows = static_cast<int>(w.shape[0]);
  const int cols = static_cast<int>(w.shape[1]);
  const uinfer::Q8Matrix matrix = uinfer::quantize_rows_q8(w.data.data(), rows, cols);

  for (int r = 0; r < rows; ++r) {
    const double scale = matrix.scale[static_cast<size_t>(r)];
    for (int j = 0; j < cols; ++j) {
      const size_t index = static_cast<size_t>(r) * cols + j;
      const double dequantized =
          static_cast<double>(matrix.q[index]) * static_cast<double>(matrix.scale[r]);
      const double error = std::fabs(dequantized - static_cast<double>(w.data[index]));
      // Half a scale step (the half-away rounding bound) plus one f32 ulp of
      // the dequantized value: at exact .5 ratios the f32 division can round
      // a ratio to the tie and land one ulp over the mathematical bound.
      const double slack = static_cast<double>(std::numeric_limits<float>::epsilon()) *
                           std::max(1.0, std::fabs(dequantized));
      EXPECT_LE(error, 0.5 * scale + slack) << "row " << r << " col " << j;
    }
  }
}

TEST(Int8, RoundHalfAwayFromZero) {
  // The row max is 127 * 2^-8, so scale is exactly 2^-8 and the ratios below
  // are exact halves that must round away from zero (not to even).
  constexpr float kStep = 1.0f / 256.0f;
  const std::vector<float> w = {
      127.0f * kStep, 0.5f * kStep,  1.5f * kStep,  2.5f * kStep,
      -0.5f * kStep,  -1.5f * kStep, -2.5f * kStep, 1.25f * kStep,
  };
  const uinfer::Q8Matrix matrix = uinfer::quantize_rows_q8(w.data(), 1, 8);
  ASSERT_EQ(matrix.scale.size(), 1u);
  EXPECT_EQ(matrix.scale[0], kStep);
  const std::vector<int8_t> expected = {127, 1, 2, 3, -1, -2, -3, 1};
  EXPECT_EQ(matrix.q, expected);
}

TEST(Int8, ZeroRow) {
  const std::vector<float> w = {0.0f, 0.0f, 0.0f, 1.0f, -2.0f, 0.5f};
  const uinfer::Q8Matrix matrix = uinfer::quantize_rows_q8(w.data(), 2, 3);
  ASSERT_EQ(matrix.scale.size(), 2u);
  EXPECT_EQ(matrix.scale[0], 0.0f);
  EXPECT_EQ(matrix.q[0], 0);
  EXPECT_EQ(matrix.q[1], 0);
  EXPECT_EQ(matrix.q[2], 0);
  EXPECT_GT(matrix.scale[1], 0.0f);
  // The zero row dequantizes to exactly zero.
  std::vector<float> out(3, 1.0f);
  uinfer::dequantize_row_q8(matrix.view(), 0, out.data());
  EXPECT_EQ(out, (std::vector<float>{0.0f, 0.0f, 0.0f}));
}

TEST(Int8, RejectsGroup) {
  ExpectQuantizeError(1, 8, 8, "group 8");
  ExpectQuantizeError(1, 8, -1, "group -1");
  ExpectQuantizeError(1, 48, 32, "not a multiple");
}

TEST(Int8, RejectsNegativeShape) {
  ExpectQuantizeError(-1, 8, 0, "non-negative");
  ExpectQuantizeError(4, -1, 0, "non-negative");
}

TEST(Int8, EmptyMatrixIsAllowed) {
  const uinfer::Q8Matrix matrix = uinfer::quantize_rows_q8(nullptr, 0, 0);
  EXPECT_EQ(matrix.rows, 0);
  EXPECT_EQ(matrix.cols, 0);
  EXPECT_TRUE(matrix.q.empty());
  EXPECT_TRUE(matrix.scale.empty());
}

TEST(Int8, QuantizeThroughputSanity) {
#ifdef NDEBUG
  // FR-1.20 throughput sanity: the real embedding/LM-head size in release.
  constexpr int kRows = 151936;
#else
  // Sanitizer builds use a smaller matrix (memory and runtime only).
  constexpr int kRows = 8192;
#endif
  constexpr int kCols = 896;
  std::vector<float> w(static_cast<size_t>(kRows) * kCols);
  uint32_t state = 0x12345678u;
  for (float& value : w) {
    state = state * 1664525u + 1013904223u;
    value = static_cast<float>(state >> 8) * (1.0f / 8388608.0f) - 1.0f;
  }

  const auto wall_start = std::chrono::steady_clock::now();
  const std::clock_t cpu_start = std::clock();
  const uinfer::Q8Matrix matrix = uinfer::quantize_rows_q8(w.data(), kRows, kCols);
  const double wall_seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - wall_start).count();
  const double cpu_seconds =
      static_cast<double>(std::clock() - cpu_start) / static_cast<double>(CLOCKS_PER_SEC);

  std::printf("[int8] quantized %dx%d: wall %.3f s, cpu %.3f s (%.1f Mweights/s cpu)\n", kRows,
              kCols, wall_seconds, cpu_seconds,
              static_cast<double>(kRows) * kCols / cpu_seconds / 1e6);
  fflush(stdout);

  EXPECT_EQ(matrix.q.size(), w.size());
  EXPECT_EQ(matrix.scale.size(), static_cast<size_t>(kRows));
#ifdef NDEBUG
  // Gated on CPU time: several test binaries and CI jobs share this machine,
  // so wall time is not a stable property. On an idle machine the
  // two are within a few percent of each other.
  EXPECT_LT(cpu_seconds, 2.0);
#endif
}
