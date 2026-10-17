#include <uinfer/npy.h>

#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <iterator>
#include <string>
#include <vector>

#include <uinfer/error.h>

#include "test_temp_dir.h"

namespace {

std::filesystem::path Fixture(const char* name) {
  return std::filesystem::path(UINFER_FIXTURES_DIR) / "io" / name;
}

// Every value is exactly representable in f32, so comparisons are exact.
std::vector<float> CanonicalData() {
  std::vector<float> data(12);
  for (int i = 0; i < 12; ++i) {
    data[static_cast<size_t>(i)] = static_cast<float>(i) * 0.25f - 1.5f;
  }
  return data;
}

std::string ReadBytes(const std::filesystem::path& path) {
  std::ifstream stream(path, std::ios::binary);
  return std::string{std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>()};
}

void ExpectNpyError(const std::filesystem::path& path, std::initializer_list<const char*> needles) {
  try {
    const uinfer::NpyF32 array = uinfer::read_npy_f32(path);
    FAIL() << path << ": expected uinfer::Error, got shape of size " << array.shape.size();
  } catch (const uinfer::Error& error) {
    const std::string message = error.what();
    for (const char* needle : needles) {
      EXPECT_NE(message.find(needle), std::string::npos) << message;
    }
  }
}

}  // namespace

TEST(Npy, RoundTrip) {
  const uinfer_test::TempDir dir;
  const std::filesystem::path path = dir.path() / "round_trip.npy";
  const std::vector<float> data = CanonicalData();
  uinfer::write_npy_f32(path, data, {3, 4});

  const uinfer::NpyF32 read = uinfer::read_npy_f32(path);
  EXPECT_EQ(read.shape, (std::vector<int64_t>{3, 4}));
  EXPECT_EQ(read.data, data);
}

TEST(Npy, WrittenHeaderIsV1Aligned) {
  const uinfer_test::TempDir dir;
  const std::filesystem::path path = dir.path() / "header.npy";
  uinfer::write_npy_f32(path, CanonicalData(), {3, 4});

  const std::string bytes = ReadBytes(path);
  ASSERT_GE(bytes.size(), 10u);
  EXPECT_EQ(std::memcmp(bytes.data(), "\x93NUMPY", 6), 0);
  EXPECT_EQ(static_cast<unsigned char>(bytes[6]), 1u);
  EXPECT_EQ(static_cast<unsigned char>(bytes[7]), 0u);
  const auto header_len = static_cast<size_t>(static_cast<unsigned char>(bytes[8])) |
                          (static_cast<size_t>(static_cast<unsigned char>(bytes[9])) << 8);
  EXPECT_EQ((10 + header_len) % 64, 0u);
  EXPECT_EQ(bytes[10 + header_len - 1], '\n');
  EXPECT_NE(bytes.substr(10, header_len).find("'descr': '<f4'"), std::string::npos);
  EXPECT_NE(bytes.substr(10, header_len).find("'fortran_order': False"), std::string::npos);
  EXPECT_EQ(bytes.size(), 10 + header_len + 12 * sizeof(float));
}

TEST(Npy, ReadsNumpyWrittenFile) {
  const uinfer::NpyF32 read = uinfer::read_npy_f32(Fixture("numpy_f32.npy"));
  EXPECT_EQ(read.shape, (std::vector<int64_t>{2, 3}));
  const std::vector<float> expected = {1.5f, -2.0f, 3.25f, 0.0f, 0.5f, -8.0f};
  EXPECT_EQ(read.data, expected);
}

TEST(Npy, ReadsVersion2) {
  const uinfer::NpyF32 read = uinfer::read_npy_f32(Fixture("numpy_f32_v2.npy"));
  EXPECT_EQ(read.shape, (std::vector<int64_t>{2, 3}));
  const std::vector<float> expected = {1.5f, -2.0f, 3.25f, 0.0f, 0.5f, -8.0f};
  EXPECT_EQ(read.data, expected);
}

TEST(Npy, ReadsTinyGoldenLogits) {
  const uinfer::NpyF32 read = uinfer::read_npy_f32(std::filesystem::path(UINFER_FIXTURES_DIR) /
                                                   "tiny-qwen2" / "golden_logits.npy");
  EXPECT_EQ(read.shape, (std::vector<int64_t>{280, 512}));
  EXPECT_EQ(read.data.size(), 280u * 512u);
}

TEST(Npy, RejectsFortranOrder) { ExpectNpyError(Fixture("numpy_fortran.npy"), {"fortran_order"}); }

TEST(Npy, RejectsF64) { ExpectNpyError(Fixture("numpy_f64.npy"), {"descr", "<f8"}); }

TEST(Npy, RejectsBigEndian) { ExpectNpyError(Fixture("numpy_be_f32.npy"), {"descr", ">f4"}); }

TEST(Npy, WriteRejectsMismatchedShape) {
  const uinfer_test::TempDir dir;
  const std::filesystem::path path = dir.path() / "bad.npy";
  const std::vector<float> data = CanonicalData();
  EXPECT_THROW(uinfer::write_npy_f32(path, data, {}), uinfer::Error);
  EXPECT_THROW(uinfer::write_npy_f32(path, data, {2, 3}), uinfer::Error);
  EXPECT_THROW(uinfer::write_npy_f32(path, data, {3, 0}), uinfer::Error);
  EXPECT_FALSE(std::filesystem::exists(path));
}

TEST(Npy, CppWrittenFixtureMatchesWriter) {
  // The committed fixture is the exact output of write_npy_f32 for the
  // canonical array; numpy.load reads it on the Python side.
  const std::vector<float> data = CanonicalData();
  const std::filesystem::path committed = Fixture("cpp_written_f32.npy");

  const uinfer::NpyF32 read = uinfer::read_npy_f32(committed);
  EXPECT_EQ(read.shape, (std::vector<int64_t>{3, 4}));
  EXPECT_EQ(read.data, data);

  const uinfer_test::TempDir dir;
  const std::filesystem::path fresh = dir.path() / "cpp_written_f32.npy";
  uinfer::write_npy_f32(fresh, data, {3, 4});
  EXPECT_EQ(ReadBytes(committed), ReadBytes(fresh));
}
