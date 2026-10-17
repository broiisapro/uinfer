#include <uinfer/safetensors.h>

#include <gtest/gtest.h>

#include <bit>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

std::filesystem::path Fixture(const char* name) {
  return std::filesystem::path(UINFER_FIXTURES_DIR) / "io" / name;
}

// Minimal reader for the committed uint32 `.npy` table (the engine's
// read_npy_f32 accepts float32 only).
std::vector<uint32_t> ReadU32Npy(const std::filesystem::path& path) {
  std::ifstream stream(path, std::ios::binary);
  if (!stream) {
    throw std::runtime_error("cannot open " + path.string());
  }
  char magic[6] = {};
  char version[2] = {};
  stream.read(magic, sizeof(magic));
  stream.read(version, sizeof(version));
  if (!stream || std::memcmp(magic, "\x93NUMPY", sizeof(magic)) != 0) {
    throw std::runtime_error(path.string() + ": not a .npy file");
  }
  uint32_t header_len = 0;
  if (version[0] == 1) {
    unsigned char raw[2] = {};
    stream.read(reinterpret_cast<char*>(raw), sizeof(raw));
    header_len = static_cast<uint32_t>(raw[0]) | (static_cast<uint32_t>(raw[1]) << 8);
  } else if (version[0] == 2) {
    unsigned char raw[4] = {};
    stream.read(reinterpret_cast<char*>(raw), sizeof(raw));
    header_len = static_cast<uint32_t>(raw[0]) | (static_cast<uint32_t>(raw[1]) << 8) |
                 (static_cast<uint32_t>(raw[2]) << 16) | (static_cast<uint32_t>(raw[3]) << 24);
  } else {
    throw std::runtime_error(path.string() + ": unsupported npy version");
  }
  std::string header(header_len, '\0');
  stream.read(header.data(), static_cast<std::streamsize>(header.size()));
  if (!stream || header.find("'<u4'") == std::string::npos ||
      header.find("False") == std::string::npos) {
    throw std::runtime_error(path.string() + ": expected a little-endian u4 C-order array");
  }
  std::vector<uint32_t> values;
  uint32_t value = 0;
  while (stream.read(reinterpret_cast<char*>(&value), sizeof(value))) {
    values.push_back(value);
  }
  if (!stream.eof()) {
    throw std::runtime_error(path.string() + ": truncated data section");
  }
  return values;
}

}  // namespace

TEST(Bf16, ConversionIsBitShiftNotRounding) {
  std::vector<uint16_t> input(65536);
  for (uint32_t bits = 0; bits < 65536; ++bits) {
    input[bits] = static_cast<uint16_t>(bits);
  }
  std::vector<float> output(65536, 0.0f);
  uinfer::bf16_to_f32(input.data(), output.data(), input.size());

  const std::vector<uint32_t> table = ReadU32Npy(Fixture("bf16_all.npy"));
  ASSERT_EQ(table.size(), input.size());

  for (uint32_t bits = 0; bits < 65536; ++bits) {
    const uint32_t actual = std::bit_cast<uint32_t>(output[bits]);
    ASSERT_EQ(actual, bits << 16) << "bf16 pattern " << bits << " (scalar reference)";
    ASSERT_EQ(actual, table[bits]) << "bf16 pattern " << bits << " (numpy table)";
  }

  // Spot checks that distinguish a shift from a rounded conversion.
  const std::vector<uint16_t> spot = {0x0001, 0x3F81, 0x8000, 0x7FC0, 0xFF80, 0x4049};
  std::vector<float> spot_output(spot.size(), 0.0f);
  uinfer::bf16_to_f32(spot.data(), spot_output.data(), spot.size());
  EXPECT_EQ(std::bit_cast<uint32_t>(spot_output[0]), 0x00010000u);  // smallest subnormal
  EXPECT_EQ(std::bit_cast<uint32_t>(spot_output[1]), 0x3F810000u);  // 1.0078125
  EXPECT_EQ(std::bit_cast<uint32_t>(spot_output[2]), 0x80000000u);  // -0
  EXPECT_EQ(std::bit_cast<uint32_t>(spot_output[3]), 0x7FC00000u);  // NaN
  EXPECT_EQ(std::bit_cast<uint32_t>(spot_output[4]), 0xFF800000u);  // -inf
  EXPECT_EQ(std::bit_cast<uint32_t>(spot_output[5]), 0x40490000u);  // 3.140625
}
