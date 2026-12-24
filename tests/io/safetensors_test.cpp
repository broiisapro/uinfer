#include <uinfer/safetensors.h>

#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include <uinfer/error.h>
#include <uinfer/tensor.h>

#include "test_temp_dir.h"

namespace {

std::filesystem::path Fixture(const char* name) {
  return std::filesystem::path(UINFER_FIXTURES_DIR) / "io" / name;
}

void ExpectOpenError(const char* file, std::initializer_list<const char*> needles) {
  try {
    const uinfer::SafetensorsFile opened = uinfer::SafetensorsFile::open(Fixture(file));
    FAIL() << file << ": expected uinfer::Error";
  } catch (const uinfer::Error& error) {
    const std::string message = error.what();
    for (const char* needle : needles) {
      EXPECT_NE(message.find(needle), std::string::npos) << file << ": " << message;
    }
  }
}

template <typename Callable>
void ExpectReadError(Callable&& call, std::initializer_list<const char*> needles) {
  try {
    call();
    FAIL() << "expected uinfer::Error";
  } catch (const uinfer::Error& error) {
    const std::string message = error.what();
    for (const char* needle : needles) {
      EXPECT_NE(message.find(needle), std::string::npos) << message;
    }
  }
}

uint16_t ReadHalfBits(const uinfer::TensorView& view, size_t index) {
  uint16_t bits = 0;
  std::memcpy(&bits, view.data + index * sizeof(uint16_t), sizeof(bits));
  return bits;
}

}  // namespace

TEST(Safetensors, ParsesHeader) {
  const uinfer::SafetensorsFile file = uinfer::SafetensorsFile::open(Fixture("good.safetensors"));

  const std::vector<std::string> expected_names = {
      "matrix.bf16", "matrix.f32", "matrix.i8", "one.f16", "scalar.f32", "scalar.i8", "vector.f16",
  };
  EXPECT_EQ(file.names(), expected_names);
  EXPECT_EQ(file.find("no.such.tensor"), nullptr);
  EXPECT_EQ(file.find("__metadata__"), nullptr);

  const uinfer::TensorView* f32 = file.find("matrix.f32");
  ASSERT_NE(f32, nullptr);
  EXPECT_EQ(f32->dtype, uinfer::DType::F32);
  EXPECT_EQ(f32->shape, (std::vector<int64_t>{2, 2}));
  EXPECT_EQ(f32->numel(), 4);
  EXPECT_EQ(f32->nbytes, 16u);
  const float* f32_values = reinterpret_cast<const float*>(f32->data);
  EXPECT_EQ(f32_values[0], 1.0f);
  EXPECT_EQ(f32_values[1], -2.0f);
  EXPECT_EQ(f32_values[2], 3.5f);
  EXPECT_EQ(f32_values[3], 4.25f);

  const uinfer::TensorView* bf16 = file.find("matrix.bf16");
  ASSERT_NE(bf16, nullptr);
  EXPECT_EQ(bf16->dtype, uinfer::DType::BF16);
  EXPECT_EQ(bf16->shape, (std::vector<int64_t>{2, 3}));
  EXPECT_EQ(bf16->nbytes, 12u);
  std::vector<float> converted(6, 0.0f);
  uinfer::bf16_to_f32(reinterpret_cast<const uint16_t*>(bf16->data), converted.data(), 6);
  EXPECT_EQ(converted[0], 1.5f);
  EXPECT_EQ(converted[1], -2.25f);
  EXPECT_EQ(converted[2], 0.0f);
  EXPECT_EQ(converted[3], 3.0f);
  EXPECT_EQ(converted[4], 1024.0f);
  EXPECT_EQ(converted[5], -0.5f);

  const uinfer::TensorView* i8 = file.find("matrix.i8");
  ASSERT_NE(i8, nullptr);
  EXPECT_EQ(i8->dtype, uinfer::DType::I8);
  EXPECT_EQ(i8->numel(), 4);
  EXPECT_EQ(i8->nbytes, 4u);
  const int8_t* i8_values = reinterpret_cast<const int8_t*>(i8->data);
  EXPECT_EQ(i8_values[0], -128);
  EXPECT_EQ(i8_values[1], -1);
  EXPECT_EQ(i8_values[2], 0);
  EXPECT_EQ(i8_values[3], 127);

  const uinfer::TensorView* one_f16 = file.find("one.f16");
  ASSERT_NE(one_f16, nullptr);
  EXPECT_EQ(one_f16->dtype, uinfer::DType::F16);
  EXPECT_EQ(one_f16->shape, (std::vector<int64_t>{1}));
  EXPECT_EQ(one_f16->numel(), 1);
  EXPECT_EQ(one_f16->nbytes, 2u);
  EXPECT_EQ(ReadHalfBits(*one_f16, 0), 0x3400u);  // 0.25

  const uinfer::TensorView* vector_f16 = file.find("vector.f16");
  ASSERT_NE(vector_f16, nullptr);
  EXPECT_EQ(vector_f16->shape, (std::vector<int64_t>{4}));
  EXPECT_EQ(ReadHalfBits(*vector_f16, 0), 0x3800u);  // 0.5
  EXPECT_EQ(ReadHalfBits(*vector_f16, 1), 0xB400u);  // -0.25
  EXPECT_EQ(ReadHalfBits(*vector_f16, 2), 0x4000u);  // 2.0
  EXPECT_EQ(ReadHalfBits(*vector_f16, 3), 0xC400u);  // -4.0

  const uinfer::TensorView* scalar = file.find("scalar.f32");
  ASSERT_NE(scalar, nullptr);
  EXPECT_EQ(scalar->dtype, uinfer::DType::F32);
  EXPECT_TRUE(scalar->shape.empty());
  EXPECT_EQ(scalar->numel(), 1);
  EXPECT_EQ(scalar->nbytes, 4u);
  EXPECT_EQ(reinterpret_cast<const float*>(scalar->data)[0], 1.5f);

  const uinfer::TensorView* scalar_i8 = file.find("scalar.i8");
  ASSERT_NE(scalar_i8, nullptr);
  EXPECT_EQ(scalar_i8->dtype, uinfer::DType::I8);
  EXPECT_TRUE(scalar_i8->shape.empty());
  EXPECT_EQ(scalar_i8->nbytes, 1u);
  EXPECT_EQ(reinterpret_cast<const int8_t*>(scalar_i8->data)[0], -1);
}

TEST(Safetensors, RejectsHoles) {
  ExpectOpenError("holes.safetensors", {"hole", "b.f32"});
  ExpectOpenError("hole_before_first.safetensors", {"hole before the first", "a.f32"});
}

TEST(Safetensors, RejectsBadSize) {
  ExpectOpenError("bad_size.safetensors", {"b.f32", "data_offsets"});
}

TEST(Safetensors, RejectsOverlap) {
  ExpectOpenError("overlap.safetensors", {"overlapping", "a.f32", "b.f32"});
}

TEST(Safetensors, RejectsHugeHeader) {
  ExpectOpenError("huge_header.safetensors", {"header", "100 MB"});
  ExpectOpenError("header_past_eof.safetensors", {"header", "past the end of the file"});
}

TEST(Safetensors, RejectsUnknownDtype) {
  ExpectOpenError("unknown_dtype.safetensors", {"a.f64", "F64"});
}

TEST(Safetensors, RejectsMalformedJson) {
  ExpectOpenError("malformed_json.safetensors", {"malformed JSON"});
}

TEST(Safetensors, RejectsMissingFile) { ExpectOpenError("missing.safetensors", {"cannot open"}); }

TEST(Safetensors, MetadataRoundTrip) {
  const uinfer::SafetensorsFile file = uinfer::SafetensorsFile::open(Fixture("good.safetensors"));
  const std::map<std::string, std::string>& metadata = file.metadata();
  EXPECT_EQ(metadata.size(), 1u);
  ASSERT_EQ(metadata.count("producer"), 1u);
  EXPECT_EQ(metadata.at("producer"), "io_fixtures.py");
  EXPECT_EQ(file.find("__metadata__"), nullptr);
}

TEST(Safetensors, ReadTensorIntoMatchesTheMapping) {
  const uinfer::SafetensorsFile file = uinfer::SafetensorsFile::open(Fixture("good.safetensors"));
  for (const std::string& name : file.names()) {
    const uinfer::TensorView* view = file.find(name);
    ASSERT_NE(view, nullptr);
    std::vector<std::byte> copied(view->nbytes + 4, std::byte{0xAB});
    file.read_tensor_into(name, copied.data());
    EXPECT_EQ(std::memcmp(copied.data(), view->data, view->nbytes), 0) << name;
    // The read stops after the tensor's bytes and leaves the tail untouched.
    EXPECT_EQ(copied[view->nbytes], std::byte{0xAB}) << name;
  }
}

TEST(Safetensors, ReadTensorRangeCopiesTheRequestedSlice) {
  const uinfer::SafetensorsFile file = uinfer::SafetensorsFile::open(Fixture("good.safetensors"));
  const uinfer::TensorView* bf16 = file.find("matrix.bf16");
  ASSERT_NE(bf16, nullptr);
  ASSERT_EQ(bf16->nbytes, 12u);
  const auto* values = reinterpret_cast<const uint16_t*>(bf16->data);

  std::vector<uint16_t> middle(4, 0xFFFF);
  file.read_tensor_range("matrix.bf16", 4, middle.data(), 8);
  EXPECT_EQ(middle[0], values[2]);
  EXPECT_EQ(middle[1], values[3]);
  EXPECT_EQ(middle[2], values[4]);
  EXPECT_EQ(middle[3], values[5]);

  // A zero-length read at the end of the tensor is a no-op.
  file.read_tensor_range("matrix.bf16", bf16->nbytes, nullptr, 0);

  // Reading through the new API does not disturb the mapped bytes.
  EXPECT_EQ(reinterpret_cast<const uint16_t*>(bf16->data)[0], values[0]);
}

TEST(Safetensors, ReadTensorRejectsBadRequests) {
  const uinfer::SafetensorsFile file = uinfer::SafetensorsFile::open(Fixture("good.safetensors"));
  std::byte byte = std::byte{0};

  ExpectReadError([&] { file.read_tensor_into("no.such.tensor", &byte); },
                  {"no.such.tensor", "no such tensor"});
  ExpectReadError([&] { file.read_tensor_range("no.such.tensor", 0, &byte, 1); },
                  {"no.such.tensor", "no such tensor"});
  // matrix.f32 is 16 bytes: a 12..20 range is past the end.
  ExpectReadError([&] { file.read_tensor_range("matrix.f32", 12, &byte, 8); },
                  {"matrix.f32", "exceeds", "16 bytes"});
  ExpectReadError([&] { file.read_tensor_range("matrix.f32", 17, &byte, 0); },
                  {"matrix.f32", "exceeds"});
  ExpectReadError(
      [&] { file.read_tensor_range("matrix.f32", std::numeric_limits<uint64_t>::max(), &byte, 8); },
      {"matrix.f32", "exceeds"});
  ExpectReadError([&] { file.read_tensor_range("matrix.f32", 0, nullptr, 4); },
                  {"matrix.f32", "destination is null"});
}

TEST(Safetensors, MoveKeepsViewsValidUntilDestroyed) {
  uinfer::SafetensorsFile file = uinfer::SafetensorsFile::open(Fixture("good.safetensors"));
  const uinfer::TensorView* before = file.find("matrix.f32");
  ASSERT_NE(before, nullptr);
  const std::byte* data = before->data;
  const float first_value = reinterpret_cast<const float*>(before->data)[0];

  // The mapping is heap-owned and the views are direct pointers into it, so a
  // move transfers ownership without invalidating them.
  uinfer::SafetensorsFile moved = std::move(file);
  const uinfer::TensorView* after = moved.find("matrix.f32");
  ASSERT_NE(after, nullptr);
  EXPECT_EQ(after, before);
  EXPECT_EQ(after->data, data);
  EXPECT_EQ(reinterpret_cast<const float*>(after->data)[0], first_value);

  // Move assignment replaces the mapping; the new owner's views are valid.
  uinfer::SafetensorsFile replacement = uinfer::SafetensorsFile::open(Fixture("good.safetensors"));
  moved = std::move(replacement);
  const uinfer::TensorView* reassigned = moved.find("matrix.f32");
  ASSERT_NE(reassigned, nullptr);
  EXPECT_EQ(reinterpret_cast<const float*>(reassigned->data)[0], first_value);
  EXPECT_EQ(reassigned->numel(), 4);
}

namespace {

// Opens a file with this header and `data_bytes` zero bytes after it.
void ExpectHeaderError(const std::string& header, size_t data_bytes,
                       std::initializer_list<const char*> needles) {
  SCOPED_TRACE(header);
  const uinfer_test::TempDir dir;
  const std::filesystem::path path = dir.path() / "damaged.safetensors";
  std::string bytes;
  for (int i = 0; i < 8; ++i) {
    bytes.push_back(static_cast<char>((header.size() >> (8 * i)) & 0xFFu));
  }
  bytes += header + std::string(data_bytes, '\0');
  std::ofstream(path, std::ios::binary) << bytes;
  ExpectReadError([&] { uinfer::SafetensorsFile::open(path); }, needles);
}

std::string Entry(const std::string& shape, const std::string& offsets) {
  return R"({"t":{"dtype":"F32","shape":)" + shape + R"(,"data_offsets":)" + offsets + "}}";
}

}  // namespace

TEST(Safetensors, RejectsDataOutsideTheFile) {
  // One float too many, and offsets that would wrap around.
  ExpectHeaderError(Entry("[3]", "[0,12]"), 8, {"'t'", "ends at byte 12", "only 8 bytes"});
  ExpectHeaderError(Entry("[1]", "[8,4]"), 8, {"'t'", "end precedes begin"});
  ExpectHeaderError(Entry("[1]", "[-4,0]"), 8, {"'t'", "negative data_offsets"});
  ExpectHeaderError(Entry("[1]", "[18446744073709551612,18446744073709551615]"), 8, {"'t'"});
}

TEST(Safetensors, RejectsShapesThatOverflow) {
  // Products that are small again after wrapping at 2^64.
  ExpectHeaderError(Entry("[4294967296,4294967296]", "[0,0]"), 0, {"shape product overflows"});
  ExpectHeaderError(Entry("[4611686018427387904]", "[0,0]"), 0, {"tensor size overflows"});
  ExpectHeaderError(Entry("[18446744073709551615]", "[0,0]"), 0, {"does not fit in int64"});
  ExpectHeaderError(Entry("[-1]", "[0,4]"), 4, {"negative shape entry"});
  ExpectHeaderError(Entry("[1.5]", "[0,4]"), 4, {"shape entry must be an integer"});
}

TEST(Safetensors, RejectsHeadersOfTheWrongForm) {
  ExpectHeaderError("[]", 0, {"must be a JSON object"});
  ExpectHeaderError(R"({"__metadata__":1})", 0, {"'__metadata__' must be an object"});
  ExpectHeaderError(R"({"__metadata__":{"a":1}})", 0, {"must be a string"});
  ExpectHeaderError(R"({"t":1})", 0, {"'t'", "JSON object"});
  ExpectHeaderError(R"({"t":{"shape":[1],"data_offsets":[0,4]}})", 4, {"'dtype'"});
  ExpectHeaderError(R"({"t":{"dtype":"F32","data_offsets":[0,4]}})", 4, {"'shape'"});
  ExpectHeaderError(R"({"t":{"dtype":"F32","shape":[1]}})", 4, {"'data_offsets'"});
  ExpectHeaderError(Entry("[1]", "[0]"), 4, {"'data_offsets'"});
}

TEST(Safetensors, RejectsFilesTooShortForAHeader) {
  const uinfer_test::TempDir dir;
  const std::filesystem::path path = dir.path() / "short.safetensors";
  for (const size_t size : {0u, 7u}) {
    std::ofstream(path, std::ios::binary) << std::string(size, '\0');
    ExpectReadError([&] { uinfer::SafetensorsFile::open(path); }, {"shorter than the 8-byte"});
  }
  ExpectReadError([&] { uinfer::SafetensorsFile::open(dir.path()); }, {"not a regular file"});
}

TEST(Safetensors, AFileThatShrinksWhileOpenIsAnError) {
  const uinfer_test::TempDir dir;
  const std::filesystem::path path = dir.path() / "shrinks.safetensors";
  std::filesystem::copy_file(Fixture("good.safetensors"), path);
  const uinfer::SafetensorsFile file = uinfer::SafetensorsFile::open(path);
  std::filesystem::resize_file(path, 8);
  std::vector<float> values(4);
  ExpectReadError([&] { file.read_tensor_into("matrix.f32", values.data()); },
                  {"matrix.f32", "file ended before"});
}
