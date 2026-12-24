#include <gtest/gtest.h>

#include <atomic>
#include <filesystem>
#include <fstream>
#include <string>

#include <unistd.h>

#include <uinfer/error.h>
#include <uinfer/tokenizer.h>

namespace {

// Unique directory per call so concurrent test runs (agents, CI jobs on the
// same machine) never share a path.
std::filesystem::path UniqueTempDir() {
  static std::atomic<unsigned> counter{0};
  const auto dir = std::filesystem::temp_directory_path() /
                   ("uinfer-tokenizer-loader-" + std::to_string(::getpid()) + "-" +
                    std::to_string(counter.fetch_add(1)));
  std::filesystem::create_directories(dir);
  return dir;
}

class TempTokenizerFile {
 public:
  TempTokenizerFile() : dir_(UniqueTempDir()) {}

  std::filesystem::path Write(const std::string& contents, const std::string& name = "t.json") {
    const auto path = dir_ / name;
    std::ofstream out(path, std::ios::binary);
    out << contents;
    out.close();
    return path;
  }

  ~TempTokenizerFile() {
    std::error_code error;
    std::filesystem::remove_all(dir_, error);
  }

 private:
  std::filesystem::path dir_;
};

// The Qwen2 split pattern as it appears inside tokenizer.json (JSON escaping
// still to be applied: this raw string holds the JSON text, so each regex `\`
// must be written as `\\`).
constexpr const char* kQwenPatternJson =
    "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\\\r\\\\n\\\\p{L}\\\\p{N}]?\\\\p{L}+|\\\\p{N}| "
    "?[^\\\\s\\\\p{L}\\\\p{N}]+[\\\\r\\\\n]*|\\\\s*[\\\\r\\\\n]+|\\\\s+(?!\\\\S)|\\\\s+";

std::string MakeJson(const std::string& normalizer, const std::string& pre_tokenizer,
                     const std::string& model) {
  return "{\"normalizer\":" + normalizer + ",\"pre_tokenizer\":" + pre_tokenizer +
         ",\"model\":" + model + "}";
}

std::string CorrectPreTokenizer(const std::string& regex = kQwenPatternJson) {
  return "{\"type\":\"Sequence\",\"pretokenizers\":[{\"type\":\"Split\",\"pattern\":{\"Regex\":\"" +
         regex +
         "\"},\"behavior\":\"Isolated\",\"invert\":false},{\"type\":\"ByteLevel\","
         "\"use_regex\":false,\"add_prefix_space\":false}]}";
}

}  // namespace

TEST(Tokenizer, RejectsUnreadableAndMalformedFiles) {
  TempTokenizerFile files;
  EXPECT_THROW(uinfer::Tokenizer::from_file(files.Write("not json", "bad.json")), uinfer::Error);
  EXPECT_THROW(uinfer::Tokenizer::from_file("definitely-missing-tokenizer.json"), uinfer::Error);
}

TEST(Tokenizer, RejectsUnexpectedNormalizerAndPreTokenizer) {
  TempTokenizerFile files;
  const std::string nfd_normalizer = MakeJson("{\"type\":\"NFD\"}", CorrectPreTokenizer(),
                                              "{\"type\":\"BPE\",\"vocab\":{},\"merges\":[]}");
  EXPECT_THROW(uinfer::Tokenizer::from_file(files.Write(nfd_normalizer, "nfd.json")),
               uinfer::Error);

  const std::string split_only =
      MakeJson("{\"type\":\"NFC\"}",
               "{\"type\":\"Sequence\",\"pretokenizers\":[{\"type\":\"Split\",\"pattern\":"
               "{\"Regex\":\".\"},\"behavior\":\"Isolated\",\"invert\":false}]}",
               "{\"type\":\"BPE\",\"vocab\":{},\"merges\":[]}");
  EXPECT_THROW(uinfer::Tokenizer::from_file(files.Write(split_only, "split-only.json")),
               uinfer::Error);

  const std::string wrong_regex = MakeJson("{\"type\":\"NFC\"}", CorrectPreTokenizer("."),
                                           "{\"type\":\"BPE\",\"vocab\":{},\"merges\":[]}");
  EXPECT_THROW(uinfer::Tokenizer::from_file(files.Write(wrong_regex, "wrong-regex.json")),
               uinfer::Error);
}

TEST(Tokenizer, RejectsNonByteLevelBpeModels) {
  TempTokenizerFile files;
  const std::string wordpiece = MakeJson("{\"type\":\"NFC\"}", CorrectPreTokenizer(),
                                         "{\"type\":\"WordPiece\",\"vocab\":{},\"merges\":[]}");
  EXPECT_THROW(uinfer::Tokenizer::from_file(files.Write(wordpiece, "wordpiece.json")),
               uinfer::Error);

  const std::string byte_fallback =
      MakeJson("{\"type\":\"NFC\"}", CorrectPreTokenizer(),
               "{\"type\":\"BPE\",\"byte_fallback\":true,\"vocab\":{},\"merges\":[]}");
  EXPECT_THROW(uinfer::Tokenizer::from_file(files.Write(byte_fallback, "byte-fallback.json")),
               uinfer::Error);
}

TEST(Tokenizer, AcceptsAMinimalValidTokenizer) {
  TempTokenizerFile files;
  const std::string minimal = MakeJson(
      "{\"type\":\"NFC\"}", CorrectPreTokenizer(),
      "{\"type\":\"BPE\",\"vocab\":{\"a\":0,\"b\":1,\"ab\":2},\"merges\":[[\"a\",\"b\"]]}");
  const auto tokenizer = uinfer::Tokenizer::from_file(files.Write(minimal, "minimal.json"));
  EXPECT_EQ(tokenizer.encode("ab"), (std::vector<std::int32_t>{2}));
  EXPECT_EQ(tokenizer.encode("ba"), (std::vector<std::int32_t>{1, 0}));
  EXPECT_FALSE(tokenizer.special_id("<|endoftext|>").has_value());
}

// One entry with a huge id must not decide how much memory is taken, nor turn
// into another id when it is cut to 32 bits.
TEST(Tokenizer, RejectsIdsFarAboveTheNumberOfEntries) {
  TempTokenizerFile files;
  const auto load = [&](const std::string& vocab_id, const std::string& added_id) {
    std::string json =
        MakeJson("{\"type\":\"NFC\"}", CorrectPreTokenizer(),
                 "{\"type\":\"BPE\",\"vocab\":{\"a\":0,\"b\":" + vocab_id + "},\"merges\":[]}");
    json.insert(json.size() - 1,
                ",\"added_tokens\":[{\"id\":" + added_id + ",\"content\":\"<|end|>\"}]");
    return uinfer::Tokenizer::from_file(files.Write(json));
  };
  for (const std::string id : {"-1", "65539", "2000000000", "2147483647", "4294967301",
                               "1099511627776", "9223372036854775807", "18446744073709551615"}) {
    EXPECT_THROW(load(id, "2"), uinfer::Error) << id;
    EXPECT_THROW(load("1", id), uinfer::Error) << id;
  }
  // Gaps are allowed up to 65536 ids above the three entries.
  EXPECT_EQ(load("65538", "2").encode("b"), (std::vector<std::int32_t>{65538}));
  EXPECT_EQ(load("1", "65538").special_id("<|end|>"), 65538);
}
