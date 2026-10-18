#pragma once

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <unistd.h>

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <uinfer/tokenizer.h>

namespace tokenizer_test {

inline std::string FixturePath(const std::string& relative) {
  return std::string(UINFER_FIXTURES_DIR) + "/" + relative;
}

// One process-wide tokenizer instance: loading the 7 MB tokenizer.json is
// expensive and every test in a binary uses the same pinned file.
inline const uinfer::Tokenizer& SharedTokenizer() {
  static const uinfer::Tokenizer tokenizer =
      uinfer::Tokenizer::from_file(FixturePath("qwen2.5-tokenizer/tokenizer.json"));
  return tokenizer;
}

struct CorpusRecord {
  std::string text;
  std::vector<std::int32_t> ids;
};

inline std::vector<CorpusRecord> LoadCorpusFile(const std::string& path) {
  std::ifstream input(path);
  if (!input) throw std::runtime_error("cannot open " + path);
  std::vector<CorpusRecord> records;
  std::string line;
  while (std::getline(input, line)) {
    if (line.empty()) continue;
    const auto json = nlohmann::json::parse(line);
    records.push_back(
        {json.at("text").get<std::string>(), json.at("ids").get<std::vector<std::int32_t>>()});
  }
  return records;
}

inline std::vector<CorpusRecord> LoadCorpus(const std::string& relative) {
  return LoadCorpusFile(FixturePath(relative));
}

// Encodes every record and reports the first 10 mismatches with the text, the
// expected ids and the actual ids.
inline void CheckCorpusRecordsExact(const std::vector<CorpusRecord>& records,
                                    const std::string& label) {
  const auto& tokenizer = SharedTokenizer();
  ASSERT_FALSE(records.empty()) << label;
  std::size_t mismatches = 0;
  std::string report;
  for (const auto& record : records) {
    const auto actual = tokenizer.encode(record.text);
    if (actual == record.ids) continue;
    if (mismatches < 10) {
      report += "\n  text     = " + nlohmann::json(record.text).dump();
      report += "\n  expected = " + nlohmann::json(record.ids).dump();
      report += "\n  actual   = " + nlohmann::json(actual).dump();
    }
    ++mismatches;
  }
  EXPECT_EQ(mismatches, 0u) << label << " mismatches (" << records.size() << " records)" << report;
}

inline void CheckCorpusExact(const std::string& relative) {
  CheckCorpusRecordsExact(LoadCorpus(relative), relative);
}

inline void CheckCorpusFileExact(const std::string& path) {
  CheckCorpusRecordsExact(LoadCorpusFile(path), path + " (extra corpus)");
}

// The Qwen2 split pattern as it must appear inside tokenizer.json (the JSON
// text needs a doubled backslash for every regex backslash).
inline std::string MinimalTokenizerJson(const std::string& vocab_json,
                                        const std::string& merges_json = "[]") {
  static constexpr const char* kPatternJson =
      "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\\\r\\\\n\\\\p{L}\\\\p{N}]?\\\\p{L}+|\\\\p{N}| "
      "?[^\\\\s\\\\p{L}\\\\p{N}]+[\\\\r\\\\n]*|\\\\s*[\\\\r\\\\n]+|\\\\s+(?!\\\\S)|\\\\s+";
  return std::string(
             "{\"normalizer\":{\"type\":\"NFC\"},\"pre_tokenizer\":{\"type\":\"Sequence\","
             "\"pretokenizers\":[{\"type\":\"Split\",\"pattern\":{\"Regex\":\"") +
         kPatternJson +
         "\"},\"behavior\":\"Isolated\",\"invert\":false},{\"type\":\"ByteLevel\","
         "\"use_regex\":false,\"add_prefix_space\":false}]},\"model\":{\"type\":\"BPE\","
         "\"vocab\":" +
         vocab_json + ",\"merges\":" + merges_json + "}}";
}

// Writes `json_text` to a unique temp directory, loads a tokenizer from it and
// removes the file again; the tokenizer keeps everything in memory.
inline uinfer::Tokenizer LoadTokenizerJson(const std::string& json_text) {
  static std::atomic<unsigned> counter{0};
  const auto dir = std::filesystem::temp_directory_path() /
                   ("uinfer-tokenizer-test-" + std::to_string(::getpid()) + "-" +
                    std::to_string(counter.fetch_add(1)));
  std::filesystem::create_directories(dir);
  const auto path = dir / "tokenizer.json";
  {
    std::ofstream out(path, std::ios::binary);
    out << json_text;
  }
  uinfer::Tokenizer tokenizer = uinfer::Tokenizer::from_file(path);
  std::error_code error;
  std::filesystem::remove_all(dir, error);
  return tokenizer;
}

}  // namespace tokenizer_test
