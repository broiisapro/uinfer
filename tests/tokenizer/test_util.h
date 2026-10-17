#pragma once

#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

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

inline std::vector<CorpusRecord> LoadCorpus(const std::string& relative) {
  std::ifstream input(FixturePath(relative));
  if (!input) throw std::runtime_error("cannot open " + FixturePath(relative));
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

// Encodes every record and reports the first 10 mismatches with the text, the
// expected ids and the actual ids.
inline void CheckCorpusExact(const std::string& relative) {
  const auto& tokenizer = SharedTokenizer();
  const auto records = LoadCorpus(relative);
  ASSERT_FALSE(records.empty()) << relative;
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
  EXPECT_EQ(mismatches, 0u) << relative << " mismatches (" << records.size() << " records)"
                            << report;
}

}  // namespace tokenizer_test
