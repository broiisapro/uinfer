#include <gtest/gtest.h>

#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "../../src/tokenizer/internal.h"

namespace {

using uinfer::tokenizer_detail::nfc_normalize;
using uinfer::tokenizer_detail::split_pretokens;

std::vector<std::string> Pieces(std::string_view text) {
  std::vector<std::string> pieces;
  for (const auto& [begin, end] : split_pretokens(text)) {
    pieces.emplace_back(text.substr(begin, end - begin));
  }
  return pieces;
}

void ExpectPieces(std::string_view text, const std::vector<std::string>& expected) {
  EXPECT_EQ(Pieces(text), expected) << "input: " << std::string(text);
}

}  // namespace

// Every expectation here is the reference pre-tokenization of the Qwen2
// pattern; the inputs are NFC (the pipeline normalizes before this step).
TEST(Tokenizer, PreTokenizeContractions) {
  ExpectPieces("don't", {"don", "'t"});
  ExpectPieces("DON'T", {"DON", "'T"});
  ExpectPieces("we'll", {"we", "'ll"});
  ExpectPieces("We'Ll", {"We", "'Ll"});
  ExpectPieces("it's", {"it", "'s"});
  ExpectPieces("you've", {"you", "'ve"});
  ExpectPieces("I'm", {"I", "'m"});
  ExpectPieces("he'd", {"he", "'d"});
  ExpectPieces("can't", {"can", "'t"});
  ExpectPieces("o'clock", {"o", "'clock"});
  ExpectPieces("s'", {"s", "'"});
  ExpectPieces("'s", {"'s"});
  ExpectPieces("''s", {"''", "s"});
  ExpectPieces("'t", {"'t"});
  ExpectPieces("'re", {"'re"});
  ExpectPieces("'ve", {"'ve"});
  ExpectPieces("'m", {"'m"});
  ExpectPieces("'ll", {"'ll"});
  ExpectPieces("'d", {"'d"});
  ExpectPieces("'r", {"'r"});
  ExpectPieces("d'Artagnan", {"d", "'Artagnan"});
  // Simple case folding: U+017F (long s) folds to 's', so this is a
  // contraction, not an optional-prefix letter run.
  ExpectPieces("'\u017fx", {"'\u017f", "x"});
}

TEST(Tokenizer, PreTokenizeLetterRunsWithOptionalPrefix) {
  ExpectPieces("hello world", {"hello", " world"});
  ExpectPieces(" word", {" word"});
  ExpectPieces("!word", {"!word"});
  ExpectPieces("?word", {"?word"});
  ExpectPieces("(x)", {"(x", ")"});
  ExpectPieces("The quick brown fox.", {"The", " quick", " brown", " fox", "."});
  ExpectPieces("\u00a0word", {"\u00a0word"});
  ExpectPieces("\u3000word", {"\u3000word"});
  ExpectPieces("\tword", {"\tword"});
  ExpectPieces("\u2028word", {"\u2028word"});
  ExpectPieces("a\u00a0b", {"a", "\u00a0b"});
  ExpectPieces("a\u3000b", {"a", "\u3000b"});
  ExpectPieces("caf\u00e9", {"caf\u00e9"});
  ExpectPieces("\u4e2d\u6587", {"\u4e2d\u6587"});
  ExpectPieces("\u0645\u0631\u062d\u0628\u0627", {"\u0645\u0631\u062d\u0628\u0627"});
}

TEST(Tokenizer, PreTokenizeDigitsIndividually) {
  ExpectPieces("0", {"0"});
  ExpectPieces("2026", {"2", "0", "2", "6"});
  ExpectPieces("a1b2", {"a", "1", "b", "2"});
  ExpectPieces("3.14159", {"3", ".", "1", "4", "1", "5", "9"});
  ExpectPieces("\u0661\u0662\u0663", {"\u0661", "\u0662", "\u0663"});
  ExpectPieces("\u2460\u2461", {"\u2460", "\u2461"});
}

TEST(Tokenizer, PreTokenizePunctuationRuns) {
  ExpectPieces("!!!", {"!!!"});
  ExpectPieces("?!", {"?!"});
  ExpectPieces("word!", {"word", "!"});
  ExpectPieces(" ?", {" ?"});
  ExpectPieces("!!\n\n", {"!!\n\n"});
  ExpectPieces("a!!!b", {"a", "!!!", "b"});
  ExpectPieces("a...b", {"a", "...", "b"});
  ExpectPieces("a , b", {"a", " ,", " b"});
}

TEST(Tokenizer, PreTokenizeNewlineRuns) {
  ExpectPieces("\n", {"\n"});
  ExpectPieces("\n\n", {"\n\n"});
  ExpectPieces("\r\n", {"\r\n"});
  ExpectPieces("\r\n\r\n", {"\r\n\r\n"});
  ExpectPieces("x  \n", {"x", "  \n"});
  ExpectPieces("a\r\nb", {"a", "\r\n", "b"});
  ExpectPieces(" \n ", {" \n", " "});
  ExpectPieces("\t\t\n", {"\t\t\n"});
  ExpectPieces("x \n", {"x", " \n"});
}

TEST(Tokenizer, PreTokenizeTrailingWhitespaceLookahead) {
  ExpectPieces("a b", {"a", " b"});
  ExpectPieces("a  b", {"a", " ", " b"});
  ExpectPieces("a   b", {"a", "  ", " b"});
  ExpectPieces("x  y  z", {"x", " ", " y", " ", " z"});
  ExpectPieces("x   ", {"x", "   "});
  ExpectPieces("  ", {"  "});
  ExpectPieces(" ", {" "});
  ExpectPieces("\t", {"\t"});
  ExpectPieces("\t\t", {"\t\t"});
  ExpectPieces("a\t\tb", {"a", "\t", "\tb"});
  ExpectPieces("a \t b", {"a", " \t", " b"});
  ExpectPieces("\u00a0\u00a0", {"\u00a0\u00a0"});
  ExpectPieces("a \u00a0\t b", {"a", " \u00a0\t", " b"});
}

TEST(Tokenizer, PreTokenizeCombiningMarksAreOther) {
  ExpectPieces("q\u0323\u0307", {"q", "\u0323\u0307"});
  ExpectPieces("\u0928\u092e\u0938\u094d\u0924\u0947",
               {"\u0928\u092e\u0938", "\u094d\u0924", "\u0947"});
}

TEST(Tokenizer, PreTokenizeEmoji) {
  ExpectPieces("\U0001f600", {"\U0001f600"});
  ExpectPieces("a\U0001f600b", {"a", "\U0001f600b"});
  ExpectPieces("word\U0001f600", {"word", "\U0001f600"});
}

TEST(Tokenizer, PreTokenizeInvalidUtf8TilesByteWise) {
  // An invalid byte counts as "other": it can prefix a letter run (like any
  // punctuation) and otherwise becomes part of a punctuation run, so the
  // pieces still tile the input byte for byte.
  ExpectPieces(
      "\xFF"
      "abc",
      {"\xFF"
       "abc"});
  ExpectPieces(
      "a"
      "\xFF"
      "b",
      {"a",
       "\xFF"
       "b"});
  ExpectPieces("a\xC3", {"a", "\xC3"});
  ExpectPieces("\xE4\xB8", {"\xE4\xB8"});
}

TEST(Tokenizer, NfcNormalizeComposesAndReorders) {
  EXPECT_EQ(nfc_normalize("cafe\u0301"), "caf\u00e9");
  EXPECT_EQ(nfc_normalize("q\u0307\u0323"), "q\u0323\u0307");
  EXPECT_EQ(nfc_normalize("\u1100\u1161"), "\uAC00");
  EXPECT_EQ(nfc_normalize("plain ASCII"), "plain ASCII");
  EXPECT_EQ(nfc_normalize(""), "");
  const std::string invalid = "\xE4\xB8";
  EXPECT_EQ(nfc_normalize(invalid), invalid);
}
