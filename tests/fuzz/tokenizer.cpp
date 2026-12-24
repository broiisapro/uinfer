#include <uinfer/tokenizer.h>

#include <algorithm>
#include <string_view>

#include "targets.h"

namespace uinfer_fuzz {

bool fuzz_tokenizer(Input input) {
  const std::filesystem::path path = write_input(input);
  const auto tokenizer = Accepted([&] { return ::uinfer::Tokenizer::from_file(path); });
  if (!tokenizer) {
    return false;
  }
  (void)tokenizer->special_id("<|im_end|>");

  // A made-up vocabulary may lack a byte, and then encode refuses the text.
  const std::string_view start(reinterpret_cast<const char*>(input.data()),
                               std::min<size_t>(input.size(), 200));
  for (const std::string_view text : {std::string_view("Hi <|im_end|>\n 12 é\xff"), start}) {
    for (const bool parse_special : {true, false}) {
      const auto ids = Accepted([&] { return tokenizer->encode(text, parse_special); });
      if (ids) {
        (void)Accepted([&] { return tokenizer->decode(*ids); });
      }
    }
  }
  return true;
}

}  // namespace uinfer_fuzz
