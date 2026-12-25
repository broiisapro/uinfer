#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <optional>
#include <span>
#include <string>

#include <uinfer/error.h>

// One function per kind of outside data. Each hands the input to the real
// reader and, when the reader accepts it, checks what the header promises about
// the result. A reader may only refuse an input with uinfer::Error: any other
// exception, a sanitizer report, a hang or a failed Check is a bug. The functions
// return whether the reader accepted the input. For the chat server, which reads
// from a connection, the input is a request; see server.cpp.
//
// The functions run in two ways: driven by libFuzzer (libfuzzer_main.cpp,
// preset linux-fuzz) and once per known input as normal tests (corpus_test.cpp).
namespace uinfer_fuzz {

using Input = std::span<const uint8_t>;

bool fuzz_safetensors(Input input);
bool fuzz_config(Input input);
bool fuzz_tokenizer(Input input);
bool fuzz_uinfer(Input input);
bool fuzz_npy(Input input);
bool fuzz_server(Input input);

// The input as a file, because the readers take a path. There is one such file
// per process and name; it holds the bytes of the latest call.
std::filesystem::path write_input(Input input);
// A second path beside it, for targets that write a file themselves.
std::filesystem::path output_path();

inline void Check(bool holds, const char* promise) {
  if (!holds) {
    std::fprintf(stderr, "broken promise: %s\n", promise);
    std::abort();
  }
}

// What `read` returns, or nothing when it refuses the input the proper way.
template <typename Read>
auto Accepted(const Read& read) -> std::optional<decltype(read())> {
  try {
    return read();
  } catch (const ::uinfer::Error&) {
    return std::nullopt;
  }
}

}  // namespace uinfer_fuzz
