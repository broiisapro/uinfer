#pragma once

#include <memory>
#include <string>
#include <vector>

#include <uinfer/model.h>
#include <uinfer/scheduler.h>
#include <uinfer/tokenizer.h>

namespace uinfer::test {

/// The pinned Qwen tokenizer cut down to the 512 ids of the tiny model: the
/// first `text_tokens` (at most 509) entries, then <|endoftext|>=509,
/// <|im_start|>=510 and <|im_end|>=511. Chat prompts then only have ids the
/// model knows. With fewer text tokens, the ids between have no text.
Tokenizer TinyTokenizer(int text_tokens = 509);

/// The tiny fixture on the reference backend, where a batch changes no bit.
std::unique_ptr<Qwen2Model> TinyModel();

/// The text the request gets from a scheduler that runs nothing else.
struct Answer {
  std::string text;
  int prompt_tokens = 0;
  int completion_tokens = 0;
};
Answer AnswerAlone(const Tokenizer& tokenizer, const std::string& user_message, int max_tokens,
                   const SamplerConfig& sampler = {});

}  // namespace uinfer::test
