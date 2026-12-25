#include "text_stream.h"

#include <algorithm>
#include <string_view>
#include <utility>

namespace uinfer::serving {

TextStream::TextStream(const Tokenizer& tokenizer, std::vector<std::string> stops)
    : decoder_(tokenizer), stops_(std::move(stops)) {}

std::string TextStream::push(int32_t token) {
  if (stopped_) {
    return {};
  }
  held_ += decoder_.push(token);
  return take(false);
}

std::string TextStream::finish() {
  if (stopped_) {
    return {};
  }
  held_ += decoder_.flush();
  return take(true);
}

std::string TextStream::take(bool last) {
  size_t end = std::string::npos;
  for (const std::string& stop : stops_) {
    end = std::min(end, held_.find(stop));
  }
  if (end != std::string::npos) {
    stopped_ = true;
    std::string text = held_.substr(0, end);
    held_.clear();
    return text;
  }

  size_t keep = 0;
  if (!last) {
    const std::string_view held = held_;
    for (const std::string& stop : stops_) {
      for (size_t size = std::min(held.size(), stop.size() - 1); size > keep; --size) {
        if (held.substr(held.size() - size) == std::string_view(stop).substr(0, size)) {
          keep = size;
          break;
        }
      }
    }
  }
  std::string text = held_.substr(0, held_.size() - keep);
  held_.erase(0, text.size());
  return text;
}

}  // namespace uinfer::serving
