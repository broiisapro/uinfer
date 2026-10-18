#include "rope_table.h"

#include <uinfer/error.h>

#include <cmath>
#include <string>

namespace uinfer {

RopeTable::RopeTable(int max_pos, int head_dim, double theta) {
  if (max_pos < 1) {
    throw Error("RopeTable: max_pos must be >= 1, got " + std::to_string(max_pos));
  }
  if (head_dim < 2 || head_dim % 2 != 0) {
    throw Error("RopeTable: head_dim must be even and >= 2, got " + std::to_string(head_dim));
  }
  if (!(theta > 0.0)) {
    throw Error("RopeTable: theta must be positive, got " + std::to_string(theta));
  }
  max_pos_ = max_pos;
  head_dim_ = head_dim;
  const int half = head_dim / 2;
  cos_.resize(static_cast<size_t>(max_pos) * half);
  sin_.resize(static_cast<size_t>(max_pos) * half);
  for (int pos = 0; pos < max_pos; ++pos) {
    float* cos_row = cos_.data() + static_cast<size_t>(pos) * half;
    float* sin_row = sin_.data() + static_cast<size_t>(pos) * half;
    for (int i = 0; i < half; ++i) {
      const double inv_freq = std::pow(theta, -2.0 * static_cast<double>(i) / head_dim);
      const double angle = static_cast<double>(pos) * inv_freq;
      cos_row[i] = static_cast<float>(std::cos(angle));
      sin_row[i] = static_cast<float>(std::sin(angle));
    }
  }
}

int RopeTable::max_pos() const { return max_pos_; }

int RopeTable::head_dim() const { return head_dim_; }

int RopeTable::half_dim() const { return head_dim_ / 2; }

const float* RopeTable::cos(int pos) const {
  if (pos < 0 || pos >= max_pos_) {
    throw Error("RopeTable::cos: pos " + std::to_string(pos) + " outside [0, " +
                std::to_string(max_pos_) + ")");
  }
  return cos_.data() + static_cast<size_t>(pos) * half_dim();
}

const float* RopeTable::sin(int pos) const {
  if (pos < 0 || pos >= max_pos_) {
    throw Error("RopeTable::sin: pos " + std::to_string(pos) + " outside [0, " +
                std::to_string(max_pos_) + ")");
  }
  return sin_.data() + static_cast<size_t>(pos) * half_dim();
}

}  // namespace uinfer
