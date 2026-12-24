#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <optional>

namespace uinfer::detail {

struct Chunk {
  int64_t begin = 0;
  int64_t end = 0;
};

/// Deterministic partition of [begin, end) into at most `max_chunks` contiguous
/// chunks. Every chunk starts at begin + k*grain; only the last chunk may end
/// off a grain boundary. The partition depends only on the constructor's
/// arguments, never on timing.
class Partition {
 public:
  Partition() = default;

  Partition(int64_t begin, int64_t end, int64_t grain, int64_t max_chunks) {
    const int64_t total = end - begin;
    if (total <= 0) {
      return;
    }
    const int64_t full_units = total / grain;
    const int64_t remainder = total % grain;
    const int64_t units = full_units + (remainder > 0 ? 1 : 0);
    count_ = std::min<int64_t>(max_chunks, units);
    base_ = full_units / count_;
    extra_ = full_units % count_;
    begin_ = begin;
    end_ = end;
    grain_ = grain;
  }

  int64_t count() const { return count_; }

  Chunk chunk(int64_t index) const {
    const int64_t first_unit = index * base_ + std::min(index, extra_);
    const int64_t units = base_ + (index < extra_ ? 1 : 0);
    Chunk result;
    result.begin = begin_ + first_unit * grain_;
    result.end = (index + 1 == count_) ? end_ : result.begin + units * grain_;
    return result;
  }

 private:
  int64_t count_ = 0;
  int64_t base_ = 0;
  int64_t extra_ = 0;
  int64_t begin_ = 0;
  int64_t end_ = 0;
  int64_t grain_ = 0;
};

/// Hands out chunk indices of one job at a time, each index exactly once.
///
/// Jobs are numbered. A thread that is late, and still holds the number of a
/// finished job, gets nothing from the job that replaced it: the job number,
/// the next index and the count share one atomic word, so checking them and
/// taking the index is a single step.
class ChunkQueue {
 public:
  /// The most chunks one job can have; the count is stored in 16 bits.
  static constexpr int64_t kMaxChunks = 65535;

  /// Opens job `job` with the indices [first, count) available, where
  /// first <= count <= kMaxChunks. Only call it when every index of the
  /// previous job has been taken.
  void Open(uint32_t job, uint32_t first, uint32_t count) {
    word_.store(Pack(job, first, count), std::memory_order_release);
  }

  /// The next index of job `job`, or nothing when the job is used up or is no
  /// longer the open one.
  std::optional<uint32_t> Take(uint32_t job) {
    uint64_t word = word_.load(std::memory_order_acquire);
    for (;;) {
      const uint32_t next = static_cast<uint32_t>(word >> 16) & 0xffffu;
      const uint32_t count = static_cast<uint32_t>(word) & 0xffffu;
      if (static_cast<uint32_t>(word >> 32) != job || next >= count) {
        return std::nullopt;
      }
      if (word_.compare_exchange_weak(word, Pack(job, next + 1, count), std::memory_order_acq_rel,
                                      std::memory_order_acquire)) {
        return next;
      }
    }
  }

 private:
  static uint64_t Pack(uint32_t job, uint32_t next, uint32_t count) {
    return (static_cast<uint64_t>(job) << 32) | (static_cast<uint64_t>(next) << 16) | count;
  }

  std::atomic<uint64_t> word_{0};
};

}  // namespace uinfer::detail
