// Temporary: three deliberate bugs that a normal build does not notice, to see
// that the sanitizer jobs fail. Never merged.
#include <cstdlib>
#include <thread>

#include <gtest/gtest.h>

namespace {

__attribute__((noinline)) int ReadAt(const volatile int* data, int index) { return data[index]; }

}  // namespace

TEST(Planted, HeapOverflow) {
  int* data = static_cast<int*>(std::calloc(5, sizeof(int)));
  ASSERT_NE(data, nullptr);
  volatile int sink = ReadAt(data, 5);
  (void)sink;
  std::free(data);
}

TEST(Planted, Leak) {
  void* volatile lost = std::malloc(1234);
  ASSERT_NE(lost, nullptr);
  lost = nullptr;
}

TEST(Planted, DataRace) {
  int counter = 0;
  std::thread first([&] { counter += 1; });
  std::thread second([&] { counter += 1; });
  first.join();
  second.join();
  EXPECT_GE(counter, 1);
}
