#include "../../src/serve/connections.h"

#include <sys/socket.h>

#include <chrono>
#include <functional>
#include <memory>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

namespace {

using uinfer::serving::Connections;
using uinfer::serving::ConnectionThreads;
using uinfer::serving::kMaxWaitingConnections;

// httplib's pool while none of its new threads has started: a job counts as
// waiting until one takes it.
class UnstartedPool : public httplib::TaskQueue {
 public:
  explicit UnstartedPool(size_t max_waiting) : max_waiting_(max_waiting) {}
  bool enqueue(std::function<void()> job) override {
    if (max_waiting_ > 0 && jobs.size() >= max_waiting_) {
      return false;
    }
    jobs.push_back(std::move(job));
    return true;
  }
  void shutdown() override {}

  std::vector<std::function<void()>> jobs;

 private:
  const size_t max_waiting_;
};

TEST(ConnectionThreads, RoomDoesNotDependOnHowFastThreadsStart) {
  constexpr size_t kThreads = 40;
  constexpr size_t kRoom = kThreads + kMaxWaitingConnections;
  const int socket = ::socket(AF_INET, SOCK_STREAM, 0);
  ASSERT_GE(socket, 0);
  Connections connections;
  UnstartedPool* pool = nullptr;
  ConnectionThreads threads(connections, kThreads, std::chrono::seconds(30),
                            [&](size_t, size_t max_waiting) {
                              auto made = std::make_unique<UnstartedPool>(max_waiting);
                              pool = made.get();
                              return made;
                            });
  size_t served = 0;
  const auto connect = [&] {
    return connections.accept(socket) && threads.enqueue([&] { ++served; });
  };
  for (size_t i = 0; i < kRoom; ++i) {
    EXPECT_TRUE(connect()) << "connection " << i;
  }
  EXPECT_FALSE(connect());
  // One that ends makes room for exactly one.
  pool->jobs.front()();
  EXPECT_TRUE(connect());
  EXPECT_FALSE(connect());
  for (size_t i = 1; i < pool->jobs.size(); ++i) {
    pool->jobs[i]();
  }
  EXPECT_EQ(served, kRoom + 1);
  threads.shutdown();
  ::close(socket);
}

}  // namespace
