#include <gtest/gtest.h>

#include <atomic>
#include <thread>
#include <vector>

#include "report/bounded_queue.h"
#include "report/frame_ring.h"

using namespace mm::report;

TEST(BoundedQueue, DropOldestWhenFull) {
  BoundedQueue<int> q(4);
  for (int i = 0; i < 10; ++i) q.push(i);

  EXPECT_EQ(q.size(), 4u);
  EXPECT_EQ(q.dropped(), 6u);

  // 剩下的是最后 4 个
  int v = 0;
  std::vector<int> got;
  while (q.try_pop(v)) got.push_back(v);
  EXPECT_EQ(got, (std::vector<int>{6, 7, 8, 9}));
}

TEST(BoundedQueue, PushUnderCapacityKeepsAll) {
  BoundedQueue<int> q(8);
  for (int i = 0; i < 8; ++i) EXPECT_TRUE(q.push(i));
  EXPECT_EQ(q.size(), 8u);
  EXPECT_EQ(q.dropped(), 0u);
}

TEST(BoundedQueue, ShutdownWakesBlockingPop) {
  BoundedQueue<int> q(4);
  std::atomic<bool> returned{false};
  std::thread t([&] {
    int v = 0;
    const bool ok = q.pop(v);
    returned.store(!ok);  // shutdown 后 pop 应返回 false
  });

  std::this_thread::sleep_for(std::chrono::milliseconds(30));
  q.shutdown();
  t.join();
  EXPECT_TRUE(returned.load());
}

TEST(BoundedQueue, ConcurrentProducerConsumer) {
  constexpr int kTotal = 100000;
  BoundedQueue<int> q(64);  // 故意做小，让丢弃发生

  std::atomic<long> consumed{0};
  std::atomic<long> last_seen{-1};
  std::atomic<bool> order_ok{true};

  std::thread consumer([&] {
    int v = 0;
    while (consumed.load() < kTotal) {
      if (!q.pop(v)) break;
      if (v <= last_seen.load()) order_ok.store(false);
      last_seen.store(v);
      consumed.fetch_add(1);
    }
  });

  for (int i = 0; i < kTotal; ++i) q.push(i);
  while (consumed.load() < kTotal && q.size() > 0) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  q.shutdown();
  consumer.join();

  EXPECT_TRUE(order_ok.load()) << "消费者看到的顺序必须单调";
  EXPECT_GT(consumed.load(), 0);
}

TEST(FrameRing, DropsByBytesNotByCount) {
  FrameRing ring(100);
  ring.push(std::vector<uint8_t>(40), Clock::now());
  ring.push(std::vector<uint8_t>(40), Clock::now());
  EXPECT_EQ(ring.size(), 2u);
  EXPECT_EQ(ring.bytes(), 80u);

  // 再来 40B 会挤掉最老的一条
  ring.push(std::vector<uint8_t>(40), Clock::now());
  EXPECT_EQ(ring.size(), 2u);
  EXPECT_EQ(ring.bytes(), 80u);
  EXPECT_EQ(ring.dropped(), 1u);

  FrameRing::Entry e;
  ASSERT_TRUE(ring.pop(e));
  EXPECT_EQ(e.wire.size(), 40u);
}

TEST(FrameRing, RejectsFrameLargerThanCapacity) {
  FrameRing ring(64);
  ring.push(std::vector<uint8_t>(128), Clock::now());
  EXPECT_TRUE(ring.empty());
  EXPECT_EQ(ring.dropped(), 1u);
}

TEST(FrameRing, PopIsFifo) {
  FrameRing ring(1024);
  for (uint8_t i = 0; i < 3; ++i) {
    ring.push(std::vector<uint8_t>{i}, Clock::now());
  }
  FrameRing::Entry e;
  for (uint8_t i = 0; i < 3; ++i) {
    ASSERT_TRUE(ring.pop(e));
    ASSERT_EQ(e.wire.size(), 1u);
    EXPECT_EQ(e.wire[0], i);
  }
  EXPECT_FALSE(ring.pop(e));
}
