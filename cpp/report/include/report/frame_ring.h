// 断网期间的本地缓存：按"字节上限"而不是"帧数上限"来淘汰，
// 因为帧长可变（一条 LLM 预警的 payload 比一条检测结果长得多），
// 按帧数限制会让内存占用失控。
//
// 线程模型：只在网络线程内部使用，不加锁。
#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <vector>

namespace mm {
namespace report {

using Clock = std::chrono::steady_clock;

class FrameRing {
 public:
  struct Entry {
    std::vector<uint8_t> wire;  // 已编码整帧，可直接 send
    Clock::time_point enq;      // 入队时刻，用来算上报延迟
  };

  explicit FrameRing(size_t max_bytes);

  // 超限时丢最旧。单帧本身就超过 max_bytes 时直接丢弃并计数。
  void push(std::vector<uint8_t> wire, Clock::time_point enq);

  bool pop(Entry& out);
  bool empty() const { return q_.empty(); }
  size_t size() const { return q_.size(); }
  size_t bytes() const { return bytes_; }
  uint64_t dropped() const { return dropped_; }
  size_t max_bytes() const { return max_bytes_; }

 private:
  std::deque<Entry> q_;
  size_t max_bytes_;
  size_t bytes_ = 0;
  uint64_t dropped_ = 0;
};

}  // namespace report
}  // namespace mm
