// 有界阻塞队列：生产端（推理线程）只管 push，绝不因为消费端慢而卡住。
// 满了丢最旧——上报要的是"最新状态"，积压的旧帧过期就没价值了。
#pragma once

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <mutex>
#include <utility>

namespace mm {
namespace report {

template <typename T>
class BoundedQueue {
 public:
  explicit BoundedQueue(size_t cap) : cap_(cap ? cap : 1) {}

  // 永不阻塞。队列满时丢队首，返回 false 表示本次发生了丢弃。
  bool push(T v) {
    bool kept = true;
    {
      std::lock_guard<std::mutex> lk(m_);
      if (stop_) return false;
      while (q_.size() >= cap_) {
        q_.pop_front();
        ++dropped_;
        kept = false;
      }
      q_.push_back(std::move(v));
    }
    cv_.notify_one();
    return kept;
  }

  // 阻塞取，shutdown 后立即返回 false。
  bool pop(T& out) {
    std::unique_lock<std::mutex> lk(m_);
    cv_.wait(lk, [this] { return !q_.empty() || stop_; });
    if (q_.empty()) return false;
    out = std::move(q_.front());
    q_.pop_front();
    return true;
  }

  // 非阻塞取，队列空时返回 false。
  bool try_pop(T& out) {
    std::lock_guard<std::mutex> lk(m_);
    if (q_.empty()) return false;
    out = std::move(q_.front());
    q_.pop_front();
    return true;
  }

  void shutdown() {
    {
      std::lock_guard<std::mutex> lk(m_);
      stop_ = true;
    }
    cv_.notify_all();
  }

  size_t size() const {
    std::lock_guard<std::mutex> lk(m_);
    return q_.size();
  }

  size_t capacity() const { return cap_; }

  uint64_t dropped() const {
    std::lock_guard<std::mutex> lk(m_);
    return dropped_;
  }

 private:
  mutable std::mutex m_;
  std::condition_variable cv_;
  std::deque<T> q_;
  size_t cap_;
  bool stop_ = false;
  uint64_t dropped_ = 0;
};

}  // namespace report
}  // namespace mm
