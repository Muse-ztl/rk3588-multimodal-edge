#include "report/frame_ring.h"

#include <utility>

namespace mm {
namespace report {

FrameRing::FrameRing(size_t max_bytes) : max_bytes_(max_bytes ? max_bytes : 1) {}

void FrameRing::push(std::vector<uint8_t> wire, Clock::time_point enq) {
  if (wire.size() > max_bytes_) {  // 单帧比整个容量还大，留着也会把队列挤空
    ++dropped_;
    return;
  }
  while (bytes_ + wire.size() > max_bytes_ && !q_.empty()) {
    bytes_ -= q_.front().wire.size();
    q_.pop_front();
    ++dropped_;
  }
  bytes_ += wire.size();
  q_.push_back(Entry{std::move(wire), enq});
}

bool FrameRing::pop(Entry& out) {
  if (q_.empty()) return false;
  out = std::move(q_.front());
  q_.pop_front();
  bytes_ -= out.wire.size();
  return true;
}

}  // namespace report
}  // namespace mm
