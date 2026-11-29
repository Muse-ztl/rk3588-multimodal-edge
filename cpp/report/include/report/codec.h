// 帧编解码：解决 TCP 流的粘包与半包。
//
// 长度前缀的做法是：能读到头就拿到整帧长度，读不够就等下一次 feed。
// 半包残留在 Decoder 自己的缓冲里，所以一次 feed 可以是半个包、也可以是三个包。
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "report/frame.h"

namespace mm {
namespace report {

// 把一帧编码成可直接 write() 的字节流。
std::vector<uint8_t> encode(const Frame& f);

class Decoder {
 public:
  enum class Status {
    kOk,
    kBadLength,  // len 越界：太小或超过 kMaxFrameSize
    kBadCrc,     // CRC 不匹配：链路错位或对端不是本协议
  };

  // 追加数据并尽量多解出完整帧。出错后内部缓冲被清空，调用方应断开连接。
  std::vector<Frame> feed(const uint8_t* data, size_t n);

  Status status() const { return status_; }
  bool failed() const { return status_ != Status::kOk; }

  // 尚未组成整帧的残留字节数
  size_t buffered() const { return buf_.size() - off_; }

  void reset();

 private:
  void compact();

  std::vector<uint8_t> buf_;
  size_t off_ = 0;
  Status status_ = Status::kOk;
};

}  // namespace report
}  // namespace mm
