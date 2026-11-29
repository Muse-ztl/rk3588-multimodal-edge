#include "report/codec.h"

#include <algorithm>
#include <array>

namespace mm {
namespace report {

namespace {

const std::array<uint16_t, 256>& crc_table() {
  static const std::array<uint16_t, 256> table = [] {
    std::array<uint16_t, 256> t{};
    for (int i = 0; i < 256; ++i) {
      uint16_t c = static_cast<uint16_t>(i << 8);
      for (int b = 0; b < 8; ++b) {
        c = (c & 0x8000) ? static_cast<uint16_t>((c << 1) ^ 0x1021)
                         : static_cast<uint16_t>(c << 1);
      }
      t[i] = c;
    }
    return t;
  }();
  return table;
}

}  // namespace

uint16_t crc16(const uint8_t* data, size_t n) {
  const auto& t = crc_table();
  uint16_t c = 0xFFFF;
  for (size_t i = 0; i < n; ++i) {
    c = static_cast<uint16_t>((c << 8) ^ t[((c >> 8) ^ data[i]) & 0xFF]);
  }
  return c;
}

std::vector<uint8_t> encode(const Frame& f) {
  const size_t len = kHeaderSize + f.payload.size() + kTrailerSize;
  std::vector<uint8_t> out(len);
  put_be32(out.data(), static_cast<uint32_t>(len));
  put_be16(out.data() + 4, kProtoVersion);
  put_be16(out.data() + 6, static_cast<uint16_t>(f.type));
  put_be32(out.data() + 8, f.seq);
  if (!f.payload.empty()) {
    std::copy(f.payload.begin(), f.payload.end(), out.begin() + kHeaderSize);
  }
  // 覆盖 ver..payload：[4, len-2)，正好跳过 4 字节 len 和 2 字节尾 crc
  put_be16(out.data() + len - kTrailerSize, crc16(out.data() + 4, len - 6));
  return out;
}

std::vector<Frame> Decoder::feed(const uint8_t* data, size_t n) {
  std::vector<Frame> frames;
  if (failed()) return frames;
  if (n) buf_.insert(buf_.end(), data, data + n);

  while (buffered() >= kHeaderSize) {
    const uint8_t* p = buf_.data() + off_;
    const uint32_t len = be32(p);

    if (len < kMinFrameSize || len > kMaxFrameSize) {
      status_ = Status::kBadLength;
      buf_.clear();
      off_ = 0;
      return frames;
    }
    if (buffered() < len) break;  // 半包，等下次 feed

    if (crc16(p + 4, len - 6) != be16(p + len - kTrailerSize)) {
      status_ = Status::kBadCrc;
      buf_.clear();
      off_ = 0;
      return frames;
    }

    Frame f;
    f.type = static_cast<MsgType>(be16(p + 6));
    f.seq = be32(p + 8);
    f.payload.assign(p + kHeaderSize, p + len - kTrailerSize);
    frames.push_back(std::move(f));

    off_ += len;
  }

  compact();
  return frames;
}

void Decoder::reset() {
  buf_.clear();
  off_ = 0;
  status_ = Status::kOk;
}

void Decoder::compact() {
  if (off_ == 0) return;
  // 消费过半或残留很小才搬，避免每解一帧就 memmove 一次（否则是 O(n^2)）
  if (off_ >= buf_.size()) {
    buf_.clear();
    off_ = 0;
  } else if (off_ >= 8192 || off_ * 2 >= buf_.size()) {
    buf_.erase(buf_.begin(), buf_.begin() + static_cast<std::ptrdiff_t>(off_));
    off_ = 0;
  }
}

}  // namespace report
}  // namespace mm
