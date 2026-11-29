// 上报帧的公共定义：类型、序列号、CRC。
//
// 布局（全部大端）：头部 + payload + 尾部 CRC
//   0        4      6      8     12                len-2   len
//   +--------+------+------+-----+------------------+------+
//   | len(4) |ver(2)|type(2)|seq(4)|     payload      |crc(2)|
//   +--------+------+------+-----+------------------+------+
//
// len   整帧字节数（含 12 字节头和 2 字节尾）
// ver   协议版本，用于后续兼容
// type  消息类型，见 MsgType
// seq   单调递增序号，断网续传时对端据此去重
// crc   CRC16-CCITT，覆盖 offset 4 起的 len-6 字节（ver..payload，不含 len 与 crc）
//
// CRC 放在帧尾而不是头部，是为了让校验范围保持连续：
// 若 CRC 夹在头部中间，范围里就会带上 CRC 字段自己，编码时它是 0、解码时已是真值。
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace mm {
namespace report {

constexpr uint16_t kProtoVersion = 1;
constexpr size_t kHeaderSize = 12;   // len(4) ver(2) type(2) seq(4)
constexpr size_t kTrailerSize = 2;   // crc(2)
constexpr size_t kMinFrameSize = kHeaderSize + kTrailerSize;
// 超过这个长度直接断链：不设上限的话，对端只要发一个 len=4G 的头就能把内存吃光。
constexpr size_t kMaxFrameSize = 1u << 20;  // 1 MiB

enum class MsgType : uint16_t {
  kPing = 0x01,
  kPong = 0x02,
  kDetection = 0x10,
  kWarning = 0x11,
};

inline const char* type_name(MsgType t) {
  switch (t) {
    case MsgType::kPing: return "ping";
    case MsgType::kPong: return "pong";
    case MsgType::kDetection: return "detection";
    case MsgType::kWarning: return "warning";
  }
  return "unknown";
}

struct Frame {
  MsgType type = MsgType::kPing;
  uint32_t seq = 0;
  std::vector<uint8_t> payload;
};

// CRC16-CCITT（poly 0x1021，init 0xFFFF，不反转）
uint16_t crc16(const uint8_t* data, size_t n);

// -------------------------------------------------------------- 端序工具
inline uint16_t be16(const uint8_t* p) {
  return static_cast<uint16_t>((static_cast<uint16_t>(p[0]) << 8) | p[1]);
}

inline uint32_t be32(const uint8_t* p) {
  return (static_cast<uint32_t>(p[0]) << 24) | (static_cast<uint32_t>(p[1]) << 16) |
         (static_cast<uint32_t>(p[2]) << 8) | static_cast<uint32_t>(p[3]);
}

inline void put_be16(uint8_t* p, uint16_t v) {
  p[0] = static_cast<uint8_t>(v >> 8);
  p[1] = static_cast<uint8_t>(v);
}

inline void put_be32(uint8_t* p, uint32_t v) {
  p[0] = static_cast<uint8_t>(v >> 24);
  p[1] = static_cast<uint8_t>(v >> 16);
  p[2] = static_cast<uint8_t>(v >> 8);
  p[3] = static_cast<uint8_t>(v);
}

}  // namespace report
}  // namespace mm
