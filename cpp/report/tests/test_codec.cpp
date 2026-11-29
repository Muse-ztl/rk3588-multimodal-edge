#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

#include "report/codec.h"

using namespace mm::report;

namespace {

Frame make_frame(MsgType t, uint32_t seq, size_t payload_size) {
  Frame f;
  f.type = t;
  f.seq = seq;
  f.payload.resize(payload_size);
  for (size_t i = 0; i < payload_size; ++i) {
    f.payload[i] = static_cast<uint8_t>((seq * 31 + i) & 0xFF);
  }
  return f;
}

}  // namespace

TEST(Codec, RoundTrip) {
  const Frame in = make_frame(MsgType::kDetection, 4242, 37);
  const auto wire = encode(in);
  ASSERT_EQ(wire.size(), kMinFrameSize + in.payload.size());

  Decoder dec;
  auto out = dec.feed(wire.data(), wire.size());
  ASSERT_FALSE(dec.failed());
  ASSERT_EQ(out.size(), 1u);
  EXPECT_EQ(out[0].type, MsgType::kDetection);
  EXPECT_EQ(out[0].seq, 4242u);
  EXPECT_EQ(out[0].payload, in.payload);
}

TEST(Codec, EmptyPayloadIsLegal) {
  const Frame in = make_frame(MsgType::kPing, 0, 0);
  const auto wire = encode(in);
  EXPECT_EQ(wire.size(), kMinFrameSize);

  Decoder dec;
  auto out = dec.feed(wire.data(), wire.size());
  ASSERT_EQ(out.size(), 1u);
  EXPECT_TRUE(out[0].payload.empty());
}

TEST(Codec, RejectsTooShortLength) {
  std::vector<uint8_t> wire(kHeaderSize, 0);
  put_be32(wire.data(), 5);  // 比头还短

  Decoder dec;
  dec.feed(wire.data(), wire.size());
  EXPECT_TRUE(dec.failed());
  EXPECT_EQ(dec.status(), Decoder::Status::kBadLength);
}

TEST(Codec, RejectsTooLongLength) {
  std::vector<uint8_t> wire(kHeaderSize, 0);
  put_be32(wire.data(), static_cast<uint32_t>(kMaxFrameSize + 1));

  Decoder dec;
  dec.feed(wire.data(), wire.size());
  EXPECT_TRUE(dec.failed());
  EXPECT_EQ(dec.status(), Decoder::Status::kBadLength);
  EXPECT_EQ(dec.buffered(), 0u);  // 缓冲必须被清掉，不能越积越多
}

TEST(Codec, RejectsBadCrc) {
  auto wire = encode(make_frame(MsgType::kDetection, 1, 16));
  wire[wire.size() - 1] ^= 0xFF;  // 破坏尾部 crc

  Decoder dec;
  dec.feed(wire.data(), wire.size());
  EXPECT_TRUE(dec.failed());
  EXPECT_EQ(dec.status(), Decoder::Status::kBadCrc);
}

TEST(Codec, RejectsCorruptedPayload) {
  auto wire = encode(make_frame(MsgType::kDetection, 1, 16));
  wire[kHeaderSize + 3] ^= 0x01;  // 改 payload 的 1 bit

  Decoder dec;
  dec.feed(wire.data(), wire.size());
  EXPECT_TRUE(dec.failed());
  EXPECT_EQ(dec.status(), Decoder::Status::kBadCrc);
}

TEST(Codec, ByteByByteFeed) {
  const auto wire = encode(make_frame(MsgType::kWarning, 7, 40));
  Decoder dec;

  size_t total = 0;
  for (size_t i = 0; i + 1 < wire.size(); ++i) {
    auto out = dec.feed(&wire[i], 1);
    total += out.size();
    EXPECT_EQ(total, 0u) << "第 " << i << " 字节就提前解出帧了";
  }
  auto last = dec.feed(&wire.back(), 1);
  EXPECT_EQ(last.size(), 1u);
  EXPECT_EQ(dec.buffered(), 0u);
}

TEST(Codec, TwoFramesInOneFeed) {
  const auto a = encode(make_frame(MsgType::kDetection, 1, 8));
  const auto b = encode(make_frame(MsgType::kDetection, 2, 9));
  std::vector<uint8_t> both;
  both.insert(both.end(), a.begin(), a.end());
  both.insert(both.end(), b.begin(), b.end());

  Decoder dec;
  auto out = dec.feed(both.data(), both.size());
  ASSERT_EQ(out.size(), 2u);
  EXPECT_EQ(out[0].seq, 1u);
  EXPECT_EQ(out[1].seq, 2u);
}

TEST(Codec, RandomChunking) {
  std::vector<uint8_t> stream;
  for (uint32_t i = 0; i < 20; ++i) {
    const auto w = encode(make_frame(MsgType::kDetection, i, 1 + i * 7));
    stream.insert(stream.end(), w.begin(), w.end());
  }

  // 伪随机切片，模拟 TCP 任意分段
  uint32_t seed = 12345;
  auto next = [&seed]() {
    seed = seed * 1103515245u + 12345u;
    return (seed >> 16) & 0x7FFF;
  };

  Decoder dec;
  std::vector<uint32_t> got;
  size_t off = 0;
  while (off < stream.size()) {
    const size_t chunk = std::min<size_t>(1 + (next() % 23), stream.size() - off);
    for (const auto& f : dec.feed(stream.data() + off, chunk)) got.push_back(f.seq);
    off += chunk;
  }
  ASSERT_EQ(got.size(), 20u);
  for (uint32_t i = 0; i < 20; ++i) EXPECT_EQ(got[i], i);
  EXPECT_EQ(dec.buffered(), 0u);
}
