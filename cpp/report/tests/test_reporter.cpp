#include <gtest/gtest.h>

#include <string>

#include "report/codec.h"
#include "report/reporter.h"

using namespace mm;
using namespace mm::report;

namespace {

Observation make_obs() {
  Observation o;
  o.frame_id = 123456789;
  o.ts = 1700000000.25;
  o.risk_level = "danger";
  o.location_text = "person(0.92)@中央近处，vehicle(0.61)@左侧";
  Detection d1;
  d1.class_id = 0;
  d1.score = 0.92f;
  d1.x1 = 1.5f;
  d1.y1 = 2.5f;
  d1.x2 = 100.25f;
  d1.y2 = 200.75f;
  Detection d2;
  d2.class_id = 2;
  d2.score = 0.61f;
  d2.x1 = 10.f;
  d2.y1 = 20.f;
  d2.x2 = 30.f;
  d2.y2 = 40.f;
  o.dets = {d1, d2};
  return o;
}

}  // namespace

TEST(Reporter, ObservationRoundTrip) {
  const Observation o = make_obs();
  const Frame f = encode_observation(o, 99);

  EXPECT_EQ(f.seq, 99u);
  EXPECT_EQ(f.type, MsgType::kWarning);  // risk=danger 走预警通道

  ObservationLite lite;
  ASSERT_TRUE(decode_observation(f.payload, &lite));
  EXPECT_EQ(lite.frame_id, o.frame_id);
  EXPECT_DOUBLE_EQ(lite.ts, o.ts);
  EXPECT_EQ(lite.risk_level, "danger");
  EXPECT_EQ(lite.det_count, 2);
  EXPECT_EQ(lite.text, o.location_text);
}

TEST(Reporter, NormalRiskUsesDetectionChannel) {
  Observation o = make_obs();
  o.risk_level = "normal";
  EXPECT_EQ(encode_observation(o, 1).type, MsgType::kDetection);
}

TEST(Reporter, EmptyObservationStillEncodes) {
  Observation o;
  o.frame_id = 1;
  o.risk_level = "normal";
  const Frame f = encode_observation(o, 3);

  ObservationLite lite;
  ASSERT_TRUE(decode_observation(f.payload, &lite));
  EXPECT_EQ(lite.det_count, 0);
  EXPECT_TRUE(lite.text.empty());
}

TEST(Reporter, LongTextIsTruncatedNotOverflowed) {
  Observation o = make_obs();
  o.location_text = std::string(1000, 'x');  // 超过 u8 长度位
  const Frame f = encode_observation(o, 1);

  ObservationLite lite;
  ASSERT_TRUE(decode_observation(f.payload, &lite));
  EXPECT_EQ(lite.text.size(), 255u);
}

TEST(Reporter, FrameSurvivesEncodeDecodeThroughCodec) {
  const Observation o = make_obs();
  const Frame f = encode_observation(o, 42);
  const auto wire = encode(f);

  Decoder dec;
  auto out = dec.feed(wire.data(), wire.size());
  ASSERT_EQ(out.size(), 1u);
  EXPECT_EQ(out[0].seq, 42u);

  ObservationLite lite;
  ASSERT_TRUE(decode_observation(out[0].payload, &lite));
  EXPECT_EQ(lite.text, o.location_text);
}
