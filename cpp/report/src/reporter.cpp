#include "report/reporter.h"

#include <algorithm>
#include <cstring>
#include <utility>

namespace mm {
namespace report {

namespace {

constexpr uint8_t kRiskNormal = 0;
constexpr uint8_t kRiskWarning = 1;
constexpr uint8_t kRiskDanger = 2;
constexpr size_t kMaxTextLen = 255;

uint8_t risk_code(const std::string& s) {
  if (s == "danger") return kRiskDanger;
  if (s == "warning") return kRiskWarning;
  return kRiskNormal;
}

const char* risk_name(uint8_t c) {
  switch (c) {
    case kRiskDanger: return "danger";
    case kRiskWarning: return "warning";
    default: return "normal";
  }
}

void put_be64(uint8_t* p, uint64_t v) {
  for (int i = 0; i < 8; ++i) p[i] = static_cast<uint8_t>(v >> (56 - 8 * i));
}

uint64_t get_be64(const uint8_t* p) {
  uint64_t v = 0;
  for (int i = 0; i < 8; ++i) v = (v << 8) | p[i];
  return v;
}

void put_f64(uint8_t* p, double d) {
  uint64_t bits = 0;
  std::memcpy(&bits, &d, sizeof(bits));
  put_be64(p, bits);
}

double get_f64(const uint8_t* p) {
  const uint64_t bits = get_be64(p);
  double d = 0.0;
  std::memcpy(&d, &bits, sizeof(d));
  return d;
}

void put_f32(uint8_t* p, float f) {
  uint32_t bits = 0;
  std::memcpy(&bits, &f, sizeof(bits));
  put_be32(p, bits);
}

size_t det_bytes(size_t n) { return n * (1 + 4 * 5); }

}  // namespace

Frame encode_observation(const Observation& obs, uint32_t seq) {
  const size_t n = obs.dets.size();
  const size_t text_len = std::min(obs.location_text.size(), kMaxTextLen);

  size_t cap = 8 + 8 + 1 + 2 + det_bytes(n) + 1 + text_len;
  std::vector<uint8_t> buf(cap);
  uint8_t* p = buf.data();

  put_be64(p, static_cast<uint64_t>(obs.frame_id));
  p += 8;
  put_f64(p, obs.ts);
  p += 8;
  *p++ = risk_code(obs.risk_level);
  put_be16(p, static_cast<uint16_t>(n));
  p += 2;

  for (size_t i = 0; i < n; ++i) {
    const Detection& d = obs.dets[i];
    *p++ = static_cast<uint8_t>(d.class_id & 0xFF);
    put_f32(p, d.score);
    p += 4;
    put_f32(p, d.x1);
    p += 4;
    put_f32(p, d.y1);
    p += 4;
    put_f32(p, d.x2);
    p += 4;
    put_f32(p, d.y2);
    p += 4;
  }

  *p++ = static_cast<uint8_t>(text_len);
  if (text_len) {
    std::memcpy(p, obs.location_text.data(), text_len);
    p += text_len;
  }
  buf.resize(static_cast<size_t>(p - buf.data()));

  Frame f;
  f.type = obs.risk_level == "normal" ? MsgType::kDetection : MsgType::kWarning;
  f.seq = seq;
  f.payload = std::move(buf);
  return f;
}

bool decode_observation(const std::vector<uint8_t>& payload, ObservationLite* out) {
  if (payload.size() < 8 + 8 + 1 + 2 + 1) return false;
  const uint8_t* p = payload.data();
  const uint8_t* end = p + payload.size();

  out->frame_id = static_cast<long>(get_be64(p));
  p += 8;
  out->ts = get_f64(p);
  p += 8;
  out->risk_level = risk_name(*p++);
  const uint16_t n = be16(p);
  p += 2;

  if (static_cast<size_t>(end - p) < det_bytes(n) + 1) return false;
  p += det_bytes(n);
  out->det_count = static_cast<int>(n);

  const size_t text_len = *p++;
  if (static_cast<size_t>(end - p) < text_len) return false;
  out->text.assign(reinterpret_cast<const char*>(p), text_len);
  return true;
}

Reporter::Reporter(ClientConfig cfg) : client_(std::move(cfg)) {}

Reporter::~Reporter() { client_.stop(0); }

void Reporter::start() { client_.start(); }

void Reporter::stop(int drain_ms) { client_.stop(drain_ms); }

void Reporter::publish(const Observation& obs) {
  client_.submit(encode_observation(obs, seq_.fetch_add(1)));
}

}  // namespace report
}  // namespace mm
