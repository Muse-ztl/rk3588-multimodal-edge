// 把流水线的 Observation 接到上报客户端上。
//
// 主链路只需要一行：
//   reporter.publish(obs);
// publish() 内部只做一次序列化 + 一次入队，不碰 socket，不会拖慢推理线程。
#pragma once

#include <atomic>
#include <cstdint>
#include <string>
#include <vector>

#include "common.h"
#include "report/client.h"
#include "report/frame.h"

namespace mm {
namespace report {

// payload 布局（大端）：
//   u64 frame_id | f64 ts | u8 risk | u16 det_count
//   det_count * (u8 class_id | f32 score | f32 x1 | f32 y1 | f32 x2 | f32 y2)
//   u8 text_len | text bytes (UTF-8)
Frame encode_observation(const Observation& obs, uint32_t seq);

// 只解出主要字段，用于单测与对端校验。
struct ObservationLite {
  long frame_id = 0;
  double ts = 0.0;
  std::string risk_level;
  int det_count = 0;
  std::string text;
};

bool decode_observation(const std::vector<uint8_t>& payload, ObservationLite* out);

class Reporter {
 public:
  explicit Reporter(ClientConfig cfg);
  ~Reporter();

  Reporter(const Reporter&) = delete;
  Reporter& operator=(const Reporter&) = delete;

  void start();
  // 退出前把待发缓存冲干净（最多等 drain_ms），别让最后几帧被丢掉
  void stop(int drain_ms = 2000);

  // 线程安全，不阻塞。
  void publish(const Observation& obs);

  ReportClient& client() { return client_; }

 private:
  ReportClient client_;
  std::atomic<uint32_t> seq_{0};
};

}  // namespace report
}  // namespace mm
