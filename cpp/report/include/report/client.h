// 上报客户端：单线程 poll 驱动，心跳保活、指数退避重连、断网续传。
//
// 线程模型
//   业务线程  --submit()-->  BoundedQueue  --网络线程-->  FrameRing  --send()-->  socket
// submit() 不阻塞、不碰 socket；网络线程只做 poll / send / recv，
// 所以推理线程永远不会被网络反压。
#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "report/bounded_queue.h"
#include "report/codec.h"
#include "report/frame.h"
#include "report/frame_ring.h"

namespace mm {
namespace report {

using Clock = std::chrono::steady_clock;
using NowFn = std::function<Clock::time_point()>;

struct ClientConfig {
  std::string host = "127.0.0.1";
  uint16_t port = 9999;
  int heartbeat_ms = 5000;      // 多久发一次心跳
  int heartbeat_miss = 3;       // 连续几轮没收到 pong 就判定断线
  int connect_timeout_ms = 2000;
  int min_backoff_ms = 1000;    // 重连退避起点
  int max_backoff_ms = 30000;   // 退避上限
  size_t max_pending_bytes = 4u << 20;  // 断网缓存上限
  bool tcp_nodelay = true;
  int inbox_capacity = 64;      // 业务线程 → 网络线程 的队列容量
  int poll_ms = 50;             // 后台线程单轮 poll 上限
};

enum class State { kIdle, kOffline, kConnecting, kOnline };
const char* state_name(State s);

struct ClientStats {
  uint64_t submitted = 0;   // submit() 次数
  uint64_t sent = 0;        // 完整写进 socket 的帧数
  uint64_t dropped = 0;     // 队列/缓存溢出丢弃
  uint64_t reconnects = 0;  // 成功（重）连接次数
  uint64_t crc_errors = 0;  // 收到的坏帧
  size_t pending_frames = 0;
  size_t pending_bytes = 0;
};

class ReportClient {
 public:
  explicit ReportClient(ClientConfig cfg, NowFn clock = nullptr);
  ~ReportClient();

  ReportClient(const ReportClient&) = delete;
  ReportClient& operator=(const ReportClient&) = delete;

  // 线程安全、不阻塞。帧先编码后进待发队列。
  void submit(const Frame& f);

  // 推进一轮状态机。wait_ms 是 poll 的超时（0 = 只看一眼）。
  void tick(int wait_ms);

  void start();
  // drain_ms > 0：退出前把待发缓存尽量发完（最多等这么久），避免最后几帧被丢掉。
  void stop(int drain_ms = 2000);
  bool running() const { return running_.load(); }

  State state() const { return state_; }
  ClientStats stats() const;
  // submit → 整帧写完 的耗时样本（ms），仅统计真正发出去的帧
  std::vector<double> latencies() const;

 private:
  struct Inbox {
    Frame f;
    Clock::time_point enq;
  };

  Clock::time_point now() const { return now_fn_ ? now_fn_() : Clock::now(); }

  bool connect_once();
  void close_fd();
  void go_offline();
  void drain_inbox();
  void pump_out();
  void handle_readable();
  void send_control(MsgType t);
  int next_backoff_ms();
  void wake();
  void loop();

  ClientConfig cfg_;
  NowFn now_fn_;

  State state_ = State::kOffline;
  int fd_ = -1;
  int wake_fd_ = -1;

  // 业务线程 → 网络线程
  BoundedQueue<Inbox> inbox_;

  // 网络线程私有
  FrameRing pending_;
  Decoder decoder_;
  std::vector<uint8_t> out_;   // 正在写、还没写完的整帧
  Clock::time_point out_enq_{};
  size_t out_off_ = 0;
  bool out_active_ = false;

  Clock::time_point last_send_{};
  Clock::time_point last_rx_{};    // 最后一次收到任何字节（活着的证据）
  Clock::time_point last_ping_{};  // 最后一次主动发心跳
  Clock::time_point connect_deadline_{};
  Clock::time_point next_retry_{};
  bool retry_scheduled_ = false;
  int backoff_ms_ = 0;

  mutable std::mutex stats_mtx_;
  ClientStats stats_;
  std::vector<double> latencies_;

  std::thread thread_;
  std::atomic<bool> running_{false};
  std::atomic<bool> stop_{false};
  std::atomic<bool> draining_{false};
  Clock::time_point drain_deadline_{};
};

}  // namespace report
}  // namespace mm
