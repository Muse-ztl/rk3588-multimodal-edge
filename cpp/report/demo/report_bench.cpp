// 自包含基准：不需要另开终端、不需要手动 kill，
// 一条命令跑完「正常链路延迟」+「断网期间提交的帧是否全部补发」。
//
//   ./report_bench
//
// 场景二的做法：先把接收端停掉并等客户端判定 offline（此时提交的帧才会进本地缓冲），
// 再提交 N 帧，然后重启接收端，看最终收到多少。
// 断网那一刻"已经写进 socket 缓冲、对端还没来得及读"的帧本来就会丢——
// 那属于"至少一次投递需要 ACK"的范畴，不在本基准的断言范围内。
#include <arpa/inet.h>
#include <netinet/in.h>
#include <poll.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <mutex>
#include <thread>
#include <vector>

#include "report/client.h"
#include "report/codec.h"

using namespace mm::report;

namespace {

class Collector {
 public:
  bool start() {
    lfd_ = ::socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (lfd_ < 0) return false;
    int one = 1;
    ::setsockopt(lfd_, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    a.sin_port = htons(port_);  // 首次为 0 让内核挑，重启时复用同一个端口
    if (::bind(lfd_, reinterpret_cast<sockaddr*>(&a), sizeof(a)) < 0) return false;
    socklen_t len = sizeof(a);
    ::getsockname(lfd_, reinterpret_cast<sockaddr*>(&a), &len);
    port_ = ntohs(a.sin_port);
    if (::listen(lfd_, 8) < 0) return false;
    stop_.store(false);
    thread_ = std::thread([this] { run(); });
    return true;
  }

  void stop() {
    stop_.store(true);
    if (thread_.joinable()) thread_.join();
    // 关掉监听和当前连接，模拟"网络断了"
    {
      std::lock_guard<std::mutex> lk(m_);
      if (cfd_ >= 0) {
        ::shutdown(cfd_, SHUT_RDWR);
        ::close(cfd_);
        cfd_ = -1;
      }
    }
    if (lfd_ >= 0) {
      ::close(lfd_);
      lfd_ = -1;
    }
  }

  uint16_t port() const { return port_; }
  long frames() const { return frames_.load(); }
  void reset_count() { frames_.store(0); }

 private:
  void run() {
    while (!stop_.load()) {
      pollfd p{lfd_, POLLIN, 0};
      if (::poll(&p, 1, 30) <= 0) continue;
      const int cfd = ::accept(lfd_, nullptr, nullptr);
      if (cfd < 0) continue;
      {
        std::lock_guard<std::mutex> lk(m_);
        cfd_ = cfd;
      }
      serve(cfd);
      {
        std::lock_guard<std::mutex> lk(m_);
        if (cfd_ == cfd) cfd_ = -1;
      }
      ::close(cfd);
    }
  }

  void serve(int cfd) {
    Decoder dec;
    std::vector<uint8_t> buf(16 * 1024);
    while (!stop_.load()) {
      pollfd p{cfd, POLLIN, 0};
      if (::poll(&p, 1, 30) <= 0) continue;
      const ssize_t n = ::recv(cfd, buf.data(), buf.size(), 0);
      if (n <= 0) return;
      for (const auto& f : dec.feed(buf.data(), static_cast<size_t>(n))) {
        if (f.type == MsgType::kPing) {
          Frame pong;
          pong.type = MsgType::kPong;
          const auto wire = encode(pong);
          ::send(cfd, wire.data(), wire.size(), MSG_NOSIGNAL);
        } else {
          ++frames_;
        }
      }
      if (dec.failed()) return;  // 协议出错就断开，别越积越多
    }
  }

  int lfd_ = -1;
  int cfd_ = -1;
  uint16_t port_ = 0;
  std::atomic<bool> stop_{false};
  std::atomic<long> frames_{0};
  std::thread thread_;
  std::mutex m_;
};

double percentile(std::vector<double> v, double p) {
  if (v.empty()) return 0.0;
  std::sort(v.begin(), v.end());
  size_t i = static_cast<size_t>(p * static_cast<double>(v.size() - 1));
  if (i >= v.size()) i = v.size() - 1;
  return v[i];
}

Frame payload_frame(uint32_t seq, size_t bytes) {
  Frame f;
  f.type = MsgType::kDetection;
  f.seq = seq;
  f.payload.assign(bytes, static_cast<uint8_t>(seq & 0xFF));
  return f;
}

bool wait_for(ReportClient& c, const std::function<bool()>& pred, int ms) {
  const auto end = std::chrono::steady_clock::now() + std::chrono::milliseconds(ms);
  while (std::chrono::steady_clock::now() < end) {
    c.tick(5);
    if (pred()) return true;
  }
  return pred();
}

}  // namespace

int main() {
  constexpr int kNormal = 1000;
  constexpr int kOutage = 200;
  int failures = 0;

  Collector col;
  if (!col.start()) {
    std::fprintf(stderr, "collector start failed\n");
    return 1;
  }

  ClientConfig cfg;
  cfg.host = "127.0.0.1";
  cfg.port = col.port();
  cfg.heartbeat_ms = 200;
  cfg.heartbeat_miss = 3;
  cfg.min_backoff_ms = 200;
  cfg.max_backoff_ms = 2000;

  ReportClient client(cfg);

  // ---------------------------------------------- 1) 正常链路
  // 一边提交一边推进：业务线程的入队上限是 64，一次塞 1000 帧会让队列按设计丢最旧。
  for (int i = 0; i < kNormal; ++i) {
    client.submit(payload_frame(static_cast<uint32_t>(i), 256));
    if ((i % 16) == 15) client.tick(0);
  }
  wait_for(client, [&] { return client.stats().sent >= kNormal; }, 5000);
  wait_for(client, [&] { return col.frames() >= kNormal; }, 5000);

  const auto lat = client.latencies();
  std::printf("[bench] 正常链路  提交=%d 发送=%llu 接收=%ld\n", kNormal,
              static_cast<unsigned long long>(client.stats().sent), col.frames());
  if (!lat.empty()) {
    std::printf("[bench] 上报延迟  p50=%.2fms  p95=%.2fms  max=%.2fms  (n=%zu)\n",
                percentile(lat, 0.50), percentile(lat, 0.95), percentile(lat, 1.0), lat.size());
  }
  if (col.frames() != kNormal) {
    std::printf("[bench] FAIL: 正常链路少收了 %ld 帧\n", kNormal - col.frames());
    ++failures;
  }

  // ---------------------------------------------- 2) 断网
  col.stop();
  wait_for(client, [&] { return client.state() == State::kOffline; }, 3000);
  if (client.state() != State::kOffline) {
    std::printf("[bench] FAIL: 接收端停了但客户端没判定 offline\n");
    return 1;
  }
  std::printf("[bench] 已断开（state=%s），开始提交断网期间的 %d 帧\n",
              state_name(client.state()), kOutage);

  for (int i = 0; i < kOutage; ++i) {
    client.submit(payload_frame(static_cast<uint32_t>(kNormal + i), 256));
    client.tick(0);  // offline 时 tick 只把帧搬进本地缓冲
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
  }
  client.tick(0);
  const auto st_offline = client.stats();
  std::printf("[bench] 断网期间: 待发 %zu 帧 / %zu 字节, 已丢弃 %llu\n",
              st_offline.pending_frames, st_offline.pending_bytes,
              static_cast<unsigned long long>(st_offline.dropped));

  // ---------------------------------------------- 3) 恢复
  col.reset_count();
  if (!col.start()) {
    std::printf("[bench] FAIL: 接收端重启失败\n");
    return 1;
  }
  wait_for(client, [&] { return client.state() == State::kOnline; }, 8000);
  const bool all = wait_for(client, [&] { return col.frames() >= kOutage; }, 8000);

  std::printf("[bench] 恢复后    重连=%llu 接收=%ld / 期望=%d\n",
              static_cast<unsigned long long>(client.stats().reconnects), col.frames(),
              kOutage);
  if (!all || col.frames() != kOutage) {
    std::printf("[bench] FAIL: 断网期间的数据没有全部补发\n");
    ++failures;
  } else {
    std::printf("[bench] PASS: 断网期间提交的 %d 帧全部补发\n", kOutage);
  }

  col.stop();
  return failures ? 1 : 0;
}
