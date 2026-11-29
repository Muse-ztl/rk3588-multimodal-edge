#include <gtest/gtest.h>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <poll.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <thread>
#include <vector>

#include "report/client.h"
#include "report/codec.h"

using namespace mm::report;

namespace {

// 极简 loopback 服务端：接受连接、按协议解包、可选回 pong。
class TestServer {
 public:
  explicit TestServer(bool reply_pong) : reply_pong_(reply_pong) {
    lfd_ = ::socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
    int one = 1;
    ::setsockopt(lfd_, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    a.sin_port = 0;  // 让内核挑端口
    ::bind(lfd_, reinterpret_cast<sockaddr*>(&a), sizeof(a));
    socklen_t len = sizeof(a);
    ::getsockname(lfd_, reinterpret_cast<sockaddr*>(&a), &len);
    port_ = ntohs(a.sin_port);
    ::listen(lfd_, 4);
    thread_ = std::thread([this] { run(); });
  }

  ~TestServer() { stop(); }

  uint16_t port() const { return port_; }
  long frames() const { return frames_.load(); }
  long pings() const { return pings_.load(); }
  int accepts() const { return accepts_.load(); }

  void stop() {
    if (stop_.exchange(true)) return;
    if (thread_.joinable()) thread_.join();
    if (lfd_ >= 0) {
      ::close(lfd_);
      lfd_ = -1;
    }
  }

 private:
  void run() {
    while (!stop_.load()) {
      pollfd p{lfd_, POLLIN, 0};
      if (::poll(&p, 1, 50) <= 0) continue;
      const int cfd = ::accept(lfd_, nullptr, nullptr);
      if (cfd < 0) continue;
      ++accepts_;
      serve(cfd);
      ::close(cfd);
    }
  }

  void serve(int cfd) {
    Decoder dec;
    std::vector<uint8_t> buf(16 * 1024);
    while (!stop_.load()) {
      pollfd p{cfd, POLLIN, 0};
      if (::poll(&p, 1, 50) <= 0) continue;
      const ssize_t n = ::recv(cfd, buf.data(), buf.size(), 0);
      if (n <= 0) return;
      for (const auto& f : dec.feed(buf.data(), static_cast<size_t>(n))) {
        if (f.type == MsgType::kPing) {
          ++pings_;
          if (reply_pong_) {
            Frame pong;
            pong.type = MsgType::kPong;
            const auto wire = encode(pong);
            ::send(cfd, wire.data(), wire.size(), MSG_NOSIGNAL);
          }
        } else {
          ++frames_;
        }
      }
      if (dec.failed()) dec.reset();
    }
  }

  bool reply_pong_;
  int lfd_ = -1;
  uint16_t port_ = 0;
  std::atomic<bool> stop_{false};
  std::atomic<long> frames_{0};
  std::atomic<long> pings_{0};
  std::atomic<int> accepts_{0};
  std::thread thread_;
};

// 假时钟：让心跳/退避的测试不依赖 sleep。
struct FakeClock {
  Clock::time_point t = Clock::time_point(std::chrono::seconds(1000));
  void advance_ms(int ms) { t += std::chrono::milliseconds(ms); }
};

Frame payload_frame(uint32_t seq, size_t bytes) {
  Frame f;
  f.type = MsgType::kDetection;
  f.seq = seq;
  f.payload.assign(bytes, 0xAB);
  return f;
}

bool wait_until(const std::function<bool()>& pred, int ms = 2000) {
  const auto end = std::chrono::steady_clock::now() + std::chrono::milliseconds(ms);
  while (std::chrono::steady_clock::now() < end) {
    if (pred()) return true;
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
  }
  return pred();
}

}  // namespace

TEST(Client, ConnectsAndSendsAllFrames) {
  TestServer srv(true);
  FakeClock fc;
  ClientConfig cfg;
  cfg.host = "127.0.0.1";
  cfg.port = srv.port();
  cfg.heartbeat_ms = 1000;

  ReportClient c(cfg, [&fc] { return fc.t; });
  for (uint32_t i = 0; i < 5; ++i) c.submit(payload_frame(i, 64));

  ASSERT_TRUE(wait_until([&] {
    c.tick(5);
    const auto st = c.stats();
    return st.sent >= 5;
  })) << "5 帧没能在 2s 内发完，state=" << state_name(c.state());

  EXPECT_EQ(c.state(), State::kOnline);
  EXPECT_TRUE(wait_until([&] { return srv.frames() == 5; }));
  EXPECT_EQ(srv.frames(), 5);
  EXPECT_GE(c.stats().reconnects, 1u);

  const auto lat = c.latencies();
  ASSERT_EQ(lat.size(), 5u);
  for (double v : lat) EXPECT_GE(v, 0.0);
}

TEST(Client, LargeFrameSurvivesPartialWrites) {
  TestServer srv(true);
  FakeClock fc;
  ClientConfig cfg;
  cfg.host = "127.0.0.1";
  cfg.port = srv.port();

  ReportClient c(cfg, [&fc] { return fc.t; });
  c.submit(payload_frame(1, 300 * 1024));  // 远大于默认 socket 缓冲，必然部分写

  ASSERT_TRUE(wait_until([&] {
    c.tick(5);
    return c.stats().sent >= 1;
  }, 3000));

  EXPECT_TRUE(wait_until([&] { return srv.frames() == 1; }, 3000));
  EXPECT_EQ(srv.frames(), 1);
}

TEST(Client, GoesOfflineWhenPongMissing) {
  TestServer srv(false);  // 只收不回
  FakeClock fc;
  ClientConfig cfg;
  cfg.host = "127.0.0.1";
  cfg.port = srv.port();
  cfg.heartbeat_ms = 1000;
  cfg.heartbeat_miss = 3;

  ReportClient c(cfg, [&fc] { return fc.t; });
  c.submit(payload_frame(1, 8));
  ASSERT_TRUE(wait_until([&] {
    c.tick(5);
    return c.state() == State::kOnline;
  }));
  EXPECT_EQ(c.state(), State::kOnline);

  fc.advance_ms(1000 * 3 + 1);  // 超过 3 个心跳周期
  c.tick(0);
  EXPECT_EQ(c.state(), State::kOffline);
}

TEST(Client, StaysOnlineWhileDataFlowing) {
  TestServer srv(true);
  FakeClock fc;
  ClientConfig cfg;
  cfg.host = "127.0.0.1";
  cfg.port = srv.port();
  cfg.heartbeat_ms = 1000;
  cfg.heartbeat_miss = 3;

  ReportClient c(cfg, [&fc] { return fc.t; });
  ASSERT_TRUE(wait_until([&] {
    c.tick(5);
    return c.state() == State::kOnline;
  }));

  // 业务数据持续在发、时钟推进 10 个心跳周期，不能被误判成断线。
  // （旧实现只在"空闲"时才发 ping，连续发数据就永远不发 ping → 15s 后自己断开。）
  for (int i = 0; i < 10; ++i) {
    fc.advance_ms(1000);
    c.submit(payload_frame(static_cast<uint32_t>(i), 32));
    for (int k = 0; k < 5; ++k) c.tick(2);
    ASSERT_EQ(c.state(), State::kOnline) << "第 " << i + 1 << " 个心跳周期被误判断线";
  }
  EXPECT_GT(srv.pings(), 0) << "数据一直在发时也应该照常发心跳";
}

TEST(Client, DrainsPendingOnStop) {
  TestServer srv(true);
  FakeClock fc;
  ClientConfig cfg;
  cfg.host = "127.0.0.1";
  cfg.port = srv.port();
  cfg.heartbeat_ms = 1000;

  ReportClient c(cfg, [&fc] { return fc.t; });
  c.start();
  // 30 帧小于入队容量 64，不会被丢弃
  for (uint32_t i = 0; i < 30; ++i) c.submit(payload_frame(i, 64));

  // 立刻停：应该先把缓存冲出去再退
  c.stop(3000);
  EXPECT_EQ(c.stats().sent, 30u) << "stop() 没把待发缓存 flush 掉";
  EXPECT_EQ(c.stats().pending_frames, 0u);
  EXPECT_TRUE(wait_until([&] { return srv.frames() == 30; }, 2000));
}

TEST(Client, ReconnectsAfterBackoff) {
  TestServer srv(true);
  FakeClock fc;
  ClientConfig cfg;
  cfg.host = "127.0.0.1";
  cfg.port = srv.port();
  cfg.heartbeat_ms = 1000;
  cfg.heartbeat_miss = 3;
  cfg.min_backoff_ms = 1000;

  ReportClient c(cfg, [&fc] { return fc.t; });
  c.submit(payload_frame(1, 8));
  ASSERT_TRUE(wait_until([&] {
    c.tick(5);
    return c.state() == State::kOnline;
  }));
  const uint64_t reconnects_before = c.stats().reconnects;

  // 制造断线
  fc.advance_ms(3001);
  c.tick(0);
  ASSERT_EQ(c.state(), State::kOffline);

  // 退避未到：不该重连
  fc.advance_ms(500);
  c.tick(0);
  EXPECT_EQ(c.state(), State::kOffline);

  // 退避已过：应重新连上
  fc.advance_ms(700);
  ASSERT_TRUE(wait_until([&] {
    c.tick(5);
    return c.state() == State::kOnline;
  })) << "退避到期后没能重连";

  EXPECT_GT(c.stats().reconnects, reconnects_before);
  // 服务端是串行 accept 的：第一条连接要等它 recv 到 0 才退出 serve()，
  // 所以新连接的 accept 可能晚几十毫秒，这里等一会儿再断言。
  EXPECT_TRUE(wait_until([&] { return srv.accepts() >= 2; }, 1000));
}
