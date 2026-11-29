// 上报模块的命令行演示 / 联调工具。
//
//   发送端：./report_demo --host 127.0.0.1 --port 9999 --frames 1000
//   接收端：./report_demo --listen --port 9999
//
// 接收端会按协议解包、回 pong、统计丢帧与 CRC 错误，
// 断网演练时用它看"恢复后补齐了多少"，比 nc 好用。
#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <signal.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "report/client.h"
#include "report/codec.h"
#include "report/frame.h"

using namespace mm::report;

namespace {

struct Options {
  bool listen = false;
  std::string host = "127.0.0.1";
  int port = 9999;
  int frames = 1000;
  int hz = 50;
  size_t payload_bytes = 256;
  int heartbeat_ms = 5000;
  int timeout_s = 30;
  int progress_ms = 0;  // >0 时接收端定期打印进度，便于观察被 kill 前的累计值
};

void usage() {
  std::fprintf(stderr,
               "usage: report_demo [options]\n"
               "  --listen              作为接收端\n"
               "  --host H              目标地址 (默认 127.0.0.1)\n"
               "  --port P              端口 (默认 9999)\n"
               "  --frames N            发送/期望接收的帧数 (默认 1000)\n"
               "  --hz N                发送频率 (默认 50)\n"
               "  --payload-bytes N     每帧 payload 大小 (默认 256)\n"
               "  --heartbeat-ms N      心跳周期 (默认 5000)\n"
               "  --timeout-s N         发送端最长等待 (默认 30)\n"
               "  --progress-ms N       接收端每 N 毫秒打印一次进度 (默认 0 关闭)\n");
}

bool parse(int argc, char** argv, Options* o) {
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&](const char* name) -> const char* {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "%s 需要一个值\n", name);
        std::exit(2);
      }
      return argv[++i];
    };
    if (a == "--listen") o->listen = true;
    else if (a == "--host") o->host = next("--host");
    else if (a == "--port") o->port = std::atoi(next("--port"));
    else if (a == "--frames") o->frames = std::atoi(next("--frames"));
    else if (a == "--hz") o->hz = std::atoi(next("--hz"));
    else if (a == "--payload-bytes") o->payload_bytes = static_cast<size_t>(std::atoi(next("--payload-bytes")));
    else if (a == "--heartbeat-ms") o->heartbeat_ms = std::atoi(next("--heartbeat-ms"));
    else if (a == "--timeout-s") o->timeout_s = std::atoi(next("--timeout-s"));
    else if (a == "--progress-ms") o->progress_ms = std::atoi(next("--progress-ms"));
    else if (a == "-h" || a == "--help") { usage(); std::exit(0); }
    else { usage(); return false; }
  }
  return true;
}

double percentile(std::vector<double> v, double p) {
  if (v.empty()) return 0.0;
  std::sort(v.begin(), v.end());
  size_t idx = static_cast<size_t>(p * static_cast<double>(v.size() - 1));
  if (idx >= v.size()) idx = v.size() - 1;
  return v[idx];
}

// ------------------------------------------------------------- 接收端
int run_listen(const Options& o) {
  const int lfd = ::socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
  if (lfd < 0) { std::perror("socket"); return 1; }
  int one = 1;
  ::setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));

  sockaddr_in addr;
  ::memset(&addr, 0, sizeof(addr));
  addr.sin_family = AF_INET;
  addr.sin_port = htons(static_cast<uint16_t>(o.port));
  addr.sin_addr.s_addr = htonl(INADDR_ANY);
  if (::bind(lfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
    std::perror("bind");
    return 1;
  }
  ::listen(lfd, 4);
  std::printf("[recv] listening on %s:%d\n", o.host.c_str(), o.port);
  std::fflush(stdout);

  const int cfd = ::accept(lfd, nullptr, nullptr);
  if (cfd < 0) { std::perror("accept"); return 1; }
  std::printf("[recv] client connected\n");
  std::fflush(stdout);

  Decoder dec;
  std::vector<uint8_t> buf(64 * 1024);
  long total = 0, pings = 0, bad = 0;
  uint32_t expect_seq = 0;
  long seq_gaps = 0;

  const int poll_ms = o.progress_ms > 0 ? o.progress_ms : 30000;
  auto next_progress = std::chrono::steady_clock::now() +
                       std::chrono::milliseconds(poll_ms);

  while (true) {
    pollfd p{cfd, POLLIN, 0};
    const int rc = ::poll(&p, 1, poll_ms);
    if (o.progress_ms > 0 && std::chrono::steady_clock::now() >= next_progress) {
      std::printf("[recv] progress frames=%ld seq_gaps=%ld\n", total, seq_gaps);
      std::fflush(stdout);
      next_progress += std::chrono::milliseconds(poll_ms);
    }
    if (rc < 0) break;
    if (rc == 0) {
      if (o.progress_ms > 0) continue;  // 只是到了打印窗口
      break;                            // 30s 没动静，认为对端已经走了
    }
    const ssize_t n = ::recv(cfd, buf.data(), buf.size(), 0);
    if (n <= 0) break;
    for (const auto& f : dec.feed(buf.data(), static_cast<size_t>(n))) {
      if (f.type == MsgType::kPing) {
        ++pings;
        Frame pong;
        pong.type = MsgType::kPong;
        const auto wire = encode(pong);
        ::send(cfd, wire.data(), wire.size(), MSG_NOSIGNAL);
        continue;
      }
      if (f.seq != expect_seq) ++seq_gaps;
      expect_seq = f.seq + 1;
      ++total;
    }
    if (dec.failed()) {
      ++bad;
      std::printf("[recv] protocol error: %s\n",
                  dec.status() == Decoder::Status::kBadLength ? "bad length" : "bad crc");
      dec.reset();
    }
    if (o.frames > 0 && total >= o.frames) break;
  }

  std::printf("[recv] frames=%ld pings=%ld protocol_errors=%ld seq_gaps=%ld\n",
              total, pings, bad, seq_gaps);
  ::close(cfd);
  ::close(lfd);
  return bad ? 1 : 0;
}

// ------------------------------------------------------------- 发送端
int run_send(const Options& o) {
  ClientConfig cfg;
  cfg.host = o.host;
  cfg.port = static_cast<uint16_t>(o.port);
  cfg.heartbeat_ms = o.heartbeat_ms;
  ReportClient client(cfg);
  client.start();

  const auto period = std::chrono::microseconds(1000000 / (o.hz > 0 ? o.hz : 1));
  auto next = std::chrono::steady_clock::now();
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(o.timeout_s);

  uint32_t seq = 0;
  while (seq < static_cast<uint32_t>(o.frames)) {
    if (std::chrono::steady_clock::now() >= deadline) break;
    Frame f;
    f.type = MsgType::kDetection;
    f.seq = seq;
    f.payload.resize(o.payload_bytes);
    for (size_t i = 0; i < f.payload.size(); ++i) {
      f.payload[i] = static_cast<uint8_t>((seq + i) & 0xFF);
    }
    client.submit(f);
    ++seq;
    next += period;
    std::this_thread::sleep_until(next);
  }

  // 等发完（或超时）
  const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(o.timeout_s);
  while (std::chrono::steady_clock::now() < end) {
    const auto st = client.stats();
    if (st.sent >= static_cast<uint64_t>(seq)) break;
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }

  const auto st = client.stats();
  const auto lat = client.latencies();
  std::printf("[send] submitted=%llu sent=%llu dropped=%llu reconnects=%llu pending=%zu\n",
              static_cast<unsigned long long>(st.submitted),
              static_cast<unsigned long long>(st.sent),
              static_cast<unsigned long long>(st.dropped),
              static_cast<unsigned long long>(st.reconnects), st.pending_frames);
  if (!lat.empty()) {
    double sum = 0.0;
    for (double v : lat) sum += v;
    std::printf("[send] latency ms: p50=%.2f p95=%.2f max=%.2f avg=%.2f (n=%zu)\n",
                percentile(lat, 0.50), percentile(lat, 0.95), percentile(lat, 1.0),
                sum / static_cast<double>(lat.size()), lat.size());
  }
  client.stop();
  return st.sent >= static_cast<uint64_t>(seq) ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
  ::signal(SIGPIPE, SIG_IGN);
  Options o;
  if (!parse(argc, argv, &o)) return 2;
  return o.listen ? run_listen(o) : run_send(o);
}
