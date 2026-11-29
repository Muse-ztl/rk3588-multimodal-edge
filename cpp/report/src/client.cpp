#include "report/client.h"

#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <string.h>
#include <sys/eventfd.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <utility>

#include "report/bounded_queue.h"
#include "report/codec.h"

namespace mm {
namespace report {

const char* state_name(State s) {
  switch (s) {
    case State::kIdle: return "idle";
    case State::kOffline: return "offline";
    case State::kConnecting: return "connecting";
    case State::kOnline: return "online";
  }
  return "?";
}

namespace {

constexpr size_t kMaxLatencySamples = 100000;

int set_nonblock(int fd) {
  int fl = ::fcntl(fd, F_GETFL, 0);
  if (fl < 0) return -1;
  return ::fcntl(fd, F_SETFL, fl | O_NONBLOCK);
}

}  // namespace

ReportClient::ReportClient(ClientConfig cfg, NowFn clock)
    : cfg_(std::move(cfg)),
      now_fn_(std::move(clock)),
      inbox_(static_cast<size_t>(cfg_.inbox_capacity > 0 ? cfg_.inbox_capacity : 1)),
      pending_(cfg_.max_pending_bytes) {
  wake_fd_ = ::eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
  state_ = State::kOffline;
  const auto t = now();
  last_send_ = t;
  last_rx_ = t;
  last_ping_ = t;
}

ReportClient::~ReportClient() {
  stop(2000);  // 即使调用方忘了 stop()，也尽量把缓存的帧冲出去
  if (wake_fd_ >= 0) {
    ::close(wake_fd_);
    wake_fd_ = -1;
  }
}

void ReportClient::wake() {
  if (wake_fd_ >= 0) {
    const uint64_t one = 1;
    ssize_t n = ::write(wake_fd_, &one, sizeof(one));
    (void)n;  // 写满也无所谓，网络线程下一轮照样会 drain
  }
}

void ReportClient::submit(const Frame& f) {
  Inbox item;
  item.f = f;
  item.enq = now();
  inbox_.push(std::move(item));
  wake();
}

void ReportClient::start() {
  if (running_.exchange(true)) return;
  stop_.store(false);
  draining_.store(false);
  thread_ = std::thread([this] { loop(); });
}

void ReportClient::stop(int drain_ms) {
  if (!running_.exchange(false)) {
    close_fd();
    return;
  }
  if (drain_ms > 0) {
    // 让网络线程先把待发缓存冲干净，最多等 drain_ms
    drain_deadline_ = now() + std::chrono::milliseconds(drain_ms);
    draining_.store(true);
  } else {
    stop_.store(true);
  }
  wake();
  if (thread_.joinable()) thread_.join();
  draining_.store(false);
  close_fd();
}

void ReportClient::loop() {
  while (!stop_.load()) {
    tick(cfg_.poll_ms);
    if (draining_.load()) {
      // pending_ / out_ 是网络线程私有的，这里读不会和别的线程抢
      const auto t = now();
      if ((pending_.empty() && !out_active_) || t >= drain_deadline_) break;
    }
  }
}

void ReportClient::tick(int wait_ms) {
  drain_inbox();

  if (state_ == State::kOffline) {
    if (!retry_scheduled_ || now() >= next_retry_) {
      retry_scheduled_ = false;
      if (connect_once()) {
        state_ = State::kConnecting;
        last_rx_ = now();
        last_ping_ = now();
        last_send_ = now();
      } else {
        go_offline();
      }
    }
  }

  if (state_ == State::kConnecting && now() >= connect_deadline_) {
    go_offline();  // 握手迟迟不成功，按失败处理
  }

  // 组 poll 集合
  struct pollfd fds[2];
  int nfds = 0;
  int fd_slot = -1;
  if (fd_ >= 0) {
    fds[nfds].fd = fd_;
    short ev = 0;
    if (state_ == State::kOnline && out_active_) ev |= POLLOUT;
    if (state_ == State::kOnline) ev |= POLLIN;
    if (state_ == State::kConnecting) ev |= POLLOUT;
    fds[nfds].events = ev;
    fds[nfds].revents = 0;
    fd_slot = nfds++;
  }
  const int wake_slot = nfds;
  fds[nfds].fd = wake_fd_;
  fds[nfds].events = POLLIN;
  fds[nfds].revents = 0;
  ++nfds;

  int timeout = wait_ms;
  if (state_ == State::kOffline && retry_scheduled_) {
    const auto remain = std::chrono::duration_cast<std::chrono::milliseconds>(
                            next_retry_ - now())
                            .count();
    if (remain < 0) {
      timeout = 0;
    } else if (timeout < 0 || remain < timeout) {
      timeout = static_cast<int>(remain);
    }
  }

  int rc;
  do {
    rc = ::poll(fds, static_cast<nfds_t>(nfds), timeout);
  } while (rc < 0 && errno == EINTR);

  if (rc > 0) {
    if (fd_slot >= 0 && fds[fd_slot].revents) {
      const short re = fds[fd_slot].revents;
      if (state_ == State::kConnecting) {
        int err = 0;
        socklen_t len = sizeof(err);
        if (::getsockopt(fd_, SOL_SOCKET, SO_ERROR, &err, &len) < 0 || err != 0) {
          go_offline();
        } else {
          state_ = State::kOnline;
          last_rx_ = now();
          last_ping_ = now();
          last_send_ = now();
          backoff_ms_ = 0;
          {
            std::lock_guard<std::mutex> lk(stats_mtx_);
            ++stats_.reconnects;
          }
        }
      } else if (state_ == State::kOnline) {
        if (re & (POLLERR | POLLHUP)) {
          go_offline();
        } else {
          if (re & POLLOUT) pump_out();
          if (state_ == State::kOnline && (re & POLLIN)) handle_readable();
        }
      }
    }
    if (fds[wake_slot].revents & POLLIN) {
      uint64_t v = 0;
      ssize_t n = ::read(wake_fd_, &v, sizeof(v));
      (void)n;
      drain_inbox();
    }
  }

  if (state_ == State::kOnline) {
    const auto t = now();
    // 存活判据是「多久没收到任何字节」，而不是「多久没收到 pong」：
    // 连续发数据的链路上对端很少回包，用 pong 判会把自己误判成断线。
    const auto idle_rx =
        std::chrono::duration_cast<std::chrono::milliseconds>(t - last_rx_).count();
    if (idle_rx >= static_cast<long long>(cfg_.heartbeat_ms) * cfg_.heartbeat_miss) {
      go_offline();
    } else {
      // 心跳按固定周期发，与业务流量无关——否则一直有数据就永远不会发 ping
      const auto since_ping =
          std::chrono::duration_cast<std::chrono::milliseconds>(t - last_ping_).count();
      if (since_ping >= cfg_.heartbeat_ms) send_control(MsgType::kPing);
      pump_out();
    }
  }

  {
    std::lock_guard<std::mutex> lk(stats_mtx_);
    stats_.pending_frames = pending_.size();
    stats_.pending_bytes = pending_.bytes();
    stats_.dropped = pending_.dropped() + inbox_.dropped();
  }
}

void ReportClient::drain_inbox() {
  Inbox item;
  uint64_t moved = 0;
  while (inbox_.try_pop(item)) {
    pending_.push(encode(item.f), item.enq);
    ++moved;
  }
  if (moved) {
    std::lock_guard<std::mutex> lk(stats_mtx_);
    stats_.submitted += moved;
  }
}

bool ReportClient::connect_once() {
  close_fd();

  struct addrinfo hints;
  ::memset(&hints, 0, sizeof(hints));
  hints.ai_family = AF_UNSPEC;
  hints.ai_socktype = SOCK_STREAM;

  struct addrinfo* res = nullptr;
  const std::string port = std::to_string(cfg_.port);
  if (::getaddrinfo(cfg_.host.c_str(), port.c_str(), &hints, &res) != 0 || !res) {
    return false;
  }

  int fd = -1;
  for (struct addrinfo* p = res; p; p = p->ai_next) {
    fd = ::socket(p->ai_family, p->ai_socktype | SOCK_CLOEXEC, p->ai_protocol);
    if (fd < 0) continue;
    if (set_nonblock(fd) < 0) {
      ::close(fd);
      fd = -1;
      continue;
    }
    if (cfg_.tcp_nodelay) {
      int one = 1;
      ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    }
    if (::connect(fd, p->ai_addr, p->ai_addrlen) == 0) {
      break;  // 本地回环常见：直接连上
    }
    if (errno == EINPROGRESS) {
      break;  // 交给 poll 判成功与否
    }
    ::close(fd);
    fd = -1;
  }
  ::freeaddrinfo(res);
  if (fd < 0) return false;

  fd_ = fd;
  connect_deadline_ = now() + std::chrono::milliseconds(cfg_.connect_timeout_ms);
  return true;
}

void ReportClient::close_fd() {
  if (fd_ >= 0) {
    ::close(fd_);
    fd_ = -1;
  }
  out_active_ = false;
  out_.clear();
  out_off_ = 0;
}

void ReportClient::go_offline() {
  close_fd();
  state_ = State::kOffline;
  retry_scheduled_ = true;
  next_retry_ = now() + std::chrono::milliseconds(next_backoff_ms());
}

int ReportClient::next_backoff_ms() {
  if (backoff_ms_ <= 0) {
    backoff_ms_ = cfg_.min_backoff_ms;
  } else {
    backoff_ms_ = std::min(backoff_ms_ * 2, cfg_.max_backoff_ms);
  }
  return backoff_ms_;
}

void ReportClient::send_control(MsgType t) {
  if (fd_ < 0) return;
  Frame f;
  f.type = t;
  const std::vector<uint8_t> wire = encode(f);
  ssize_t n = ::send(fd_, wire.data(), wire.size(), MSG_NOSIGNAL);
  if (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) {
    go_offline();
    return;
  }
  if (n > 0) {
    last_send_ = now();
    if (t == MsgType::kPing) last_ping_ = now();
  }
}

void ReportClient::pump_out() {
  if (fd_ < 0) return;
  while (true) {
    if (!out_active_) {
      FrameRing::Entry e;
      if (!pending_.pop(e)) return;
      out_ = std::move(e.wire);
      out_enq_ = e.enq;
      out_off_ = 0;
      out_active_ = true;
    }
    while (out_off_ < out_.size()) {
      ssize_t n = ::send(fd_, out_.data() + out_off_, out_.size() - out_off_,
                         MSG_NOSIGNAL);
      if (n > 0) {
        out_off_ += static_cast<size_t>(n);
      } else if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
        return;  // 等 POLLOUT
      } else if (n < 0 && errno == EINTR) {
        continue;
      } else {
        go_offline();
        return;
      }
    }
    // 整帧写完
    const double ms = std::chrono::duration<double, std::milli>(now() - out_enq_).count();
    {
      std::lock_guard<std::mutex> lk(stats_mtx_);
      ++stats_.sent;
      if (latencies_.size() < kMaxLatencySamples) latencies_.push_back(ms);
    }
    out_active_ = false;
    out_.clear();
    out_off_ = 0;
    last_send_ = now();
  }
}

void ReportClient::handle_readable() {
  uint8_t buf[4096];
  while (true) {
    ssize_t n = ::recv(fd_, buf, sizeof(buf), 0);
    if (n > 0) {
      last_rx_ = now();  // 收到任何字节都算链路活着
      auto frames = decoder_.feed(buf, static_cast<size_t>(n));
      for (const auto& f : frames) {
        if (f.type == MsgType::kPing) {
          send_control(MsgType::kPong);
        }
        // kPong 不需要额外处理：上面那行 last_rx_ 已经把整帧算作"活着"的证据
      }
      if (decoder_.failed()) {
        {
          std::lock_guard<std::mutex> lk(stats_mtx_);
          ++stats_.crc_errors;
        }
        go_offline();
        return;
      }
    } else if (n == 0) {
      go_offline();  // 对端关闭
      return;
    } else if (errno == EAGAIN || errno == EWOULDBLOCK) {
      return;
    } else if (errno == EINTR) {
      continue;
    } else {
      go_offline();
      return;
    }
  }
}

ClientStats ReportClient::stats() const {
  std::lock_guard<std::mutex> lk(stats_mtx_);
  return stats_;
}

std::vector<double> ReportClient::latencies() const {
  std::lock_guard<std::mutex> lk(stats_mtx_);
  return latencies_;
}

}  // namespace report
}  // namespace mm
