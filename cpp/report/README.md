# 网络上报模块（report）

板子算出来的东西得送出去。这个模块负责把 `Observation` 可靠地推给边缘管理端：
自定义帧协议、心跳保活、断线重连、断网期间本地缓存续传，全部跑在一个 `poll` 线程里。

**不依赖 OpenCV / RKNN / ONNX Runtime / RKLLM**，x86 上 `cmake && ctest` 就能跑，
同一份代码原样上板。

## 结构

```
report/
├── include/report/
│   ├── frame.h          帧常量、消息类型、CRC16、大端读写
│   ├── codec.h          编码 / 解码器（处理粘包半包）
│   ├── bounded_queue.h  有界队列（满则丢最旧），业务线程 → 网络线程
│   ├── frame_ring.h     按字节上限的断网缓存
│   ├── client.h         poll 状态机 + 心跳 + 退避重连
│   └── reporter.h       Observation → Frame 的适配层与对外门面
├── src/                 对应实现
├── demo/
│   ├── report_demo.cpp  命令行收发工具，断网演练时比 nc 好用
│   └── report_bench.cpp 自包含基准：延迟 + 断网补发校验
└── tests/               GoogleTest：编解码 / 队列 / 客户端状态机 / 适配层
```

## 帧格式

```
 0        4      6      8     12                len-2   len
 +--------+------+------+-----+------------------+------+
 | len(4) |ver(2)|type(2)|seq(4)|     payload      |crc(2)|
 +--------+------+------+-----+------------------+------+
```

| 字段 | 说明 |
|---|---|
| `len` | 整帧字节数（含 12B 头和 2B 尾），大端 |
| `ver` | 协议版本 |
| `type` | `0x01` ping / `0x02` pong / `0x10` 检测结果 / `0x11` 预警 |
| `seq` | 单调递增，断网续传时对端据此去重 |
| `crc` | CRC16-CCITT，覆盖 `ver..payload` |

两条约束是刻意加的：

- `kMinFrameSize = 14`、`kMaxFrameSize = 1 MiB`，越界**直接断链**。
  不设上限的话，对端发一个 `len = 0xFFFFFFFF` 的头就能把进程内存吃干。
- CRC 放帧尾而不是头部中间。放中间时校验范围会把自己算进去：
  编码时该字段还是 0、解码时已是真值，两边永远对不上。
  （这是本模块开发中真实踩到的坑，`Codec.RejectsBadCrc` 现在守着它。）

## 线程模型

```
推理线程 ─ submit() ─▶ BoundedQueue(64) ─▶ 网络线程 ─▶ FrameRing(4MB) ─▶ send()
                ▲  写 eventfd 唤醒              │
                └───────────────────────────────┘
```

- `submit()` **不阻塞、不碰 socket**，网络再慢也不会反压推理线程；
- 网络线程只有一个，`poll` 同时看 socket 和 `eventfd`（提交侧靠它唤醒，避免空转）；
- 队满丢**最旧**帧：上报要的是最新状态，积压的旧帧过期就没价值。

## 设计取舍（面试常被问）

| 选择 | 理由 |
|---|---|
| 先 `mutex + condvar`，不上无锁队列 | 瓶颈在 socket 不在锁，正确性和可读性优先；知道什么时候才该上无锁更加分 |
| `poll` 而不是 `epoll` | 只有一个 fd，poll 更简单；epoll 是万级连接才划算 |
| 应用层心跳，不用 TCP keepalive | keepalive 默认 2 小时，且只能探链路存活，探不出对端进程假死 |
| 断网缓存按**字节**上限淘汰 | 帧长可变（一条 LLM 预警比一条检测结果长得多），按帧数限制会让内存失控 |
| `seq` 放在头里而不是 payload | 传输层去重不应该依赖解析业务报文 |

## 实测

`~/mmbuild/report/report_bench`（WSL2 / Ubuntu 22.04 / loopback，Debug 构建）：

```
[bench] 正常链路  提交=1000 发送=1000 接收=1000
[bench] 上报延迟  p50=0.07ms  p95=0.09ms  max=0.27ms  (n=1000)
[bench] 断网期间: 待发 200 帧 / 54000 字节, 已丢弃 0
[bench] 恢复后    重连=2 接收=200 / 期望=200
[bench] PASS: 断网期间提交的 200 帧全部补发
```

注意这里只说"**断网期间提交的**帧全部补发"。断网那一瞬间已经写进 socket 缓冲、
对端还没来得及读的帧仍然会丢——那是"至少一次投递需要应用层 ACK"的范畴，
本模块目前是"断网缓存 + 重连补发"，不是 ack-based 重传。

## 接进流水线

```cpp
#include "report/reporter.h"

mm::report::ClientConfig rcfg;
rcfg.host = report_host;   // 命令行传入，默认 127.0.0.1
rcfg.port = report_port;

mm::report::Reporter reporter(rcfg);
reporter.start();          // 后台 poll 线程

// 每产出一条观测就 publish，线程安全、非阻塞
reporter.publish(obs);
```

`Reporter` 必须活到进程结束（放在 `main` 栈上或静态区），析构会自动停线程。
板端不需要上报时把 `rcfg.port = 0` 或干脆不构造即可，不影响原有流水线。

## 跑起来

```bash
# 单测（GoogleTest，首次配置会 FetchContent 拉 v1.14.0）
cmake -S cpp -B build -DMM_BUILD_APP=OFF -DMM_BUILD_TESTS=ON
cmake --build build -j4
ctest --test-dir build --output-on-failure

# 基准：延迟 + 断网补发
./build/report/report_bench

# 手动联调：两个终端
./build/report/report_demo --listen --port 9999 --progress-ms 200
./build/report/report_demo --host 127.0.0.1 --port 9999 --frames 1000 --hz 200
```

离线环境（拿不到 GTest）可以指定本地源码：
`-DFETCHCONTENT_SOURCE_DIR_GOOGLETEST=/path/to/googletest`；
或者 `-DMM_REPORT_USE_SYSTEM_GTEST=ON` 用系统里那份。

## 单测覆盖

| 套件 | 用例 |
|---|---|
| `report_codec` | 往返、空 payload、长度过小/过大、CRC 错、payload 篡改、逐字节喂、一次喂两帧、随机切片 |
| `report_queue` | 满则丢最旧、未满全留、shutdown 唤醒阻塞 pop、并发生产消费顺序单调、按字节淘汰、超大帧拒绝、FIFO |
| `report_client` | 连接并发完所有帧、大帧部分写、pong 缺失判定离线、退避到期重连 |
| `report_reporter` | Observation 往返、风险等级选通道、空观测、超长文本截断、与 codec 串起来 |
