# RK3588 边缘多模态推理

视频进来，先检测人和车，再让端侧的 Qwen2.5-1.5B 说一句中文预警。检测和生成都在 Orange Pi 5 Pro 上跑，不依赖云端。

![demo frame](assets/demo_frame.jpg)

上图是 `mm_edge` 实际输出的帧：框、危险区和 risk 标记由 C++ 画；底部那句中文是 LLM 输出，因为 OpenCV 自带字体没有中文字形，配图时用 `tools/render_zh.py` 叠了一行，不参与推理。

![tests](https://github.com/Muse-ztl/rk3588-multimodal-edge/actions/workflows/ci.yml/badge.svg)

## 能做什么

- RF-DETR-Nano 拆成两段：DINOv2 backbone 走 RKNN / NPU，Transformer 和检测头走 CPU 上的 ONNX Runtime
- 规则层判断"人员进入危险区 / 人车过近 / 人员聚集"，LLM 只负责把确定的事实讲成人话
- CV 线程和 LLM 线程异步，观测只保留最新一条，预警不会越积越旧
- RKNN 输入输出走零拷贝；`--no-zero-copy` 可以切回旧路径做 A/B
- 结果通过 `cpp/report` 的上报模块发给边缘管理端：自定义帧协议 + 心跳保活 + 断线重连 + 断网续传；`--report-port` 打开

## 网络上报（cpp/report）

推理结果要送出去，所以单独做了一个网络模块：自定义长度前缀帧协议、`poll` 非阻塞收发、
心跳保活、指数退避重连、断网期间本地缓存续传。纯 POSIX + STL，x86 和板端同一份代码，
单测用 GoogleTest。

```bash
cmake -S cpp -B build -DMM_BUILD_APP=OFF -DMM_BUILD_TESTS=ON
cmake --build build -j4 && ctest --test-dir build --output-on-failure
./build/report/report_bench     # 延迟 + 断网补发校验
```

loopback 实测（WSL2 / Debug 构建）：

```
[bench] 正常链路  提交=1000 发送=1000 接收=1000
[bench] 上报延迟  p50=0.07ms  p95=0.09ms  max=0.27ms  (n=1000)
[bench] 断网期间: 待发 200 帧 / 54000 字节, 已丢弃 0
[bench] 恢复后    重连=2 接收=200 / 期望=200
```

板端（Orange Pi 5 Pro / aarch64 / Release）跑同样 1000 帧：p50 **0.20ms**、p95 **1.06ms**，
断网期间 200 帧恢复后 200/200 补齐。整机联调（20s 真实视频 + Qwen2.5-1.5B）：
接收端 `frames=88 pings=4 protocol_errors=0 seq_gaps=0`，发送端 `submitted=88 sent=88 dropped=0`。

打开上报：

```bash
./build/mm_edge --video ../data/demo_scene.mp4 --llm ~/rkllm_work/model/Qwen2.5-1.5B.rkllm \
  --report-host 127.0.0.1 --report-port 9999
```

细节见 [cpp/report/README.md](cpp/report/README.md)。

## 跑起来

x86 上导出模型：

```bash
python3 -m venv ~/venv_rfdetr && source ~/venv_rfdetr/bin/activate
pip install rfdetr onnx onnxruntime supervision
export HF_ENDPOINT=https://hf-mirror.com
python scripts/export_split_onnx.py --weights rfdetr_nano.pth --out output --skip-full

python3 -m venv ~/rknn_env && source ~/rknn_env/bin/activate
pip install rknn-toolkit2==2.3.2 "setuptools<81" "onnx==1.16.1" "numpy<2"
python scripts/convert_backbone_rknn.py --input output/backbone.onnx --output output/backbone.rknn
```

板端需要 RKNN runtime 2.3.2、ONNX Runtime C++ SDK 和 RKLLM 1.2.3：

```bash
cd cpp
cmake -B build -DCMAKE_BUILD_TYPE=Release \
  -DONNXRUNTIME_DIR=$HOME/deps/onnxruntime-linux-aarch64-1.23.2
cmake --build build -j4

./build/mm_edge \
  --video ../data/demo_scene.mp4 \
  --backbone ../models/backbone.rknn \
  --head ../models/detection.onnx \
  --llm ~/rkllm_work/model/Qwen2.5-1.5B.rkllm \
  --out ../output --stride 4 --core-mask 1 --cv-cores 0,1,2,3 --no-loop
```

单图基准：`./build/mm_edge --bench 10 --image ../data/sample.jpg ...`，`--bench-json` 落盘。

## 实测

Orange Pi 5 Pro（RK3588S，16GB），CV 绑 A55、backbone 绑 NPU core0，`sample.jpg` 跑 200 次：

| 阶段 | 原版 p50 | 零拷贝 p50 |
|---|---|---|
| Backbone（NPU） | 188.4 ms | 188.6 ms |
| Transformer + 检测头（CPU 4 线程） | 39.7 ms | 38.7 ms |
| 输入 + 输出拷贝 | 5.7 ms | 0.7 ms |
| 单帧 | 242.1 ms（p95 333.2） | **235.0 ms（p95 314.4）** |

I/O 省掉约 5ms 以后，瓶颈很清楚：backbone 占单帧的 78%，继续抠拷贝没有意义。
fp16 backbone 和 ONNX 参考的数值对齐：余弦 0.9998，相对 L2 1.9%，最大绝对误差 1.04（离群点）。

完整流水线（180 帧、45 次推理、3 次 LLM 调用）：CV 单帧 263ms、3.7 fps；
LLM 首 token p50 1.5s，端到端 p50 5.5s。LLM 波动比 CV 大，三次调用在
`assets/llm_traces_demo.jsonl`，原始 report 在 `assets/report_demo.json`。
零拷贝前后的 raw JSON 在 `assets/bench_baseline.json`、`assets/bench_zerocopy.json`。

## 目录

```
cpp/                  板端 C++ 实现
  src/                rfdetr_split / scene / llm / pipeline / main
  tests/              x86 单测（规则、Prompt、统计、JSON）
  report/             网络上报模块（协议 / 队列 / 客户端 / 单测 / 基准）
scripts/              x86 侧导出和转换；板端数值对齐脚本
assets/               实测 report、bench JSON、LLM 输出
docs/OPTIMIZATION.md  零拷贝、数值对齐和瓶颈分析
docs/NOTES.md         实现细节
```

## 限制

- 演示素材是合成的，不含真实监控画面
- 检测头是 ORT 动态量化，backbone 是 FP16，都没做 QAT；backbone INT8 还没跑
- LLM 是 Qwen2.5-1.5B 的 w8a8；w4a16 转换流程在 `docs/quantize_w4a16.md`，没有在板上跑
- 只处理一路视频，不接摄像头流，也不做多轮对话
- NPU 跑 backbone 时 CPU 跑 head，两段还没做流水线重叠
- 上报模块默认关闭；给 `--report-port` 才会上报，不给时行为与接入前完全一致（它当初只在独立子目录里，现在已接进 `pipeline.cpp`）
  所以上面那些实测数字都是「模块自身」的数字，不是板端整机端到端

## 更多

拆分推理、线程绑核、零拷贝和数值对齐分别在 `docs/NOTES.md`、`docs/OPTIMIZATION.md`。
