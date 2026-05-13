# ASR Online WebSocket 测试客户端

本目录下提供两个针对 `ws://ip:port/v1.0.0/seacraft_asr_online` 的测试脚本，用于
联调和压测部署在华为昇腾 310P3 NPU 上的实时语音转写服务。

## 接口约定（与服务端协商一致）

- 客户端发送：**16kHz、单通道、float32** 的 PCM 音频数据，每个 chunk 固定
  `7680 samples`（= 30720 字节 / 480ms）
- 客户端**每发一个 chunk 必须等服务端响应一次**（严格 `send/recv` 配对）
- 服务端响应 JSON：`{"text": "本次识别出来的新片段或空串"}`
- 文本字段语义为**增量**：客户端把所有非空 `text` 顺序拼接即为最终完整识别结果

## 1. 环境准备

```bash
source /root/miniconda3/etc/profile.d/conda.sh
conda activate asr_online
```

环境内置 `websockets==16.0`、`soundfile==0.13.1`、`numpy==1.26.4`，无需额外安装。

> 测试客户端会自动做单声道转换 + 线性重采样（纯 numpy 实现），所以即使输入
> wav 不是 16kHz / 单通道也能跑（但会有一行 INFO 提示）。

## 2. 测试音频文件位置

| 文件 | 实际格式 | 说明 |
|---|---|---|
| `../教师1.wav` | 32 kHz mono PCM16 (~180MB, ~50min) | 中文教师授课录音 |
| `../英语en.wav` | 44.1 kHz stereo PCM16 (~187MB, ~20min) | 英文录音 |

客户端会把它们自动转换为 `16kHz mono float32` 后再发送。

## 3. 单连接测试 `test_client.py`

最常用：

```bash
python test/test_client.py \
    --wav ../教师1.wav \
    --url ws://localhost:8081/v1.0.0/seacraft_asr_online
```

实时速度模式（每 480ms 才发一个 chunk，模拟真实流式场景）：

```bash
python test_client.py --wav ../教师1.wav --realtime
```

运行过程会打印每个 chunk 的累积时间、单次响应耗时与本次返回的 `text`；
结束时打印总耗时、平均 chunk 响应延迟、完整识别结果。

完整可选参数：

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--wav` | 必填 | 本地 wav 文件路径 |
| `--url` | `ws://localhost:8081/v1.0.0/seacraft_asr_online` | WebSocket 服务地址 |
| `--realtime` | `False` | 是否按真实时间速度发送 |
| `--log-level` | `INFO` | 日志级别 |

## 4. 并发测试 `test_concurrent.py`

同时打开 N 个独立 WS 连接、每个连接独立发完整段 wav，用来压测吞吐 / 稳定性
/ 多用户一致性：

```bash
python test_concurrent.py \
    --wav ../教师1.wav \
    --url ws://localhost:8081/v1.0.0/seacraft_asr_online \
    --concurrency 4
```

输出包含每条连接的耗时、成功状态，以及汇总的 min/avg/max 耗时与文本一致性
对比（以 `c00` 为基准）。

完整可选参数：

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--wav` | 必填 | 本地 wav 文件路径 |
| `--url` | `ws://localhost:8081/v1.0.0/seacraft_asr_online` | WebSocket 服务地址 |
| `--concurrency` | `4` | 并发连接数 |
| `--realtime` | `False` | 是否按真实时间速度发送 |
| `--log-level` | `INFO` | 日志级别 |

## 5. 常见问题

- **连接被拒**：服务端没启或端口不对，检查 `--url`。
- **第一个 chunk 就超时 30s**：通常是服务端首次加载模型很慢，可以增大
  `RECV_TIMEOUT`（在 `test_client.py` 顶部常量里调整）。
- **识别结果为空**：服务端响应 `{"text":""}` 是正常的（中间没出新结果），看
  最终汇总里的 `完整识别结果` 即可。
- **大文件很慢**：默认是尽快发送模式，限制在服务端响应速度；如果想模拟真实
  流式，加 `--realtime`，总耗时会接近音频实际时长。

## 6. 文件结构

```
test/
├── README.md            # 本文件
├── test_client.py       # 单连接客户端，含音频读取 / 切分 / WS 流式逻辑
└── test_concurrent.py   # 并发客户端，复用 test_client.py 的核心函数
```
