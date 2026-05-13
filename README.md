# Seacraft ASR Online (Ascend 310P3)

基于华为昇腾 **310P3** NPU 的中英文实时语音转写 WebSocket 服务，
后端使用 [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) 加载 **Paraformer-zh** OM 模型做 ASR，
CPU 端用 **CT-Transformer** ONNX 模型做标点恢复，
Silero VAD 提供说话人停顿检测作为句末兜底信号。

| 指标 | 实测值 (310P3 单卡) |
| --- | --- |
| Paraformer 加载时间 | ~25 s |
| 单 chunk 推理 (~1 s 累积音频) | 50 ms |
| 单连接平均 chunk 响应 | **51 ms** |
| 8 路并发 chunk 响应 | **273 ms** (远低于 480 ms 实时门槛) |
| RTF (real-time factor) | ~0.05 |

---

## 1. 项目结构

```
.
├── app/                       # FastAPI 服务源码
│   ├── api/                   # WebSocket / HTTP 路由
│   ├── core/                  # 配置 / 日志 / 异常
│   ├── schemas/               # Pydantic 响应模型
│   ├── services/              # ASR 调度、流式会话、推理后端
│   │   └── backend/           #   sherpa_onnx / mock 两种后端
│   └── main.py                # FastAPI app
├── model/                     # 模型文件（软链）
│   ├── paraformer -> ...      #   encoder/predictor/decoder.om + tokens.txt
│   ├── punc       -> ...      #   CT-Transformer model.int8.onnx
│   └── silero_vad.onnx -> ... #   VAD
├── test/                      # 测试客户端 + 文档
├── config.toml                # 主配置（真实 backend）
├── config.mock.toml           # mock backend 配置（不依赖 NPU/模型）
├── requirements.txt
├── run.py                     # 启动入口
└── 教师1.wav / 英语en.wav      # 测试音频
```

---

## 2. WebSocket 接口

```
URL:    ws://<host>:<port>/v1.0.0/seacraft_asr_online
        ws://<host>:<port>/v1.0.1/seacraft_asr_online   （与 v1.0.0 等价）
Method: WebSocket (无鉴权)
```

### 2.1 客户端 → 服务端

发送 **二进制** 消息，每条消息是固定 `7680` 个样本（16kHz 单通道 **480 ms**），编码由 `config.toml` 的 `client_pcm_encoding` 决定：

| `client_pcm_encoding` | 每样本 | 每包字节数 |
| --- | --- | --- |
| `float32`（默认） | IEEE754 float32 小端 | `7680 × 4 = 30720` |
| `int16_le` | 有符号 16 位 PCM 小端 | `7680 × 2 = 15360` |

服务端在内部把 `int16_le` 转为 float32 波形（除以 32768）再送识别。最后一块不足上述字节数时会在样本维右侧补零。

可选：发完所有音频后，发送一条 **文本** 消息 `"END"` 让服务端把残留音频做最终识别。

### 2.2 服务端 → 客户端

每收到一个 chunk，服务端回一条 JSON 文本消息：

```json
{ "text": "今天天气真好。", "finished": true }
```

字段语义：

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `text` | `str` | **当前句子从开始到现在的累计识别文本**。每个 chunk 都返回当前最佳识别结果；中间可能被后续识别改写（如 `"今天"` → `"今天天气"`），最终以 `finished=true` 时的 `text` 为准。 |
| `finished` | `bool` | 当前句子是否结束。一旦 `true`，下一个 chunk 视为新句子的开始，`text` 从头累积。 |

`finished=true` 触发条件（满足任一即可）：
1. **字数兜底**：`len(text) >= max_sentence_chars` (默认 15)
2. **音频时长兜底**：累计音频 >= `max_sentence_audio_seconds` (默认 18 s)
3. **VAD 端点（核心信号）**：Silero VAD 检测到说话人停顿 >= `min_silence_duration` (默认 0.5 s) 且累计字数 >= `min_finish_chars` (默认 5)
4. **VAD 端点 + 末尾标点**：兜底放宽，字数较少但有标点也算

> CT-Transformer 标点恢复对任意短语都会补句末标点，所以**单看末尾标点**不能作为 `finished` 信号；
> 真正可靠的句末信号是 VAD 端点。CT-Transformer 加的标点仅用于美化 `text` 输出。

### 2.3 累计语义示例

```jsonc
// 用户说"今天天气真好"
// chunk 1  (0~480 ms)
{"text": "今天",            "finished": false}
// chunk 2  (0~1200 ms)
{"text": "今天天气",        "finished": false}
// chunk 3  (0~1800 ms，说完后停顿)
{"text": "今天天气真好。",   "finished": true}
// chunk 4  (新句子第一个 chunk)
{"text": "明",             "finished": false}
```

---

## 3. 快速开始

### 3.1 环境准备

```bash
# 1) conda 环境（Python 3.10）
conda create -n asr_online python=3.10 -y
conda activate asr_online

# 2) Python 依赖
pip install -r requirements.txt

# 3) sherpa-onnx（含 Ascend NPU 支持）
#   该项目假定 sherpa-onnx 已编译并安装到 asr_online 环境下。
#   编译方式见 /root/workspaces/zhangs/jy-algorithm-app-asr-npu/sherpa-onnx/README:
#     cmake -DSHERPA_ONNX_ENABLE_ASCEND_NPU=ON \
#           -DSHERPA_ONNX_ENABLE_PYTHON=ON      \
#           -DSHERPA_ONNX_ENABLE_TTS=ON         \
#           -DSHERPA_ONNX_ENABLE_SPEAKER_DIARIZATION=ON \
#           ...
#   编译产物拷贝到 site-packages/sherpa_onnx/lib/：
#     /bin/cp -f build_py/lib/_sherpa_onnx*.so site-packages/sherpa_onnx/lib/
#     /bin/cp -f build_py/lib/libsherpa-onnx-*.so site-packages/sherpa_onnx/lib/

# 4) 昇腾 CANN 工具链
source /usr/local/Ascend/ascend-toolkit/set_env.sh

# 5) 模型软链（已配好，无需重复）
ls model/
#   paraformer/   - encoder.om / predictor.om / decoder.om / tokens.txt
#   punc/         - model.int8.onnx (CT-Transformer)
#   silero_vad.onnx
```

### 3.2 启动服务

```bash
# 默认读取项目根的 config.toml
python run.py

# 或自定义配置：
APP_CONFIG_FILE=/path/to/your.toml python run.py
APP_CONFIG_FILE=config.toml python run.py
```

日志输出到 `./logs/app.log` 和控制台。启动成功后看到：

```
INFO ... Paraformer recognizer loaded on Ascend NPU device=0
INFO ... CT-Transformer punctuation loaded on CPU
INFO ... ASRService started. backend=sherpa_onnx max_connections=16 max_inferences=4
INFO ... Uvicorn running on http://0.0.0.0:8081 (Press CTRL+C to quit)
```

### 3.3 健康检查

```bash
curl http://127.0.0.1:8081/healthz     # {"status":"ok"}
curl http://127.0.0.1:8081/status      # 后端 / 连接 / 会话统计
```

### 3.4 运行测试客户端

```bash
# 单连接测试（30 秒中文）
python test/test_client.py --wav 教师1.wav \
    --url ws://127.0.0.1:8081/v1.0.0/seacraft_asr_online \
    --max-seconds 30

# 单连接测试（英文）
python test/test_client.py --wav 英语en.wav --max-seconds 30

# 实时速率模拟（按 480 ms 节奏发，模拟真实采集流）
python test/test_client.py --wav 教师1.wav --realtime --max-seconds 30

# 8 路并发压测
python test/test_concurrent.py --wav 教师1.wav \
    --concurrency 8 --max-seconds 20 --log-level WARN
```

更多测试细节见 [`test/README.md`](./test/README.md)。

---

## 4. 配置文件 `config.toml`

```toml
[app]
name = "Seacraft ASR Online Service"
version = "1.0.0"
env = "prod"

[server]
host = "0.0.0.0"
port = 8081
reload = false
workers = 1                   # 务必保持为 1，多 worker 会重复占 NPU

[logging]
level = "INFO"
log_dir = "./logs"
file_name = "app.log"
max_bytes = 10485760
backup_count = 10

[asr]
backend = "sherpa_onnx"         # "sherpa_onnx" | "mock"
client_chunk_samples = 7680     # 每个 chunk 的样本数（7680 = 0.48s @ 16kHz）
sample_rate = 16000
max_concurrent_connections = 16 # WebSocket 连接上限
max_concurrent_inferences = 4   # NPU 推理队列上限（信号量）
inference_queue_timeout = 30.0  # 排队等不到 NPU 时多久放弃（秒）

[asr.device]
ascend_device_id = 0            # 多卡时切到 1/2/3

[asr.paraformer]
encoder = "./model/paraformer/encoder.om"
predictor = "./model/paraformer/predictor.om"
decoder = "./model/paraformer/decoder.om"
tokens = "./model/paraformer/tokens.txt"
provider = "ascend"             # "ascend" | "cpu"
num_threads = 2
decoding_method = "greedy_search"
debug = false

[asr.punctuation]               # 可选：留空整个 section 即禁用
enabled = true
ct_transformer = "./model/punc/model.int8.onnx"
num_threads = 2
debug = false

[asr.vad]                       # 用作"长停顿端点"兜底信号
model = "./model/silero_vad.onnx"
threshold = 0.45
min_silence_duration = 0.5      # 停顿多少秒才算 endpoint
min_speech_duration = 0.25
buffer_size_in_seconds = 60
max_speech_duration = 20.0

[asr.sentence]
end_punctuations = "。？！.?!"   # 句末重标点（不含逗号）
max_sentence_chars = 15         # 字数硬上限触发 finished
min_finish_chars = 5            # 标点 / VAD 触发 finished 的最小字数
silence_rms_threshold = 0.005   # 静音 chunk 跳过推理省 NPU
max_sentence_audio_seconds = 18.0  # 音频时长硬上限
```

---

## 5. 架构与并发模型

```
                          ┌──── WS conn 1 ──── StreamingSession (own VAD)
                          │
   ┌──────────────────┐   ├──── WS conn 2 ──── StreamingSession
   │   FastAPI App    │ ──┤
   │   asyncio event  │   └──── WS conn N
   │      loop        │
   └────────┬─────────┘
            │  recognize_audio(samples)
            │
   ┌────────▼──────────────────────────┐
   │ asr.max_concurrent_inferences     │   asyncio.Semaphore (队列上限)
   └────────┬──────────────────────────┘
            │
   ┌────────▼──────────────────────────┐
   │ NPU worker thread (max_workers=1) │   ThreadPoolExecutor
   │   • 加载 Paraformer/CT-Transformer │   ⚠ 必须单线程：Ascend ACL Context
   │   • 所有 recognize 调用串行执行    │     是线程绑定的
   └────────┬──────────────────────────┘
            │
       ┌────▼─────┐         ┌──────────────────┐
       │ Ascend NPU│         │   CPU            │
       │ Paraformer│ ──text→ │ CT-Transformer   │ → punctuated text
       └──────────┘         └──────────────────┘
```

**为什么 NPU executor 必须 `max_workers=1`？**
昇腾 ACL Context 与线程一对一绑定，跨线程访问会触发
`ctx is NULL (107002)` 错误。本项目用单线程 executor 把所有 NPU 调用串行化到
同一个工作线程上彻底规避；并发上限由 `asyncio.Semaphore` 在更上层控制。
单 chunk 推理 50 ms，单 NPU 串行也能撑 10+ 路实时音频。

---

## 6. 已知限制

* **不支持流式 Paraformer**：sherpa-onnx Ascend 后端目前只跑 **offline** ASR，
  所以我们采用"累积音频反复离线识别 + VAD 端点切句"的伪流式方案。
  中间 chunk 的 `text` 可能被后续识别改写（最终以 `finished=true` 时为准）。
* **CT-Transformer 倾向于补全标点**：对短词也会加句号，这是为什么我们不
  单看末尾标点判 `finished`，而依赖 VAD 端点。
* **每 chunk 都做一次完整识别**：累积音频越长每次推理越慢。15 字 / 18 s
  的硬上限主要为了控制单次推理 latency。
* **多进程 worker 不可用**：CANN 同一进程独占 NPU 模型加载状态，
  `server.workers > 1` 会重复占设备。要横向扩展请用多容器/多进程绑不同 device_id。

---

## 7. 排错

| 现象 | 可能原因 / 解决 |
| --- | --- |
| `Failed to import sherpa_onnx` | Python bindings 未安装，参考 §3.1 第 3 步重编 |
| `ctx is NULL (107002)` / `aclrtMemcpy failed` | 线程未绑 ACL Context。本项目已用单线程 executor 修复；如自定义改造请保留该约束 |
| 启动时卡在加载 Paraformer | 正常，OM 模型加载需要 20-30 s |
| `Inference queue full` | 并发超出 `max_concurrent_inferences`，调大或检查上游有没有积压 |
| `Maximum concurrent connections reached` | 调大 `max_concurrent_connections` |
| 客户端连接立刻被关 | 看服务日志是否拒绝（concurrency limit）；或本地 CANN env 未 source |

---

## 8. 参考

* sherpa-onnx (next-gen Kaldi)：<https://github.com/k2-fsa/sherpa-onnx>
* Paraformer 模型论文：<https://arxiv.org/abs/2206.08317>
* CT-Transformer punctuation：FunASR 项目
* 昇腾 CANN 文档：<https://www.hiascend.com/document>
