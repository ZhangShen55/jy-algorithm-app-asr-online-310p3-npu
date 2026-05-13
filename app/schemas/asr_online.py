from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class ChunkResponse(BaseModel):
    """每个 audio chunk 的响应。

    协议语义（真·流式累计）：
    - text：**当前句子从开始到现在的累计识别文本**。
        * 有声 chunk → 调推理拿最新累计文本（中间可能被改写："今天"→"今天天气"）
        * 静音 chunk → 复用上次累计文本（不变；句间静音返回 ""）
        * finished=true 时的 text 即本句最终结果
    - finished：本句话是否结束。
        * 累计音频 ≥ max_sentence_audio_seconds → true（硬兜底，防模型截断）
        * 连续静音 chunk 数 ≥ silence_finish_chunks → true（句间/句末长停顿兜底）
        * 累计字数 ≥ max_sentence_chars → true
        * VAD 端点 + 字数 ≥ min_finish_chars → true
        * VAD 端点 + 末尾是句末标点 → true
      finished=true 之后下一个 chunk 视为新句子，text/buffer/silence 计数全部重置。
    - bg：当前句子在**原音频时间轴**上的**起始秒**（= 句首第一个 chunk 的起始位置；
      包括开头的静音段都算句子的一部分）。
    - ed：当前 chunk 在**原音频时间轴**上的**结束秒**（= (chunk_idx+1) × chunk_duration）。

    示例（chunk_duration=0.48s, silence_finish_chunks=5）：
        chunk 1  (说"今天"):         {"text":"今天",        "finished":false, "bg":0.00, "ed":0.48}
        chunk 2  (说"天气真好"):      {"text":"今天天气真好。","finished":true,  "bg":0.00, "ed":0.96}
        chunk 3  (静音):             {"text":"",           "finished":false, "bg":0.96, "ed":1.44}
        chunk 4  (静音):             {"text":"",           "finished":false, "bg":0.96, "ed":1.92}
        chunk 5  (说"明天"):         {"text":"明天",        "finished":false, "bg":0.96, "ed":2.40}
        chunk 6  (静音):             {"text":"明天",        "finished":false, "bg":0.96, "ed":2.88}
        chunk 7  (静音):             {"text":"明天",        "finished":false, "bg":0.96, "ed":3.36}
        chunk 8  (说"出去"):         {"text":"明天出去",     "finished":false, "bg":0.96, "ed":3.84}
        chunk 9  (说"玩"):           {"text":"明天出去玩。", "finished":true,  "bg":0.96, "ed":4.32}
        chunk 10 (静音):             {"text":"",           "finished":false, "bg":4.32, "ed":4.80}
        chunk 11 (静音):             {"text":"",           "finished":false, "bg":4.32, "ed":5.28}
        chunk 12 (静音):             {"text":"",           "finished":false, "bg":4.32, "ed":5.76}
        chunk 13 (静音):             {"text":"",           "finished":false, "bg":4.32, "ed":6.24}
        chunk 14 (静音, 第5个):      {"text":"",           "finished":true,  "bg":4.32, "ed":6.72}
    """

    text: str = ""
    finished: bool = False
    bg: float = 0.0
    ed: float = 0.0

    model_config = ConfigDict(extra="forbid")


class ServerError(BaseModel):
    error: str
    detail: str | None = None

    model_config = ConfigDict(extra="forbid")
