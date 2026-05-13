"""StreamingSession 的纯逻辑单测：
  - 构造 14 个固定 chunk（含静音/有声/重新有声/长静音）
  - 喂给 session，验证每个 chunk 的 text/finished/bg/ed
  - 不依赖 NPU/sherpa，用最小假 backend 模拟"按累积时长返回文本"的行为
"""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.core.config import SentenceSettings
from app.services.backend.base import RecognizerBackend, Segment, VadAdapter
from app.services.streaming_session import StreamingSession


# ------------------------- 极简假 backend -------------------------
class _SilentVad(VadAdapter):
    """不触发任何 endpoint 的 VAD（让 finished 完全由静音/字数/音频长度决定，便于断言）。"""

    @property
    def window_size(self) -> int:
        return 1600

    def accept_waveform(self, samples: np.ndarray) -> None:
        pass

    def empty(self) -> bool:
        return True

    def pop(self) -> Segment:
        raise RuntimeError("never")

    def flush(self) -> None:
        pass

    def reset(self) -> None:
        pass


class _FakeBackend(RecognizerBackend):
    """通过用户在 chunk 上注入的 marker 来返回固定文本：
        chunk[0] 当作"控制位"，0=静音，1=说"今天"，2=说"天气真好"，
        3=说"明天"，4=说"明天出去"，5=说"明天出去玩"。
    StreamingSession 调 recognize_audio(整个累积 buffer) 时，我们看 buffer 的最大 marker 决定输出。
    """

    TEXTS = {
        0: "",
        1: "今天",
        2: "今天天气真好。",
        3: "明天",
        4: "明天出去",
        5: "明天出去玩。",
    }

    async def start(self) -> None:
        pass

    async def stop(self) -> None:
        pass

    def create_vad(self) -> VadAdapter:
        return _SilentVad()

    async def recognize_audio(self, samples: np.ndarray) -> str:
        # samples 是整个累积 buffer 的拼接，我们看里面最大 marker
        markers = samples[::7680]  # 每个 chunk 第 0 个 sample 即 marker
        max_marker = int(round(markers.max() if markers.size else 0))
        return self.TEXTS.get(max_marker, "")


def make_chunk(marker: int, samples: int = 7680) -> np.ndarray:
    """生成一个 7680-sample 的 chunk：
      - 若 marker == 0：纯静音（0.0），RMS=0 < silence_rms_threshold → 视为静音
      - 否则：第 0 sample = marker，其余为 0.1 的轻噪音 → RMS≈0.1 远高于阈值
    """
    arr = np.zeros(samples, dtype=np.float32)
    if marker > 0:
        arr[:] = 0.1  # 大于 silence_rms_threshold(0.005)
        arr[0] = float(marker)
    return arr


# ------------------------- 测试用例 -------------------------
EXPECTED = [
    # (chunk_idx, marker_说明, expected_text, expected_finished, expected_bg, expected_ed)
    (1,  "1=今天",     "今天",          False, 0.00, 0.48),
    (2,  "2=天气真好",  "今天天气真好。", True,  0.00, 0.96),
    (3,  "0=静音",      "",             False, 0.96, 1.44),
    (4,  "0=静音",      "",             False, 0.96, 1.92),
    (5,  "3=明天",      "明天",         False, 0.96, 2.40),
    (6,  "0=静音",      "明天",         False, 0.96, 2.88),
    (7,  "0=静音",      "明天",         False, 0.96, 3.36),
    (8,  "4=明天出去",   "明天出去",      False, 0.96, 3.84),
    (9,  "5=明天出去玩", "明天出去玩。",  True,  0.96, 4.32),
    (10, "0=静音",      "",             False, 4.32, 4.80),
    (11, "0=静音",      "",             False, 4.32, 5.28),
    (12, "0=静音",      "",             False, 4.32, 5.76),
    (13, "0=静音",      "",             False, 4.32, 6.24),
    (14, "0=静音第5个",  "",             True,  4.32, 6.72),
]


async def amain() -> int:
    cfg = SentenceSettings(
        end_punctuations="。？！.?!",
        max_sentence_chars=15,
        min_finish_chars=5,
        silence_rms_threshold=0.005,
        max_sentence_audio_seconds=18.0,
        silence_finish_chunks=5,
    )

    session = StreamingSession(
        backend=_FakeBackend(),
        session_id="unit",
        sentence_cfg=cfg,
        client_chunk_samples=7680,
        sample_rate=16000,
    )
    await session.start()

    chunks = [
        make_chunk(1),  # chunk 1: 今天
        make_chunk(2),  # chunk 2: 今天天气真好
        make_chunk(0),  # chunk 3: 静音
        make_chunk(0),  # chunk 4: 静音
        make_chunk(3),  # chunk 5: 明天
        make_chunk(0),  # chunk 6: 静音
        make_chunk(0),  # chunk 7: 静音
        make_chunk(4),  # chunk 8: 明天出去
        make_chunk(5),  # chunk 9: 明天出去玩
        make_chunk(0),  # chunk 10
        make_chunk(0),  # chunk 11
        make_chunk(0),  # chunk 12
        make_chunk(0),  # chunk 13
        make_chunk(0),  # chunk 14
    ]

    print(f"{'chunk':>5} {'说明':<14} {'text':<14} {'finished':>8} {'bg':>6} {'ed':>6}  PASS?")
    print("-" * 70)
    fail = 0
    for (idx, desc, exp_text, exp_fin, exp_bg, exp_ed), chunk in zip(EXPECTED, chunks):
        result = await session.feed_chunk(chunk)
        ok = (
            result["text"] == exp_text
            and result["finished"] == exp_fin
            and abs(result["bg"] - exp_bg) < 1e-6
            and abs(result["ed"] - exp_ed) < 1e-6
        )
        flag = "OK" if ok else "FAIL"
        if not ok:
            fail += 1
        print(
            f"{idx:>5} {desc:<14} {result['text']!r:<14} "
            f"{str(result['finished']):>8} {result['bg']:>6.2f} {result['ed']:>6.2f}  {flag}"
        )
        if not ok:
            print(
                f"      期望: text={exp_text!r}, finished={exp_fin}, "
                f"bg={exp_bg}, ed={exp_ed}"
            )

    await session.close()
    print("-" * 70)
    if fail == 0:
        print(f"全部 {len(EXPECTED)} 条用例通过 ✓")
        return 0
    print(f"FAIL: {fail}/{len(EXPECTED)} 条用例失败")
    return 1


if __name__ == "__main__":
    sys.exit(asyncio.run(amain()))
