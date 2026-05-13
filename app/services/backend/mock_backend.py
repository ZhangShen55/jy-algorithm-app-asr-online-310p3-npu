"""Mock 推理后端，用于在 sherpa-onnx 编译完成前打通链路 / 离线开发。

行为：
- 每喂入 ~3 秒音频（约 6 个 chunk）就模拟一次端点，返回固定文字
- 不依赖任何外部模型
"""
from __future__ import annotations

import asyncio
import logging
from collections import deque

import numpy as np

from app.core.config import Settings
from app.services.backend.base import RecognizerBackend, Segment, VadAdapter

_LOGGER = logging.getLogger(__name__)


class _MockVad(VadAdapter):
    _WINDOW = 1600  # 100ms @ 16kHz
    _TRIGGER_SAMPLES = 16000 * 3  # 3 秒

    def __init__(self) -> None:
        self._buf = np.zeros(0, dtype=np.float32)
        self._segments: deque[Segment] = deque()
        self._cursor_seconds = 0.0

    @property
    def window_size(self) -> int:
        return self._WINDOW

    def accept_waveform(self, samples: np.ndarray) -> None:
        self._buf = np.concatenate([self._buf, samples])
        while self._buf.size >= self._TRIGGER_SAMPLES:
            seg_samples = self._buf[: self._TRIGGER_SAMPLES].copy()
            self._buf = self._buf[self._TRIGGER_SAMPLES :]
            duration = seg_samples.size / 16000.0
            seg = Segment(
                samples=seg_samples,
                start_seconds=self._cursor_seconds,
                end_seconds=self._cursor_seconds + duration,
            )
            self._segments.append(seg)
            self._cursor_seconds += duration

    def empty(self) -> bool:
        return not self._segments

    def pop(self) -> Segment:
        return self._segments.popleft()

    def flush(self) -> None:
        if self._buf.size > 0:
            duration = self._buf.size / 16000.0
            seg = Segment(
                samples=self._buf.copy(),
                start_seconds=self._cursor_seconds,
                end_seconds=self._cursor_seconds + duration,
            )
            self._segments.append(seg)
            self._cursor_seconds += duration
            self._buf = np.zeros(0, dtype=np.float32)

    def reset(self) -> None:
        self._buf = np.zeros(0, dtype=np.float32)
        self._segments.clear()
        self._cursor_seconds = 0.0


class MockBackend(RecognizerBackend):
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._counter = 0
        self._counter_lock = asyncio.Lock()

    async def start(self) -> None:
        _LOGGER.warning(
            "MockBackend started. This is a stub - real ASR is NOT performed."
        )

    async def stop(self) -> None:
        _LOGGER.info("MockBackend stopped.")

    def create_vad(self) -> VadAdapter:
        return _MockVad()

    async def recognize_audio(self, samples: np.ndarray) -> str:
        # 模拟 NPU 推理耗时
        await asyncio.sleep(0.03)
        duration = samples.size / 16000.0
        async with self._counter_lock:
            self._counter += 1
        # 模拟"逐渐识别"：按累积音频时长返回越来越长的文本，>=5s 追加句号模拟句末
        base = "今天天气真好我们一起去公园散步吧好不好啊朋友请问"
        chars = min(len(base), max(1, int(duration / 0.6)))
        text = base[:chars]
        if duration >= 5.0 and not text.endswith("。"):
            text = text + "。"
        return text
