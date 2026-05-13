"""推理后端抽象。

设计目标：把 sherpa-onnx / Mock / 未来可能的 ACL 等不同实现统一到一组接口下，
WebSocket 层只依赖 RecognizerBackend + Segment，不感知具体推理框架。
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Segment:
    """VAD 切出的一段语音 + 元数据。"""

    samples: np.ndarray  # float32, 16kHz mono
    start_seconds: float  # 相对会话起始
    end_seconds: float


class RecognizerBackend(ABC):
    """进程级推理后端，模型常驻在 NPU/CPU，被多个连接共享。"""

    @abstractmethod
    async def start(self) -> None:
        """加载模型、创建线程池等。失败会抛 BackendNotReadyError。"""

    @abstractmethod
    async def stop(self) -> None:
        """释放资源。"""

    @abstractmethod
    def create_vad(self) -> "VadAdapter":
        """为单个连接创建独立的 VAD 实例（VAD 内部有状态）。"""

    @abstractmethod
    async def recognize_audio(self, samples: np.ndarray) -> str:
        """对一段音频做完整离线识别，返回（可能带标点的）文本。

        语义：传入 16kHz float32 mono PCM（任意长度），返回 Paraformer 识别结果。
        被并发调用时由 backend 自己负责限流和排队。
        与 `recognize_segment` 的区别：本方法不要求音频是 VAD 切出的完整段，
        可以用于实时累计音频的反复识别（每 chunk 进来都识别一次累计音频）。
        """


class VadAdapter(ABC):
    """每个连接独占的 VAD 实例的抽象包装。

    用法：
        vad.accept_waveform(pcm_chunk)
        while not vad.empty():
            seg = vad.pop()
            text = await backend.recognize_segment(seg)
    """

    @property
    @abstractmethod
    def window_size(self) -> int:
        """VAD 内部喂入窗口的样本数。"""

    @abstractmethod
    def accept_waveform(self, samples: np.ndarray) -> None:
        """喂入 16kHz float32 PCM。长度必须是 window_size 的倍数；上层负责切片。"""

    @abstractmethod
    def empty(self) -> bool:
        """是否还有未取走的已结束语音段。"""

    @abstractmethod
    def pop(self) -> Segment:
        """取走 front 段。调用前必须先确认 not empty()。"""

    @abstractmethod
    def flush(self) -> None:
        """连接结束时强制把残留缓冲也输出为一段。"""

    @abstractmethod
    def reset(self) -> None:
        """重置 VAD 内部状态（清空缓冲与上下文）。"""
