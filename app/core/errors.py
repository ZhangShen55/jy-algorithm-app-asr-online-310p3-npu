from __future__ import annotations


class ASRError(RuntimeError):
    """ASR 服务通用错误基类。"""

    def __init__(self, message: str, *, details: str | dict | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details


class ConcurrencyLimitError(ASRError):
    """连接数 / 推理并发数超限时抛出。"""


class BackendNotReadyError(ASRError):
    """后端未启动或模型加载失败时抛出。"""


class InvalidAudioChunkError(ASRError):
    """收到的客户端音频块格式不符合约定时抛出。"""
