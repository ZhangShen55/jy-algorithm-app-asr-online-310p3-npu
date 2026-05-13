from __future__ import annotations

from typing import Literal

import numpy as np

from app.core.errors import InvalidAudioChunkError

PcmEncoding = Literal["float32", "int16_le"]


def parse_audio_chunk(
    payload: bytes,
    expected_samples: int,
    *,
    encoding: PcmEncoding = "float32",
) -> np.ndarray:
    """把 WebSocket 收到的字节流解析成 float32 波形 [-1, 1] 量级，供 ASR / VAD 使用。

    - float32：小端，每样本 4 字节，整包 ``expected_samples * 4`` 字节（不足则右侧补零）。
    - int16_le：小端有符号 16 位 PCM，每样本 2 字节，整包 ``expected_samples * 2`` 字节（不足则右侧补零），
      再线性映射到 float32 ``/ 32768.0``。
    """
    if len(payload) == 0:
        raise InvalidAudioChunkError("Empty audio chunk")

    if encoding == "float32":
        if len(payload) % 4 != 0:
            raise InvalidAudioChunkError(
                f"Chunk byte length {len(payload)} not aligned to 4 (float32)"
            )
        samples = np.frombuffer(payload, dtype=np.float32)
        out = _pad_or_trim(samples, expected_samples)
        return np.ascontiguousarray(out, dtype=np.float32)

    if encoding == "int16_le":
        if len(payload) % 2 != 0:
            raise InvalidAudioChunkError(
                f"Chunk byte length {len(payload)} not aligned to 2 (int16)"
            )
        pcm = np.frombuffer(payload, dtype=np.int16)
        out = _pad_or_trim(pcm.astype(np.float32) / 32768.0, expected_samples)
        return np.ascontiguousarray(out, dtype=np.float32)

    raise InvalidAudioChunkError(f"Unsupported pcm encoding: {encoding!r}")


def _pad_or_trim(samples: np.ndarray, expected_samples: int) -> np.ndarray:
    if samples.size > expected_samples:
        raise InvalidAudioChunkError(
            f"Chunk has {samples.size} samples, exceeds expected {expected_samples}"
        )
    if samples.size < expected_samples:
        pad = np.zeros(expected_samples - samples.size, dtype=np.float32)
        return np.concatenate([samples.astype(np.float32, copy=False), pad])
    return samples


def parse_float32_chunk(payload: bytes, expected_samples: int) -> np.ndarray:
    """兼容旧调用：等价于 ``parse_audio_chunk(..., encoding='float32')``。"""
    return parse_audio_chunk(payload, expected_samples, encoding="float32")
