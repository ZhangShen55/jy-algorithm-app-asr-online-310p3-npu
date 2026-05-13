from __future__ import annotations

from app.core.config import Settings
from app.services.backend.base import RecognizerBackend


def build_backend(settings: Settings) -> RecognizerBackend:
    """根据配置选择实例化哪个推理后端。"""
    backend_name = settings.asr.backend
    if backend_name == "sherpa_onnx":
        from app.services.backend.sherpa_onnx_backend import SherpaOnnxBackend

        return SherpaOnnxBackend(settings)
    if backend_name == "mock":
        from app.services.backend.mock_backend import MockBackend

        return MockBackend(settings)
    raise ValueError(f"Unknown ASR backend: {backend_name}")
