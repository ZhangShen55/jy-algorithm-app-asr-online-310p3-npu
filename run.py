"""启动入口。

在 import FastAPI 之前先设置 ASCEND_DEVICE_ID 环境变量，
确保 sherpa-onnx 加载模型时绑定到正确的 NPU device。
"""
from __future__ import annotations

import os

import uvicorn

from app.core.config import get_settings


def _bootstrap_device() -> None:
    settings = get_settings()
    if settings.asr.backend == "sherpa_onnx":
        device_id = settings.asr.device.ascend_device_id
        os.environ.setdefault("ASCEND_DEVICE_ID", str(device_id))


if __name__ == "__main__":
    _bootstrap_device()
    settings = get_settings()
    uvicorn.run(
        "app.main:app",
        host=settings.server.host,
        port=settings.server.port,
        reload=settings.server.reload,
        workers=settings.server.workers,
    )
