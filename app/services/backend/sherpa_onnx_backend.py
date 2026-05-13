"""基于 sherpa-onnx Python API + 昇腾 NPU 的推理后端。

- Paraformer-zh 离线 OM 模型（encoder/predictor/decoder 三分片）跑在 NPU
- Silero VAD ONNX 跑在 CPU
- 每个 WebSocket 连接独享一个 VAD 实例（VAD 有内部状态），但共享同一个 Recognizer
- 通过 asyncio.Semaphore 限制单卡上同时推理的请求数，避免 NPU 队列过长
"""
from __future__ import annotations

import asyncio
import logging
import os
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from app.core.config import Settings
from app.core.errors import BackendNotReadyError, ConcurrencyLimitError
from app.services.backend.base import RecognizerBackend, Segment, VadAdapter  # noqa: F401

_LOGGER = logging.getLogger(__name__)


class _SherpaVad(VadAdapter):
    """sherpa-onnx VoiceActivityDetector 的薄封装。"""

    def __init__(
        self,
        sherpa_onnx_module,
        model_path: str,
        threshold: float,
        min_silence_duration: float,
        min_speech_duration: float,
        max_speech_duration: float,
        buffer_size_in_seconds: int,
        sample_rate: int,
    ) -> None:
        self._sherpa = sherpa_onnx_module
        self._sample_rate = sample_rate
        config = sherpa_onnx_module.VadModelConfig()
        config.silero_vad.model = model_path
        config.silero_vad.threshold = threshold
        config.silero_vad.min_silence_duration = min_silence_duration
        config.silero_vad.min_speech_duration = min_speech_duration
        config.silero_vad.max_speech_duration = max_speech_duration
        config.sample_rate = sample_rate

        self._window_size = config.silero_vad.window_size
        self._vad = sherpa_onnx_module.VoiceActivityDetector(
            config, buffer_size_in_seconds=buffer_size_in_seconds
        )
        # 累积尾巴样本数，用于推算 segment 时间戳
        self._consumed_samples = 0

    @property
    def window_size(self) -> int:
        return self._window_size

    def accept_waveform(self, samples: np.ndarray) -> None:
        # sherpa-onnx 要求一次 accept_waveform 的长度 == window_size，
        # 由 StreamingSession 在上层做切片
        self._vad.accept_waveform(samples)

    def empty(self) -> bool:
        return self._vad.empty()

    def pop(self) -> Segment:
        front = self._vad.front
        samples = np.array(front.samples, dtype=np.float32)
        start = front.start / float(self._sample_rate)
        end = start + samples.size / float(self._sample_rate)
        self._vad.pop()
        return Segment(samples=samples, start_seconds=start, end_seconds=end)

    def flush(self) -> None:
        self._vad.flush()

    def reset(self) -> None:
        self._vad.reset()


class SherpaOnnxBackend(RecognizerBackend):
    """昇腾 NPU 推理后端。

    线程模型说明：Ascend ACL Context 是**线程绑定**的，因此所有 NPU 调用
    必须在加载模型的同一个工作线程里执行。我们用 `max_workers=1` 的
    `ThreadPoolExecutor` 实现：模型加载、所有 recognize_audio 调用都
    被串行化到这一个 worker thread 上，从根本上避免多 asyncio 任务被分配到
    不同线程后出现 "ctx is NULL" (107002) 的 ACL 上下文丢失错误。
    并发度通过 `asr.max_concurrent_inferences` 信号量在 asyncio 层限制，
    单线程内串行执行（RTF≈0.05，已能支撑数十路实时音频）。
    """

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._sherpa = None  # type: ignore[assignment]
        self._recognizer = None
        self._punct = None  # CT-Transformer; None 表示禁用
        self._inference_semaphore = asyncio.Semaphore(
            settings.asr.max_concurrent_inferences
        )
        self._inference_timeout = settings.asr.inference_queue_timeout
        # 专属单 worker 线程池：保证 Ascend ACL Context 绑定在固定线程上
        self._npu_executor: ThreadPoolExecutor | None = None

    async def start(self) -> None:
        # 创建专属 NPU 线程池（max_workers=1，保证 ACL context 绑定）
        self._npu_executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="npu-worker"
        )

        # 在主线程导入 sherpa_onnx 并加载模型
        try:
            import sherpa_onnx  # type: ignore[import-not-found]
        except ImportError as exc:
            raise BackendNotReadyError(
                "Failed to import sherpa_onnx. Please ensure it is built with "
                "SHERPA_ONNX_ENABLE_ASCEND_NPU=ON and SHERPA_ONNX_ENABLE_PYTHON=ON, "
                f"then installed via `pip install .`. Original error: {exc}"
            ) from exc

        self._sherpa = sherpa_onnx

        paraformer_cfg = self._settings.asr.paraformer
        for path_attr in ("encoder", "predictor", "decoder", "tokens"):
            path_str = getattr(paraformer_cfg, path_attr)
            if not Path(path_str).is_file():
                raise BackendNotReadyError(
                    f"Paraformer model file missing: {path_attr}={path_str}"
                )

        vad_cfg = self._settings.asr.vad
        if not Path(vad_cfg.model).is_file():
            raise BackendNotReadyError(
                f"Silero VAD model file missing: {vad_cfg.model}"
            )

        # sherpa-onnx 的 paraformer 参数是逗号分隔的 encoder,predictor,decoder
        paraformer_arg = (
            f"{paraformer_cfg.encoder},{paraformer_cfg.predictor},{paraformer_cfg.decoder}"
        )

        device_id = self._settings.asr.device.ascend_device_id
        os.environ["ASCEND_DEVICE_ID"] = str(device_id)

        _LOGGER.info(
            "Loading Paraformer recognizer. provider=%s device_id=%s paraformer=%s",
            paraformer_cfg.provider,
            device_id,
            paraformer_arg,
        )

        # 关键：模型必须在专属 NPU 线程里加载，否则后续推理调用因 ACL context
        # 不在同一线程会触发 107002 错误
        loop = asyncio.get_running_loop()
        self._recognizer = await loop.run_in_executor(
            self._npu_executor,
            lambda: sherpa_onnx.OfflineRecognizer.from_paraformer(
                paraformer=paraformer_arg,
                tokens=paraformer_cfg.tokens,
                num_threads=paraformer_cfg.num_threads,
                sample_rate=self._settings.asr.sample_rate,
                feature_dim=80,
                decoding_method=paraformer_cfg.decoding_method,
                debug=paraformer_cfg.debug,
                provider=paraformer_cfg.provider,
            ),
        )

        _LOGGER.info("Paraformer recognizer loaded on Ascend NPU device=%s", device_id)

        # 可选：加载 CT-Transformer 标点恢复模型（CPU，毫秒级，可显著提升 finished 判定）
        punct_cfg = self._settings.asr.punctuation
        if punct_cfg is not None and punct_cfg.enabled:
            if not Path(punct_cfg.ct_transformer).is_file():
                raise BackendNotReadyError(
                    f"Punctuation model file missing: {punct_cfg.ct_transformer}"
                )
            # CT-Transformer 跑在 CPU，无 context 绑定问题，但为了一致仍走 NPU 线程
            self._punct = await loop.run_in_executor(
                self._npu_executor,
                lambda: self._build_punctuation(sherpa_onnx, punct_cfg),
            )
            _LOGGER.info("CT-Transformer punctuation loaded on CPU")
        else:
            _LOGGER.info("Punctuation post-processing disabled.")

    @staticmethod
    def _build_punctuation(sherpa_onnx_module, cfg):
        return sherpa_onnx_module.OfflinePunctuation(
            sherpa_onnx_module.OfflinePunctuationConfig(
                model=sherpa_onnx_module.OfflinePunctuationModelConfig(
                    ct_transformer=cfg.ct_transformer,
                    num_threads=cfg.num_threads,
                    provider="cpu",
                    debug=cfg.debug,
                )
            )
        )

    async def stop(self) -> None:
        self._recognizer = None
        self._punct = None
        self._sherpa = None
        if self._npu_executor is not None:
            self._npu_executor.shutdown(wait=False)
            self._npu_executor = None

    def create_vad(self) -> VadAdapter:
        if self._sherpa is None:
            raise BackendNotReadyError("SherpaOnnxBackend not started")
        vad_cfg = self._settings.asr.vad
        return _SherpaVad(
            self._sherpa,
            model_path=vad_cfg.model,
            threshold=vad_cfg.threshold,
            min_silence_duration=vad_cfg.min_silence_duration,
            min_speech_duration=vad_cfg.min_speech_duration,
            max_speech_duration=vad_cfg.max_speech_duration,
            buffer_size_in_seconds=vad_cfg.buffer_size_in_seconds,
            sample_rate=self._settings.asr.sample_rate,
        )

    async def recognize_audio(self, samples: np.ndarray) -> str:
        if self._recognizer is None or self._npu_executor is None:
            raise BackendNotReadyError("SherpaOnnxBackend not started")

        try:
            await asyncio.wait_for(
                self._inference_semaphore.acquire(), timeout=self._inference_timeout
            )
        except asyncio.TimeoutError as exc:
            raise ConcurrencyLimitError(
                "Inference queue full",
                details={"timeout_s": self._inference_timeout},
            ) from exc

        try:
            loop = asyncio.get_running_loop()
            text = await loop.run_in_executor(
                self._npu_executor, self._decode_blocking, samples
            )
            return text
        finally:
            self._inference_semaphore.release()

    def _decode_blocking(self, samples: np.ndarray) -> str:
        """在 worker thread 内执行同步推理调用：Paraformer -> (可选) CT-Transformer。"""
        assert self._recognizer is not None
        stream = self._recognizer.create_stream()
        stream.accept_waveform(self._settings.asr.sample_rate, samples)
        self._recognizer.decode_stream(stream)
        raw_text = (stream.result.text or "").strip()
        if not raw_text:
            return ""
        if self._punct is None:
            return raw_text
        try:
            return self._punct.add_punctuation(raw_text).strip()
        except Exception:  # noqa: BLE001
            _LOGGER.exception("Punctuation post-processing failed, returning raw text")
            return raw_text
