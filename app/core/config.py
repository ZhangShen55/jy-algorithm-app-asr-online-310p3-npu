from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - python < 3.11
    import tomli as tomllib  # type: ignore[no-redef]


class AppSettings(BaseModel):
    name: str = "Seacraft ASR Online Service"
    version: str = "1.0.0"
    env: str = "prod"


class ServerSettings(BaseModel):
    host: str = "0.0.0.0"
    port: int = 8081
    reload: bool = False
    workers: int = 1


class LoggingSettings(BaseModel):
    level: str = "INFO"
    log_dir: str = "./logs"
    file_name: str = "app.log"
    max_bytes: int = 10 * 1024 * 1024
    backup_count: int = 10


class DeviceSettings(BaseModel):
    ascend_device_id: int = 0


class ParaformerSettings(BaseModel):
    encoder: str
    predictor: str
    decoder: str
    tokens: str
    provider: Literal["ascend", "cpu", "cuda"] = "ascend"
    num_threads: int = 2
    decoding_method: str = "greedy_search"
    debug: bool = False


class PunctuationSettings(BaseModel):
    enabled: bool = True
    ct_transformer: str
    num_threads: int = 2
    debug: bool = False


class VadSettings(BaseModel):
    model: str
    threshold: float = 0.45
    min_silence_duration: float = 0.5
    min_speech_duration: float = 0.25
    buffer_size_in_seconds: int = 60
    max_speech_duration: float = 20.0


class SentenceSettings(BaseModel):
    end_punctuations: str = "。？！.?!"
    max_sentence_chars: int = 15
    min_finish_chars: int = 5
    silence_rms_threshold: float = 0.005
    max_sentence_audio_seconds: float = 18.0
    # 连续静音 chunk 数 >= 此值时强制 finished=true（句间长静音兜底）
    # 例：5 chunks × 0.48s = 2.4s 持续静音就切一刀
    silence_finish_chunks: int = 5


class AsrSettings(BaseModel):
    backend: Literal["sherpa_onnx", "mock"] = "sherpa_onnx"
    client_chunk_samples: int = 7680
    # WebSocket 二进制帧：float32（4 字节/样本）或 int16 小端有符号（2 字节/样本），见 parse_audio_chunk
    client_pcm_encoding: Literal["float32", "int16_le"] = "float32"
    sample_rate: int = 16000
    max_concurrent_connections: int = 16
    max_concurrent_inferences: int = 4
    inference_queue_timeout: float = 30.0
    device: DeviceSettings = Field(default_factory=DeviceSettings)
    paraformer: ParaformerSettings
    punctuation: PunctuationSettings | None = None
    vad: VadSettings
    sentence: SentenceSettings = Field(default_factory=SentenceSettings)


class Settings(BaseModel):
    app: AppSettings = Field(default_factory=AppSettings)
    server: ServerSettings = Field(default_factory=ServerSettings)
    logging: LoggingSettings = Field(default_factory=LoggingSettings)
    asr: AsrSettings


def _load_toml_file(config_path: Path) -> dict:
    with config_path.open("rb") as handle:
        return tomllib.load(handle)


@lru_cache(maxsize=1)
def get_settings(config_file: str | None = None) -> Settings:
    raw_path = config_file or os.environ.get("APP_CONFIG_FILE", "config.toml")
    config_path = Path(raw_path).expanduser().resolve()

    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    payload = _load_toml_file(config_path)
    return Settings(**payload)
