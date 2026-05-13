"""模拟上游「读文件 → 按块发 WebSocket」的写法，但修正常见坑，可与当前 ASR 服务联调。

你原脚本里的问题（会导致跑不通或识别全空）：
1. ``open(pcm_file, 'rb').read()`` 读的是 **.wav 整文件**，前 44 字节是 **WAV 头**，不能当 PCM 发。
2. 注释写 32-bit，但 ``SAMPLE_WIDTH = 2`` 实际是 **16-bit**；且服务端 ``client_pcm_encoding`` 必须与字节格式一致。
3. 当前服务约定：**7680 samples/块、16kHz、单声道**；每块字节数：
   - ``float32`` → 30720 字节（config 默认）
   - ``int16_le`` → 15360 字节（需在 config.toml 设 ``client_pcm_encoding = "int16_le"``）

用法（与仓库内 ``教师1.wav``、本机默认端口，**float32**，与服务默认配置一致）::

    conda activate asr_online
    cd /path/to/jy-algorithm-app-asr-online-npu
    python test/wb_upstream_style_client.py \\
        --wav 教师1.wav \\
        --url ws://127.0.0.1:8082/v1.0.1/seacraft_asr_online

若上游发 **int16 小端 PCM**（每块 15360 字节），服务侧改 ``int16_le`` 后::

    python test/wb_upstream_style_client.py --pcm int16 ...
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import websockets
from websockets.exceptions import ConnectionClosed

# 与服务端 config.toml 中 client_chunk_samples 一致
CHUNK_SAMPLES = 7680
TARGET_SR = 16000
RECV_TIMEOUT = 120.0
CONNECT_TIMEOUT = 15.0


def _resample_linear(audio: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    if src_sr == dst_sr:
        return audio.astype(np.float32, copy=False)
    duration = len(audio) / src_sr
    n_dst = int(round(duration * dst_sr))
    if n_dst <= 0:
        return np.zeros(0, dtype=np.float32)
    src_t = np.arange(len(audio), dtype=np.float64) / src_sr
    dst_t = np.arange(n_dst, dtype=np.float64) / dst_sr
    return np.interp(dst_t, src_t, audio).astype(np.float32)


def load_wav_mono_16k(wav_path: Path) -> np.ndarray:
    """读 WAV → float32 单声道 @16kHz（自动跳过 WAV 头）。"""
    if not wav_path.is_file():
        raise FileNotFoundError(wav_path)
    audio, sr = sf.read(str(wav_path), dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1).astype(np.float32)
    if sr != TARGET_SR:
        audio = _resample_linear(audio, sr, TARGET_SR)
    return audio.astype(np.float32, copy=False)


def split_chunks_f32(audio: np.ndarray) -> list[np.ndarray]:
    n = (len(audio) + CHUNK_SAMPLES - 1) // CHUNK_SAMPLES
    out: list[np.ndarray] = []
    for i in range(n):
        seg = audio[i * CHUNK_SAMPLES : (i + 1) * CHUNK_SAMPLES]
        if len(seg) < CHUNK_SAMPLES:
            seg = np.concatenate(
                [seg, np.zeros(CHUNK_SAMPLES - len(seg), dtype=np.float32)]
            )
        out.append(seg.astype(np.float32))
    return out


def chunk_to_bytes(chunk: np.ndarray, pcm: str) -> bytes:
    if pcm == "float32":
        return chunk.astype(np.float32).tobytes()
    if pcm == "int16":
        # [-1,1] float → int16；若已是整文件读出的 float 波形，这样与 soundfile 一致
        s = np.clip(chunk, -1.0, 1.0)
        return (s * 32767.0).astype(np.int16).tobytes()
    raise ValueError(pcm)


async def send_audio_chunks(
    wav_path: Path,
    ws_url: str,
    *,
    pcm: str,
    send_end: bool,
    max_chunks: int | None,
) -> None:
    audio = load_wav_mono_16k(wav_path)
    chunks = split_chunks_f32(audio)
    if max_chunks is not None:
        chunks = chunks[: max(0, max_chunks)]
    expected_bytes = CHUNK_SAMPLES * (4 if pcm == "float32" else 2)
    print(f"WAV={wav_path} samples={len(audio)} chunks={len(chunks)} pcm={pcm} bytes/chunk={expected_bytes}")

    async with websockets.connect(ws_url, max_size=None, open_timeout=CONNECT_TIMEOUT) as ws:
        for idx, ch in enumerate(chunks):
            payload = chunk_to_bytes(ch, pcm)
            assert len(payload) == expected_bytes, (len(payload), expected_bytes)
            await ws.send(payload)
            raw = await asyncio.wait_for(ws.recv(), timeout=RECV_TIMEOUT)
            if isinstance(raw, bytes):
                raw = raw.decode("utf-8", errors="replace")
            msg = json.loads(raw)
            print(
                f"[{idx + 1:04d}/{len(chunks)}] "
                f"finished={msg.get('finished')} bg={msg.get('bg')} ed={msg.get('ed')} "
                f"text={msg.get('text', '')!r}"
            )

        if send_end:
            await ws.send("END")
            raw = await asyncio.wait_for(ws.recv(), timeout=RECV_TIMEOUT)
            if isinstance(raw, bytes):
                raw = raw.decode("utf-8", errors="replace")
            print("FINAL:", raw)


def main() -> None:
    p = argparse.ArgumentParser(description="上游风格 WB 测试（正确读 WAV + 7680 块）")
    p.add_argument("--wav", type=Path, default=Path("教师1.wav"), help="WAV 路径（非裸 PCM）")
    p.add_argument(
        "--url",
        default="ws://127.0.0.1:8082/v1.0.1/seacraft_asr_online",
        help="WebSocket URL（路径需与服务一致：v1.0.0 或 v1.0.1）",
    )
    p.add_argument(
        "--pcm",
        choices=("float32", "int16"),
        default="float32",
        help="二进制帧格式：float32 对应服务端默认；int16 需服务端 client_pcm_encoding=int16_le",
    )
    p.add_argument(
        "--max-chunks",
        type=int,
        default=None,
        help="只发前 N 个块（调试用，默认发完全部）",
    )
    p.add_argument("--no-end", action="store_true", help="不发 END（默认发 END 做 finalize）")
    args = p.parse_args()

    try:
        asyncio.run(
            send_audio_chunks(
                args.wav.resolve(),
                args.url,
                pcm=args.pcm,
                send_end=not args.no_end,
                max_chunks=args.max_chunks,
            )
        )
    except FileNotFoundError as e:
        print("错误:", e, file=sys.stderr)
        sys.exit(2)
    except (ConnectionClosed, asyncio.TimeoutError, OSError, json.JSONDecodeError) as e:
        print("连接/协议错误:", e, file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
