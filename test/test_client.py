"""
单连接 ASR WebSocket 测试客户端。

用途：
    - 读取本地 wav 文件，按 7680 samples（480ms @ 16kHz）切分为 float32 chunk
    - 逐 chunk 发送，严格 send/recv 配对接收服务端返回的增量识别文本
    - 打印每个 chunk 的耗时与文本，结束后汇总完整识别结果与耗时统计

依赖（asr_online conda 环境已包含）：
    websockets, soundfile, numpy
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import time
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import soundfile as sf
import websockets
from websockets.exceptions import ConnectionClosed

# ASR 服务约束
TARGET_SR: int = 16000          # 目标采样率
CHUNK_SAMPLES: int = 7680       # 每个 chunk 的样本数 (16k * 0.48s)
CHUNK_BYTES: int = CHUNK_SAMPLES * 4  # float32 -> 4 bytes/sample = 30720
CHUNK_DURATION: float = CHUNK_SAMPLES / TARGET_SR  # 0.48s
RECV_TIMEOUT: float = 30.0       # 单次 recv 超时（秒）
CONNECT_TIMEOUT: float = 10.0    # 连接超时（秒）

logger = logging.getLogger("asr_client")


# ---------------------------------------------------------------------------
# 音频读取与预处理
# ---------------------------------------------------------------------------
def _resample_linear(audio: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    """简易线性插值重采样（精度对 ASR 联调足够，省去 scipy/librosa 依赖）。"""
    if src_sr == dst_sr:
        return audio.astype(np.float32, copy=False)
    duration = len(audio) / src_sr
    n_dst = int(round(duration * dst_sr))
    if n_dst <= 0:
        return np.zeros(0, dtype=np.float32)
    src_t = np.arange(len(audio), dtype=np.float64) / src_sr
    dst_t = np.arange(n_dst, dtype=np.float64) / dst_sr
    return np.interp(dst_t, src_t, audio).astype(np.float32)


def load_wav_as_float32_16k_mono(wav_path: str) -> np.ndarray:
    """读 wav 文件 → 单通道 float32 @ 16kHz。

    支持任意采样率、单/多通道；多通道取均值，非 16kHz 走线性重采样。
    """
    path = Path(wav_path)
    if not path.exists():
        raise FileNotFoundError(f"音频文件不存在: {wav_path}")

    audio, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if audio.ndim > 1:
        logger.info("多通道音频 (%d ch)，取均值合并为单声道", audio.shape[1])
        audio = audio.mean(axis=1).astype(np.float32)

    if sr != TARGET_SR:
        logger.info("采样率 %d Hz != 目标 %d Hz，执行线性重采样", sr, TARGET_SR)
        audio = _resample_linear(audio, sr, TARGET_SR)
    return audio.astype(np.float32, copy=False)


def split_into_chunks(audio: np.ndarray, chunk_size: int = CHUNK_SAMPLES) -> List[np.ndarray]:
    """按 chunk_size 切分，最后一块不足补零。"""
    n_chunks = (len(audio) + chunk_size - 1) // chunk_size
    chunks: List[np.ndarray] = []
    for i in range(n_chunks):
        seg = audio[i * chunk_size : (i + 1) * chunk_size]
        if len(seg) < chunk_size:
            pad = np.zeros(chunk_size - len(seg), dtype=np.float32)
            seg = np.concatenate([seg, pad]).astype(np.float32)
        chunks.append(seg)
    return chunks


# ---------------------------------------------------------------------------
# WebSocket 单连接发送 / 接收
# ---------------------------------------------------------------------------
async def stream_one_connection(
    url: str,
    chunks: List[np.ndarray],
    realtime: bool = False,
    conn_tag: str = "client",
) -> dict:
    """对单个 WS 连接执行：连接 → 逐 chunk send/recv → 汇总。

    Returns:
        dict: {
            "ok": bool,
            "error": Optional[str],
            "total_chunks": int,
            "non_empty_chunks": int,
            "full_text": str,
            "total_seconds": float,
            "avg_chunk_seconds": float,
            "per_chunk": List[(idx, elapsed, text)]
        }
    """
    result: dict = {
        "ok": False,
        "error": None,
        "total_chunks": len(chunks),
        "non_empty_chunks": 0,
        "full_text": "",
        "total_seconds": 0.0,
        "avg_chunk_seconds": 0.0,
        "per_chunk": [],
    }

    texts: List[str] = []
    per_chunk: List[Tuple[int, float, str]] = []

    try:
        ws = await asyncio.wait_for(
            websockets.connect(url, max_size=None), timeout=CONNECT_TIMEOUT
        )
    except (OSError, asyncio.TimeoutError, ConnectionClosed) as e:
        result["error"] = f"连接失败: {e!r}"
        logger.error("[%s] 连接 %s 失败: %r", conn_tag, url, e)
        return result

    chunk_costs: List[float] = []
    overall_start = time.perf_counter()

    try:
        async with ws:
            loop_start = time.perf_counter()
            for idx, chunk in enumerate(chunks):
                # --- 实时模式：等到该 chunk 应该发送的时间点 ---
                if realtime:
                    target_t = loop_start + idx * CHUNK_DURATION
                    delay = target_t - time.perf_counter()
                    if delay > 0:
                        await asyncio.sleep(delay)

                payload = chunk.tobytes()
                if len(payload) != CHUNK_BYTES:
                    raise RuntimeError(
                        f"chunk 大小异常: {len(payload)} != {CHUNK_BYTES}"
                    )

                t0 = time.perf_counter()
                try:
                    await ws.send(payload)
                    raw = await asyncio.wait_for(ws.recv(), timeout=RECV_TIMEOUT)
                except asyncio.TimeoutError:
                    msg = f"chunk #{idx} recv 超时 (> {RECV_TIMEOUT}s)"
                    logger.warning("[%s] %s", conn_tag, msg)
                    result["error"] = msg
                    break
                except ConnectionClosed as e:
                    msg = f"chunk #{idx} 连接被关闭: {e!r}"
                    logger.warning("[%s] %s", conn_tag, msg)
                    result["error"] = msg
                    break
                cost = time.perf_counter() - t0
                chunk_costs.append(cost)

                # --- 解析响应 ---
                text = ""
                finished = False
                bg = ed = 0.0
                try:
                    if isinstance(raw, bytes):
                        raw = raw.decode("utf-8", errors="replace")
                    msg = json.loads(raw)
                    text = msg.get("text", "") or ""
                    finished = bool(msg.get("finished", False))
                    bg = float(msg.get("bg", 0.0))
                    ed = float(msg.get("ed", 0.0))
                except (json.JSONDecodeError, ValueError, TypeError):
                    logger.warning("[%s] chunk #%d 非 JSON 响应: %r", conn_tag, idx, raw)

                per_chunk.append((idx, cost, text))
                if text:
                    result["non_empty_chunks"] += 1
                if finished and text:
                    texts.append(text)

                # 进度打印（保留少量 print，方便人工跟踪）
                cumulative_t = time.perf_counter() - loop_start
                marker = "[done]" if finished else "      "
                print(
                    f"[{conn_tag}] chunk #{idx:04d} "
                    f"cum={cumulative_t:6.2f}s rt={cost*1000:6.1f}ms "
                    f"bg={bg:6.2f} ed={ed:6.2f} "
                    f"{marker} fin={str(finished):5s} text={text!r}"
                )

            # 所有 chunk 发完后，主动通知服务端 finalize，
            # 收最后一次（可能挂着没标点也没到 15 字的尾句）识别结果
            if result["error"] is None:
                try:
                    await ws.send("END")
                    raw = await asyncio.wait_for(ws.recv(), timeout=RECV_TIMEOUT)
                    if isinstance(raw, bytes):
                        raw = raw.decode("utf-8", errors="replace")
                    msg = json.loads(raw)
                    final_text = msg.get("text", "") or ""
                    final_finished = bool(msg.get("finished", False))
                    final_bg = float(msg.get("bg", 0.0))
                    final_ed = float(msg.get("ed", 0.0))
                    print(
                        f"[{conn_tag}] [FINAL] fin={str(final_finished):5s} "
                        f"bg={final_bg:.2f} ed={final_ed:.2f} text={final_text!r}"
                    )
                    if final_text and final_finished:
                        texts.append(final_text)
                except (asyncio.TimeoutError, ConnectionClosed, json.JSONDecodeError) as e:
                    logger.warning("[%s] finalize 阶段异常: %r", conn_tag, e)

            result["ok"] = result["error"] is None
    except Exception as e:
        result["error"] = f"未捕获异常: {e!r}"
        logger.exception("[%s] 流式发送过程中异常", conn_tag)

    total = time.perf_counter() - overall_start
    result["total_seconds"] = total
    result["avg_chunk_seconds"] = (
        sum(chunk_costs) / len(chunk_costs) if chunk_costs else 0.0
    )
    result["full_text"] = "".join(texts)
    result["per_chunk"] = per_chunk
    return result


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------
def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="ASR WebSocket 单连接测试客户端")
    p.add_argument("--wav", required=True, help="本地 wav 路径")
    p.add_argument(
        "--url",
        default="ws://localhost:8081/v1.0.0/seacraft_asr_online",
        help="WS 服务地址",
    )
    p.add_argument(
        "--realtime",
        action="store_true",
        help="是否按真实时间速度发送（默认尽快发送）",
    )
    p.add_argument(
        "--max-seconds",
        type=float,
        default=None,
        help="只处理音频的前 N 秒，方便快速验证长录音",
    )
    p.add_argument("--log-level", default="INFO", help="日志级别 (DEBUG/INFO/WARN)")
    return p.parse_args()


async def _amain(args: argparse.Namespace) -> int:
    logger.info("加载音频: %s", args.wav)
    audio = load_wav_as_float32_16k_mono(args.wav)
    duration = len(audio) / TARGET_SR
    logger.info("音频时长 %.2fs (%d samples @ %d Hz)", duration, len(audio), TARGET_SR)

    if args.max_seconds is not None and args.max_seconds > 0:
        max_samples = int(args.max_seconds * TARGET_SR)
        if max_samples < len(audio):
            audio = audio[:max_samples]
            logger.info(
                "裁剪到前 %.2fs (%d samples) 以便快速测试", args.max_seconds, len(audio)
            )

    chunks = split_into_chunks(audio, CHUNK_SAMPLES)
    logger.info("切分为 %d 个 chunk，每 chunk %d samples", len(chunks), CHUNK_SAMPLES)

    result = await stream_one_connection(
        url=args.url,
        chunks=chunks,
        realtime=args.realtime,
        conn_tag="single",
    )

    # --- 汇总 ---
    print("\n" + "=" * 70)
    print("识别汇总")
    print("=" * 70)
    print(f"是否成功     : {result['ok']}  错误: {result['error']}")
    print(f"总 chunk 数  : {result['total_chunks']}")
    print(f"有 text chunk: {result['non_empty_chunks']}")
    print(f"总耗时       : {result['total_seconds']:.2f}s")
    print(f"平均 chunk 响应: {result['avg_chunk_seconds']*1000:.1f}ms")
    print(f"完整识别结果 :\n{result['full_text']}")
    print("=" * 70)
    return 0 if result["ok"] else 1


def main() -> None:
    args = _parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )
    try:
        exit_code = asyncio.run(_amain(args))
    except KeyboardInterrupt:
        logger.warning("用户中断")
        exit_code = 130
    raise SystemExit(exit_code)


if __name__ == "__main__":
    main()
