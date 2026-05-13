"""完整跑通一段 WAV 文件的 ASR WebSocket 测试，单脚本支持任意并发数。

特点：
- 默认跑完整段音频（不截断），可用 --max-seconds 限制
- 实时打印每个 finished=true 的句子（带连接 tag、累积时间、chunk 进度）
- 每 200 个 chunk 打印一次进度统计
- 完成后输出每路连接的完整识别文本、并发一致性检查
- 复用 test_client.py 里的音频读取/重采样/切片逻辑

用法：
    # 单连接跑完整 47 分钟教师录音
    python test/run_wav.py --wav 教师1.wav

    # 4 路并发跑前 60 秒
    python test/run_wav.py --wav 教师1.wav --concurrency 4 --max-seconds 60

    # 自定义 url
    python test/run_wav.py --wav 英语en.wav --url ws://10.x.x.x:8081/v1.0.0/seacraft_asr_online
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
import time
from typing import List

import numpy as np
import websockets
from websockets.exceptions import ConnectionClosed

# 复用 test_client.py 的常量与音频处理函数
from test_client import (
    CHUNK_BYTES,
    CHUNK_DURATION,
    CHUNK_SAMPLES,
    CONNECT_TIMEOUT,
    RECV_TIMEOUT,
    TARGET_SR,
    load_wav_as_float32_16k_mono,
    split_into_chunks,
)

logger = logging.getLogger("run_wav")


async def run_one_connection(
    url: str,
    chunks: List[np.ndarray],
    tag: str,
    print_lock: asyncio.Lock,
    progress_every: int = 200,
) -> dict:
    """跑一个 WS 连接，按顺序 send/recv 全部 chunks，打印每个完成的句子。"""
    result: dict = {
        "tag": tag,
        "ok": False,
        "error": None,
        "sentences": [],          # finished=true 时的完整句子
        "chunks_total": len(chunks),
        "chunks_sent": 0,
        "chunks_received": 0,
        "elapsed_s": 0.0,
        "rt_costs": [],            # 每个 chunk 的 send→recv 耗时
    }

    t_start = time.perf_counter()

    async def aprint(line: str) -> None:
        # 多并发时串行化打印，避免行错乱
        async with print_lock:
            print(line, flush=True)

    try:
        ws = await asyncio.wait_for(
            websockets.connect(url, max_size=None), timeout=CONNECT_TIMEOUT
        )
    except (OSError, asyncio.TimeoutError, ConnectionClosed) as e:
        result["error"] = f"连接失败: {e!r}"
        await aprint(f"[{tag}] X 连接失败: {e!r}")
        return result

    try:
        async with ws:
            for idx, chunk in enumerate(chunks):
                payload = chunk.tobytes()
                if len(payload) != CHUNK_BYTES:
                    result["error"] = f"chunk 大小异常 {len(payload)} != {CHUNK_BYTES}"
                    break

                t0 = time.perf_counter()
                try:
                    await ws.send(payload)
                    result["chunks_sent"] += 1
                    raw = await asyncio.wait_for(ws.recv(), timeout=RECV_TIMEOUT)
                except asyncio.TimeoutError:
                    result["error"] = f"chunk #{idx} recv 超时"
                    break
                except ConnectionClosed as e:
                    result["error"] = f"chunk #{idx} 连接被关闭: {e!r}"
                    break
                rt = time.perf_counter() - t0
                result["rt_costs"].append(rt)
                result["chunks_received"] += 1

                try:
                    raw_str = raw if isinstance(raw, str) else raw.decode(
                        "utf-8", errors="replace"
                    )
                    msg = json.loads(raw_str)
                    text = msg.get("text", "") or ""
                    finished = bool(msg.get("finished", False))
                    bg = float(msg.get("bg", 0.0))
                    ed = float(msg.get("ed", 0.0))
                except (json.JSONDecodeError, ValueError, TypeError):
                    text = ""
                    finished = False
                    bg = ed = 0.0

                if finished and text:
                    result["sentences"].append({"text": text, "bg": bg, "ed": ed})
                    elapsed = time.perf_counter() - t_start
                    await aprint(
                        f"[{tag}] wall={elapsed:7.2f}s bg={bg:7.2f}s ed={ed:7.2f}s "
                        f"chunk={idx + 1:5d}/{len(chunks)} "
                        f"#{len(result['sentences']):4d}: {text}"
                    )
                elif finished and not text:
                    # 静音兜底切句（silence_gap）：打印较短一行便于观察
                    elapsed = time.perf_counter() - t_start
                    await aprint(
                        f"[{tag}] wall={elapsed:7.2f}s bg={bg:7.2f}s ed={ed:7.2f}s "
                        f"chunk={idx + 1:5d}/{len(chunks)}  [silence_gap]"
                    )

                # 进度提示
                if progress_every > 0 and (idx + 1) % progress_every == 0:
                    elapsed = time.perf_counter() - t_start
                    recent = result["rt_costs"][-progress_every:]
                    avg_rt = sum(recent) / len(recent) * 1000.0
                    audio_t = (idx + 1) * CHUNK_DURATION
                    await aprint(
                        f"[{tag}] ... 进度 chunk={idx + 1}/{len(chunks)} "
                        f"audio={audio_t:.2f}s wall={elapsed:.1f}s  "
                        f"近 avg_rt={avg_rt:.1f}ms  已识别 {len(result['sentences'])} 句"
                    )

            # 发完所有 chunk 后，主动发 END 让服务端 finalize 残余
            if result["error"] is None:
                try:
                    await ws.send("END")
                    raw = await asyncio.wait_for(ws.recv(), timeout=RECV_TIMEOUT)
                    raw_str = raw if isinstance(raw, str) else raw.decode(
                        "utf-8", errors="replace"
                    )
                    msg = json.loads(raw_str)
                    final_text = msg.get("text", "") or ""
                    final_finished = bool(msg.get("finished", False))
                    final_bg = float(msg.get("bg", 0.0))
                    final_ed = float(msg.get("ed", 0.0))
                    if final_finished and final_text:
                        result["sentences"].append(
                            {"text": final_text, "bg": final_bg, "ed": final_ed}
                        )
                        elapsed = time.perf_counter() - t_start
                        await aprint(
                            f"[{tag}] wall={elapsed:7.2f}s bg={final_bg:7.2f}s "
                            f"ed={final_ed:7.2f}s [FINAL] "
                            f"#{len(result['sentences']):4d}: {final_text}"
                        )
                except (asyncio.TimeoutError, ConnectionClosed, json.JSONDecodeError) as e:
                    await aprint(f"[{tag}] ! finalize 阶段异常: {e!r}")

            result["ok"] = result["error"] is None
    except Exception as e:  # noqa: BLE001
        result["error"] = f"未捕获异常: {e!r}"
        await aprint(f"[{tag}] !! 未捕获异常: {e!r}")

    result["elapsed_s"] = time.perf_counter() - t_start
    return result


def _print_summary(results: List[dict], audio_seconds: float, overall_s: float) -> None:
    print("\n" + "=" * 90)
    print(
        f" 汇总  并发={len(results)}  音频时长={audio_seconds:.2f}s  "
        f"总墙钟={overall_s:.2f}s"
    )
    print("=" * 90)

    for r in results:
        status = "OK" if r["ok"] else f"FAIL({r['error']})"
        avg_rt = (
            sum(r["rt_costs"]) / len(r["rt_costs"]) * 1000.0 if r["rt_costs"] else 0.0
        )
        max_rt = max(r["rt_costs"]) * 1000.0 if r["rt_costs"] else 0.0
        print(
            f"  [{r['tag']}] {status:60s} "
            f"耗时 {r['elapsed_s']:6.2f}s  "
            f"avg_rt={avg_rt:6.1f}ms  max_rt={max_rt:6.1f}ms  "
            f"recv={r['chunks_received']}/{r['chunks_total']}  "
            f"sentences={len(r['sentences'])}"
        )

    # 完整识别文本：默认打 c00
    ok_results = [r for r in results if r["ok"]]
    if not ok_results:
        print("\n  X 没有任何连接成功，跳过文本输出")
        return

    print("\n" + "-" * 90)
    base = ok_results[0]
    full_text = "".join(s["text"] for s in base["sentences"])
    print(f" 完整识别文本（{base['tag']}，共 {len(base['sentences'])} 句，"
          f"{len(full_text)} 字符）：")
    print("-" * 90)
    print(full_text)
    print("-" * 90)

    if len(ok_results) > 1:
        texts = ["".join(s["text"] for s in r["sentences"]) for r in ok_results]
        uniq = set(texts)
        if len(uniq) == 1:
            print(f"\n  v {len(ok_results)} 路并发识别结果完全一致")
        else:
            print(f"\n  ! 并发识别结果不一致：{len(uniq)} 种不同结果")
            for i, t in enumerate(sorted(uniq, key=len, reverse=True)):
                preview = t[:160] + ("..." if len(t) > 160 else "")
                count = texts.count(t)
                print(f"    variant#{i + 1} (出现 {count} 次, {len(t)} 字符): {preview}")


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="完整跑 WAV 文件的 ASR 测试，支持并发")
    p.add_argument("--wav", required=True, help="本地 WAV 路径")
    p.add_argument(
        "--url",
        default="ws://127.0.0.1:8081/v1.0.0/seacraft_asr_online",
        help="WS 服务地址",
    )
    p.add_argument("--concurrency", type=int, default=1, help="并发连接数")
    p.add_argument(
        "--max-seconds",
        type=float,
        default=None,
        help="只处理前 N 秒（默认全长，注意 47 分钟录音单连接需 4-5 分钟）",
    )
    p.add_argument(
        "--progress-every",
        type=int,
        default=200,
        help="每多少 chunk 打印一次进度提示（0 关闭）",
    )
    p.add_argument("--log-level", default="WARN", help="日志级别 DEBUG/INFO/WARN")
    return p.parse_args()


async def _amain(args: argparse.Namespace) -> int:
    print(f"\n=== ASR WebSocket 端到端测试 ===")
    print(f"  WAV         : {args.wav}")
    print(f"  WS URL      : {args.url}")
    print(f"  Concurrency : {args.concurrency}")
    if args.max_seconds:
        print(f"  Max seconds : {args.max_seconds}")
    print("")

    audio = load_wav_as_float32_16k_mono(args.wav)
    duration = len(audio) / TARGET_SR
    print(f"  音频时长 {duration:.2f}s ({len(audio)} samples @ {TARGET_SR} Hz)")

    if args.max_seconds and args.max_seconds > 0:
        max_samples = int(args.max_seconds * TARGET_SR)
        if max_samples < len(audio):
            audio = audio[:max_samples]
            duration = len(audio) / TARGET_SR
            print(f"  裁剪到前 {args.max_seconds:.2f}s")

    chunks = split_into_chunks(audio, CHUNK_SAMPLES)
    print(
        f"  切分为 {len(chunks)} 个 chunk，每 chunk {CHUNK_SAMPLES} samples "
        f"({CHUNK_DURATION * 1000:.0f}ms)"
    )
    print(f"  开始发送...\n")

    print_lock = asyncio.Lock()
    t_overall = time.perf_counter()
    tasks = [
        asyncio.create_task(
            run_one_connection(
                url=args.url,
                chunks=chunks,
                tag=f"c{i:02d}",
                print_lock=print_lock,
                progress_every=args.progress_every,
            )
        )
        for i in range(args.concurrency)
    ]
    results = await asyncio.gather(*tasks)
    overall_s = time.perf_counter() - t_overall

    _print_summary(results, audio_seconds=duration, overall_s=overall_s)
    return 0 if all(r["ok"] for r in results) else 1


def main() -> None:
    args = _parse_args()
    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.WARNING))
    sys.exit(asyncio.run(_amain(args)))


if __name__ == "__main__":
    main()
