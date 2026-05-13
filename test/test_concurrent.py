"""
并发 ASR WebSocket 测试客户端。

用途：
    - 同时启动 N 个独立 WebSocket 连接，每个连接独立把整个 wav 文件流式发完
    - 收集每个连接的：完整识别文本 / 总耗时 / 平均 chunk 响应延迟
    - 汇总：识别结果是否一致、最大 / 最小 / 平均耗时，便于压测和稳定性观察

依赖（asr_online conda 环境已包含）：
    websockets, soundfile, numpy
"""
from __future__ import annotations

import argparse
import asyncio
import logging
from typing import List

from test_client import (
    CHUNK_SAMPLES,
    TARGET_SR,
    load_wav_as_float32_16k_mono,
    split_into_chunks,
    stream_one_connection,
)

logger = logging.getLogger("asr_concurrent")


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="ASR WebSocket 并发测试客户端")
    p.add_argument("--wav", required=True, help="本地 wav 路径")
    p.add_argument(
        "--url",
        default="ws://localhost:8081/v1.0.0/seacraft_asr_online",
        help="WS 服务地址",
    )
    p.add_argument("--concurrency", type=int, default=4, help="并发连接数")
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
    p.add_argument("--log-level", default="INFO", help="日志级别")
    return p.parse_args()


async def _amain(args: argparse.Namespace) -> int:
    logger.info("加载音频: %s", args.wav)
    audio = load_wav_as_float32_16k_mono(args.wav)
    duration = len(audio) / TARGET_SR
    logger.info("音频时长 %.2fs", duration)

    if args.max_seconds is not None and args.max_seconds > 0:
        max_samples = int(args.max_seconds * TARGET_SR)
        if max_samples < len(audio):
            audio = audio[:max_samples]
            logger.info("裁剪到前 %.2fs", args.max_seconds)

    chunks = split_into_chunks(audio, CHUNK_SAMPLES)
    logger.info(
        "切分为 %d chunk，并发数=%d，URL=%s", len(chunks), args.concurrency, args.url
    )

    tasks = [
        asyncio.create_task(
            stream_one_connection(
                url=args.url,
                chunks=chunks,
                realtime=args.realtime,
                conn_tag=f"c{i:02d}",
            )
        )
        for i in range(args.concurrency)
    ]

    results: List[dict] = await asyncio.gather(*tasks, return_exceptions=False)

    # ---------------- 汇总报告 ----------------
    print("\n" + "=" * 78)
    print(f"并发测试汇总 (concurrency={args.concurrency})")
    print("=" * 78)

    ok_results = [r for r in results if r["ok"]]
    fail_results = [r for r in results if not r["ok"]]

    for i, r in enumerate(results):
        status = "OK" if r["ok"] else f"FAIL({r['error']})"
        print(
            f"  [c{i:02d}] {status} "
            f"total={r['total_seconds']:6.2f}s "
            f"avg_chunk={r['avg_chunk_seconds']*1000:6.1f}ms "
            f"non_empty={r['non_empty_chunks']}/{r['total_chunks']}"
        )

    if ok_results:
        totals = [r["total_seconds"] for r in ok_results]
        avgs = [r["avg_chunk_seconds"] for r in ok_results]
        print("-" * 78)
        print(
            f"耗时   : min={min(totals):.2f}s  "
            f"avg={sum(totals)/len(totals):.2f}s  max={max(totals):.2f}s"
        )
        print(
            f"chunk 响应: min={min(avgs)*1000:.1f}ms  "
            f"avg={(sum(avgs)/len(avgs))*1000:.1f}ms  max={max(avgs)*1000:.1f}ms"
        )

        # 文本一致性比较：以第一条 OK 结果为基准
        baseline = ok_results[0]["full_text"]
        diff_idx = [
            i for i, r in enumerate(results) if r["ok"] and r["full_text"] != baseline
        ]
        if not diff_idx:
            print(f"识别结果一致性: 全部 {len(ok_results)} 条 OK 结果一致")
        else:
            print(f"识别结果一致性: 有 {len(diff_idx)} 条与基准 (c00) 不同: {diff_idx}")
            for i in diff_idx[:3]:  # 只打前 3 条差异，避免刷屏
                print(f"  [c{i:02d}] text: {results[i]['full_text'][:120]}...")
        print(f"基准识别结果 (c00):\n{baseline}")
    else:
        print("没有任何连接成功，无法做一致性比较")

    if fail_results:
        print(f"失败连接数: {len(fail_results)}/{len(results)}")
    print("=" * 78)

    return 0 if not fail_results else 1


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
