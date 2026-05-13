"""WebSocket 实时 ASR 端点。

协议（与客户端 SDK 约定）：
- 端点（两条等价，便于业务侧版本号对齐）：
  - ws://host:port/v1.0.0/seacraft_asr_online
  - ws://host:port/v1.0.1/seacraft_asr_online
  若路径写错，握手阶段会收到 HTTP 403（Starlette 对「无匹配 WebSocket 路由」的默认拒绝）。
- 客户端每发一块 PCM 数据（16kHz mono, 7680 samples = 480ms），等收一条 JSON 响应。
  编码由 ``config.toml`` 的 ``client_pcm_encoding`` 决定：``float32``（30720 字节/包）或 ``int16_le``（15360 字节/包）。
- 服务端响应 JSON：{"text": "...", "finished": bool, "bg": float, "ed": float}
    text:     当前句子累计识别文本
    finished: 当前句子是否结束（句末标点 / 字数上限 / VAD 端点 / 音频长度上限）
    bg:       当前句子在原音频时间轴上的起始秒（= 句首 chunk 的开始位置）
    ed:       当前 chunk 在原音频时间轴上的结束秒（= chunk_idx × 0.48）
"""
from __future__ import annotations

import json
import logging
from uuid import uuid4

from fastapi import APIRouter, Depends, WebSocket, WebSocketDisconnect
from starlette.websockets import WebSocketState

from app.api.deps import get_asr_service
from app.core.errors import (
    ASRError,
    ConcurrencyLimitError,
    InvalidAudioChunkError,
)
from app.services.asr_service import ASRService
from app.utils.audio import parse_audio_chunk

router = APIRouter(tags=["asr-online"])
logger = logging.getLogger(__name__)


# 关闭码（自定义 4xxx 段）
_WS_CLOSE_BUSY = 4001
_WS_CLOSE_INVALID = 4002
_WS_CLOSE_INTERNAL = 4003


@router.websocket("/v1.0.1/seacraft_asr_online")
@router.websocket("/v1.0.0/seacraft_asr_online")
async def seacraft_asr_online(
    websocket: WebSocket,
    svc: ASRService = Depends(get_asr_service),
) -> None:
    await websocket.accept()
    session_id = uuid4().hex[:12]
    expected_samples = svc.settings.asr.client_chunk_samples
    pcm_encoding = svc.settings.asr.client_pcm_encoding

    logger.info(
        "WS connection accepted. session=%s expected_samples=%d pcm_encoding=%s",
        session_id,
        expected_samples,
        pcm_encoding,
    )

    try:
        async with svc.acquire_session(session_id) as session:
            try:
                while True:
                    message = await websocket.receive()
                    if message.get("type") == "websocket.disconnect":
                        break
                    if message.get("bytes") is None:
                        # 兼容：客户端可能发文本指令；目前只支持二进制 PCM
                        text_payload = message.get("text")
                        if text_payload and _is_end_signal(text_payload):
                            tail = await session.finalize()
                            await _send_json(websocket, tail)
                            break
                        logger.warning(
                            "session=%s ignoring non-binary message: %r",
                            session_id,
                            text_payload,
                        )
                        await _send_json(websocket, {"text": "", "finished": False, "bg": 0.0, "ed": 0.0})
                        continue

                    payload = message["bytes"]
                    samples = parse_audio_chunk(
                        payload, expected_samples, encoding=pcm_encoding
                    )
                    result = await session.feed_chunk(samples)
                    await _send_json(websocket, result)
            except WebSocketDisconnect:
                logger.info("session=%s client disconnected", session_id)
            except InvalidAudioChunkError as exc:
                logger.warning("session=%s invalid chunk: %s", session_id, exc)
                await _safe_close(websocket, _WS_CLOSE_INVALID, str(exc))
                return
    except ConcurrencyLimitError as exc:
        logger.warning("session=%s busy: %s", session_id, exc)
        await _safe_close(websocket, _WS_CLOSE_BUSY, exc.message)
        return
    except ASRError as exc:
        logger.exception("session=%s asr error", session_id)
        await _safe_close(websocket, _WS_CLOSE_INTERNAL, exc.message)
        return
    except Exception:  # noqa: BLE001
        logger.exception("session=%s unexpected error", session_id)
        await _safe_close(websocket, _WS_CLOSE_INTERNAL, "internal error")
        return

    if websocket.client_state != WebSocketState.DISCONNECTED:
        await websocket.close()


async def _send_json(websocket: WebSocket, payload: dict) -> None:
    await websocket.send_text(json.dumps(payload, ensure_ascii=False))


async def _safe_close(websocket: WebSocket, code: int, reason: str) -> None:
    try:
        if websocket.client_state != WebSocketState.DISCONNECTED:
            await websocket.close(code=code, reason=reason[:120])
    except Exception:  # noqa: BLE001
        logger.exception("Error while closing websocket")


def _is_end_signal(text: str) -> bool:
    """允许客户端发送 \"END\"/\"<eof>\"/\"{\\\"action\\\":\\\"finalize\\\"}\" 主动结束。"""
    stripped = text.strip().lower()
    if stripped in {"end", "<eof>", "finalize", "stop"}:
        return True
    try:
        payload = json.loads(text)
        return isinstance(payload, dict) and payload.get("action") in {"end", "finalize"}
    except Exception:  # noqa: BLE001
        return False
