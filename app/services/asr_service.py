"""进程级 ASR 服务：管理后端生命周期、连接计数、并发限制。"""
from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager

from app.core.config import Settings
from app.core.errors import BackendNotReadyError, ConcurrencyLimitError
from app.services.backend import build_backend
from app.services.backend.base import RecognizerBackend
from app.services.streaming_session import StreamingSession

_LOGGER = logging.getLogger(__name__)


class ASRService:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._backend: RecognizerBackend = build_backend(settings)
        self._connection_semaphore = asyncio.Semaphore(
            settings.asr.max_concurrent_connections
        )
        self._active_connections = 0
        self._stats_lock = asyncio.Lock()
        self._sessions_started = 0
        self._sessions_finished = 0

    @property
    def backend(self) -> RecognizerBackend:
        return self._backend

    @property
    def settings(self) -> Settings:
        return self._settings

    async def start(self) -> None:
        await self._backend.start()
        _LOGGER.info(
            "ASRService started. backend=%s max_connections=%d max_inferences=%d",
            self._settings.asr.backend,
            self._settings.asr.max_concurrent_connections,
            self._settings.asr.max_concurrent_inferences,
        )

    async def stop(self) -> None:
        await self._backend.stop()
        _LOGGER.info(
            "ASRService stopped. sessions_started=%d sessions_finished=%d",
            self._sessions_started,
            self._sessions_finished,
        )

    @asynccontextmanager
    async def acquire_session(self, session_id: str):
        try:
            await asyncio.wait_for(
                self._connection_semaphore.acquire(), timeout=0.001
            )
        except asyncio.TimeoutError as exc:
            raise ConcurrencyLimitError(
                "Maximum concurrent connections reached",
                details={"max": self._settings.asr.max_concurrent_connections},
            ) from exc

        async with self._stats_lock:
            self._active_connections += 1
            self._sessions_started += 1

        session = StreamingSession(
            backend=self._backend,
            session_id=session_id,
            sentence_cfg=self._settings.asr.sentence,
            client_chunk_samples=self._settings.asr.client_chunk_samples,
            sample_rate=self._settings.asr.sample_rate,
        )
        await session.start()
        _LOGGER.info("session=%s started active=%d", session_id, self._active_connections)

        try:
            yield session
        finally:
            await session.close()
            async with self._stats_lock:
                self._active_connections -= 1
                self._sessions_finished += 1
            self._connection_semaphore.release()
            _LOGGER.info(
                "session=%s ended active=%d", session_id, self._active_connections
            )

    async def get_status(self) -> dict:
        async with self._stats_lock:
            return {
                "backend": self._settings.asr.backend,
                "active_connections": self._active_connections,
                "sessions_started": self._sessions_started,
                "sessions_finished": self._sessions_finished,
                "max_concurrent_connections": self._settings.asr.max_concurrent_connections,
                "max_concurrent_inferences": self._settings.asr.max_concurrent_inferences,
            }
