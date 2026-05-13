"""?? WebSocket ????????????????

?????? chunk ?? {"text", "finished", "bg", "ed"}
- text: ????????????? chunk ???????????
- finished: ??????
- bg: ?????????????????????? ed?
- ed: ?? chunk ???????????

?? chunk ???
- ?????? finished?buffer ?? ? text=""
- ? buffer ???????/???? ? text=????????????
- ?? NPU ??????
- ???? chunk ? >= silence_finish_chunks ? ?? finished=true??????
"""
from __future__ import annotations

import logging
from typing import Optional

import numpy as np

from app.core.config import SentenceSettings
from app.services.backend.base import RecognizerBackend, VadAdapter

_LOGGER = logging.getLogger(__name__)


class StreamingSession:
    def __init__(
        self,
        backend: RecognizerBackend,
        session_id: str,
        sentence_cfg: SentenceSettings,
        client_chunk_samples: int,
        sample_rate: int = 16000,
    ) -> None:
        self._backend = backend
        self._session_id = session_id
        self._sentence_cfg = sentence_cfg
        self._sample_rate = sample_rate
        # ????? chunk ???????????? bg/ed ????
        self._chunk_duration = client_chunk_samples / float(sample_rate)

        self._vad: Optional[VadAdapter] = None
        # ??????????? chunk ?????
        self._sentence_buffer: list[np.ndarray] = []
        # ?? VAD ????? window ???
        self._vad_tail = np.zeros(0, dtype=np.float32)
        # ?????????????? chunk ????????????
        self._current_text = ""
        # ??????? chunk ?????????????? bg ???
        self._sentence_start_chunk_idx = 0
        # ???? chunk ???????? chunk ??????
        self._consecutive_silence_chunks = 0

        # ??
        self._chunks_count = 0  # ????? chunk_idx ???
        self._sentences_count = 0
        self._closed = False

    async def start(self) -> None:
        self._vad = self._backend.create_vad()

    @property
    def session_id(self) -> str:
        return self._session_id

    @property
    def chunks_processed(self) -> int:
        return self._chunks_count

    @property
    def sentences_emitted(self) -> int:
        return self._sentences_count

    async def feed_chunk(self, samples: np.ndarray) -> dict:
        """???????????? {"text", "finished", "bg", "ed"}?

        bg/ed ????? chunk ?? chunk_duration ??? 0 ???? chunk_idx??
          - ? chunk ???????? = [chunk_idx * d,  (chunk_idx+1) * d]
          - bg = sentence_start_chunk_idx * d  ???????? chunk ??????
                                                 ?????????????
          - ed = (chunk_idx + 1) * d           ?? chunk ??????

        ?? chunk ???
          - ?? NPU ???text ?? self._current_text
          - ?? _consecutive_silence_chunks???????? finished
        """
        if self._closed:
            return {"text": "", "finished": False, "bg": 0.0, "ed": 0.0}
        if self._vad is None:
            raise RuntimeError("Session not started")

        # ?? chunk ????????????0-based?
        chunk_idx = self._chunks_count
        self._chunks_count += 1

        # ???buffer ??????? chunk_idx ??????
        if not self._sentence_buffer:
            self._sentence_start_chunk_idx = chunk_idx

        self._sentence_buffer.append(samples.copy())

        bg = round(self._sentence_start_chunk_idx * self._chunk_duration, 2)
        ed = round((chunk_idx + 1) * self._chunk_duration, 2)

        # ??? VAD??????"???"??
        vad_endpoint_hit = self._feed_vad(samples)

        is_silence = self._is_silence(samples)
        if is_silence:
            self._consecutive_silence_chunks += 1
            text = self._current_text  # ???????????
        else:
            self._consecutive_silence_chunks = 0
            audio = np.concatenate(self._sentence_buffer)
            try:
                text = await self._backend.recognize_audio(audio)
            except Exception:
                _LOGGER.exception(
                    "session=%s recognize_audio failed chunk=%d audio_seconds=%.2f",
                    self._session_id,
                    self._chunks_count,
                    audio.size / float(self._sample_rate),
                )
                return {"text": self._current_text, "finished": False, "bg": bg, "ed": ed}
            self._current_text = text

        audio_seconds = sum(c.size for c in self._sentence_buffer) / float(self._sample_rate)
        finished = self._should_finish(
            text=text,
            audio_seconds=audio_seconds,
            vad_endpoint_hit=vad_endpoint_hit,
            consecutive_silence=self._consecutive_silence_chunks,
        )

        if finished:
            self._sentences_count += 1
            _LOGGER.info(
                "session=%s sentence#%d done text=%r bg=%.2f ed=%.2f silence=%d reason=%s",
                self._session_id,
                self._sentences_count,
                text,
                bg,
                ed,
                self._consecutive_silence_chunks,
                self._finish_reason(
                    text, audio_seconds, vad_endpoint_hit, self._consecutive_silence_chunks
                ),
            )
            self._reset_sentence_state()

        return {"text": text, "finished": finished, "bg": bg, "ed": ed}

    async def finalize(self) -> dict:
        """?????????????????????"""
        # finalize ???????????? ? ???????? chunk ??
        bg = round(self._sentence_start_chunk_idx * self._chunk_duration, 2)
        ed = round(self._chunks_count * self._chunk_duration, 2)

        if self._closed or self._vad is None:
            return {"text": "", "finished": False, "bg": bg, "ed": ed}

        if not self._sentence_buffer:
            return {"text": "", "finished": False, "bg": bg, "ed": ed}

        audio = np.concatenate(self._sentence_buffer)
        if self._is_silence(audio):
            self._reset_sentence_state()
            return {"text": "", "finished": False, "bg": bg, "ed": ed}

        try:
            text = await self._backend.recognize_audio(audio)
        except Exception:
            _LOGGER.exception("session=%s finalize recognize_audio failed", self._session_id)
            return {"text": self._current_text, "finished": False, "bg": bg, "ed": ed}

        self._sentences_count += 1
        _LOGGER.info(
            "session=%s finalize sentence#%d text=%r bg=%.2f ed=%.2f",
            self._session_id,
            self._sentences_count,
            text,
            bg,
            ed,
        )
        self._reset_sentence_state()
        return {"text": text, "finished": True, "bg": bg, "ed": ed}

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._vad is not None:
            self._vad.reset()
        _LOGGER.info(
            "session=%s closed chunks=%d sentences=%d",
            self._session_id,
            self._chunks_count,
            self._sentences_count,
        )

    # ------------------------------------------------------------------
    # ??????
    # ------------------------------------------------------------------
    def _feed_vad(self, samples: np.ndarray) -> bool:
        """? chunk ?? vad.window_size ???? VAD?
        ??? chunk ??????"???????"? VAD ???"""
        assert self._vad is not None
        self._vad_tail = np.concatenate([self._vad_tail, samples])
        window = self._vad.window_size
        while self._vad_tail.size >= window:
            self._vad.accept_waveform(self._vad_tail[:window])
            self._vad_tail = self._vad_tail[window:]

        endpoint = False
        while not self._vad.empty():
            # ???????"???"??
            self._vad.pop()
            endpoint = True
        return endpoint

    def _is_silence(self, samples: np.ndarray) -> bool:
        if samples.size == 0:
            return True
        rms = float(np.sqrt(np.mean(samples.astype(np.float32) ** 2) + 1e-12))
        return rms < self._sentence_cfg.silence_rms_threshold

    def _should_finish(
        self,
        *,
        text: str,
        audio_seconds: float,
        vad_endpoint_hit: bool,
        consecutive_silence: int,
    ) -> bool:
        """??????????????
          1) ???? >= max_sentence_audio_seconds ? finished?????? Paraformer ???
          2) ???? chunk ? >= silence_finish_chunks ? finished???/????????
          3) ?? >= max_sentence_chars              ? finished?????????
          4) ???????? + ?? >= min_finish_chars ? finished?CT-Transformer ?????
          5) VAD ?? + ?? >= min_finish_chars     ? finished???????
        """
        if audio_seconds >= self._sentence_cfg.max_sentence_audio_seconds:
            return True
        if consecutive_silence >= self._sentence_cfg.silence_finish_chunks:
            return True
        if not text:
            return False
        nchars = _char_count(text)
        if nchars >= self._sentence_cfg.max_sentence_chars:
            return True
        if (
            text[-1] in self._sentence_cfg.end_punctuations
            and nchars >= self._sentence_cfg.min_finish_chars
        ):
            return True
        if vad_endpoint_hit and nchars >= self._sentence_cfg.min_finish_chars:
            return True
        return False

    def _finish_reason(
        self,
        text: str,
        audio_seconds: float,
        vad_endpoint_hit: bool,
        consecutive_silence: int,
    ) -> str:
        if audio_seconds >= self._sentence_cfg.max_sentence_audio_seconds:
            return "max_audio"
        if consecutive_silence >= self._sentence_cfg.silence_finish_chunks:
            return "silence_gap"
        if not text:
            return "?"
        nchars = _char_count(text)
        if nchars >= self._sentence_cfg.max_sentence_chars:
            return "max_chars"
        if (
            text[-1] in self._sentence_cfg.end_punctuations
            and nchars >= self._sentence_cfg.min_finish_chars
        ):
            return "punct"
        if vad_endpoint_hit and nchars >= self._sentence_cfg.min_finish_chars:
            return "vad_endpoint"
        return "?"

    def _reset_sentence_state(self) -> None:
        self._sentence_buffer.clear()
        self._current_text = ""
        self._consecutive_silence_chunks = 0


def _char_count(text: str) -> int:
    """???????????????????????

    ??? len(text) ????????????"??"???????
    ??????????????? finished ????????
    """
    return len(text)
