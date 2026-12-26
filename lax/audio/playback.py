"""Persistent sentence-by-sentence audio playback with turn_id filtering, blocking enqueue, RMS loudness reporting, and instant barge-in stop."""

from __future__ import annotations

import logging
import queue
import threading
import time
from typing import Any, Callable

from lax.audio import np
from lax.core.config import LaxConfig

try:
    import sounddevice as sd
except ImportError:
    sd = None  # type: ignore[assignment]


def resample_pcm_linear(pcm: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    """Resample 1-D float32 mono PCM from src_rate to dst_rate using fast NumPy linear interpolation."""
    if src_rate <= 0 or dst_rate <= 0 or src_rate == dst_rate or pcm.size == 0:
        return pcm.astype(np.float32)
    duration_s = pcm.shape[0] / float(src_rate)
    target_len = max(1, int(round(duration_s * dst_rate)))
    if target_len == pcm.shape[0]:
        return pcm.astype(np.float32)
    src_positions = np.linspace(0.0, 1.0, num=pcm.shape[0], endpoint=True)
    dst_positions = np.linspace(0.0, 1.0, num=target_len, endpoint=True)
    return np.interp(dst_positions, src_positions, pcm).astype(np.float32)


class AudioPlayback:
    """Plays synthesized PCM audio chunks through a persistent OutputStream with turn_id validation and sample-rate normalization."""

    def __init__(
        self,
        config: LaxConfig,
        logger: logging.Logger,
        on_loudness: Callable[[float], None] | None = None,
        on_state_change: Callable[[bool], None] | None = None,
        on_sentence_done: Callable[[int], None] | None = None,
    ) -> None:
        self.config = config
        self.logger = logger
        self.sample_rate: int = int(self.config.get("tts", "sample_rate", 22050))
        self.device_index: int = int(self.config.get("audio", "output_device_index", -1))
        self._on_loudness = on_loudness
        self._on_state_change = on_state_change
        self._on_sentence_done = on_sentence_done

        self._chunk_queue: queue.Queue[tuple[int, np.ndarray]] = queue.Queue(maxsize=128)
        self._active_turn_id: int = 0
        self._turn_lock = threading.Lock()
        self._stop_flag = threading.Event()
        self._shutdown_flag = threading.Event()
        self._is_playing: bool = False
        self._out_stream: Any = None
        self.last_input_sample_rate: int = self.sample_rate
        self.resampled_chunks_count: int = 0
        self._worker = threading.Thread(target=self._playback_loop, daemon=True)
        self._worker.start()

    @property
    def is_playing(self) -> bool:
        """Return True while audio is actively playing through speakers/headphones."""
        return self._is_playing

    def set_active_turn(self, turn_id: int) -> None:
        """Advance the active turn ID and clear any stale audio from prior turns."""
        with self._turn_lock:
            if turn_id > self._active_turn_id:
                self._active_turn_id = turn_id
                self._stop_flag.clear()

    def enqueue_pcm(
        self,
        turn_id: int,
        pcm_float32: np.ndarray,
        sample_rate: int | None = None,
        channels: int = 1,
    ) -> None:
        """Add a synthesized sentence PCM array if its turn_id matches the current active turn, resampling if sample_rate differs."""
        with self._turn_lock:
            if turn_id < self._active_turn_id:
                self.logger.debug("Discarded stale TTS chunk for interrupted turn %d (active=%d).", turn_id, self._active_turn_id)
                return
            if turn_id > self._active_turn_id:
                self._active_turn_id = turn_id
                self._stop_flag.clear()

        if pcm_float32.size == 0:
            if self._on_sentence_done:
                self._on_sentence_done(turn_id)
            return

        chunk = pcm_float32.astype(np.float32)
        if channels > 1 and chunk.ndim == 1 and chunk.size % channels == 0:
            chunk = chunk.reshape(-1, channels).mean(axis=1).astype(np.float32)

        in_rate = int(sample_rate) if sample_rate is not None and sample_rate > 0 else self.sample_rate
        self.last_input_sample_rate = in_rate
        if in_rate != self.sample_rate:
            chunk = resample_pcm_linear(chunk, src_rate=in_rate, dst_rate=self.sample_rate)
            self.resampled_chunks_count += 1

        while not self._shutdown_flag.is_set():
            with self._turn_lock:
                if turn_id < self._active_turn_id or self._stop_flag.is_set():
                    return
            try:
                self._chunk_queue.put((turn_id, chunk), timeout=0.1)
                return
            except queue.Full:
                self.logger.warning("Playback queue full; waiting for audio buffer space rather than dropping sentence.")

    def stop_and_clear(self, new_turn_id: int | None = None) -> None:
        """Immediately halt active playback, update or increment active_turn_id, and drain the audio chunk queue."""
        with self._turn_lock:
            if new_turn_id is None:  # local barge-in: reject everything in flight
                self._active_turn_id += 1
                self._stop_flag.set()
            else:  # new turn from the brain: accept its chunks
                self._active_turn_id = new_turn_id
                self._stop_flag.clear()
        while True:
            try:
                _ = self._chunk_queue.get_nowait()
            except queue.Empty:
                break

    def shutdown(self) -> None:
        """Terminate playback worker thread and close persistent output stream."""
        self._shutdown_flag.set()
        self.stop_and_clear()
        if self._out_stream is not None:
            try:
                self._out_stream.stop()
                self._out_stream.close()
            except Exception:
                pass
            self._out_stream = None

    def _ensure_persistent_stream(self) -> Any:
        """Open a single persistent sounddevice.OutputStream reused across all sentences."""
        if sd is None:
            return None
        if self._out_stream is not None:
            return self._out_stream
        device = None if self.device_index < 0 else self.device_index
        try:
            stream = sd.OutputStream(
                samplerate=self.sample_rate,
                channels=1,
                dtype="float32",
                device=device,
            )
            stream.start()
            self._out_stream = stream
            return stream
        except Exception as exc:
            self.logger.error("Failed opening persistent OutputStream: %s", exc)
            self._out_stream = None
            return None

    def _playback_loop(self) -> None:
        step_samples = int(self.sample_rate * 0.04)  # 40ms lip-sync slices

        while not self._shutdown_flag.is_set():
            try:
                turn_id, pcm = self._chunk_queue.get(timeout=0.05)
            except queue.Empty:
                if self._is_playing:
                    self._is_playing = False
                    if self._on_loudness:
                        self._on_loudness(0.0)
                    if self._on_state_change:
                        self._on_state_change(False)
                continue

            with self._turn_lock:
                if turn_id < self._active_turn_id or self._stop_flag.is_set():
                    continue

            if not self._is_playing:
                self._is_playing = True
                if self._on_state_change:
                    self._on_state_change(True)

            out_stream = self._ensure_persistent_stream()
            interrupted = False

            if out_stream is not None:
                try:
                    offset = 0
                    total = pcm.shape[0]
                    while offset < total:
                        with self._turn_lock:
                            if turn_id < self._active_turn_id or self._stop_flag.is_set():
                                interrupted = True
                                break
                        end = min(total, offset + step_samples)
                        slice_pcm = pcm[offset:end]
                        rms = float(np.sqrt(np.mean(slice_pcm**2) + 1e-10))
                        if self._on_loudness:
                            self._on_loudness(rms)
                        out_stream.write(slice_pcm.reshape(-1, 1))
                        offset = end
                except Exception as exc:
                    self.logger.error("Playback output error: %s", exc)
                    self._out_stream = None
            else:
                duration = pcm.shape[0] / float(self.sample_rate)
                time.sleep(min(2.0, duration))

            if self._on_loudness:
                self._on_loudness(0.0)

            if not interrupted and self._on_sentence_done:
                self._on_sentence_done(turn_id)
