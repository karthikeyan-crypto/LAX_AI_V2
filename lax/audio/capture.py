"""In-memory microphone audio capture with sounddevice (never writes raw microphone audio to disk).

Supports:
- Explicit start / pause / resume / stop controls for privacy.
- Automatic stereo-to-mono downmixing.
- Device sample-rate mismatch detection and linear resampling to the target 16 kHz stream.
- Bounded in-memory queue that drops oldest frames on overflow instead of blocking PortAudio.
- Clear status reporting for microphone disconnection, permission errors, and reconnect attempts.
"""

from __future__ import annotations

import logging
import queue
import threading
from typing import Any, Callable

from lax.audio import np
from lax.audio.playback import resample_pcm_linear
from lax.core.config import LaxConfig

try:
    import sounddevice as sd
except ImportError:
    sd = None  # type: ignore[assignment]


def convert_to_mono_float32(samples: Any, channels: int = 1) -> np.ndarray:
    """Convert raw multi-channel or 1-D input audio into a contiguous mono float32 array."""
    if hasattr(samples, "ndim") and int(getattr(samples, "ndim", 1)) > 1:
        try:
            mono = samples.mean(axis=1)
            return mono.astype(np.float32)
        except Exception:
            try:
                return samples[:, 0].copy().astype(np.float32)
            except Exception:
                pass
    arr = np.array(samples.tolist() if hasattr(samples, "tolist") else list(samples), dtype=np.float32)
    ch = max(1, int(channels))
    if ch > 1 and arr.size >= ch and arr.size % ch == 0:
        raw_vals = arr.tolist()
        mixed = [
            sum(raw_vals[idx : idx + ch]) / float(ch)
            for idx in range(0, len(raw_vals), ch)
        ]
        return np.array(mixed, dtype=np.float32)
    return arr


def normalize_frame(
    indata: Any,
    *,
    input_sample_rate: int,
    target_sample_rate: int,
    input_channels: int = 1,
    stereo_to_mono: bool = True,
    auto_resample: bool = True,
) -> np.ndarray:
    """Normalize an incoming audio frame to mono float32 at `target_sample_rate`."""
    mono = convert_to_mono_float32(indata, channels=input_channels if stereo_to_mono else 1)
    if (
        auto_resample
        and input_sample_rate > 0
        and target_sample_rate > 0
        and input_sample_rate != target_sample_rate
        and mono.size > 0
    ):
        mono = resample_pcm_linear(mono, src_rate=input_sample_rate, dst_rate=target_sample_rate)
    return mono


class AudioCapture:
    """Streams normalized mono float32 audio frames into a bounded in-memory queue."""

    def __init__(
        self,
        config: LaxConfig,
        logger: logging.Logger,
        on_status: Callable[[str, str], None] | None = None,
    ) -> None:
        self.config = config
        self.logger = logger
        self._on_status = on_status

        self.sample_rate: int = int(self.config.get("audio", "sample_rate", 16000))
        self.channels: int = max(1, int(self.config.get("audio", "channels", 1)))
        self.frame_ms: int = max(10, int(self.config.get("audio", "frame_duration_ms", 30)))
        self.blocksize: int = max(1, int(self.sample_rate * (self.frame_ms / 1000.0)))
        self.device_index: int = int(self.config.get("audio", "input_device_index", -1))
        self.max_queue_frames: int = max(20, int(self.config.get("audio", "max_queue_frames", 250)))
        self.stereo_to_mono: bool = bool(self.config.get("audio", "stereo_to_mono", True))
        self.auto_resample: bool = bool(self.config.get("audio", "auto_resample", True))

        self.frame_queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=self.max_queue_frames)
        self._stream: Any = None
        self._actual_sample_rate: int = self.sample_rate
        self._actual_channels: int = self.channels
        self._lock = threading.Lock()
        self.muted: bool = False
        self.paused: bool = False
        self.status: str = "stopped"
        self.last_error: str = ""

    def _emit_status(self, status: str, message: str = "") -> None:
        self.status = status
        if message:
            self.last_error = message if status in ("error", "disconnected") else ""
        if self._on_status is not None:
            try:
                self._on_status(status, message)
            except Exception:
                pass

    @property
    def is_active(self) -> bool:
        """Return True when the microphone stream is open and running."""
        return self._stream is not None

    def clear_buffer(self) -> int:
        """Drop all queued microphone frames (used after TTS playback to discard room echo)."""
        cleared = 0
        while True:
            try:
                _ = self.frame_queue.get_nowait()
                cleared += 1
            except queue.Empty:
                break
        return cleared

    def _callback(self, indata: Any, frames: int, time_info: Any, status: Any) -> None:
        if status:
            status_str = str(status)
            self.logger.debug("sounddevice input status: %s", status_str)
            low = status_str.lower()
            if "disconnect" in low or "device" in low or "overflow" not in low and "error" in low:
                self._emit_status("disconnected", status_str)
        if self.muted or self.paused:
            return
        try:
            mono = normalize_frame(
                indata,
                input_sample_rate=self._actual_sample_rate,
                target_sample_rate=self.sample_rate,
                input_channels=self._actual_channels,
                stereo_to_mono=self.stereo_to_mono,
                auto_resample=self.auto_resample,
            )
            if mono.size == 0:
                return
            try:
                self.frame_queue.put_nowait(mono)
            except queue.Full:
                try:
                    _ = self.frame_queue.get_nowait()
                    self.frame_queue.put_nowait(mono)
                except queue.Empty:
                    pass
        except Exception as exc:
            self.logger.error("Microphone callback error: %s", exc)

    def _open_stream_with_fallback(self, device: int | None) -> Any:
        """Open InputStream at target rate/channels, falling back to device native rate/channels if needed."""
        try:
            stream = sd.InputStream(
                samplerate=self.sample_rate,
                blocksize=self.blocksize,
                device=device,
                channels=self.channels,
                dtype="float32",
                callback=self._callback,
            )
            self._actual_sample_rate = self.sample_rate
            self._actual_channels = self.channels
            return stream
        except Exception as primary_exc:
            if not (self.auto_resample or self.stereo_to_mono):
                raise primary_exc
            dev_info = sd.query_devices(device, "input")
            native_sr = int(round(float(dev_info.get("default_samplerate", self.sample_rate))))
            max_ch = int(dev_info.get("max_input_channels", self.channels))
            use_ch = min(2, max(1, max_ch)) if self.stereo_to_mono else self.channels
            native_block = max(1, int(native_sr * (self.frame_ms / 1000.0)))
            self.logger.info(
                "Retrying microphone with device native format (%d Hz, %d ch) and automatic normalization to %d Hz mono.",
                native_sr,
                use_ch,
                self.sample_rate,
            )
            stream = sd.InputStream(
                samplerate=native_sr,
                blocksize=native_block,
                device=device,
                channels=use_ch,
                dtype="float32",
                callback=self._callback,
            )
            self._actual_sample_rate = native_sr
            self._actual_channels = use_ch
            return stream

    def start(self) -> bool:
        """Start the sounddevice InputStream after explicit user activation."""
        with self._lock:
            if sd is None:
                msg = "sounddevice library not available; microphone capture disabled."
                self.logger.warning(msg)
                self._emit_status("error", msg)
                return False
            if self._stream is not None:
                self.paused = False
                self._emit_status("muted" if self.muted else "listening", "")
                return True

            device = None if self.device_index < 0 else self.device_index
            try:
                self._stream = self._open_stream_with_fallback(device)
                self._stream.start()
                self.paused = False
                self.clear_buffer()
                self.logger.info(
                    "Microphone capture started (in=%d Hz/%d ch -> out=%d Hz mono, %d ms frames).",
                    self._actual_sample_rate,
                    self._actual_channels,
                    self.sample_rate,
                    self.frame_ms,
                )
                self._emit_status("muted" if self.muted else "listening", "")
                return True
            except PermissionError as exc:
                msg = f"Microphone permission denied: {exc}"
                self.logger.error(msg)
                self._stream = None
                self._emit_status("error", msg)
                return False
            except Exception as exc:
                low = str(exc).lower()
                status_kind = "error" if ("permission" in low or "access denied" in low) else "disconnected"
                msg = f"Failed to open microphone stream: {exc}"
                self.logger.error(msg)
                self._stream = None
                self._emit_status(status_kind, msg)
                return False

    def pause(self) -> None:
        """Pause microphone frame ingestion and clear buffered audio without closing the app."""
        self.paused = True
        self.clear_buffer()
        if self._stream is not None:
            self._emit_status("paused", "")

    def resume(self) -> bool:
        """Resume listening, restarting the stream automatically if disconnected."""
        self.paused = False
        self.clear_buffer()
        if self._stream is None:
            return self.start()
        try:
            if hasattr(self._stream, "active") and not self._stream.active:
                self._stream.start()
            self._emit_status("muted" if self.muted else "listening", "")
            return True
        except Exception as exc:
            self.logger.warning("Microphone resume failed; attempting reconnect: %s", exc)
            self.stop()
            return self.start()

    def stop(self) -> None:
        """Stop and close the microphone stream completely."""
        with self._lock:
            self.paused = False
            if self._stream is not None:
                try:
                    self._stream.stop()
                    self._stream.close()
                except Exception:
                    pass
                self._stream = None
            self.clear_buffer()
            self._emit_status("stopped", "")

    def check_health(self) -> bool:
        """Return False if an active stream unexpectedly stopped or disconnected."""
        if self._stream is None:
            return False
        if hasattr(self._stream, "active") and not self._stream.active and not self.paused:
            self.logger.warning("Microphone stream became inactive unexpectedly.")
            self.stop()
            self._emit_status("disconnected", "Microphone stream disconnected.")
            return False
        return True

    def read_frame(self, timeout: float = 0.05) -> np.ndarray | None:
        """Pop the next normalized mono float32 PCM frame from the in-memory queue."""
        try:
            return self.frame_queue.get(timeout=timeout)
        except queue.Empty:
            return None
