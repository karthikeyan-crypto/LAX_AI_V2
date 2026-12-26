"""Silero VAD wrapper via sherpa-onnx with pre-roll buffering, pause tolerance, max-utterance cap, and RMS fallback."""

from __future__ import annotations

import logging
import math
from collections import deque
from pathlib import Path
from typing import Any

from lax.audio import np
from lax.core.config import LaxConfig

try:
    import sherpa_onnx
except ImportError:
    sherpa_onnx = None  # type: ignore[assignment]


def compute_frame_rms(frame: np.ndarray) -> float:
    """Compute RMS loudness safely for both NumPy arrays and stdlib float32 PCM shims."""
    if frame.size == 0:
        return 0.0
    try:
        return float(np.sqrt(np.mean(frame**2) + 1e-10))
    except Exception:
        vals = frame.tolist()
        if not vals:
            return 0.0
        return math.sqrt(sum(v * v for v in vals) / float(len(vals)) + 1e-10)


class VoiceActivityDetector:
    """Detects speech start, active speech, short-pause continuity, and utterance completion.

    Preserves leading words/syllables using a configurable pre-roll ring buffer and prevents
    tiny background clicks from triggering ASR requests via `min_speech_duration`.
    """

    def __init__(self, config: LaxConfig, logger: logging.Logger) -> None:
        self.config = config
        self.logger = logger
        self.sample_rate: int = int(self.config.get("audio", "sample_rate", 16000))
        self.frame_ms: int = max(10, int(self.config.get("audio", "frame_duration_ms", 30)))
        self.threshold: float = float(self.config.get("vad", "threshold", 0.50))
        self.energy_threshold: float = float(self.config.get("vad", "energy_threshold", 0.022))
        self.min_silence: float = max(0.20, float(self.config.get("vad", "min_silence_duration", 0.70)))
        self.min_speech: float = max(0.08, float(self.config.get("vad", "min_speech_duration", 0.25)))
        self.preroll_ms: int = max(0, int(self.config.get("vad", "preroll_ms", 320)))
        self.max_utterance_s: float = max(2.0, float(self.config.get("vad", "max_utterance_duration", 25.0)))
        self.window_size: int = int(self.config.get("vad", "window_size", 512))

        self._preroll_maxlen = max(1, int(round(self.preroll_ms / float(self.frame_ms)))) if self.preroll_ms > 0 else 0
        self._preroll_ring: deque[np.ndarray] = deque(maxlen=max(1, self._preroll_maxlen))
        self._last_preroll_snapshot: list[np.ndarray] = []

        self._vad: Any = None
        self._in_speech: bool = False
        self._fallback_buffer: list[np.ndarray] = []
        self._voiced_frame_count: int = 0
        self._silence_frames: int = 0
        self._active_samples: int = 0
        self._init_sherpa_vad()

    @property
    def in_speech(self) -> bool:
        """Return True while the detector is actively accumulating an utterance."""
        return self._in_speech

    @property
    def using_silero(self) -> bool:
        """Return True when backed by sherpa-onnx Silero VAD instead of RMS fallback."""
        return self._vad is not None

    def _init_sherpa_vad(self) -> None:
        model_path: Path = self.config.resolve_path(
            self.config.get("vad", "model_path", "models/sherpa/silero_vad.onnx")
        )
        if sherpa_onnx is None or not model_path.is_file():
            self.logger.info("sherpa-onnx Silero VAD model not found at %s; using fast RMS energy VAD.", model_path)
            return

        try:
            vad_cfg = sherpa_onnx.VadModelConfig()
            vad_cfg.silero_vad.model = str(model_path)
            vad_cfg.silero_vad.threshold = self.threshold
            vad_cfg.silero_vad.min_silence_duration = self.min_silence
            vad_cfg.silero_vad.min_speech_duration = self.min_speech
            vad_cfg.silero_vad.window_size = self.window_size
            vad_cfg.silero_vad.max_speech_duration = self.max_utterance_s
            vad_cfg.sample_rate = self.sample_rate
            vad_cfg.num_threads = 1
            vad_cfg.provider = "cpu"
            self._vad = sherpa_onnx.VoiceActivityDetector(vad_cfg, buffer_size_in_seconds=max(30, int(self.max_utterance_s) + 5))
            self.logger.info("Initialized sherpa-onnx Silero VAD (%s).", model_path.name)
        except Exception as exc:
            self.logger.warning("Failed to initialize sherpa-onnx VAD: %s", exc)
            self._vad = None

    def pop_preroll_frames(self) -> list[np.ndarray]:
        """Return and clear the pre-roll frames captured immediately before the latest speech start."""
        frames = list(self._last_preroll_snapshot)
        self._last_preroll_snapshot.clear()
        return frames

    def reset(self, *, clear_preroll: bool = True) -> None:
        """Reset internal VAD buffers and optionally wipe the pre-roll ring."""
        self._in_speech = False
        self._fallback_buffer.clear()
        self._voiced_frame_count = 0
        self._silence_frames = 0
        self._active_samples = 0
        self._last_preroll_snapshot.clear()
        if clear_preroll:
            self._preroll_ring.clear()
        if self._vad is not None:
            try:
                self._vad.reset()
            except Exception:
                pass

    def _finalize_fallback(self) -> np.ndarray | None:
        min_speech_frames = max(2, int(round((self.min_speech * 1000.0) / float(self.frame_ms))))
        utterance: np.ndarray | None = None
        if self._voiced_frame_count >= min_speech_frames and self._fallback_buffer:
            utterance = np.concatenate(self._fallback_buffer)
        self.reset(clear_preroll=True)
        return utterance

    def process_frame(self, frame: np.ndarray) -> tuple[bool, np.ndarray | None]:
        """Feed one normalized mono float32 frame.

        Returns `(is_speech_active, completed_utterance_pcm_or_None)`.
        """
        if frame.size == 0:
            return self._in_speech, None

        if self._vad is not None:
            was_in_speech = self._in_speech
            self._vad.accept_waveform(frame.tolist())
            is_active = bool(self._vad.is_speech_detected())
            if is_active and not was_in_speech:
                self._in_speech = True
                self._last_preroll_snapshot = list(self._preroll_ring) if self._preroll_maxlen > 0 else []
                self._preroll_ring.clear()
                self._active_samples = frame.size
            elif is_active:
                self._active_samples += frame.size
            else:
                if self._preroll_maxlen > 0:
                    self._preroll_ring.append(frame)

            completed_pcm: np.ndarray | None = None
            if not self._vad.empty():
                raw_samples = np.array(self._vad.front.samples, dtype=np.float32)
                self._vad.pop()
                self._in_speech = False
                self._active_samples = 0
                min_samples = int(self.min_speech * self.sample_rate)
                if raw_samples.size >= min_samples:
                    completed_pcm = raw_samples
                self._last_preroll_snapshot.clear()
            elif self._in_speech and self._active_samples >= int(self.max_utterance_s * self.sample_rate):
                # Safety cap if Silero stays continuously active in heavy background noise
                self._vad.flush()
                if not self._vad.empty():
                    completed_pcm = np.array(self._vad.front.samples, dtype=np.float32)
                    self._vad.pop()
                self.reset(clear_preroll=True)
                return False, completed_pcm
            return is_active, completed_pcm

        # Fast RMS energy fallback with pre-roll preservation, short-pause tolerance, and noise rejection
        rms = compute_frame_rms(frame)
        max_silence_frames = max(2, int(round((self.min_silence * 1000.0) / float(self.frame_ms))))
        max_utt_samples = int(self.max_utterance_s * self.sample_rate)

        if rms >= self.energy_threshold:
            if not self._in_speech:
                self._in_speech = True
                self._voiced_frame_count = 0
                self._silence_frames = 0
                self._active_samples = 0
                self._fallback_buffer.clear()
                preroll = list(self._preroll_ring) if self._preroll_maxlen > 0 else []
                self._last_preroll_snapshot = list(preroll)
                self._fallback_buffer.extend(preroll)
                self._active_samples += sum(f.size for f in preroll)
                self._preroll_ring.clear()
            self._voiced_frame_count += 1
            self._silence_frames = 0
            self._fallback_buffer.append(frame)
            self._active_samples += frame.size
            if self._active_samples >= max_utt_samples:
                return False, self._finalize_fallback()
            return True, None

        if self._in_speech:
            self._fallback_buffer.append(frame)
            self._active_samples += frame.size
            self._silence_frames += 1
            if self._silence_frames >= max_silence_frames or self._active_samples >= max_utt_samples:
                return False, self._finalize_fallback()
            return True, None

        if self._preroll_maxlen > 0:
            self._preroll_ring.append(frame)
        return False, None
