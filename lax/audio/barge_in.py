"""Barge-In Monitor: interrupts LAX during TTS playback ONLY when headphone mode is active (or explicit opt-in)."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Callable

from lax.audio import np
from lax.audio.vad import compute_frame_rms
from lax.core.config import LaxConfig

if TYPE_CHECKING:
    from lax.audio.speaker import SpeakerVerifier


class BargeInController:
    """Listens while LAX speaks when safely configured (headphone mode) and stops playback on interruption."""

    def __init__(
        self,
        config: LaxConfig,
        speaker_verifier: SpeakerVerifier | None,
        logger: logging.Logger,
        on_barge_in: Callable[[np.ndarray], None],
    ) -> None:
        self.config = config
        self.speaker_verifier = speaker_verifier
        self.logger = logger
        self._on_barge_in = on_barge_in

        self.enabled: bool = bool(self.config.get("audio", "barge_in_enabled", False))
        self.headphone_mode: bool = bool(self.config.get("audio", "headphone_mode", False))
        self.require_speaker_for_barge_in: bool = bool(self.config.get("speaker", "enabled", False))
        self.sample_rate: int = int(self.config.get("audio", "sample_rate", 16000))
        self.open_speaker_rms_floor: float = float(
            self.config.get("audio", "barge_in_open_speaker_rms_floor", 0.035)
        )
        self.bleed_ratio: float = float(self.config.get("audio", "barge_in_bleed_ratio", 1.15))

        min_verify_ms: float = float(self.config.get("audio", "barge_in_min_verify_ms", 450))
        self._min_verify_samples: int = int(self.sample_rate * (min_verify_ms / 1000.0))
        self._active_frames: list[np.ndarray] = []

    def reset(self) -> None:
        """Clear accumulated barge-in candidate buffer."""
        self._active_frames.clear()

    def process_during_speaking(self, frame: np.ndarray, vad_is_speech: bool, current_playback_rms: float) -> bool:
        """Evaluate microphone frame while LAX is in SPEAKING state. Returns True if barge-in triggered."""
        # Safe default: never risk open-speaker echo loops unless headphone_mode is enabled
        if not self.enabled or not self.headphone_mode:
            self._active_frames.clear()
            return False

        mic_rms = compute_frame_rms(frame)
        if not self.headphone_mode and mic_rms < max(self.open_speaker_rms_floor, current_playback_rms * self.bleed_ratio):
            self._active_frames.clear()
            return False

        if not vad_is_speech:
            self._active_frames.clear()
            return False

        self._active_frames.append(frame)
        accumulated = np.concatenate(self._active_frames)
        if accumulated.shape[0] < self._min_verify_samples:
            return False

        self._active_frames.clear()
        if self.require_speaker_for_barge_in and self.speaker_verifier is not None:
            verified, score = self.speaker_verifier.verify_utterance(accumulated)
            if not verified:
                return False
            self.logger.info("Barge-in confirmed by verified voice (cosine=%.3f). Interrupting playback.", score)
        else:
            self.logger.info("Headphone barge-in triggered by speech activity. Interrupting playback.")

        self._on_barge_in(accumulated)
        return True
