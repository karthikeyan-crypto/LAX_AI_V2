"""Continuous Hands-Free Voice Session Coordinator (no wake word required).

Drives:
  Microphone frame -> Echo Guard (half-duplex during TTS + cooldown) -> VAD with pre-roll ->
  Incremental speech frames -> Complete utterance ready for ASR -> Auto-resume listening

Also cleanly tracks explicit listening-session controls (`start`, `pause`, `resume`, `stop`)
and keeps speaker verification strictly non-blocking for normal conversation.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from lax.audio import np
from lax.audio.vad import VoiceActivityDetector, compute_frame_rms
from lax.core.config import LaxConfig


@dataclass
class VoiceStepResult:
    """Structured outcome produced when processing one microphone frame."""

    speech_started: bool = False
    speech_active: bool = False
    preroll_frames: list[np.ndarray] = field(default_factory=list)
    speech_frame: np.ndarray | None = None
    completed_utterance: np.ndarray | None = None
    noise_dropped: bool = False
    utterance_turn_id: int = 0
    mic_rms: float = 0.0
    echo_guarded: bool = False
    cooldown_just_ended: bool = False


class ContinuousVoiceSession:
    """State-safe coordinator for wake-word-free continuous listening and TTS echo prevention."""

    def __init__(
        self,
        config: LaxConfig,
        vad: VoiceActivityDetector,
        logger: logging.Logger,
        *,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.config = config
        self.vad = vad
        self.logger = logger
        self._clock: Callable[[], float] = clock or time.monotonic

        self.sample_rate: int = int(self.config.get("audio", "sample_rate", 16000))
        self.echo_guard_mode: str = str(self.config.get("audio", "echo_guard_mode", "half_duplex")).strip().lower()
        self.tts_echo_cooldown_s: float = max(
            0.0, float(self.config.get("audio", "tts_echo_cooldown_ms", 350)) / 1000.0
        )
        self.barge_in_enabled: bool = bool(self.config.get("audio", "barge_in_enabled", False))
        self.headphone_mode: bool = bool(self.config.get("audio", "headphone_mode", False))
        self.duplicate_debounce_s: float = max(
            0.5, float(self.config.get("audio", "duplicate_utterance_debounce_s", 1.5))
        )

        # Explicit listening session flags — never activates silently unless configured
        self.session_enabled: bool = bool(self.config.get("audio", "auto_start_listening", False))
        self.paused: bool = False
        self.muted: bool = False
        self.is_speaking_tts: bool = False

        self._echo_cooldown_until: float = 0.0
        self._was_in_cooldown: bool = False
        self._speech_in_progress: bool = False
        self.active_utterance_turn_id: int = 0
        self._last_accepted_transcript: str = ""
        self._last_accepted_at: float = 0.0
        self._last_tts_text: str = ""

    @property
    def is_listening_active(self) -> bool:
        """Return True when the session is actively accepting user speech."""
        return (
            self.session_enabled
            and not self.paused
            and not self.muted
            and not self.is_speaking_tts
            and self._clock() >= self._echo_cooldown_until
        )

    @property
    def is_echo_guarded(self) -> bool:
        """Return True while microphone frames are suppressed to prevent TTS feedback."""
        if self.is_speaking_tts:
            return not (self.barge_in_enabled and self.headphone_mode and self.echo_guard_mode == "barge_in")
        return self._clock() < self._echo_cooldown_until

    @property
    def status_label(self) -> str:
        """Human-readable listening status for the desktop GUI indicator."""
        if not self.session_enabled:
            return "stopped"
        if self.muted:
            return "muted"
        if self.paused:
            return "paused"
        if self.is_speaking_tts or self._clock() < self._echo_cooldown_until:
            return "echo_guard"
        return "listening"

    def start_listening(self) -> None:
        """Explicitly enable continuous listening mode."""
        self.session_enabled = True
        self.paused = False
        self._speech_in_progress = False
        self.vad.reset(clear_preroll=True)

    def pause_listening(self) -> None:
        """Pause continuous listening without shutting down LAX."""
        self.paused = True
        self._speech_in_progress = False
        self.vad.reset(clear_preroll=True)

    def resume_listening(self) -> None:
        """Resume continuous listening after pause."""
        self.session_enabled = True
        self.paused = False
        self._speech_in_progress = False
        self.vad.reset(clear_preroll=True)

    def stop_listening(self) -> None:
        """Stop continuous listening completely until re-enabled."""
        self.session_enabled = False
        self.paused = False
        self._speech_in_progress = False
        self.is_speaking_tts = False
        self._echo_cooldown_until = 0.0
        self._was_in_cooldown = False
        self.vad.reset(clear_preroll=True)

    def notify_playback_started(self, tts_text: str = "") -> None:
        """Engage echo protection immediately when TTS playback begins."""
        self.is_speaking_tts = True
        self._speech_in_progress = False
        self._was_in_cooldown = False
        if tts_text:
            self._last_tts_text = " ".join(tts_text.strip().lower().split())
        self.vad.reset(clear_preroll=True)

    def notify_playback_finished(self) -> None:
        """Start the short post-TTS echo cooldown and reset VAD so LAX resumes listening cleanly."""
        self.is_speaking_tts = False
        self._speech_in_progress = False
        self.vad.reset(clear_preroll=True)
        now = self._clock()
        if self.tts_echo_cooldown_s > 0.0:
            self._echo_cooldown_until = now + self.tts_echo_cooldown_s
            self._was_in_cooldown = True
        else:
            self._echo_cooldown_until = 0.0
            self._was_in_cooldown = False

    def should_allow_barge_in(self) -> bool:
        """Allow live barge-in only when explicitly enabled in headphone mode (prevents open-speaker echo)."""
        return self.barge_in_enabled and self.headphone_mode and self.session_enabled and not self.paused and not self.muted

    def filter_transcript(self, raw_text: str) -> str:
        """Validate recognized text, rejecting empty noise, immediate duplicates, and exact TTS echo."""
        cleaned = " ".join(str(raw_text or "").strip().split())
        if not cleaned:
            return ""
        # Ignore punctuation-only artifacts
        if not any(ch.isalnum() for ch in cleaned):
            return ""
        now = self._clock()
        low = cleaned.lower()

        # Suppress immediate identical duplicate transcript
        if low == self._last_accepted_transcript and (now - self._last_accepted_at) <= self.duplicate_debounce_s:
            self.logger.debug("Dropped duplicate consecutive transcript within debounce window.")
            return ""

        # Extra safeguard: if residual room echo matches the exact sentence LAX just spoke during cooldown tail
        if self._last_tts_text and low == self._last_tts_text and (now - self._echo_cooldown_until) <= 1.5:
            self.logger.info("Suppressed residual TTS echo transcript.")
            return ""

        self._last_accepted_transcript = low
        self._last_accepted_at = now
        return cleaned

    def process_frame(self, frame: np.ndarray) -> VoiceStepResult:
        """Evaluate one microphone frame through session gating, echo protection, and VAD."""
        rms = compute_frame_rms(frame)
        result = VoiceStepResult(mic_rms=rms, utterance_turn_id=self.active_utterance_turn_id)

        if not self.session_enabled or self.paused or self.muted:
            return result

        now = self._clock()
        if self.is_speaking_tts:
            result.echo_guarded = True
            return result

        if now < self._echo_cooldown_until:
            result.echo_guarded = True
            return result

        if self._was_in_cooldown:
            self._was_in_cooldown = False
            self.vad.reset(clear_preroll=True)
            result.cooldown_just_ended = True

        was_in_speech = self._speech_in_progress
        is_active, completed_utt = self.vad.process_frame(frame)
        result.speech_active = is_active

        if is_active:
            if not was_in_speech:
                self._speech_in_progress = True
                self.active_utterance_turn_id += 1
                result.utterance_turn_id = self.active_utterance_turn_id
                result.speech_started = True
                result.preroll_frames = self.vad.pop_preroll_frames()
            result.speech_frame = frame

        if completed_utt is not None:
            result.completed_utterance = completed_utt
            result.utterance_turn_id = self.active_utterance_turn_id
            self._speech_in_progress = False
        elif was_in_speech and not is_active:
            # Noise burst ended below min_speech_duration
            result.noise_dropped = True
            self._speech_in_progress = False

        return result
