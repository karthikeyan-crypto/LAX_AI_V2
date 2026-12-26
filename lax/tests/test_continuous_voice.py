"""Continuous Hands-Free Voice Interaction Test Suite (`lax/tests/test_continuous_voice.py`).

Uses deterministic synthetic PCM frames, fake clock, mocked ASR, and fake WhatsApp page objects.
No physical microphone, speakers, browser, or network connection is required.
"""

from __future__ import annotations

import logging
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

from lax.audio import np
from lax.audio.asr import StreamingAsrEngine
from lax.audio.barge_in import BargeInController
from lax.audio.capture import AudioCapture, convert_to_mono_float32, normalize_frame
from lax.audio.continuous import ContinuousVoiceSession
from lax.audio.vad import VoiceActivityDetector
from lax.automation.audit import AutomationAuditLogger
from lax.automation.browser_manager import BrowserManager
from lax.automation.registry import ToolRegistry
from lax.automation.tools.whatsapp_tools import set_browser_services_for_testing
from lax.automation.whatsapp import WhatsAppAutomator
from lax.brain.context import ConversationContext
from lax.brain.emotion import EmotionEstimator
from lax.brain.persona import PersonaEngine
from lax.core.config import LaxConfig
from lax.core.ipc import EventType
from lax.core.state_machine import LaxState, StateMachine
from lax.memory.db import MemoryDatabase
from lax.memory.retrieval import MemoryRetriever
from lax.tests.test_whatsapp_automation import _FakeContext, _FakePlaywright, _FakeWhatsAppPage


class _FakeClock:
    """Deterministic monotonic clock for cooldown, debounce, and timing tests."""

    def __init__(self, start: float = 100.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def _make_frame(amplitude: float, samples: int = 480) -> np.ndarray:
    """Build a synthetic 30 ms mono float32 frame at 16 kHz."""
    if amplitude == 0.0:
        return np.zeros(samples, dtype=np.float32)
    return np.array([float(amplitude)] * samples, dtype=np.float32)


def _feed_frames(session: ContinuousVoiceSession, frames: list[np.ndarray]) -> list[Any]:
    return [session.process_frame(frame) for frame in frames]


class TestContinuousVoiceInteraction(unittest.TestCase):
    """Covers all 17 continuous wake-word-free voice scenarios plus echo guard and security gates."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.config = LaxConfig(
            Path("lax/config.toml"),
            local_override_path=Path(self.temp_dir.name) / "nonexistent_local.toml",
        )
        self.config._data["audio"]["sample_rate"] = 16000
        self.config._data["audio"]["frame_duration_ms"] = 30
        self.config._data["audio"]["auto_start_listening"] = False
        self.config._data["audio"]["continuous_listening_enabled"] = False
        self.config._data["audio"]["tts_echo_cooldown_ms"] = 350
        self.config._data["audio"]["barge_in_enabled"] = False
        self.config._data["audio"]["headphone_mode"] = False
        self.config._data["audio"]["duplicate_utterance_debounce_s"] = 1.5
        self.config._data["vad"]["energy_threshold"] = 0.022
        self.config._data["vad"]["min_silence_duration"] = 0.60  # 20 frames @ 30 ms
        self.config._data["vad"]["preroll_ms"] = 150             # 5 frames @ 30 ms
        self.config._data["vad"]["max_utterance_duration"] = 3.0 # 100 frames @ 30 ms
        self.config._data["memory"]["db_path"] = str(Path(self.temp_dir.name) / "mem.sqlite3")
        self.config._data["automation"]["audit_log_path"] = str(Path(self.temp_dir.name) / "audit.jsonl")
        self.config._data["browser"]["user_data_dir"] = str(Path(self.temp_dir.name) / "edge_profile")
        self.config._data["whatsapp"]["message_verify_timeout_s"] = 0.5

        self.logger = logging.getLogger("lax.test.continuous_voice")
        self.clock = _FakeClock()
        self.vad = VoiceActivityDetector(self.config, self.logger)
        self.vad._vad = None  # Force deterministic RMS fallback in unit tests
        self.session = ContinuousVoiceSession(self.config, self.vad, self.logger, clock=self.clock)

    def tearDown(self) -> None:
        set_browser_services_for_testing(None, None)
        self.temp_dir.cleanup()

    def test_asr_defaults_to_whisper_and_passes_configured_command_hints(self) -> None:
        asr = StreamingAsrEngine(self.config, self.logger)
        self.assertEqual(asr.engine_name, "whisper_base_en_int8")

        mock_rec = MagicMock()
        mock_rec.transcribe.return_value = (
            iter([MagicMock(text=" WhatsApp "), MagicMock(text=" Arun Kumar")]),
            None,
        )
        asr._recognizer = mock_rec
        asr._is_offline_recognizer = True
        asr._is_faster_whisper = True
        self.config._data["asr"]["phrase_hints"] = ["WhatsApp"]
        self.config._data["asr"]["name_hints"] = ["Arun Kumar", "Priya Patel"]
        partials: list[str] = []

        transcript = asr.transcribe_utterance(np.ones(16000, dtype=np.float32), on_partial=partials.append)

        self.assertEqual(transcript, "WhatsApp Arun Kumar")
        self.assertEqual(partials, ["WhatsApp Arun Kumar"])
        self.assertEqual(mock_rec.transcribe.call_args.kwargs["language"], "en")
        self.assertEqual(
            mock_rec.transcribe.call_args.kwargs["initial_prompt"],
            "Person and contact names: Arun Kumar, Priya Patel",
        )

    def test_default_asr_hints_cover_common_lax_voice_commands(self) -> None:
        asr = StreamingAsrEngine(self.config, self.logger)
        mock_rec = MagicMock()
        mock_rec.transcribe.return_value = (iter([MagicMock(text=" open it")]), None)
        asr._recognizer = mock_rec
        asr._is_offline_recognizer = True
        asr._is_faster_whisper = True

        self.assertEqual(asr.transcribe_utterance(np.ones(8000, dtype=np.float32)), "open it")
        prompt = mock_rec.transcribe.call_args.kwargs["initial_prompt"]
        for command_term in (
            "open it",
            "Notepad",
            "Calculator",
            "VS Code",
            "WhatsApp status",
            "check RAM",
            "run tests",
            "yes confirm",
            "retry cloud",
        ):
            with self.subTest(command_term=command_term):
                self.assertIn(command_term, prompt)

    def test_short_lax_command_is_not_dropped_by_vad_minimum(self) -> None:
        self.assertEqual(self.vad.min_speech, 0.12)
        self.session.start_listening()

        frames = [_make_frame(0.12) for _ in range(5)] + [_make_frame(0.0) for _ in range(20)]
        results = _feed_frames(self.session, frames)

        completed = [result.completed_utterance for result in results if result.completed_utterance is not None]
        self.assertEqual(len(completed), 1)
        self.assertGreaterEqual(completed[0].size, int(0.12 * 16000))

    def test_missing_selected_whisper_does_not_fall_back_to_legacy_asr(self) -> None:
        self.config._data["asr"]["whisper_model_dir"] = str(Path(self.temp_dir.name) / "missing_whisper")
        asr = StreamingAsrEngine(self.config, self.logger)

        self.assertFalse(asr.is_available)
        self.assertIsNone(asr._recognizer)

    def _run_utterance(
        self,
        *,
        preroll_frames: int = 5,
        speech_frames: int = 12,
        silence_frames: int = 22,
        preroll_amp: float = 0.005,
        speech_amp: float = 0.12,
    ) -> list[Any]:
        frames = (
            [_make_frame(preroll_amp) for _ in range(preroll_frames)]
            + [_make_frame(speech_amp) for _ in range(speech_frames)]
            + [_make_frame(0.0) for _ in range(silence_frames)]
        )
        return _feed_frames(self.session, frames)

    # 1. Speaking without a wake phrase works immediately after Start Listening
    # 2. Speech onset and active state detected properly
    def test_01_02_direct_speech_without_wake_phrase_and_detection(self) -> None:
        self.assertFalse(self.session.is_listening_active)  # Silent by default until explicit start
        self.assertEqual(self.session.status_label, "stopped")

        self.session.start_listening()
        self.assertTrue(self.session.is_listening_active)
        self.assertEqual(self.session.status_label, "listening")

        results = self._run_utterance(preroll_frames=4, speech_frames=12, silence_frames=22)
        starts = [r for r in results if r.speech_started]
        actives = [r for r in results if r.speech_active]
        completed = [r.completed_utterance for r in results if r.completed_utterance is not None]

        self.assertEqual(len(starts), 1)
        self.assertGreaterEqual(len(actives), 12)
        self.assertEqual(len(completed), 1)
        self.assertEqual(starts[0].utterance_turn_id, 1)

    # 3. Complete sentences reach ASR with full pre-roll + speech + trailing audio
    # 4. Leading words are NOT cut off (pre-roll frames included)
    # 5. Final words are NOT cut off (trailing silence frames included)
    def test_03_04_05_preroll_complete_sentence_and_trailing_tail_preserved(self) -> None:
        self.session.start_listening()
        # Use distinct amplitudes so we can verify first & last samples survived
        lead_frames = [_make_frame(0.01) for _ in range(5)]
        speech_frames = [_make_frame(0.15) for _ in range(10)]
        tail_frames = [_make_frame(0.002) for _ in range(20)]

        results = _feed_frames(self.session, lead_frames + speech_frames + tail_frames)
        start_res = next(r for r in results if r.speech_started)
        end_res = next(r for r in results if r.completed_utterance is not None)

        self.assertEqual(len(start_res.preroll_frames), 5)
        total_expected_samples = (5 + 10 + 20) * 480
        self.assertEqual(end_res.completed_utterance.size, total_expected_samples)
        raw = end_res.completed_utterance.tolist()
        self.assertAlmostEqual(raw[0], 0.01, places=3)       # Leading pre-roll intact
        self.assertAlmostEqual(raw[5 * 480], 0.15, places=3) # Speech body intact
        self.assertAlmostEqual(raw[-1], 0.002, places=3)     # Trailing tail intact

        # Verify full utterance feeds cleanly into StreamingAsrEngine
        asr = StreamingAsrEngine(self.config, self.logger)
        mock_rec = MagicMock()
        mock_stream = MagicMock()
        mock_rec.create_stream.return_value = mock_stream
        mock_rec.is_ready.return_value = False
        mock_rec.get_result.return_value = ""
        asr._recognizer = mock_rec
        asr._is_offline_recognizer = False
        asr.start_stream()
        for pf in start_res.preroll_frames:
            asr.accept_chunk(pf)
        for sf in speech_frames:
            asr.accept_chunk(sf)
        mock_rec.is_ready.side_effect = [True, False]
        mock_rec.get_result.return_value = "What is the weather today"
        final_text = asr.finalize_stream()
        self.assertEqual(final_text, "What is the weather today")

    # 6. Short pauses (< min_silence_duration) do NOT split one utterance
    def test_06_short_pause_does_not_terminate_utterance(self) -> None:
        self.session.start_listening()
        frames = (
            [_make_frame(0.12) for _ in range(6)]
            + [_make_frame(0.0) for _ in range(10)]  # 300 ms pause < 600 ms threshold
            + [_make_frame(0.12) for _ in range(6)]
            + [_make_frame(0.0) for _ in range(21)]  # final silence closes utterance
        )
        results = _feed_frames(self.session, frames)
        completed = [r.completed_utterance for r in results if r.completed_utterance is not None]
        starts = [r for r in results if r.speech_started]
        self.assertEqual(len(starts), 1)
        self.assertEqual(len(completed), 1)

    # 7. Short noise bursts (< min_speech_duration) are dropped and emit no utterance
    def test_07_noise_burst_dropped(self) -> None:
        self.session.start_listening()
        frames = (
            [_make_frame(0.15) for _ in range(3)]   # 90 ms click < 120 ms minimum speech duration
            + [_make_frame(0.0) for _ in range(22)]
        )
        results = _feed_frames(self.session, frames)
        completed = [r.completed_utterance for r in results if r.completed_utterance is not None]
        self.assertEqual(len(completed), 0)

    # 8. Pure silence generates zero requests
    def test_08_silence_generates_no_requests(self) -> None:
        self.session.start_listening()
        results = _feed_frames(self.session, [_make_frame(0.0) for _ in range(100)])
        self.assertFalse(any(r.speech_started for r in results))
        self.assertFalse(any(r.completed_utterance is not None for r in results))
        self.assertEqual(self.session.active_utterance_turn_id, 0)

    # 9. Two consecutive spoken requests produce distinct utterance turn IDs and outputs
    def test_09_two_consecutive_requests(self) -> None:
        self.session.start_listening()
        r1 = self._run_utterance(preroll_frames=3, speech_frames=10, silence_frames=22)
        r2 = self._run_utterance(preroll_frames=3, speech_frames=10, silence_frames=22)
        c1 = [r for r in r1 if r.completed_utterance is not None]
        c2 = [r for r in r2 if r.completed_utterance is not None]
        self.assertEqual(len(c1), 1)
        self.assertEqual(len(c2), 1)
        self.assertEqual(c1[0].utterance_turn_id, 1)
        self.assertEqual(c2[0].utterance_turn_id, 2)

    # 10. Multi-turn conversation works seamlessly without restarting the session
    def test_10_multi_turn_conversation_continuity(self) -> None:
        persona = PersonaEngine(self.config)
        emotion = EmotionEstimator(self.config, self.logger)
        memory_db = MemoryDatabase(self.config)
        retriever = MemoryRetriever(self.config, memory_db)
        ctx = ConversationContext(self.config, persona, emotion, memory_db, retriever)

        ctx.record_completed_turn("Hi there", "Hello! What are we working on today?")
        _, _, messages_turn2 = ctx.build_turn_messages("Can you help me debug Python?", use_cloud_budget=True)
        joined = " ".join(m["content"] for m in messages_turn2)
        self.assertIn("Hi there", joined)
        self.assertIn("debug Python", joined)

        # Session stays listening across turns after TTS finishes & cooldown passes
        self.session.start_listening()
        self.session.notify_playback_started("Hello! What are we working on today?")
        self.session.notify_playback_finished()
        self.clock.advance(0.40)
        self.assertTrue(self.session.is_listening_active)
        res = self._run_utterance(preroll_frames=2, speech_frames=10, silence_frames=22)
        self.assertTrue(any(r.completed_utterance is not None for r in res))

    # 11. Echo guard suppresses microphone frames during TTS + cooldown and blocks exact residual echo
    def test_11_echo_guard_blocks_tts_self_recognition(self) -> None:
        self.session.start_listening()
        tts_sentence = "Sure, I have opened Visual Studio Code for you."
        self.session.notify_playback_started(tts_sentence)
        self.assertTrue(self.session.is_echo_guarded)
        self.assertEqual(self.session.status_label, "echo_guard")

        # Loud frames during TTS playback must be suppressed
        during_tts = _feed_frames(self.session, [_make_frame(0.25) for _ in range(15)])
        self.assertTrue(all(r.echo_guarded for r in during_tts))
        self.assertFalse(any(r.speech_started for r in during_tts))

        # Immediately after TTS finishes, cooldown suppresses lingering speaker echo
        self.session.notify_playback_finished()
        self.clock.advance(0.10)  # Inside 350 ms cooldown
        during_cooldown = _feed_frames(self.session, [_make_frame(0.20) for _ in range(10)])
        self.assertTrue(all(r.echo_guarded for r in during_cooldown))
        self.assertFalse(any(r.speech_started for r in during_cooldown))

        # Exact residual TTS echo text is filtered right after cooldown tail
        self.clock.advance(0.30)  # Past 350 ms cooldown
        self.assertEqual(self.session.filter_transcript(tts_sentence), "")
        self.assertEqual(self.session.filter_transcript("..."), "")
        self.assertEqual(self.session.filter_transcript("Thanks, now check RAM usage"), "Thanks, now check RAM usage")
        # Immediate identical duplicate transcript is suppressed
        self.assertEqual(self.session.filter_transcript("Thanks, now check RAM usage"), "")
        # After debounce expires, the user can repeat the phrase intentionally
        self.clock.advance(2.0)
        self.assertEqual(self.session.filter_transcript("Thanks, now check RAM usage"), "Thanks, now check RAM usage")

        # Barge-in must stay disabled when speakers are used (headphone_mode=False)
        triggered: list[Any] = []
        barge = BargeInController(
            self.config,
            speaker_verifier=None,
            logger=self.logger,
            on_barge_in=triggered.append,
        )
        self.assertFalse(self.session.should_allow_barge_in())
        self.assertFalse(barge.process_during_speaking(_make_frame(0.5), vad_is_speech=True, current_playback_rms=0.1))
        self.assertEqual(triggered, [])

    # 12. Unknown/unverified speaker can converse normally without wake word or enrollment
    def test_12_unknown_speaker_can_converse_normally(self) -> None:
        persona = PersonaEngine(self.config)
        emotion = EmotionEstimator(self.config, self.logger)
        memory_db = MemoryDatabase(self.config)
        retriever = MemoryRetriever(self.config, memory_db)
        ctx = ConversationContext(self.config, persona, emotion, memory_db, retriever)

        # Simulate continuous turn metadata with speaker_verified=False
        self.session.start_listening()
        res = self._run_utterance(preroll_frames=2, speech_frames=10, silence_frames=22)
        self.assertTrue(any(r.completed_utterance is not None for r in res))
        decision, _, messages = ctx.build_turn_messages("Tell me a fun fact about space", use_cloud_budget=True)
        self.assertIsNotNone(decision)
        self.assertTrue(len(messages) >= 2)

    # 13. Microphone disconnect handling, stereo->mono downmixing, and sample-rate normalization
    def test_13_mic_disconnect_and_audio_format_normalization(self) -> None:
        statuses: list[tuple[str, str]] = []
        capture = AudioCapture(self.config, self.logger, on_status=lambda s, m: statuses.append((s, m)))
        fake_stream = MagicMock()
        fake_stream.active = False  # Simulate sudden unplug / disconnect
        capture._stream = fake_stream
        self.assertFalse(capture.check_health())
        self.assertEqual(statuses[-1][0], "disconnected")

        # Interleaved stereo -> mono downmix
        stereo = [0.2, 0.6, -0.4, 0.4]
        mono = convert_to_mono_float32(stereo, channels=2)
        self.assertEqual(mono.size, 2)
        self.assertAlmostEqual(mono.tolist()[0], 0.4, places=4)
        self.assertAlmostEqual(mono.tolist()[1], 0.0, places=4)

        # 48 kHz stereo -> 16 kHz mono normalization
        raw_48k_stereo = [0.5] * (480 * 2)  # 10 ms @ 48 kHz stereo
        norm = normalize_frame(
            raw_48k_stereo,
            input_sample_rate=48000,
            target_sample_rate=16000,
            input_channels=2,
            stereo_to_mono=True,
            auto_resample=True,
        )
        self.assertEqual(norm.size, 160)  # 10 ms @ 16 kHz mono

    # 14. ASR failure does not crash or stop continuous listening
    def test_14_asr_failure_recovers_and_continues_listening(self) -> None:
        self.session.start_listening()
        asr = StreamingAsrEngine(self.config, self.logger)
        mock_rec = MagicMock()
        mock_stream = MagicMock()
        mock_rec.create_stream.return_value = mock_stream
        asr._recognizer = mock_rec
        asr._is_offline_recognizer = False

        # First utterance raises inside finalize_stream -> caught gracefully, stream reset, returns ""
        mock_rec.is_ready.side_effect = RuntimeError("Simulated ONNX decode error")
        asr.start_stream()
        asr._streamed_frame_count = 1
        result_on_error = asr.finalize_stream()
        self.assertEqual(result_on_error, "")
        self.assertIsNone(asr._active_stream)

        # Session stays active and handles next utterance normally
        self.assertTrue(self.session.is_listening_active)
        res = self._run_utterance(preroll_frames=2, speech_frames=10, silence_frames=22)
        self.assertTrue(any(r.completed_utterance is not None for r in res))

    # 15. Pause, Resume, and Stop controls suppress frames cleanly
    def test_15_pause_resume_and_stop_controls(self) -> None:
        self.session.start_listening()
        self.session.pause_listening()
        self.assertEqual(self.session.status_label, "paused")
        self.assertFalse(self.session.is_listening_active)

        paused_res = _feed_frames(self.session, [_make_frame(0.20) for _ in range(15)])
        self.assertFalse(any(r.speech_started for r in paused_res))

        self.session.resume_listening()
        self.assertEqual(self.session.status_label, "listening")
        self.assertTrue(self.session.is_listening_active)
        resumed_res = self._run_utterance(preroll_frames=2, speech_frames=10, silence_frames=22)
        self.assertTrue(any(r.completed_utterance is not None for r in resumed_res))

        self.session.stop_listening()
        self.assertEqual(self.session.status_label, "stopped")
        self.assertFalse(self.session.is_listening_active)
        stopped_res = _feed_frames(self.session, [_make_frame(0.20) for _ in range(15)])
        self.assertFalse(any(r.speech_started for r in stopped_res))

    # 16. WhatsApp send stays protected: unverified voice "yes" & keyboard blocked, explicit GUI confirm button succeeds
    def test_16_whatsapp_send_still_requires_trusted_confirmation(self) -> None:
        page = _FakeWhatsAppPage()
        page.contacts = [{"display_name": "Arun Kumar", "subtitle": ""}]
        fake_pw = _FakePlaywright(lambda: _FakeContext(page))
        browser = BrowserManager(
            self.config,
            logger=self.logger,
            playwright_factory=lambda: fake_pw,
            edge_detector=lambda _cfg: r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        )
        automator = WhatsAppAutomator(
            self.config,
            browser,
            logger=self.logger,
            journal_path=Path(self.temp_dir.name) / "wa_journal.json",
            settle_scale=0.0,
        )
        set_browser_services_for_testing(browser, automator)
        audit = AutomationAuditLogger(self.config)
        registry = ToolRegistry(self.config, audit)
        # Even if user sets require_speaker_verification=False for casual apps, WhatsApp stays protected
        registry.require_speaker = False
        self.assertTrue(registry.require_speaker_for_whatsapp_send)

        try:
            prop = registry.build_proposal(
                "whatsapp_prepare_message",
                {"recipient": "Arun Kumar", "message": "I am on my way"},
            )
            ok_stage, stage_msg = registry.stage_or_execute(prop, speaker_verified=False)
            self.assertFalse(ok_stage)  # Staged awaiting confirmation — NOT sent yet
            self.assertTrue(registry.has_pending_confirmation)
            self.assertEqual(page.outgoing_messages, [])
            self.assertIn("Arun Kumar", stage_msg)

            # Unverified voice saying "yes" MUST be blocked and preserve pending proposal
            ok_unv, msg_unv = registry.handle_confirmation_reply(
                "Yes, send it.", speaker_verified=False, input_source="voice"
            )
            self.assertFalse(ok_unv)
            self.assertEqual(page.outgoing_messages, [])
            self.assertIn("confirm", msg_unv.lower())
            self.assertTrue(registry.has_pending_confirmation)

            # Explicit GUI Confirm / Send button click on that intact draft MUST succeed
            ok_btn, _ = registry.handle_confirmation_reply(
                "yes", speaker_verified=False, input_source="gui_confirm_bar"
            )
            self.assertTrue(ok_btn)
            self.assertEqual(len(page.outgoing_messages), 1)
            self.assertEqual(page.outgoing_messages[0], "I am on my way")

            # On a new draft, plain keyboard input MUST be blocked and must NOT send
            prop2 = registry.build_proposal(
                "whatsapp_prepare_message",
                {"recipient": "Arun Kumar", "message": "Keyboard bypass attempt"},
            )
            registry.stage_or_execute(prop2, speaker_verified=False)
            ok_kb, _ = registry.handle_confirmation_reply(
                "Yes, send it.", speaker_verified=False, input_source="gui_keyboard"
            )
            self.assertFalse(ok_kb)
            self.assertEqual(len(page.outgoing_messages), 1)
        finally:
            browser.shutdown()

    # 17. Zero wake-word requirement anywhere in runtime code or configuration
    def test_17_no_wake_word_requirement_in_runtime_pipeline(self) -> None:
        root = self.config.project_root
        self.assertFalse((root / "lax" / "audio" / "wakeword.py").exists())
        self.assertFalse(hasattr(EventType, "WAKE_DETECTED"))
        self.assertFalse(hasattr(LaxState, "WAKE"))

        sm = StateMachine()
        self.assertTrue(sm.transition(LaxState.LISTENING))
        self.assertTrue(sm.transition(LaxState.THINKING))
        self.assertTrue(sm.transition(LaxState.SPEAKING))
        self.assertTrue(sm.transition(LaxState.LISTENING))
        self.assertTrue(sm.transition(LaxState.PAUSED))
        self.assertTrue(sm.transition(LaxState.LISTENING))

        config_raw = (root / "lax" / "config.toml").read_text(encoding="utf-8")
        main_raw = (root / "lax" / "main.py").read_text(encoding="utf-8")
        self.assertNotIn("[wakeword]", config_raw)
        self.assertNotIn("wake_phrase", config_raw)
        self.assertNotIn("wakeword", main_raw.lower())
        self.assertNotIn("strip_leading_wake_phrase", main_raw)

    # Extra safeguard: max_utterance_duration forces clean endpointing
    def test_max_utterance_duration_caps_continuous_speech(self) -> None:
        self.session.start_listening()
        # 120 frames * 30 ms = 3.6 s > max_utterance_duration (3.0 s)
        results = _feed_frames(self.session, [_make_frame(0.15) for _ in range(120)])
        completed = [r.completed_utterance for r in results if r.completed_utterance is not None]
        self.assertGreaterEqual(len(completed), 1)
        self.assertLessEqual(completed[0].size, int(3.0 * 16000) + 480)


if __name__ == "__main__":
    unittest.main()
