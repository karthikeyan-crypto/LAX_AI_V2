"""LAX Full Multiprocessing Integration & Continuous Voice Interaction Entrypoint.

Coordinates 3 child processes (`LAX-Audio`, `LAX-Speech`, `LAX-Brain`) plus the main GUI process
connected via multiprocessing queues:
1. LAX-Audio  (explicit mic capture with stereo->mono & resampling, Silero VAD with pre-roll,
               half-duplex TTS echo guard + cooldown, optional headphone barge-in, persistent playback)
2. LAX-Speech (offline ASR via faster-whisper or sherpa-onnx with error recovery, in-process TTS)
3. LAX-Brain  (threaded cloud/local LLM turn worker, turn-tagged sentence accounting, background idle
               consolidation, persona, emotion, SQLite FTS5 memory, confirmation-gated automation)
4. Main GUI   (Tkinter desktop window + listening/privacy controls + VAD meter + live captions + avatar)

No wake-word detection is used anywhere in the runtime pipeline. Anyone can speak naturally while
listening mode is active; sensitive actions such as WhatsApp sending still require verified voice
or explicit trusted local GUI confirmation.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import sys
import threading
import time
from pathlib import Path

from lax.core.config import LaxConfig
from lax.core.ipc import EventType, IpcBus, IpcMessage, build_audio_payload
from lax.core.logging import setup_logger
from lax.core.state_machine import LaxState, StateMachine


def run_audio_process(config_path: Path, bus: IpcBus) -> None:
    """Dedicated Audio Process: manages continuous VAD listening, echo protection, and TTS playback."""
    from lax.audio import np
    from lax.audio.barge_in import BargeInController
    from lax.audio.capture import AudioCapture
    from lax.audio.continuous import ContinuousVoiceSession
    from lax.audio.playback import AudioPlayback
    from lax.audio.vad import VoiceActivityDetector

    config = LaxConfig(config_path)
    logger = setup_logger("audio", config)
    logger.info("Audio process started (PID=%d, continuous wake-word-free mode).", os.getpid())

    def emit_mic_status(status: str, message: str = "") -> None:
        bus.safe_put(
            bus.gui_queue,
            IpcMessage(
                event=EventType.MIC_STATUS,
                source="audio",
                payload={"status": status, "message": message},
            ),
        )

    capture = AudioCapture(config, logger, on_status=emit_mic_status)
    vad = VoiceActivityDetector(config, logger)
    session = ContinuousVoiceSession(config, vad, logger)

    # Speaker verifier is optional and NEVER blocks normal conversation
    speaker = None
    if bool(config.get("speaker", "enabled", False)):
        from lax.audio.speaker import SpeakerVerifier

        speaker = SpeakerVerifier(config, logger)

    latest_playback_rms: float = 0.0
    idle_poll_s: float = max(0.01, float(config.get("app", "idle_poll_ms", 25)) / 1000.0)
    sample_rate: int = int(config.get("audio", "sample_rate", 16000))
    channels: int = int(config.get("audio", "channels", 1))
    mic_reconnect_interval_s: float = max(0.5, float(config.get("audio", "mic_reconnect_interval_s", 2.0)))
    last_mic_level_emit: float = 0.0
    last_reconnect_attempt: float = 0.0

    def on_loudness(rms: float) -> None:
        nonlocal latest_playback_rms
        latest_playback_rms = rms
        bus.safe_put(
            bus.gui_queue,
            IpcMessage(event=EventType.PLAYBACK_LOUDNESS, source="audio", payload={"rms": rms}),
        )

    def on_playback_state(is_playing: bool) -> None:
        if is_playing:
            session.notify_playback_started()
            capture.clear_buffer()
            bus.safe_put(bus.speech_queue, IpcMessage(event=EventType.VAD_SPEECH_END, source="audio", payload={"echo_guard": True}))
            if session.session_enabled and not session.paused:
                emit_mic_status("echo_guard", "Speaking (microphone paused to prevent echo)")
            bus.safe_put(bus.brain_queue, IpcMessage(event=EventType.PLAYBACK_STARTED, source="audio"))
        else:
            session.notify_playback_finished()
            capture.clear_buffer()
            bus.safe_put(bus.brain_queue, IpcMessage(event=EventType.PLAYBACK_FINISHED, source="audio"))

    def on_sentence_done(turn_id: int) -> None:
        bus.safe_put(
            bus.brain_queue,
            IpcMessage(event=EventType.SENTENCE_PLAYED, source="audio", payload={"turn_id": turn_id}),
        )

    playback = AudioPlayback(
        config,
        logger,
        on_loudness=on_loudness,
        on_state_change=on_playback_state,
        on_sentence_done=on_sentence_done,
    )

    def on_barge_in_triggered(interrupt_pcm: np.ndarray) -> None:
        playback.stop_and_clear()
        session.notify_playback_finished()
        session._echo_cooldown_until = 0.0  # Immediate listening on explicit headphone barge-in
        bus.drain_queue(bus.speech_queue)
        msg = IpcMessage(event=EventType.BARGE_IN_TRIGGERED, source="audio")
        bus.safe_put(bus.speech_queue, msg)
        bus.safe_put(bus.brain_queue, msg)

    barge_in = BargeInController(config, speaker, logger, on_barge_in=on_barge_in_triggered)

    # Privacy guarantee: only auto-open mic if explicitly configured AND required models exist
    if session.session_enabled:
        allow_missing = bool(config.get("audio", "allow_start_without_models", False))
        if not allow_missing:
            from lax.scripts.setup_models import (
                check_required_local_models,
                format_missing_models_message,
            )

            models_ok, model_entries = check_required_local_models(config)
            if not models_ok:
                err_msg = format_missing_models_message(model_entries)
                logger.error(err_msg)
                session.stop_listening()
                emit_mic_status("error", err_msg)
            else:
                capture.start()
        else:
            capture.start()
    else:
        emit_mic_status("stopped", "Click 'Start Listening' to enable microphone capture.")

    try:
        while not bus.shutdown_event.is_set():
            # 1. Process incoming control / TTS messages
            while True:
                msg = bus.safe_get(bus.audio_queue, timeout=0.0)
                if msg is None:
                    break
                if msg.event == EventType.LISTENING_CONTROL:
                    action = str(msg.payload.get("action", "")).strip().lower()
                    if action == "start":
                        allow_missing = bool(config.get("audio", "allow_start_without_models", False))
                        if not allow_missing:
                            from lax.scripts.setup_models import (
                                check_required_local_models,
                                format_missing_models_message,
                            )

                            models_ok, model_entries = check_required_local_models(config)
                            if not models_ok:
                                err_msg = format_missing_models_message(model_entries)
                                logger.error(err_msg)
                                session.stop_listening()
                                emit_mic_status("error", err_msg)
                                continue
                        session.start_listening()
                        barge_in.reset()
                        started = capture.start()
                        if not started:
                            session.stop_listening()
                        else:
                            emit_mic_status(session.status_label, "")
                    elif action == "pause":
                        session.pause_listening()
                        barge_in.reset()
                        capture.pause()
                        bus.safe_put(bus.speech_queue, IpcMessage(event=EventType.VAD_SPEECH_END, source="audio"))
                        emit_mic_status("paused", "")
                    elif action == "resume":
                        session.resume_listening()
                        barge_in.reset()
                        resumed = capture.resume()
                        if resumed:
                            emit_mic_status(session.status_label, "")
                        else:
                            emit_mic_status("disconnected", capture.last_error or "Microphone unavailable")
                    elif action == "stop":
                        session.stop_listening()
                        barge_in.reset()
                        capture.stop()
                        bus.safe_put(bus.speech_queue, IpcMessage(event=EventType.VAD_SPEECH_END, source="audio"))
                        emit_mic_status("stopped", "")
                elif msg.event == EventType.STATE_CHANGE:
                    new_state = LaxState(msg.payload.get("state", "IDLE"))
                    if new_state == LaxState.IDLE and not session.session_enabled:
                        vad.reset()
                        barge_in.reset()
                    elif new_state == LaxState.PAUSED:
                        session.pause_listening()
                        barge_in.reset()
                    elif new_state == LaxState.LISTENING and session.session_enabled and not session.paused:
                        if not session.is_echo_guarded:
                            emit_mic_status(session.status_label, "")
                elif msg.event == EventType.TTS_AUDIO_CHUNK:
                    pcm_bytes = msg.payload.get("pcm_bytes", b"")
                    chunk_turn_id = int(msg.payload.get("turn_id", 0))
                    chunk_sr = int(msg.payload.get("sample_rate", playback.sample_rate))
                    chunk_ch = int(msg.payload.get("channels", 1))
                    if pcm_bytes:
                        pcm_arr = np.frombuffer(pcm_bytes, dtype=np.float32)
                        playback.enqueue_pcm(
                            chunk_turn_id,
                            pcm_arr,
                            sample_rate=chunk_sr,
                            channels=chunk_ch,
                        )
                elif msg.event == EventType.TTS_STOP_CLEAR:
                    new_tid = msg.payload.get("turn_id")
                    playback.stop_and_clear(new_turn_id=int(new_tid) if new_tid is not None else None)
                elif msg.event == EventType.BARGE_IN_TRIGGERED:
                    playback.stop_and_clear()
                    barge_in.reset()
                elif msg.event == EventType.SETTINGS_UPDATED:
                    if "mic_muted" in msg.payload:
                        muted = bool(msg.payload.get("mic_muted", False))
                        capture.muted = muted
                        session.muted = muted
                        if muted:
                            capture.clear_buffer()
                            vad.reset()
                        emit_mic_status(session.status_label, "")
                    if "headphone_mode" in msg.payload:
                        hp = bool(msg.payload.get("headphone_mode", False))
                        barge_in.headphone_mode = hp
                        session.headphone_mode = hp
                    if "barge_in_enabled" in msg.payload:
                        bi = bool(msg.payload.get("barge_in_enabled", False))
                        barge_in.enabled = bi
                        session.barge_in_enabled = bi

            now = time.monotonic()

            # 2. Monitor microphone health and recover cleanly after disconnect when listening is active
            if session.session_enabled and not session.paused:
                if not capture.check_health():
                    if now - last_reconnect_attempt >= mic_reconnect_interval_s:
                        last_reconnect_attempt = now
                        emit_mic_status("reconnecting", "Microphone disconnected; attempting reconnect...")
                        if capture.start():
                            emit_mic_status(session.status_label, "Microphone reconnected.")
                    time.sleep(idle_poll_s)
                    continue

            # 3. Read next microphone frame
            frame = capture.read_frame(timeout=idle_poll_s)
            if frame is None:
                continue

            # Optional headphone-only barge-in check while TTS is playing
            if session.is_speaking_tts and session.should_allow_barge_in():
                is_sp, _ = vad.process_frame(frame)
                barge_in.process_during_speaking(frame, is_sp, latest_playback_rms)
                continue

            step = session.process_frame(frame)

            if step.cooldown_just_ended and session.session_enabled and not session.paused:
                capture.clear_buffer()
                emit_mic_status(session.status_label, "")

            if now - last_mic_level_emit >= 0.10:
                last_mic_level_emit = now
                bus.safe_put(
                    bus.gui_queue,
                    IpcMessage(
                        event=EventType.MIC_LEVEL,
                        source="audio",
                        payload={
                            "rms": step.mic_rms,
                            "speech_active": step.speech_active,
                            "echo_guarded": step.echo_guarded,
                            "status": session.status_label,
                        },
                    ),
                )

            if step.speech_started:
                bus.safe_put(
                    bus.speech_queue,
                    IpcMessage(
                        event=EventType.VAD_SPEECH_START,
                        source="audio",
                        payload=build_audio_payload(
                            pcm_bytes=b"",
                            sample_rate=sample_rate,
                            channels=channels,
                            turn_id=step.utterance_turn_id,
                        ),
                    ),
                )
                # Forward pre-roll frames first so leading words/syllables are never cut off
                for pre_frame in step.preroll_frames:
                    bus.safe_put(
                        bus.speech_queue,
                        IpcMessage(
                            event=EventType.AUDIO_SPEECH_FRAME,
                            source="audio",
                            payload=build_audio_payload(
                                pcm_bytes=pre_frame.tobytes(),
                                sample_rate=sample_rate,
                                channels=channels,
                                turn_id=step.utterance_turn_id,
                            ),
                        ),
                    )

            if step.speech_frame is not None:
                bus.safe_put(
                    bus.speech_queue,
                    IpcMessage(
                        event=EventType.AUDIO_SPEECH_FRAME,
                        source="audio",
                        payload=build_audio_payload(
                            pcm_bytes=step.speech_frame.tobytes(),
                            sample_rate=sample_rate,
                            channels=channels,
                            turn_id=step.utterance_turn_id,
                        ),
                    ),
                )

            if step.noise_dropped:
                bus.safe_put(
                    bus.speech_queue,
                    IpcMessage(event=EventType.VAD_SPEECH_END, source="audio", payload={"noise": True}),
                )

            if step.completed_utterance is not None:
                completed_utt = step.completed_utterance
                duration_s = float(completed_utt.size) / max(1, sample_rate)
                logger.info(
                    "Speech utterance captured: duration=%.2fs, turn_id=%d",
                    duration_s,
                    step.utterance_turn_id,
                )
                # Optional speaker metadata ONLY — unknown speakers are NEVER blocked from normal conversation
                verified = False
                score = 0.0
                if speaker is not None and speaker.embedding_path.is_file():
                    try:
                        verified, score = speaker.verify_utterance(completed_utt)
                    except Exception as exc:
                        logger.debug("Optional speaker check skipped: %s", exc)

                bus.safe_put(
                    bus.speech_queue,
                    IpcMessage(
                        event=EventType.AUDIO_UTTERANCE_READY,
                        source="audio",
                        payload=build_audio_payload(
                            pcm_bytes=completed_utt.tobytes(),
                            sample_rate=sample_rate,
                            channels=channels,
                            turn_id=step.utterance_turn_id,
                            speaker_verified=verified,
                            cosine_score=score,
                        ),
                    ),
                )

    finally:
        capture.stop()
        playback.shutdown()
        logger.info("Audio process stopped.")


def run_speech_process(config_path: Path, bus: IpcBus) -> None:
    """Dedicated Speech Process: local ASR (no wake phrase) and in-process TTS."""
    from lax.audio import np
    from lax.audio.asr import StreamingAsr
    from lax.audio.tts import PiperTtsEngine

    config = LaxConfig(config_path)
    logger = setup_logger("speech", config)
    logger.info("Speech process started (PID=%d).", os.getpid())

    idle_poll_s: float = max(0.01, float(config.get("app", "idle_poll_ms", 25)) / 1000.0)
    asr = StreamingAsr(config, logger)
    tts = PiperTtsEngine(config, logger)

    def emit_partial(partial_text: str) -> None:
        cleaned_p = str(partial_text or "").strip()
        if cleaned_p:
            bus.safe_put(
                bus.gui_queue,
                IpcMessage(event=EventType.ASR_PARTIAL_TEXT, source="speech", payload={"text": cleaned_p}),
            )

    while not bus.shutdown_event.is_set():
        msg = bus.safe_get(bus.speech_queue, timeout=idle_poll_s)
        if msg is None:
            continue

        if msg.event == EventType.BARGE_IN_TRIGGERED:
            asr.reset_stream()
            bus.drain_queue(bus.speech_queue)
            continue

        if msg.event in (EventType.SPEAKER_REJECTED, EventType.VAD_SPEECH_END):
            asr.reset_stream()
            continue

        if msg.event == EventType.VAD_SPEECH_START:
            turn_id = int(msg.payload.get("turn_id", 0))
            try:
                asr.start_stream(turn_id=turn_id)
            except Exception as exc:
                logger.warning("ASR start_stream error (continuing to listen): %s", exc)
                asr.reset_stream()
            continue

        if msg.event == EventType.AUDIO_SPEECH_FRAME:
            pcm_bytes: bytes = msg.payload.get("pcm_bytes", b"")
            sr: int = int(msg.payload.get("sample_rate", asr.sample_rate))
            if pcm_bytes:
                try:
                    pcm_frame = np.frombuffer(pcm_bytes, dtype=np.float32)
                    asr.accept_chunk(pcm_frame, sample_rate=sr, on_partial=emit_partial)
                except Exception as exc:
                    logger.warning("ASR chunk error (ignored): %s", exc)
            continue

        if msg.event == EventType.AUDIO_UTTERANCE_READY:
            pcm_bytes = msg.payload.get("pcm_bytes", b"")
            verified: bool = bool(msg.payload.get("speaker_verified", False))
            sr = int(msg.payload.get("sample_rate", asr.sample_rate))
            turn_id = int(msg.payload.get("turn_id", 0))
            if not pcm_bytes:
                asr.reset_stream()
                continue

            try:
                pcm = np.frombuffer(pcm_bytes, dtype=np.float32)
                raw_transcript = asr.finalize_stream(final_utterance=pcm, sample_rate=sr, on_partial=emit_partial)
            except Exception as exc:
                logger.warning("ASR finalize error (recovering to keep listening): %s", exc)
                asr.reset_stream()
                bus.safe_put(
                    bus.brain_queue,
                    IpcMessage(event=EventType.VAD_SPEECH_END, source="speech", payload={"asr_error": True}),
                )
                continue

            transcript = " ".join(str(raw_transcript or "").strip().split())
            if not transcript or not any(ch.isalnum() for ch in transcript):
                bus.safe_put(
                    bus.brain_queue,
                    IpcMessage(event=EventType.VAD_SPEECH_END, source="speech", payload={"empty": True}),
                )
                continue

            bus.safe_put(
                bus.gui_queue,
                IpcMessage(event=EventType.ASR_FINAL_TEXT, source="speech", payload={"text": transcript}),
            )
            bus.safe_put(
                bus.brain_queue,
                IpcMessage(
                    event=EventType.ASR_FINAL_TEXT,
                    source="speech",
                    payload=build_audio_payload(
                        pcm_bytes=pcm_bytes,
                        sample_rate=sr,
                        channels=int(msg.payload.get("channels", 1)),
                        turn_id=turn_id,
                        text=transcript,
                        speaker_verified=verified,
                    ),
                ),
            )

        elif msg.event == EventType.TTS_SYNTHESIZE:
            sentence = str(msg.payload.get("sentence", "")).strip()
            turn_id = int(msg.payload.get("turn_id", 0))
            if not sentence:
                bus.safe_put(
                    bus.brain_queue,
                    IpcMessage(event=EventType.SENTENCE_PLAYED, source="speech", payload={"turn_id": turn_id}),
                )
                continue
            try:
                pcm_out, actual_sr = tts.synthesize_sentence_with_rate(sentence)
            except Exception as exc:
                logger.warning("TTS synthesis error: %s", exc)
                bus.safe_put(
                    bus.brain_queue,
                    IpcMessage(event=EventType.SENTENCE_PLAYED, source="speech", payload={"turn_id": turn_id}),
                )
                continue
            if pcm_out.size > 0:
                bus.safe_put(
                    bus.audio_queue,
                    IpcMessage(
                        event=EventType.TTS_AUDIO_CHUNK,
                        source="speech",
                        payload=build_audio_payload(
                            pcm_bytes=pcm_out.tobytes(),
                            sample_rate=actual_sr,
                            channels=1,
                            turn_id=turn_id,
                        ),
                    ),
                )
            else:
                bus.safe_put(
                    bus.brain_queue,
                    IpcMessage(event=EventType.SENTENCE_PLAYED, source="speech", payload={"turn_id": turn_id}),
                )

    logger.info("Speech process stopped.")


def run_brain_process(config_path: Path, bus: IpcBus, root_pid: int) -> None:
    """Dedicated Brain Process: handles continuous turns, context, memory, and protected automation."""
    from lax.audio import np
    from lax.automation.audit import AutomationAuditLogger
    from lax.automation.registry import ToolRegistry
    from lax.automation.tools.whatsapp_tools import reconcile_whatsapp_unresolved, shutdown_browser_services
    from lax.brain.agent import AgentOrchestrator
    from lax.brain.context import ConversationContext
    from lax.brain.emotion import EmotionEstimator
    from lax.brain.llm_client import LlamaServerClient
    from lax.brain.persona import PersonaEngine
    from lax.memory.consolidation import MemoryConsolidator
    from lax.memory.db import MemoryDatabase
    from lax.memory.retrieval import MemoryRetriever

    config = LaxConfig(config_path)
    logger = setup_logger("brain", config)
    logger.info("Brain process started (PID=%d).", os.getpid())

    fsm_lock = threading.Lock()
    listening_session_active: bool = bool(config.get("audio", "auto_start_listening", False))
    listening_paused: bool = False

    def on_state_transition(evt: object) -> None:
        bus.broadcast_state("brain", fsm.state.value)

    fsm = StateMachine(on_change=on_state_transition)

    def safe_transition(target: LaxState, reason: str = "") -> None:
        with fsm_lock:
            try:
                fsm.transition(target, reason)
            except Exception as exc:
                logger.warning("State transition notice (%s -> %s): %s", fsm.state.value, target.value, exc)

    if listening_session_active:
        safe_transition(LaxState.LISTENING, "Auto-start continuous listening enabled")

    llm_client = LlamaServerClient(config, logger)
    llm_client.start_server()

    persona = PersonaEngine(config)
    emotion_estimator = EmotionEstimator(config)
    memory_db = MemoryDatabase(config)
    memory_retriever = MemoryRetriever(config, memory_db)
    memory_consolidator = MemoryConsolidator(memory_db, memory_retriever, llm_client, logger)
    context = ConversationContext(config, persona, emotion_estimator, memory_db, memory_retriever)
    audit_logger = AutomationAuditLogger(config)
    tool_registry = ToolRegistry(config, audit_logger)
    agent_orchestrator = AgentOrchestrator(config, tool_registry, llm_client, context, logger)

    # Surface unresolved prior WhatsApp send attempts WITHOUT auto-retrying
    try:
        unresolved_wa = reconcile_whatsapp_unresolved(config)
        if unresolved_wa:
            logger.warning(
                "Found %d unresolved WhatsApp send record(s) from a previous session; automatic retry is disabled.",
                len(unresolved_wa),
            )
    except Exception as exc:
        logger.debug("Skipping WhatsApp journal reconciliation check: %s", exc)

    turn_generation_active = threading.Event()
    consolidation_active = threading.Event()
    turn_worker: threading.Thread | None = None

    sentence_lock = threading.Lock()
    current_turn_id: int = 0
    sentences_emitted: int = 0
    sentences_played: int = 0

    idle_poll_s: float = max(0.01, float(config.get("app", "idle_poll_ms", 25)) / 1000.0)
    last_ram_check = 0.0
    last_consolidation_check = time.monotonic()
    consolidation_interval_s = float(config.get("memory", "consolidation_idle_seconds", 180))
    brain_speaking_watchdog_s: float = float(config.get("app", "speaking_watchdog_s", 35.0))
    last_accepted_text: str = ""
    last_accepted_at: float = 0.0
    dup_debounce_s: float = max(0.5, float(config.get("audio", "duplicate_utterance_debounce_s", 1.5)))

    def start_new_turn() -> int:
        nonlocal current_turn_id, sentences_emitted, sentences_played
        with sentence_lock:
            current_turn_id += 1
            sentences_emitted = 0
            sentences_played = 0
            tid = current_turn_id
        bus.safe_put(
            bus.audio_queue,
            IpcMessage(event=EventType.TTS_STOP_CLEAR, source="brain", payload={"turn_id": tid}),
        )
        return tid

    def emit_assistant_sentence(sentence: str, turn_id: int) -> None:
        nonlocal sentences_emitted
        with sentence_lock:
            if turn_id != current_turn_id:
                return
            sentences_emitted += 1
        bus.safe_put(
            bus.gui_queue,
            IpcMessage(
                event=EventType.LLM_SENTENCE_READY,
                source="brain",
                payload={"sentence": sentence, "turn_id": turn_id},
            ),
        )
        bus.safe_put(
            bus.speech_queue,
            IpcMessage(
                event=EventType.TTS_SYNTHESIZE,
                source="brain",
                payload={"sentence": sentence, "turn_id": turn_id},
            ),
        )

    def check_speaking_complete() -> bool:
        with sentence_lock:
            return not turn_generation_active.is_set() and sentences_played >= sentences_emitted

    def transition_after_speaking_done(reason: str) -> None:
        """Automatically resume continuous listening after TTS finishes unless stopped/paused."""
        if listening_paused:
            safe_transition(LaxState.PAUSED, reason)
        elif listening_session_active or tool_registry.has_pending_interaction:
            safe_transition(LaxState.LISTENING, f"{reason} (resumed continuous listening)")
        else:
            safe_transition(LaxState.IDLE, reason)

    def run_consolidation_background() -> None:
        consolidation_active.set()
        try:
            if memory_consolidator.run_idle_consolidation() > 0:
                bus.safe_put(bus.gui_queue, IpcMessage(event=EventType.MEMORY_UPDATED, source="brain"))
        except Exception as exc:
            logger.warning("Background idle consolidation error: %s", exc)
        finally:
            consolidation_active.clear()

    def emit_agent_progress(step_text: str) -> None:
        bus.safe_put(
            bus.gui_queue,
            IpcMessage(event=EventType.AGENT_PROGRESS, source="brain", payload={"status": step_text}),
        )

    def emit_confirm_modal(prompt_text: str, verified_state: bool = False) -> None:
        bus.safe_put(
            bus.gui_queue,
            IpcMessage(
                event=EventType.AUTOMATION_CONFIRM_REQUEST,
                source="brain",
                payload={
                    "prompt": prompt_text,
                    "speaker_verified": verified_state,
                    "operation_id": tool_registry.pending_operation_id,
                },
            ),
        )

    def handle_local_whatsapp_attachment(path: str, recipient: str, caption: str, turn_id: int) -> None:
        """Handle picker-selected file data locally without adding it to LLM or conversation-memory context."""
        turn_generation_active.set()
        try:
            safe_transition(LaxState.THINKING, "Preparing a local WhatsApp attachment")
            if tool_registry.has_pending_interaction:
                reply_msg = "Finish or cancel the current WhatsApp action before preparing another attachment."
            else:
                _, reply_msg = tool_registry.prepare_local_whatsapp_attachment(
                    path=path,
                    recipient=recipient,
                    caption=caption,
                )
                if tool_registry.has_pending_confirmation:
                    emit_confirm_modal(reply_msg, False)
            safe_transition(LaxState.SPEAKING, "Reporting local WhatsApp attachment status")
            emit_assistant_sentence(reply_msg, turn_id)
        except Exception as exc:
            logger.error("Local WhatsApp attachment preparation failed (%s).", type(exc).__name__)
            safe_transition(LaxState.SPEAKING, "Reporting local WhatsApp attachment failure")
            emit_assistant_sentence(
                "I couldn't prepare that WhatsApp attachment. Nothing was sent; please try again.",
                turn_id,
            )
        finally:
            turn_generation_active.clear()
            if check_speaking_complete() and fsm.state == LaxState.SPEAKING:
                transition_after_speaking_done("Local WhatsApp attachment response finished")

    def handle_user_turn_worker(
        user_text: str,
        speaker_verified: bool,
        pcm_bytes: bytes,
        turn_id: int,
        input_source: str = "voice",
        operation_id: str | None = None,
    ) -> None:
        """Execute a single conversational or protected automation turn."""
        turn_generation_active.set()
        try:
            cleaned = " ".join(user_text.strip().split())
            if not cleaned:
                transition_after_speaking_done("Empty user turn")
                return

            safe_transition(LaxState.THINKING, "Processing user turn")

            # 1. Check pending risky automation confirmation or multi-turn WhatsApp flow first
            if tool_registry.has_pending_interaction:
                was_private_wa = tool_registry.has_pending_whatsapp_flow
                conf_res = agent_orchestrator.resume_after_confirmation(
                    cleaned,
                    speaker_verified=speaker_verified,
                    input_source=input_source,
                    expected_operation_id=operation_id or None,
                    on_progress=emit_agent_progress,
                    on_confirm_needed=lambda p: emit_confirm_modal(p, speaker_verified),
                )
                if conf_res is not None:
                    _, reply_msg = conf_res
                    if not tool_registry.has_pending_confirmation:
                        bus.safe_put(
                            bus.gui_queue,
                            IpcMessage(event=EventType.AUTOMATION_CONFIRM_CLEAR, source="brain"),
                        )
                    safe_transition(LaxState.SPEAKING, "Speaking confirmation outcome")
                    emit_assistant_sentence(reply_msg, turn_id)
                    context.record_completed_turn(
                        cleaned,
                        reply_msg,
                        emotion_name="neutral",
                        is_private=was_private_wa or tool_registry.has_pending_whatsapp_flow,
                    )
                    return

            # 2. Check voice memory deletion ("forget that")
            forget_reply = memory_consolidator.check_voice_forget_command(cleaned)
            if forget_reply is not None:
                bus.safe_put(bus.gui_queue, IpcMessage(event=EventType.MEMORY_UPDATED, source="brain"))
                safe_transition(LaxState.SPEAKING, "Speaking memory deletion confirmation")
                emit_assistant_sentence(forget_reply, turn_id)
                return

            # 3. Check multi-step agent plan (protected tools still enforce confirmation & security policy)
            planned_proposals = agent_orchestrator.plan_steps(cleaned)
            if planned_proposals:
                is_private_plan = any(p.tool_name.startswith("whatsapp_") for p in planned_proposals)
                _, reply_msg = agent_orchestrator.execute_plan(
                    goal=cleaned,
                    proposals=planned_proposals,
                    speaker_verified=speaker_verified,
                    on_progress=emit_agent_progress,
                    on_confirm_needed=lambda p: emit_confirm_modal(p, speaker_verified),
                )
                safe_transition(LaxState.SPEAKING, "Speaking multi-step agent outcome")
                emit_assistant_sentence(reply_msg, turn_id)
                context.record_completed_turn(
                    cleaned,
                    reply_msg,
                    emotion_name="neutral",
                    is_private=is_private_plan or tool_registry.has_pending_whatsapp_flow,
                )
                return

            # 4. Normal conversation (open to ANY speaker — no voiceprint rejection!)
            audio_arr = np.frombuffer(pcm_bytes, dtype=np.float32) if pcm_bytes else None
            use_cloud = llm_client.is_cloud_healthy()

            # Save non-distress facts before building the prompt so they are usable in this turn too.
            if not persona.is_distress_message(cleaned):
                if memory_consolidator.extract_immediate_facts(cleaned) > 0:
                    bus.safe_put(bus.gui_queue, IpcMessage(event=EventType.MEMORY_UPDATED, source="brain"))

            decision, emotion_sig, messages = context.build_turn_messages(
                cleaned,
                audio_pcm=audio_arr,
                use_cloud_budget=use_cloud,
            )

            bus.safe_put(
                bus.gui_queue,
                IpcMessage(
                    event=EventType.AVATAR_EXPRESSION,
                    source="brain",
                    payload={
                        "expression": decision.avatar_expression,
                        "mood": decision.mood.value,
                        "emotion": emotion_sig.dominant,
                        "nuance": decision.emotion_nuance,
                        "situation": decision.situation,
                    },
                ),
            )

            # 6. Speak fixed template or stream sentences from hybrid Cloud/Local LLM client
            safe_transition(LaxState.SPEAKING, "Streaming LAX response")
            collected_sentences: list[str] = []

            if decision.fixed_reply is not None:
                collected_sentences.append(decision.fixed_reply)
                emit_assistant_sentence(decision.fixed_reply, turn_id)
            elif llm_client.is_healthy():
                for sentence in llm_client.stream_chat_sentences(messages):
                    with sentence_lock:
                        aborted = turn_id != current_turn_id
                    if aborted or fsm.state in (LaxState.INTERRUPTED, LaxState.LISTENING, LaxState.PAUSED):
                        break
                    collected_sentences.append(sentence)
                    emit_assistant_sentence(sentence, turn_id)
            else:
                offline_reply = persona.get_llm_offline_reply()
                collected_sentences.append(offline_reply)
                emit_assistant_sentence(offline_reply, turn_id)

            if collected_sentences:
                context.record_completed_turn(
                    cleaned,
                    " ".join(collected_sentences),
                    emotion_name=emotion_sig.dominant,
                )

        except Exception as exc:
            logger.exception("Unhandled error inside Brain turn worker (recovered safely): %s", exc)
            transition_after_speaking_done("Recovered from turn exception")
        finally:
            turn_generation_active.clear()
            if check_speaking_complete() and fsm.state == LaxState.SPEAKING:
                transition_after_speaking_done("All emitted sentences finished playing")

    try:
        while not bus.shutdown_event.is_set():
            try:
                now = time.monotonic()

                # 1. Whole-app RAM health monitor & Cloud LLM connection status
                if now - last_ram_check >= 5.0:
                    last_ram_check = now
                    health = config.check_memory_health(root_pid=root_pid)
                    bus.safe_put(
                        bus.gui_queue,
                        IpcMessage(
                            event=EventType.RAM_WARNING,
                            source="brain",
                            payload={
                                "rss_mb": health.lax_rss_mb,
                                "avail_mb": health.system_available_mb,
                                "system_total_mb": health.system_total_mb,
                                "system_used_mb": health.system_used_mb,
                                "is_warning": health.is_warning,
                                "is_critical": health.is_critical,
                            },
                        ),
                    )
                    bus.safe_put(
                        bus.gui_queue,
                        IpcMessage(
                            event=EventType.LLM_CONNECTION_STATUS,
                            source="brain",
                            payload=llm_client.get_connection_status(),
                        ),
                    )
                    if health.is_critical:
                        logger.warning(
                            "Critical memory pressure (Total LAX=%.1f MB, Free=%.1f MB). Clearing short-term context cache.",
                            health.lax_rss_mb,
                            health.system_available_mb,
                        )
                        context.clear_short_term()

                # 2. Speaking backstop watchdog (continuous listening stays active with no idle timeout)
                if (
                    fsm.state == LaxState.SPEAKING
                    and not turn_generation_active.is_set()
                    and fsm.seconds_in_current_state >= brain_speaking_watchdog_s
                ):
                    logger.warning("Brain %.1fs SPEAKING watchdog reached; resuming.", brain_speaking_watchdog_s)
                    transition_after_speaking_done("SPEAKING watchdog")

                # 3. Idle memory consolidation in background daemon thread
                if (
                    fsm.state in (LaxState.IDLE, LaxState.PAUSED)
                    and not turn_generation_active.is_set()
                    and not consolidation_active.is_set()
                    and fsm.seconds_in_current_state >= 30.0
                    and (now - last_consolidation_check) >= consolidation_interval_s
                ):
                    last_consolidation_check = now
                    threading.Thread(target=run_consolidation_background, daemon=True).start()

                msg = bus.safe_get(bus.brain_queue, timeout=idle_poll_s)
                if msg is None:
                    continue

                if msg.event == EventType.LISTENING_CONTROL:
                    action = str(msg.payload.get("action", "")).strip().lower()
                    if action in ("start", "resume"):
                        listening_session_active = True
                        listening_paused = False
                        if not turn_generation_active.is_set() and fsm.state != LaxState.SPEAKING:
                            safe_transition(LaxState.LISTENING, f"User clicked {action} listening")
                    elif action == "pause":
                        listening_paused = True
                        if not turn_generation_active.is_set() and fsm.state != LaxState.SPEAKING:
                            safe_transition(LaxState.PAUSED, "User paused listening")
                    elif action == "stop":
                        listening_session_active = False
                        listening_paused = False
                        if not turn_generation_active.is_set() and fsm.state != LaxState.SPEAKING:
                            safe_transition(LaxState.IDLE, "User stopped microphone")

                elif msg.event == EventType.VAD_SPEECH_END:
                    if not turn_generation_active.is_set() and fsm.state == LaxState.THINKING:
                        transition_after_speaking_done("Empty or failed ASR utterance")

                elif msg.event in (EventType.BARGE_IN_TRIGGERED, EventType.AGENT_EMERGENCY_STOP):
                    agent_orchestrator.emergency_stop()
                    bus.safe_put(bus.gui_queue, IpcMessage(event=EventType.AUTOMATION_CONFIRM_CLEAR, source="brain"))
                    bus.drain_queue(bus.speech_queue)
                    start_new_turn()
                    safe_transition(LaxState.INTERRUPTED, "Interruption or emergency stop")
                    if msg.event == EventType.AGENT_EMERGENCY_STOP:
                        safe_transition(
                            LaxState.LISTENING if (listening_session_active and not listening_paused) else LaxState.IDLE,
                            "Emergency stop completed",
                        )
                    else:
                        transition_after_speaking_done("Ready after barge-in")

                elif msg.event == EventType.SENTENCE_PLAYED:
                    played_tid = int(msg.payload.get("turn_id", current_turn_id))
                    with sentence_lock:
                        if played_tid == current_turn_id:
                            sentences_played += 1
                    if check_speaking_complete() and fsm.state == LaxState.SPEAKING:
                        transition_after_speaking_done("All emitted sentences played")

                elif msg.event == EventType.WHATSAPP_LOCAL_ATTACHMENT:
                    if turn_generation_active.is_set() or fsm.state == LaxState.SPEAKING:
                        llm_client.cancel_generation()
                        bus.drain_queue(bus.speech_queue)
                        if turn_worker is not None and turn_worker.is_alive():
                            turn_worker.join(timeout=1.0)
                    tid = start_new_turn()
                    turn_worker = threading.Thread(
                        target=handle_local_whatsapp_attachment,
                        args=(
                            str(msg.payload.get("path") or ""),
                            str(msg.payload.get("recipient") or ""),
                            str(msg.payload.get("caption") or ""),
                            tid,
                        ),
                        daemon=True,
                    )
                    turn_worker.start()

                elif msg.event in (EventType.ASR_FINAL_TEXT, EventType.USER_TEXT_INPUT):
                    text = str(msg.payload.get("text", "")).strip()
                    if not text:
                        continue
                    input_source = str(
                        msg.payload.get(
                            "input_source",
                            "voice" if msg.event == EventType.ASR_FINAL_TEXT else "gui_keyboard",
                        )
                    )
                    op_id = str(msg.payload.get("operation_id", "") or "") or None

                    # Deduplicate rapid identical ASR utterances from room echo / double-endpointing
                    if msg.event == EventType.ASR_FINAL_TEXT:
                        low_t = " ".join(text.lower().split())
                        if low_t == last_accepted_text and (now - last_accepted_at) <= dup_debounce_s:
                            logger.debug("Suppressed duplicate consecutive ASR utterance.")
                            continue
                        last_accepted_text = low_t
                        last_accepted_at = now

                    # Never treat typed GUI keyboard input as verified biometric speaker input
                    if input_source == "gui_keyboard":
                        verified = False
                    else:
                        verified = bool(msg.payload.get("speaker_verified", False))
                    pcm_bytes = msg.payload.get("pcm_bytes", b"")

                    if turn_generation_active.is_set() or fsm.state == LaxState.SPEAKING:
                        llm_client.cancel_generation()
                        bus.drain_queue(bus.speech_queue)
                        if turn_worker is not None and turn_worker.is_alive():
                            turn_worker.join(timeout=1.0)

                    tid = start_new_turn()
                    turn_worker = threading.Thread(
                        target=handle_user_turn_worker,
                        args=(text, verified, pcm_bytes, tid, input_source, op_id),
                        daemon=True,
                    )
                    turn_worker.start()

                elif msg.event == EventType.SETTINGS_UPDATED:
                    if "mild_possessiveness" in msg.payload:
                        config._data.setdefault("persona", {})["mild_possessiveness"] = bool(
                            msg.payload["mild_possessiveness"]
                        )
                    if "persona_profile" in msg.payload:
                        persona.set_active_profile(str(msg.payload["persona_profile"]))

            except Exception as loop_exc:
                logger.exception("Recovered from exception in Brain main event loop: %s", loop_exc)
                transition_after_speaking_done("Recovered from loop error")

    finally:
        shutdown_browser_services()
        llm_client.stop_server()
        logger.info("Brain process stopped.")


def main() -> int:
    """Launch LAX's multiprocess architecture (3 child processes + main GUI process)."""
    mp.freeze_support()
    root_pid = os.getpid()
    config_path = Path("lax/config.toml").resolve()
    config = LaxConfig(config_path)
    logger = setup_logger("main", config)

    try:
        from lax.scripts.setup_models import (
            check_required_local_models,
            format_missing_models_message,
        )

        models_ok, model_entries = check_required_local_models(config)
        if not models_ok:
            logger.warning(format_missing_models_message(model_entries))
    except Exception as exc:
        logger.warning("Could not run startup model validation: %s", exc)

    bus = IpcBus()
    processes = [
        mp.Process(target=run_audio_process, args=(config_path, bus), name="LAX-Audio", daemon=True),
        mp.Process(target=run_speech_process, args=(config_path, bus), name="LAX-Speech", daemon=True),
        mp.Process(target=run_brain_process, args=(config_path, bus, root_pid), name="LAX-Brain", daemon=True),
    ]

    for p in processes:
        p.start()
        logger.info("Spawned %s (PID=%s)", p.name, p.pid)

    try:
        from lax.gui.app import LaxDesktopApp

        app = LaxDesktopApp(config, bus)
        app.run()
    except KeyboardInterrupt:
        logger.info("Interrupted by keyboard.")
    finally:
        bus.shutdown_event.set()
        for p in processes:
            p.join(timeout=3.0)
            if p.is_alive():
                p.terminate()
        logger.info("LAX shut down cleanly.")

    return 0


if __name__ == "__main__":
    sys.exit(main())
