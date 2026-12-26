"""Multiprocessing IPC message bus and queues for Audio, Speech, Brain, and GUI processes."""

from __future__ import annotations

import enum
import multiprocessing as mp
import queue
import time
from dataclasses import dataclass, field
from typing import Any


class EventType(str, enum.Enum):
    """IPC message types exchanged across LAX processes."""

    STATE_CHANGE = "STATE_CHANGE"
    LISTENING_CONTROL = "LISTENING_CONTROL"
    MIC_STATUS = "MIC_STATUS"
    SPEAKER_VERIFIED = "SPEAKER_VERIFIED"
    SPEAKER_REJECTED = "SPEAKER_REJECTED"
    VAD_SPEECH_START = "VAD_SPEECH_START"
    VAD_SPEECH_END = "VAD_SPEECH_END"
    MIC_LEVEL = "MIC_LEVEL"
    AUDIO_SPEECH_FRAME = "AUDIO_SPEECH_FRAME"
    AUDIO_UTTERANCE_READY = "AUDIO_UTTERANCE_READY"
    ASR_PARTIAL_TEXT = "ASR_PARTIAL_TEXT"
    ASR_FINAL_TEXT = "ASR_FINAL_TEXT"
    USER_TEXT_INPUT = "USER_TEXT_INPUT"
    LLM_TOKEN_CHUNK = "LLM_TOKEN_CHUNK"
    LLM_SENTENCE_READY = "LLM_SENTENCE_READY"
    LLM_RESPONSE_DONE = "LLM_RESPONSE_DONE"
    LLM_CANCEL = "LLM_CANCEL"
    LLM_CONNECTION_STATUS = "LLM_CONNECTION_STATUS"
    TTS_SYNTHESIZE = "TTS_SYNTHESIZE"
    TTS_AUDIO_CHUNK = "TTS_AUDIO_CHUNK"
    TTS_STOP_CLEAR = "TTS_STOP_CLEAR"
    PLAYBACK_STARTED = "PLAYBACK_STARTED"
    SENTENCE_PLAYED = "SENTENCE_PLAYED"
    PLAYBACK_FINISHED = "PLAYBACK_FINISHED"
    PLAYBACK_LOUDNESS = "PLAYBACK_LOUDNESS"
    BARGE_IN_TRIGGERED = "BARGE_IN_TRIGGERED"
    AVATAR_EXPRESSION = "AVATAR_EXPRESSION"
    MEMORY_COMMAND = "MEMORY_COMMAND"
    MEMORY_UPDATED = "MEMORY_UPDATED"
    AUTOMATION_CONFIRM_REQUEST = "AUTOMATION_CONFIRM_REQUEST"
    AUTOMATION_CONFIRM_RESPONSE = "AUTOMATION_CONFIRM_RESPONSE"
    AUTOMATION_CONFIRM_CLEAR = "AUTOMATION_CONFIRM_CLEAR"
    WHATSAPP_LOCAL_ATTACHMENT = "WHATSAPP_LOCAL_ATTACHMENT"
    AGENT_PROGRESS = "AGENT_PROGRESS"
    AGENT_EMERGENCY_STOP = "AGENT_EMERGENCY_STOP"
    SETTINGS_UPDATED = "SETTINGS_UPDATED"
    RAM_WARNING = "RAM_WARNING"
    SHUTDOWN = "SHUTDOWN"


def build_audio_payload(
    pcm_bytes: bytes,
    sample_rate: int,
    channels: int = 1,
    turn_id: int = 0,
    audio_format: str = "float32_le",
    **extra: Any,
) -> dict[str, Any]:
    """Construct a self-describing audio IPC payload containing sample_rate, channels, turn_id, and audio_format."""
    payload: dict[str, Any] = {
        "pcm_bytes": pcm_bytes,
        "sample_rate": int(sample_rate),
        "channels": int(channels),
        "turn_id": int(turn_id),
        "audio_format": str(audio_format),
    }
    payload.update(extra)
    return payload


@dataclass
class IpcMessage:
    """Serializable message passed across multiprocessing queues."""

    event: EventType
    source: str
    payload: dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)


class IpcBus:
    """Container holding dedicated multiprocessing queues for each LAX process."""

    def __init__(self, max_queue_size: int = 256) -> None:
        self.audio_queue: mp.Queue[IpcMessage] = mp.Queue(maxsize=max_queue_size)
        self.speech_queue: mp.Queue[IpcMessage] = mp.Queue(maxsize=max_queue_size)
        self.brain_queue: mp.Queue[IpcMessage] = mp.Queue(maxsize=max_queue_size)
        self.gui_queue: mp.Queue[IpcMessage] = mp.Queue(maxsize=max_queue_size)
        self.shutdown_event: mp.synchronize.Event = mp.Event()

    @staticmethod
    def safe_put(target_queue: mp.Queue[IpcMessage], msg: IpcMessage) -> bool:
        """Non-blocking put that drops the oldest item if full to prevent process deadlock."""
        try:
            target_queue.put_nowait(msg)
            return True
        except queue.Full:
            try:
                _ = target_queue.get_nowait()
            except queue.Empty:
                pass
            try:
                target_queue.put_nowait(msg)
                return True
            except queue.Full:
                return False

    @staticmethod
    def safe_get(source_queue: mp.Queue[IpcMessage], timeout: float = 0.05) -> IpcMessage | None:
        """Fetch the next message from a queue or return None on timeout."""
        try:
            return source_queue.get(timeout=timeout)
        except queue.Empty:
            return None

    @staticmethod
    def drain_queue(target_queue: mp.Queue[IpcMessage]) -> int:
        """Immediately empty a queue (used during barge-in interruption)."""
        drained = 0
        while True:
            try:
                _ = target_queue.get_nowait()
                drained += 1
            except queue.Empty:
                break
        return drained

    def broadcast_state(self, source: str, state_value: str, reason: str = "") -> None:
        """Notify all processes of a state machine transition."""
        msg = IpcMessage(
            event=EventType.STATE_CHANGE,
            source=source,
            payload={"state": state_value, "reason": reason},
        )
        for q in (self.audio_queue, self.speech_queue, self.brain_queue, self.gui_queue):
            self.safe_put(q, msg)
