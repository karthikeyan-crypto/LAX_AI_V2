"""Conversational context manager with strict token budget pruning and post-history dynamic context for KV prefix caching."""

from __future__ import annotations

from collections import deque
from typing import Any

from lax.automation.browser_policy import redact_sensitive_text
from lax.brain.emotion import EmotionEstimator, EmotionSignal
from lax.brain.persona import PersonaDecision, PersonaEngine
from lax.core.config import LaxConfig
from lax.memory.db import MemoryDatabase
from lax.memory.retrieval import MemoryRetriever


def estimate_token_count(text: str) -> int:
    """Conservative token estimator (~3.5 chars/token + message framing overhead) for 1536 context budget enforcement."""
    if not text:
        return 0
    return max(1, len(text) // 3) + 6


class ConversationContext:
    """Manages the sliding window of short-term chat turns, operational task state, enforces token budget, and combines persona + memory + emotion."""

    def __init__(
        self,
        config: LaxConfig,
        persona: PersonaEngine,
        emotion_estimator: EmotionEstimator,
        memory_db: MemoryDatabase,
        memory_retriever: MemoryRetriever,
    ) -> None:
        self.config = config
        self.persona = persona
        self.emotion_estimator = emotion_estimator
        self.memory_db = memory_db
        self.memory_retriever = memory_retriever

        max_turns: int = int(self.config.get("memory", "short_term_turns", 8))
        self._history: deque[dict[str, str]] = deque(maxlen=max_turns * 2)
        self._recent_operations: deque[str] = deque(maxlen=6)
        self._active_task_status: str = ""
        self._last_assistant_reply: str = ""
        self._last_emotion_nuance: str = "neutral"
        self._last_situation: str = "casual"

    def clear_short_term(self) -> None:
        """Clear the in-RAM short-term sliding history (leaving long-term SQLite memories untouched)."""
        self._history.clear()
        self._recent_operations.clear()
        self._active_task_status = ""
        self._last_emotion_nuance = "neutral"
        self._last_situation = "casual"

    def set_active_task_status(self, status_summary: str) -> None:
        """Record the currently running or awaiting-confirmation agent task status (isolating WhatsApp content)."""
        raw = status_summary.strip()
        if "whatsapp" in raw.lower():
            self._active_task_status = "Private WhatsApp workflow active locally (details omitted from cloud context)."
            return
        self._active_task_status = redact_sensitive_text(raw, mask_phones=True)

    def record_operation_outcome(self, tool_name: str, status: str, detail: str) -> None:
        """Record an operation outcome for continuity while isolating WhatsApp message content from cloud context."""
        t_lower = str(tool_name or "").lower()
        if t_lower.startswith("whatsapp_"):
            short_detail = "private WhatsApp operation handled locally"
        else:
            short_detail = redact_sensitive_text(detail.strip().replace("\n", " "), mask_phones=True)[:110]
        entry = f"{tool_name} -> {status} ({short_detail})"
        self._recent_operations.append(entry)

    def get_task_state_summary(self) -> str:
        """Return a concise summary of active task state and recent completed/failed operations."""
        chunks: list[str] = []
        if self._active_task_status:
            chunks.append(f"Active Task: {self._active_task_status}")
        if self._recent_operations:
            ops = "; ".join(list(self._recent_operations)[-3:])
            chunks.append(f"Recent Operations: {ops}")
        return " | ".join(chunks)

    def build_turn_messages(
        self,
        user_text: str,
        audio_pcm: Any = None,
        sample_rate: int = 16000,
        use_cloud_budget: bool = False,
    ) -> tuple[PersonaDecision, EmotionSignal, list[dict[str, str]]]:
        """Build messages with invariant system prompt + token-budgeted history + dynamic mood/situation/memory/task suffix on the current turn."""
        emotion = self.emotion_estimator.estimate(user_text, audio_pcm=audio_pcm, sample_rate=sample_rate)
        relevant_memories = self.memory_retriever.retrieve_relevant(user_text)
        task_summary = self.get_task_state_summary()
        decision = self.persona.evaluate_turn(
            user_text=user_text,
            detected_emotion=emotion.dominant,
            injected_memories=relevant_memories,
            task_state_summary=task_summary,
            last_assistant_reply=self._last_assistant_reply,
            emotion_nuance=emotion.nuance,
        )
        self._last_emotion_nuance = decision.emotion_nuance
        self._last_situation = decision.situation

        augmented_user_content = (
            f"{user_text}\n\n{decision.dynamic_turn_suffix}"
            if decision.dynamic_turn_suffix
            else user_text
        )

        if use_cloud_budget:
            ctx_size = int(self.config.get("cloud_llm", "ctx_size", 4096))
            max_completion = int(self.config.get("cloud_llm", "max_tokens", 320))
            configured_budget = int(self.config.get("cloud_llm", "max_prompt_tokens_budget", 3072))
        else:
            ctx_size = int(self.config.get("llm", "ctx_size", 1536))
            max_completion = int(self.config.get("llm", "max_tokens", 160))
            configured_budget = int(self.config.get("llm", "max_prompt_tokens_budget", 1150))

        prompt_token_budget = min(configured_budget, ctx_size - max_completion - 48)

        fixed_tokens = (
            estimate_token_count(decision.static_system_prompt)
            + estimate_token_count(augmented_user_content)
        )

        while len(self._history) >= 2:
            history_tokens = sum(estimate_token_count(m["content"]) for m in self._history)
            if (fixed_tokens + history_tokens) <= prompt_token_budget:
                break
            self._history.popleft()
            if self._history:
                self._history.popleft()

        messages: list[dict[str, str]] = [
            {"role": "system", "content": decision.static_system_prompt},
            *list(self._history),
            {"role": "user", "content": augmented_user_content},
        ]
        return decision, emotion, messages

    def record_completed_turn(
        self,
        user_text: str,
        assistant_reply: str,
        emotion_name: str = "neutral",
        *,
        is_private: bool = False,
    ) -> None:
        """Append turn to short-term window & SQLite log, omitting private WhatsApp content when `is_private=True`."""
        if is_private:
            redacted_user = "[Private WhatsApp workflow request — omitted from cloud context]"
            redacted_assistant = "[Private WhatsApp workflow handled locally]"
            self._last_assistant_reply = redacted_assistant
            self._history.append({"role": "user", "content": redacted_user})
            self._history.append({"role": "assistant", "content": redacted_assistant})
            self.memory_db.log_chat_turn("user", redacted_user, emotion=emotion_name)
            self.memory_db.log_chat_turn("assistant", redacted_assistant, emotion="neutral")
            return

        safe_user = redact_sensitive_text(user_text, mask_phones=False)
        safe_reply = redact_sensitive_text(assistant_reply, mask_phones=False)
        self._last_assistant_reply = safe_reply.strip()
        self._history.append({"role": "user", "content": safe_user})
        self._history.append({"role": "assistant", "content": safe_reply})
        self.memory_db.log_chat_turn("user", safe_user, emotion=emotion_name)
        self.memory_db.log_chat_turn("assistant", safe_reply, emotion="neutral")
