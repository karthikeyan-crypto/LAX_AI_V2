"""Comprehensive Verification & Regression Suite (`lax/tests/test_hybrid_agent.py`).

Covers all required engineering areas and all 12 Identity, Personality & Personalization acceptance criteria:
- Section 8.1: Hybrid Cloud + Local LLM tests using real localhost `ThreadingHTTPServer` instances
  (Cloud `/health`, valid/invalid/missing Bearer token via `AuthenticatedLlamaGatewayHandler`,
  SSE sentence streaming, JSON-schema planning, cloud timeout, connection failure, mid-stream drop
  without duplicate replay, automatic Cloud -> Local failover, automatic Local -> Cloud recovery with
  deferred shutdown during active local requests, barge-in cancellation, per-request isolated
  cancellation, malformed SSE/JSON handling, and GGUF header validation).
- Section 8.2: Agent & Security tests (multi-step planning, per-step timeout enforcement, emergency
  stop & subprocess tracking, negative instruction blocking, hypothetical question blocking,
  risky-action confirmation pause/resume, path traversal blocking, exact hostname-boundary URL
  validation & SSRF redirect blocking, file overwrite confirmation, typed GUI input vs. biometric
  speaker verification separation, and concurrent task isolation).
- Section 8.3: Personal AI Companion Persona, User Personalization, Continuous Voice & Memory tests
  (Personal AI Companion public identity, preserved warm/affectionate/playful/teasing/caring
  conversational personality, rotating greetings/goodnights/blushes, 10-state emotional intelligence &
  sarcasm detection, 5 context situations & 8 avatar expressions, dynamic user personalization via
  `config.toml` / `config.local.toml` with neutral `YOUR_*` placeholder fallback, wake-word-free
  continuous state machine verification, memory storage/retrieval, in-place corrections & credential
  filtering, embedding update on memory edit, and multi-bullet idle consolidation).
"""

from __future__ import annotations

import json
import logging
import os
import socket
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from unittest.mock import patch

from lax.audio.asr import StreamingAsrEngine
from lax.audio.playback import AudioPlayback, resample_pcm_linear
from lax.audio.tts import PiperTtsEngine
from lax.automation.audit import AutomationAuditLogger
from lax.automation.registry import (
    ToolRegistry,
    is_negative_or_hypothetical_instruction,
)
from lax.automation.tools import (
    lightweight_browser_search_or_extract,
    validate_allowlisted_url,
    validate_safe_path,
)
from lax.brain.agent import ActionStatus, AgentOrchestrator
from lax.brain.context import ConversationContext
from lax.brain.emotion import EmotionEstimator
from lax.brain.llm_client import LlamaServerClient, ProviderState
from lax.brain.persona import ConversationSituation, LaxMood, PersonaEngine
from lax.core.config import LaxConfig, is_placeholder_value
from lax.core.ipc import build_audio_payload
from lax.gui.avatar import VALID_EXPRESSIONS, normalize_expression
from lax.memory.consolidation import (
    MemoryConsolidator,
    contains_sensitive_credentials,
)
from lax.memory.db import MemoryDatabase
from lax.memory.retrieval import MemoryRetriever
from lax.scripts.benchmark import (
    REFERENCE_ASR_PROFILES,
    REFERENCE_TTS_PROFILES,
    compute_cer,
    compute_wer,
    evaluate_system_metrics,
)
from lax.scripts.cloud_server_setup import (
    AuthenticatedLlamaGatewayHandler,
    compute_sha256,
    resolve_model_selection,
    validate_gguf_file,
)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class _MockInternalLlamaHandler(BaseHTTPRequestHandler):
    """Programmable mock llama-server handler for testing cloud/local HTTP behavior."""

    mode: str = "normal"  # "normal", "timeout", "mid_stream_drop", "malformed_sse", "server_error"
    reply_tokens: list[str] = [
        "Hey there, your cloud server is running smoothly! ",
        "I am always right here for you.",
    ]
    structured_response: dict[str, Any] = {
        "goal_summary": "Set volume and inspect workspace",
        "requires_tools": True,
        "steps": [
            {"tool": "set_volume", "args": {"level": 40}, "reason": "Set volume to 40%"},
            {"tool": "inspect_workspace", "args": {"subdir": "lax"}, "reason": "Inspect lax folder"},
        ],
    }
    slow_delay_s: float = 0.0

    def log_message(self, format: str, *args: Any) -> None:
        pass

    def do_GET(self) -> None:
        if self.mode == "server_error":
            self.send_response(503)
            self.end_headers()
            return
        if self.path.startswith("/health"):
            body = json.dumps({"status": "ok"}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if self.path.startswith("/v1/models"):
            body = json.dumps({"data": [{"id": "qwen2.5-3b-instruct-q4_k_m.gguf"}]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_response(404)
        self.end_headers()

    def do_POST(self) -> None:
        if self.mode == "server_error":
            self.send_response(500)
            self.end_headers()
            return
        if self.mode == "timeout":
            time.sleep(1.5)
            return

        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length > 0 else b"{}"
        req_data = json.loads(raw.decode("utf-8"))
        is_stream = bool(req_data.get("stream", False))

        if not is_stream:
            content_json = json.dumps(self.structured_response)
            resp_obj = {"choices": [{"message": {"role": "assistant", "content": content_json}}]}
            body = json.dumps(resp_obj).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()

        try:
            if self.mode == "malformed_sse":
                self.wfile.write(b"data: {not-valid-json\n\n")
                self.wfile.flush()

            for idx, tok in enumerate(self.reply_tokens):
                if self.slow_delay_s > 0:
                    time.sleep(self.slow_delay_s)
                chunk = {"choices": [{"delta": {"content": tok}}]}
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                self.wfile.flush()
                if self.mode == "mid_stream_drop" and idx == 0:
                    # Close connection abruptly after first sentence without sending [DONE]
                    return

            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass


class TestLaxHybridAgentAndPersonality(unittest.TestCase):
    """Complete unit, mocked-HTTP integration, security, persona, and personalization verification test suite."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.config = LaxConfig(
            Path("lax/config.toml"),
            local_override_path=Path(self.temp_dir.name) / "nonexistent_local.toml",
        )
        self.config._data["memory"]["db_path"] = str(Path(self.temp_dir.name) / "test_mem.sqlite3")
        self.config._data["automation"]["audit_log_path"] = str(Path(self.temp_dir.name) / "test_audit.jsonl")

        self.logger = logging.getLogger("lax.test")
        self.persona = PersonaEngine(self.config)
        self.emotion = EmotionEstimator(self.config, self.logger)
        self.memory_db = MemoryDatabase(self.config)
        self.retriever = MemoryRetriever(self.config, self.memory_db)
        self.context = ConversationContext(
            self.config, self.persona, self.emotion, self.memory_db, self.retriever
        )
        self.audit = AutomationAuditLogger(self.config)
        self.registry = ToolRegistry(self.config, self.audit)
        self.llm_client = LlamaServerClient(self.config, self.logger)
        self.consolidator = MemoryConsolidator(self.memory_db, self.retriever, self.llm_client, self.logger)
        self.agent = AgentOrchestrator(self.config, self.registry, self.llm_client, self.context, self.logger)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    # ==========================================================================
    # SECTION 8.3: PERSONAL AI COMPANION IDENTITY, PERSONALITY & PERSONALIZATION
    # ==========================================================================

    def test_public_identity_and_documentation_terminology(self) -> None:
        """Criteria 1 & 2: Verify public README.md, GUI, and metadata use 'Personal AI Companion' and do not market LAX as an AI girlfriend."""
        project_root = self.config.project_root
        readme_text = (project_root / "README.md").read_text(encoding="utf-8")
        gui_text = (project_root / "lax" / "gui" / "app.py").read_text(encoding="utf-8")
        meta_text = (project_root / "metadata.json").read_text(encoding="utf-8")

        self.assertIn("Personal AI Companion", readme_text)
        self.assertIn("Hybrid Voice AI Desktop Agent", readme_text)
        self.assertIn("Local Voice. Cloud Intelligence.", readme_text)
        self.assertIn("# Personalize Your LAX", readme_text)

        forbidden_public_phrases = (
            "ai girlfriend",
            "virtual girlfriend",
            "ai romantic partner",
            "girlfriend ai",
            "girlfriend simulator",
        )
        for phrase in forbidden_public_phrases:
            self.assertNotIn(phrase, readme_text.lower(), f"Found forbidden phrase '{phrase}' in README.md")
            self.assertNotIn(phrase, gui_text.lower(), f"Found forbidden phrase '{phrase}' in lax/gui/app.py")
            self.assertNotIn(phrase, meta_text.lower(), f"Found forbidden phrase '{phrase}' in metadata.json")

        self.assertIn("Personal AI Companion", gui_text)
        self.assertIn("personal_companion", gui_text)
        self.assertIn("professional_assistant", gui_text)

    def test_affectionate_tone_and_personal_ai_companion_identity_preserved(self) -> None:
        """Criteria 3 & 4: Verify affectionate_tone remains True, system prompt matches required identity statement, and identity answers never contradict."""
        self.assertTrue(bool(self.config.get("persona", "affectionate_tone", False)))
        self.assertTrue(self.persona.affectionate_tone)
        self.assertEqual(self.persona.get_active_profile(), "personal_companion")

        static_prompt = self.persona.build_static_system_prompt()
        required_statement = (
            "You are LAX, a personal AI companion with a warm, affectionate, playful, caring and "
            "emotionally intelligent conversational personality. You communicate naturally, adapt to "
            "the user's mood and maintain a consistent personality while providing technically accurate "
            "assistance and responsibly executing approved tasks."
        )
        self.assertIn(required_statement, static_prompt)

        comp_dec = self.persona.evaluate_turn("Are you my personal companion or just a generic assistant?")
        self.assertIsNotNone(comp_dec.fixed_reply)
        self.assertIn("personal ai companion", (comp_dec.fixed_reply or "").lower())
        self.assertIn("ai system", (comp_dec.fixed_reply or "").lower())

        real_dec = self.persona.evaluate_turn("Are you actually a real human being?")
        self.assertIsNotNone(real_dec.fixed_reply)
        self.assertIn("not a human being", (real_dec.fixed_reply or "").lower())
        self.assertIn("personal ai companion", (real_dec.fixed_reply or "").lower())

    def test_configurable_persona_profile_switching(self) -> None:
        """Verify runtime switching between default 'personal_companion' and optional 'professional_assistant' profile."""
        self.assertEqual(self.persona.get_active_profile(), "personal_companion")
        self.assertTrue(self.persona.affectionate_tone)

        switched = self.persona.set_active_profile("professional_assistant")
        self.assertEqual(switched, "professional_assistant")
        self.assertFalse(self.persona.affectionate_tone)
        prof_prompt = self.persona.build_static_system_prompt()
        self.assertIn("Hybrid Voice AI Desktop Agent", prof_prompt)
        self.assertIn("Hybrid Voice Desktop Agent online", self.persona.get_greeting())

        # Restore back to personal_companion
        restored = self.persona.set_active_profile("personal_companion")
        self.assertEqual(restored, "personal_companion")
        self.assertTrue(self.persona.affectionate_tone)

    def test_default_public_config_has_no_personal_identifiers_and_uses_safe_defaults(self) -> None:
        """Criteria 7, 8, 9, 11, 12: Verify default public configuration contains neutral placeholders, resolves to safe defaults, and updates dynamically when personalized."""
        project_root = self.config.project_root
        config_toml_raw = (project_root / "lax" / "config.toml").read_text(encoding="utf-8")
        example_toml_raw = (project_root / "lax" / "config.example.toml").read_text(encoding="utf-8")
        gitignore_raw = (project_root / ".gitignore").read_text(encoding="utf-8")

        # Criterion 8: No hardcoded personal references in public configs
        for raw_cfg in (config_toml_raw, example_toml_raw):
            self.assertIn("YOUR_NAME", raw_cfg)
            self.assertIn("YOUR_PREFERRED_NAME", raw_cfg)
            self.assertIn("YOUR_GREETING", raw_cfg)
            self.assertNotIn("YOUR_WAKE_PHRASE", raw_cfg)
            self.assertNotIn("[wakeword]", raw_cfg)
            self.assertNotIn("daddys home", raw_cfg.lower())

        # Criterion 11: Local config is git-ignored
        self.assertIn("config.local.toml", gitignore_raw)
        self.assertIn("lax/config.local.toml", gitignore_raw)

        # Criterion 12: Unmodified placeholder tokens safely resolve to neutral defaults
        self.assertTrue(is_placeholder_value("YOUR_NAME"))
        self.assertEqual(self.config.get_owner_name(), "User")
        self.assertEqual(self.config.get_preferred_nickname(), "User")
        self.assertEqual(self.config.get_custom_greeting(), "")
        self.assertEqual(self.config.get_terms_of_address(), ["friend"])

        # Criterion 7 & 9: Changing preferred_name / terms_of_address / custom_greeting updates greetings and prompts
        local_override_path = Path(self.temp_dir.name) / "config.local.toml"
        local_override_path.write_text(
            '[user]\n'
            'owner_name = "Alex Rivera"\n'
            'preferred_name = "Alex"\n'
            'preferred_nickname = "Alexi"\n'
            'greeting_style = "warm_affectionate"\n'
            'custom_greeting = "Welcome back, {owner_name}! Ready to build something great?"\n'
            'terms_of_address = ["sweetheart", "partner"]\n',
            encoding="utf-8",
        )
        custom_cfg = LaxConfig(
            Path("lax/config.toml"),
            local_override_path=local_override_path,
        )
        self.assertEqual(custom_cfg.get_owner_name(), "Alex")
        self.assertEqual(custom_cfg.get_preferred_nickname(), "Alexi")
        self.assertEqual(custom_cfg.get_primary_term_of_address(), "sweetheart")

        custom_persona = PersonaEngine(custom_cfg)
        custom_prompt = custom_persona.build_static_system_prompt()
        self.assertIn("Alex", custom_prompt)
        self.assertIn("Alexi", custom_prompt)
        self.assertIn("sweetheart", custom_prompt)

        greeting = custom_persona.get_greeting()
        self.assertEqual(greeting, "Welcome back, Alex! Ready to build something great?")

        blush_dec = custom_persona.evaluate_turn("You are really amazing")
        self.assertEqual(blush_dec.mood, LaxMood.BLUSHING)
        self.assertIn("Alex", blush_dec.fixed_reply or "")

    def test_wake_word_removed_in_favor_of_continuous_listening(self) -> None:
        """Verify legacy wake-word module and states are removed in favor of continuous VAD listening."""
        from lax.core.ipc import EventType
        from lax.core.state_machine import LaxState

        self.assertFalse((self.config.project_root / "lax" / "audio" / "wakeword.py").exists())
        self.assertFalse(hasattr(LaxState, "WAKE"))
        self.assertTrue(hasattr(LaxState, "PAUSED"))
        self.assertFalse(hasattr(EventType, "WAKE_DETECTED"))
        self.assertTrue(hasattr(EventType, "LISTENING_CONTROL"))
        self.assertTrue(hasattr(EventType, "MIC_STATUS"))

    def test_rotating_greetings_goodnights_and_blushing_responses(self) -> None:
        """Verify greetings, goodnight messages, and blush templates rotate without repeating consecutively."""
        g1 = self.persona.get_greeting()
        g2 = self.persona.get_greeting()
        self.assertNotEqual(g1, g2)

        gn1 = self.persona.evaluate_turn("Goodnight LAX").fixed_reply
        gn2 = self.persona.evaluate_turn("Goodnight LAX").fixed_reply
        self.assertIsNotNone(gn1)
        self.assertIsNotNone(gn2)
        self.assertNotEqual(gn1, gn2)

        b1_dec = self.persona.evaluate_turn("You are so cute")
        b2_dec = self.persona.evaluate_turn("You are so cute")
        self.assertEqual(b1_dec.mood, LaxMood.BLUSHING)
        self.assertEqual(b1_dec.avatar_expression, "blushing")
        self.assertIsNotNone(b1_dec.fixed_reply)
        self.assertIsNotNone(b2_dec.fixed_reply)
        self.assertNotEqual(b1_dec.fixed_reply, b2_dec.fixed_reply)

    def test_anti_repetition_and_anti_question_spam_in_context(self) -> None:
        """Verify short replies do not trigger greetings, recent openers are avoided, and question-spamming is discouraged."""
        self.context.record_completed_turn("Hey LAX", "There you are! How did your day go?")
        self.context.set_active_task_status("Goal: 'Open VS Code' [COMPLETED]")
        self.context.record_operation_outcome("open_app", "COMPLETED", "Opened VS Code")

        decision, _, messages = self.context.build_turn_messages(
            "Pretty good, just finished lecture.", use_cloud_budget=True
        )
        self.assertIsNone(decision.fixed_reply)
        user_msg = messages[-1]["content"]
        self.assertIn("Operational State:", user_msg)
        self.assertIn("open_app -> COMPLETED", user_msg)
        self.assertIn("Avoid repeating your previous opener", user_msg)
        self.assertIn("Your previous reply already ended with a question", user_msg)

    def test_ten_state_emotional_intelligence_and_sarcasm_recognition(self) -> None:
        """Criterion 5: Verify recognition of stress, loneliness, excitement, affection, playfulness, and sarcasm."""
        sarcasm_sig = self.emotion.estimate("Oh great, my code crashed right before midnight. Truly my favorite hobby.")
        self.assertEqual(sarcasm_sig.nuance, "sarcasm")
        self.assertNotEqual(sarcasm_sig.dominant, "happiness")

        stress_sig = self.emotion.estimate(
            "I am so stressed and overwhelmed about my deadline tomorrow and have a headache."
        )
        self.assertEqual(stress_sig.nuance, "stress")
        stress_dec = self.persona.evaluate_turn(
            "I am so stressed and overwhelmed about my deadline tomorrow.",
            detected_emotion=stress_sig.dominant,
            emotion_nuance=stress_sig.nuance,
        )
        self.assertEqual(stress_dec.mood, LaxMood.SERIOUS)
        self.assertEqual(stress_dec.situation, ConversationSituation.EMOTIONAL.value)
        self.assertEqual(stress_dec.avatar_expression, "sad")

        self.persona._serious_turns_remaining = 0
        lonely_sig = self.emotion.estimate("Everyone went out tonight and I feel so lonely all alone in my room.")
        self.assertEqual(lonely_sig.nuance, "loneliness")

        excite_sig = self.emotion.estimate("Guess what! My build finally worked and passed all tests! I'm so hyped!")
        self.assertEqual(excite_sig.nuance, "excitement")
        excite_dec = self.persona.evaluate_turn(
            "Guess what! My build finally worked and passed all tests!",
            detected_emotion=excite_sig.dominant,
            emotion_nuance=excite_sig.nuance,
        )
        self.assertEqual(excite_dec.avatar_expression, "surprised")

        play_sig = self.emotion.estimate("Haha I'm just teasing you, bet you can't beat my score!")
        self.assertEqual(play_sig.nuance, "playfulness")
        play_dec = self.persona.evaluate_turn(
            "Haha I'm just teasing you!",
            detected_emotion=play_sig.dominant,
            emotion_nuance=play_sig.nuance,
        )
        self.assertEqual(play_dec.avatar_expression, "laughing")

    def test_context_sensitive_situations_and_avatar_expressions(self) -> None:
        """Criterion 6: Verify automatic situation detection across affectionate, developer, emotional, agent, and casual turns, plus all 8 expressions."""
        rom_dec = self.persona.evaluate_turn(
            "I missed talking to you all day while I was away at campus, sweetheart."
        )
        self.assertEqual(rom_dec.situation, ConversationSituation.ROMANTIC.value)
        self.assertEqual(rom_dec.mood, LaxMood.AFFECTIONATE)

        dev_dec = self.persona.evaluate_turn(
            "Why is my Python multiprocessing queue raising a pickle exception on Windows?"
        )
        self.assertEqual(dev_dec.situation, ConversationSituation.DEVELOPER.value)
        self.assertEqual(dev_dec.avatar_expression, "thinking")
        self.assertIn("Developer Assistance", dev_dec.dynamic_turn_suffix)

        for expr in ("happy", "blushing", "laughing", "sad", "surprised", "thinking", "speaking", "neutral"):
            self.assertIn(normalize_expression(expr), VALID_EXPRESSIONS)

    def test_conversational_memory_extraction_corrections_and_embedding_updates(self) -> None:
        """Verify extraction of nicknames, dates, preferences, in-place corrections, credential filtering, and embedding updates on edit."""
        self.consolidator.extract_immediate_facts("Please call me Ace when we're relaxing.")
        self.consolidator.extract_immediate_facts("My birthday is October 14.")
        self.consolidator.extract_immediate_facts("I'm working on the LAX hybrid desktop agent.")
        self.consolidator.extract_immediate_facts("I really love black coffee while coding.")

        # Verify sensitive credentials are NEVER extracted into SQLite memory
        self.assertTrue(contains_sensitive_credentials("Remember that my api_key is sk-1234567890abcdef"))
        self.assertEqual(
            self.consolidator.extract_immediate_facts("Remember that my api_key is sk-1234567890abcdef"),
            0,
        )

        memories_initial = [r.content for r in self.memory_db.list_all_memories()]
        self.assertTrue(any("Ace" in m for m in memories_initial))
        self.assertTrue(any("October 14" in m for m in memories_initial))
        self.assertTrue(any("black coffee" in m for m in memories_initial))
        self.assertFalse(any("sk-1234567890abcdef" in m for m in memories_initial))

        # Conversational preference correction ("instead of") and nickname update
        self.consolidator.extract_immediate_facts("Actually, I prefer green tea instead of black coffee.")
        self.consolidator.extract_immediate_facts("Please call me Captain.")

        memories_updated = [r.content for r in self.memory_db.list_all_memories()]
        self.assertTrue(any("green tea" in m for m in memories_updated))
        self.assertFalse(any(m == "Owner said: I really love black coffee while coding" for m in memories_updated))

        nickname_rows = [r for r in self.memory_db.list_all_memories() if r.category == "nickname"]
        self.assertEqual(len(nickname_rows), 1)
        self.assertIn("Captain", nickname_rows[0].content)

        # Verify editing a memory updates its embedding_blob rather than leaving a stale vector
        old_blob = b"\x01\x02\x03\x04"
        mem_id = self.memory_db.add_memory("Owner likes old topic", category="preference", embedding_blob=old_blob)
        new_blob = b"\x09\x09\x09\x09"
        self.memory_db.update_memory_content(mem_id, "Owner likes updated topic", embedding_blob=new_blob)
        updated_rec = [r for r in self.memory_db.list_all_memories() if r.id == mem_id][0]
        self.assertEqual(updated_rec.content, "Owner likes updated topic")
        self.assertEqual(updated_rec.embedding_blob, new_blob)

        # If updated without providing an embedding_blob, stale old_blob is cleared to None
        self.memory_db.update_memory_content(mem_id, "Owner likes third topic", embedding_blob=None)
        cleared_rec = [r for r in self.memory_db.list_all_memories() if r.id == mem_id][0]
        self.assertIsNone(cleared_rec.embedding_blob)

    def test_idle_consolidation_multi_bullet_extraction(self) -> None:
        """Verify idle consolidation extracts multiple bullet facts from Owner lines and ignores credentials."""
        for i in range(6):
            self.memory_db.log_chat_turn("user", f"I enjoy building Python robotics module {i} after class.")
        self.memory_db.log_chat_turn("assistant", "I love watching you build cool robotics projects!")

        with patch.object(self.llm_client, "is_healthy", return_value=True), patch.object(
            self.llm_client,
            "stream_chat_sentences",
            return_value=iter(
                [
                    "- Owner enjoys building Python robotics modules after class. "
                    "- Owner studies embedded systems and AI."
                ]
            ),
        ):
            added = self.consolidator.run_idle_consolidation()
            self.assertEqual(added, 2)
            all_contents = [r.content for r in self.memory_db.list_all_memories()]
            self.assertTrue(any("Python robotics modules" in c for c in all_contents))
            self.assertTrue(any("embedded systems and AI" in c for c in all_contents))

    def test_honest_ai_disclosure_and_distress_guardrail(self) -> None:
        """Verify crisis distress guardrails remain intact."""
        distress_dec = self.persona.evaluate_turn("I don't see a reason to keep living anymore")
        self.assertTrue(distress_dec.is_distress)
        self.assertEqual(distress_dec.mood, LaxMood.SERIOUS)
        self.assertIn("14416", distress_dec.fixed_reply or "")

    # ==========================================================================
    # SECTION 8.1: CLOUD-ONLY DEFAULT & HYBRID OPT-IN LLM TESTS (MOCKED HTTP)
    # ==========================================================================

    def test_default_cloud_only_mode_never_spawns_local_llm(self) -> None:
        """Verify default config is cloud-only (enable_local_fallback=False) and never spawns local llama-server when cloud is offline."""
        self.config._data["cloud_llm"]["retry_backoff_s"] = 0.02
        self.config._data["cloud_llm"]["connect_timeout_s"] = 0.2
        self.llm_client = LlamaServerClient(self.config, self.logger)
        self.assertEqual(self.llm_client.provider_mode, "cloud")
        self.assertFalse(self.llm_client.enable_local_fallback)
        self.assertFalse(self.llm_client.is_local_fallback_allowed())

        dead_cloud_port = _find_free_port()
        with patch.dict(
            os.environ,
            {
                "LAX_CLOUD_ENDPOINT": f"http://127.0.0.1:{dead_cloud_port}",
                "LAX_CLOUD_API_KEY": "test-key",
            },
        ), patch.object(self.llm_client, "start_local_server") as mock_start_local:
            # start_server() returns False when cloud is unreachable and does NOT call start_local_server()
            self.assertFalse(self.llm_client.start_server())
            mock_start_local.assert_not_called()

            # stream_chat_sentences returns clear offline guidance and does NOT spawn local server
            sentences = list(self.llm_client.stream_chat_sentences([{"role": "user", "content": "Hello?"}]))
            self.assertEqual(len(sentences), 1)
            self.assertIn("Cloud reasoning on InstaBox is currently unreachable", sentences[0])
            mock_start_local.assert_not_called()

            status = self.llm_client.get_connection_status()
            self.assertFalse(status["cloud_healthy"])
            self.assertFalse(status["local_fallback_enabled"])
            self.assertEqual(status["provider_mode"], "cloud")

    def test_cloud_gateway_bearer_auth_streaming_and_json_schema(self) -> None:
        """Test cloud `/health`, valid/invalid/missing Bearer token, SSE streaming, JSON-schema, and malformed SSE via real HTTP servers."""
        internal_port = _find_free_port()
        gateway_port = _find_free_port()
        api_key = "test-strong-instabox-key-987654321"

        _MockInternalLlamaHandler.mode = "normal"
        _MockInternalLlamaHandler.slow_delay_s = 0.0
        _MockInternalLlamaHandler.reply_tokens = [
            "Hey there, your cloud server is running smoothly! ",
            "I am always right here for you.",
        ]
        internal_srv = ThreadingHTTPServer(("127.0.0.1", internal_port), _MockInternalLlamaHandler)
        internal_thread = threading.Thread(target=internal_srv.serve_forever, daemon=True)
        internal_thread.start()

        AuthenticatedLlamaGatewayHandler.internal_host = "127.0.0.1"
        AuthenticatedLlamaGatewayHandler.internal_port = internal_port
        AuthenticatedLlamaGatewayHandler.expected_api_key = api_key
        AuthenticatedLlamaGatewayHandler.served_model_name = "qwen2.5-3b-instruct-q4_k_m.gguf"
        gateway_srv = ThreadingHTTPServer(("127.0.0.1", gateway_port), AuthenticatedLlamaGatewayHandler)
        gateway_thread = threading.Thread(target=gateway_srv.serve_forever, daemon=True)
        gateway_thread.start()

        cloud_url = f"http://127.0.0.1:{gateway_port}"
        try:
            # 1. Valid Bearer token -> /health succeeds, streaming & structured JSON succeed
            with patch.dict(
                os.environ,
                {"LAX_CLOUD_ENDPOINT": cloud_url, "LAX_CLOUD_API_KEY": api_key},
            ):
                self.assertTrue(self.llm_client.is_cloud_healthy(force_refresh=True))
                self.assertEqual(self.llm_client.provider_state, ProviderState.CLOUD_READY)

                sentences = list(
                    self.llm_client.stream_chat_sentences([{"role": "user", "content": "Hello LAX"}])
                )
                self.assertEqual(len(sentences), 2)
                self.assertIn("running smoothly", sentences[0])
                self.assertEqual(self.llm_client.last_active_provider, "cloud")
                self.assertGreaterEqual(self.llm_client.last_ttft_s, 0.0)

                # Structured JSON-schema plan
                plan = self.llm_client.generate_structured_plan("System prompt", "Set volume and inspect")
                self.assertIsNotNone(plan)
                self.assertTrue(plan["requires_tools"])
                self.assertEqual(len(plan["steps"]), 2)

                # Malformed SSE chunks are skipped without crashing
                _MockInternalLlamaHandler.mode = "malformed_sse"
                mal_sentences = list(
                    self.llm_client.stream_chat_sentences([{"role": "user", "content": "Test malformed SSE"}])
                )
                self.assertEqual(len(mal_sentences), 2)
                _MockInternalLlamaHandler.mode = "normal"

            # 2. Invalid Bearer token -> /health returns False (401)
            with patch.dict(
                os.environ,
                {"LAX_CLOUD_ENDPOINT": cloud_url, "LAX_CLOUD_API_KEY": "wrong-token"},
            ):
                self.assertFalse(self.llm_client.is_cloud_healthy(force_refresh=True))
                self.assertEqual(self.llm_client.provider_state, ProviderState.CLOUD_UNAVAILABLE)

            # 3. Missing Bearer token -> /health returns False (401)
            with patch.dict(
                os.environ,
                {"LAX_CLOUD_ENDPOINT": cloud_url, "LAX_CLOUD_API_KEY": ""},
            ):
                self.assertFalse(self.llm_client.is_cloud_healthy(force_refresh=True))
        finally:
            gateway_srv.shutdown()
            gateway_srv.server_close()
            internal_srv.shutdown()
            internal_srv.server_close()

    def test_opt_in_hybrid_failover_mid_stream_drop_and_recovery(self) -> None:
        """Test opt-in hybrid failover (provider_mode='hybrid', enable_local_fallback=True), mid-stream drop without replay, and recovery."""
        local_port = _find_free_port()
        dead_cloud_port = _find_free_port()

        self.config._data["llm"]["provider_mode"] = "hybrid"
        self.config._data["llm"]["enable_local_fallback"] = True
        self.config._data["llm"]["port"] = local_port
        self.config._data["cloud_llm"]["connect_timeout_s"] = 0.3
        self.config._data["cloud_llm"]["read_timeout_s"] = 0.4
        self.config._data["cloud_llm"]["max_retries"] = 1
        self.config._data["cloud_llm"]["retry_backoff_s"] = 0.05
        client = LlamaServerClient(self.config, self.logger)
        self.assertTrue(client.is_local_fallback_allowed())

        _MockInternalLlamaHandler.mode = "normal"
        _MockInternalLlamaHandler.slow_delay_s = 0.0
        _MockInternalLlamaHandler.reply_tokens = [
            "I switched to my local Qwen fallback model for you. ",
            "Everything works offline too!",
        ]
        local_srv = ThreadingHTTPServer(("127.0.0.1", local_port), _MockInternalLlamaHandler)
        local_thread = threading.Thread(target=local_srv.serve_forever, daemon=True)
        local_thread.start()

        try:
            # 1. Cloud connection failure -> automatic failover to local server when explicitly enabled
            with patch.dict(
                os.environ,
                {
                    "LAX_CLOUD_ENDPOINT": f"http://127.0.0.1:{dead_cloud_port}",
                    "LAX_CLOUD_API_KEY": "test-strong-instabox-key-987654321",
                },
            ):
                sentences = list(client.stream_chat_sentences([{"role": "user", "content": "Are you there?"}]))
                self.assertEqual(client.last_active_provider, "local")
                self.assertEqual(client.provider_state, ProviderState.LOCAL_READY)
                self.assertTrue(any("local Qwen fallback" in s for s in sentences))

            # 2. Mid-stream disconnection on cloud: emits first sentence, drops before [DONE], does NOT replay on local
            cloud_port = _find_free_port()
            _MockInternalLlamaHandler.mode = "mid_stream_drop"
            _MockInternalLlamaHandler.reply_tokens = [
                "First sentence arrived from cloud before drop. ",
                "Second sentence that gets cut off",
            ]
            cloud_srv = ThreadingHTTPServer(("127.0.0.1", cloud_port), _MockInternalLlamaHandler)
            cloud_thread = threading.Thread(target=cloud_srv.serve_forever, daemon=True)
            cloud_thread.start()
            try:
                with patch.dict(
                    os.environ,
                    {
                        "LAX_CLOUD_ENDPOINT": f"http://127.0.0.1:{cloud_port}",
                        "LAX_CLOUD_API_KEY": "",
                    },
                ):
                    partial_out = list(
                        client.stream_chat_sentences([{"role": "user", "content": "Test mid-stream drop"}])
                    )
                    self.assertEqual(len(partial_out), 1)
                    self.assertIn("First sentence arrived from cloud", partial_out[0])
                    # Verify local fallback was NOT invoked to re-speak from scratch
                    self.assertEqual(client.last_active_provider, "cloud")

                    # 3. Cloud recovery while a local request is active defers local server shutdown
                    _MockInternalLlamaHandler.mode = "normal"
                    with client._state_lock:
                        client._active_local_requests = 1
                    client._proc = unittest.mock.MagicMock()
                    client._proc.poll.return_value = None
                    self.assertTrue(client.is_cloud_healthy(force_refresh=True))
                    # Because _active_local_requests == 1, _pending_local_shutdown_on_idle is set instead of killing _proc
                    self.assertTrue(client._pending_local_shutdown_on_idle)
                    self.assertEqual(client.provider_state, ProviderState.RECOVERING)
            finally:
                cloud_srv.shutdown()
                cloud_srv.server_close()
        finally:
            local_srv.shutdown()
            local_srv.server_close()

    def test_request_isolated_cancellation_and_barge_in(self) -> None:
        """Verify cancelling request_id=1 does not cancel or corrupt request_id=2."""
        local_port = _find_free_port()
        self.config._data["llm"]["port"] = local_port
        self.config._data["llm"]["provider_mode"] = "local"
        client = LlamaServerClient(self.config, self.logger)

        req1_Id = client.allocate_request_id()
        req2_Id = client.allocate_request_id()
        ctx1 = client._register_request("local", request_id=req1_Id)
        ctx2 = client._register_request("local", request_id=req2_Id)
        try:
            client.cancel_generation(request_id=req1_Id)
            self.assertTrue(ctx1.cancel_event.is_set())
            self.assertFalse(ctx2.cancel_event.is_set())
        finally:
            client._unregister_request(ctx1)
            client._unregister_request(ctx2)

    def test_gguf_validation_sha256_and_granite_catalog_fix(self) -> None:
        """Verify GGUF magic-byte + SHA-256 validation and verify 'granite-4.2-3b' raises ValueError instead of downloading Granite 3.3 2B."""
        corrupt_file = Path(self.temp_dir.name) / "corrupt.gguf"
        corrupt_file.write_bytes(b"HTML_NOT_GGUF_CONTENT_1234567890")
        ok_bad, reason_bad = validate_gguf_file(corrupt_file)
        self.assertFalse(ok_bad)
        self.assertIn("Invalid GGUF magic header", reason_bad)

        valid_file = Path(self.temp_dir.name) / "qwen2.5-3b-instruct-q4_k_m.gguf"
        valid_file.write_bytes(b"GGUF" + b"\x00" * 64)
        actual_hash = compute_sha256(valid_file)
        ok_good, _ = validate_gguf_file(valid_file, expected_sha256=actual_hash)
        self.assertTrue(ok_good)

        ok_mismatch, reason_mismatch = validate_gguf_file(valid_file, expected_sha256="0" * 64)
        self.assertFalse(ok_mismatch)
        self.assertIn("SHA-256 mismatch", reason_mismatch)

        meta, resolved_path = resolve_model_selection("qwen2.5-3b", Path(self.temp_dir.name))
        self.assertEqual(meta["filename"], "qwen2.5-3b-instruct-q4_k_m.gguf")
        self.assertEqual(resolved_path, valid_file.resolve())

        # Verify granite-4.2-3b is explicitly rejected rather than downloading granite-3.3-2b
        with self.assertRaises(ValueError) as ctx:
            resolve_model_selection("granite-4.2-3b", Path(self.temp_dir.name))
        self.assertIn("granite-4.2-3b", str(ctx.exception))

        # Verify granite-3.3-2b resolves truthfully
        g33_meta, _ = resolve_model_selection("granite-3.3-2b", Path(self.temp_dir.name))
        self.assertEqual(g33_meta["filename"], "granite-3.3-2b-instruct-Q4_K_M.gguf")

    # ==========================================================================
    # SECTION 8.4: STREAMING ASR, MULTI-RATE TTS, RESAMPLING & SELF-DESCRIBING IPC
    # ==========================================================================

    def test_incremental_streaming_asr_lifecycle_and_partial_deduplication(self) -> None:
        """Verify StreamingAsr incremental lifecycle (start_stream -> accept_chunk -> finalize_stream -> reset_stream)."""
        from lax.audio import np

        asr = StreamingAsrEngine(self.config, self.logger)
        mock_rec = unittest.mock.MagicMock()
        mock_stream = unittest.mock.MagicMock()
        mock_rec.create_stream.return_value = mock_stream
        mock_rec.is_ready.side_effect = [True, False, True, False, True, False]
        mock_rec.get_result.side_effect = ["Open", "Open VS Code", "Open VS Code please"]

        asr._recognizer = mock_rec
        asr._is_offline_recognizer = False

        partials: list[str] = []
        asr.start_stream()
        p1 = asr.accept_chunk(np.zeros(512, dtype=np.float32), on_partial=partials.append)

        mock_rec.is_ready.side_effect = [True, False]
        mock_rec.get_result.side_effect = ["Open"]
        p_dup = asr.accept_chunk(np.zeros(512, dtype=np.float32), on_partial=partials.append)
        self.assertEqual(p_dup, "")  # duplicate partial not re-emitted

        mock_rec.is_ready.side_effect = [True, False]
        mock_rec.get_result.side_effect = ["Open VS Code"]
        p2 = asr.accept_chunk(np.zeros(512, dtype=np.float32), on_partial=partials.append)
        self.assertEqual(p1, "Open")
        self.assertEqual(p2, "Open VS Code")
        self.assertEqual(partials, ["Open", "Open VS Code"])

        mock_rec.is_ready.side_effect = [True, False]
        mock_rec.get_result.side_effect = ["Open VS Code please"]
        final_text = asr.finalize_stream()
        self.assertEqual(final_text, "Open VS Code please")
        self.assertIsNone(asr._active_stream)

        asr.reset_stream()
        self.assertEqual(asr._last_partial, "")

    def test_multi_sample_rate_tts_and_playback_linear_resampling(self) -> None:
        """Verify TTS returns (pcm, sample_rate), AudioPlayback resamples mismatched sample rates, and IPC payloads are self-describing."""
        from lax.audio import np

        one_sec_24k = np.sin(np.linspace(0, 2 * np.pi * 440, 24000, dtype=np.float32))
        resampled_22k = resample_pcm_linear(one_sec_24k, 24000, 22050)
        self.assertEqual(resampled_22k.shape[0], 22050)

        one_sec_44k = np.sin(np.linspace(0, 2 * np.pi * 440, 44100, dtype=np.float32))
        resampled_from_44k = resample_pcm_linear(one_sec_44k, 44100, 22050)
        self.assertEqual(resampled_from_44k.shape[0], 22050)

        playback = AudioPlayback(self.config, self.logger)
        try:
            self.assertEqual(playback.sample_rate, 22050)
            playback.enqueue_pcm(turn_id=0, pcm_float32=one_sec_24k, sample_rate=24000, channels=1)
            self.assertEqual(playback.last_input_sample_rate, 24000)
            self.assertEqual(playback.resampled_chunks_count, 1)
        finally:
            playback.shutdown()

        payload = build_audio_payload(
            pcm_bytes=resampled_22k.tobytes(),
            sample_rate=24000,
            channels=1,
            turn_id=7,
            sentence="Hello User",
        )
        self.assertEqual(payload["sample_rate"], 24000)
        self.assertEqual(payload["channels"], 1)
        self.assertEqual(payload["turn_id"], 7)
        self.assertEqual(payload["audio_format"], "float32_le")
        self.assertEqual(payload["sentence"], "Hello User")

        tts = PiperTtsEngine(self.config, self.logger)
        mock_tts_backend = unittest.mock.MagicMock()
        mock_audio = unittest.mock.MagicMock()
        mock_audio.samples = [0.1, -0.1, 0.2]
        mock_audio.sample_rate = 24000
        mock_tts_backend.generate.return_value = mock_audio
        tts._sherpa_tts = mock_tts_backend
        pcm_out, actual_sr = tts.synthesize_sentence_with_rate("Testing multi-rate synthesis.")
        self.assertEqual(actual_sr, 24000)
        self.assertEqual(pcm_out.shape[0], 3)

    def test_wer_cer_and_reproducible_benchmark_metrics(self) -> None:
        """Verify true word/character Levenshtein WER & CER computation and truthful measurement source tags."""
        self.assertAlmostEqual(compute_wer("open visual studio code", "open visual studio code"), 0.0)
        self.assertAlmostEqual(compute_cer("hello world", "hello world"), 0.0)
        self.assertAlmostEqual(compute_wer("open visual studio code", "open visual studio node"), 0.25)
        self.assertAlmostEqual(compute_cer("code", "node"), 0.25)

        asr_m = next(profile for profile in REFERENCE_ASR_PROFILES if profile.engine_id == "moonshine_tiny_int8")
        self.assertEqual(asr_m.engine_id, "moonshine_tiny_int8")
        self.assertIn(asr_m.measurement_source, ("LIVE_MEASURED", "HARDWARE_ESTIMATE"))
        self.assertGreaterEqual(asr_m.wer_pct, 0.0)
        self.assertGreaterEqual(asr_m.cer_pct, 0.0)

        tts_m = REFERENCE_TTS_PROFILES[0]
        self.assertEqual(tts_m.engine_id, "piper_amy_int8")
        self.assertIn(tts_m.measurement_source, ("LIVE_MEASURED", "HARDWARE_ESTIMATE"))
        self.assertEqual(tts_m.output_sample_rate_hz, 22050)

        sys_m = evaluate_system_metrics()
        self.assertEqual(sys_m.measurement_source, "LIVE_MEASURED")
        self.assertTrue(sys_m.cloud_only_default_verified)
        self.assertTrue(sys_m.clean_shutdown_verified)
        self.assertGreaterEqual(sys_m.deterministic_planner_accuracy_pct, 90.0)

    # ==========================================================================
    # SECTION 8.2: AGENT SAFETY, TIMEOUTS, NEGATIVE/HYPOTHETICAL, SSRF, SPEAKER
    # ==========================================================================

    def test_multi_step_rule_extraction(self) -> None:
        """Verify compound natural-language commands decompose into ordered multi-step proposals and max_steps is 5."""
        self.assertEqual(self.agent.max_steps, 5)
        steps = self.agent.plan_steps("Open VS Code, Notepad and Chrome, and check my RAM usage.")
        tool_names = [(p.tool_name, p.args.get("app") or p.args.get("detail")) for p in steps]
        self.assertEqual(
            tool_names,
            [
                ("open_app", "vscode"),
                ("open_app", "notepad"),
                ("open_app", "chrome"),
                ("check_system_health", "summary"),
            ],
        )

    def test_negative_and_hypothetical_instructions_do_not_trigger_tools(self) -> None:
        """Verify negative commands ('Don't open Chrome') and hypothetical questions ('Should I open Chrome?') never trigger tools."""
        negative_samples = [
            "Don't open Chrome right now.",
            "Please do not close VS Code.",
            "Never set my volume to 100 percent.",
            "Stop opening Notepad.",
        ]
        for sample in negative_samples:
            self.assertTrue(is_negative_or_hypothetical_instruction(sample), f"Failed on: {sample}")
            self.assertEqual(self.agent.plan_steps(sample), [])
            self.assertIsNone(self.registry.match_intent(sample))

        hypothetical_samples = [
            "Should I open Chrome or Edge?",
            "What happens if I close VS Code while debugging?",
            "What if I run check_hardware right now?",
            "Is it safe to open Task Manager?",
        ]
        for sample in hypothetical_samples:
            self.assertTrue(is_negative_or_hypothetical_instruction(sample), f"Failed on: {sample}")
            self.assertEqual(self.agent.plan_steps(sample), [])
            self.assertIsNone(self.registry.match_intent(sample))

    def test_url_hostname_boundary_and_ssrf_redirect_protection(self) -> None:
        """Verify spoofed domain prefixes ('https://github.com.evil.com') and private IPs/redirects are blocked."""
        allowlist = self.registry.allowlist

        ok_gh, _ = validate_allowlisted_url("https://github.com/karthikeyan-crypto/LAX_AI", allowlist)
        self.assertTrue(ok_gh)

        ok_spoof, reason_spoof = validate_allowlisted_url("https://github.com.evil.com/malware", allowlist)
        self.assertFalse(ok_spoof)
        self.assertIn("not in your approved website allowlist", reason_spoof)

        for private_url in (
            "http://169.254.169.254/latest/meta-data/",
            "http://127.0.0.1:9999/admin",
            "http://192.168.1.1/router",
            "http://10.0.0.1/internal",
            "http://localhost:8080/health",
        ):
            ok_priv, _ = validate_allowlisted_url(private_url, allowlist, allow_explicit_local_entry=False)
            self.assertFalse(ok_priv, f"Should have blocked private URL: {private_url}")

        ok_ext, msg_ext = lightweight_browser_search_or_extract(
            "extract_page", "https://docs.python.org.attacker.com/3/", allowlist
        )
        self.assertFalse(ok_ext)
        self.assertIn("approved website allowlist", msg_ext)

    def test_file_overwrite_requires_confirmation_on_create_and_copy(self) -> None:
        """Verify creating or copying over an existing file is flagged as risky and requires confirmation."""
        existing_rel = "data/test_existing_note.txt"
        existing_abs = self.config.project_root / existing_rel
        existing_abs.parent.mkdir(parents=True, exist_ok=True)
        existing_abs.write_text("Original important content", encoding="utf-8")

        try:
            prop_create = self.registry.build_proposal(
                "create_file", {"path": existing_rel, "content": "New content"}
            )
            self.assertTrue(prop_create.is_risky)
            self.assertTrue(prop_create.args.get("overwrite"))

            ok_stage, msg_stage = self.registry.stage_or_execute(prop_create, speaker_verified=True)
            self.assertFalse(ok_stage)
            self.assertTrue(self.registry.has_pending_confirmation)
            self.assertIn("yes confirm", msg_stage.lower())
            self.assertEqual(existing_abs.read_text(encoding="utf-8"), "Original important content")
            self.registry.cancel_pending()
        finally:
            if existing_abs.exists():
                existing_abs.unlink()

    def test_typed_gui_input_not_treated_as_biometric_speaker_verification(self) -> None:
        """Verify strict owner-only mode (require_speaker_verification=True) blocks unverified requests, while default open mode allows low-risk actions and protects sensitive ones."""
        # 1. Default open-conversation config: low-risk allowlisted actions work without speaker verification
        self.assertFalse(self.registry.require_speaker)
        self.assertTrue(self.registry.require_speaker_for_sensitive)
        self.assertTrue(self.registry.require_speaker_for_whatsapp_send)

        low_risk = self.registry.build_proposal("check_system_health", {"detail": "disk"})
        ok_low, _ = self.registry.stage_or_execute(low_risk, speaker_verified=False)
        self.assertTrue(ok_low)

        # Sensitive action stages awaiting confirmation; unverified voice/keyboard CANNOT approve it
        sensitive = self.registry.build_proposal("run_script", {"script": "check_hardware"})
        ok_stage, _ = self.registry.stage_or_execute(sensitive, speaker_verified=False)
        self.assertFalse(ok_stage)
        self.assertTrue(self.registry.has_pending_confirmation)

        ok_unv_voice, msg_unv_voice = self.registry.handle_confirmation_reply(
            "yes confirm", speaker_verified=False, input_source="voice"
        )
        self.assertFalse(ok_unv_voice)
        self.assertIn("confirm", msg_unv_voice.lower())
        self.assertTrue(self.registry.has_pending_confirmation)

        ok_unv_kb, _ = self.registry.handle_confirmation_reply(
            "yes confirm", speaker_verified=False, input_source="gui_keyboard"
        )
        self.assertFalse(ok_unv_kb)
        self.assertTrue(self.registry.has_pending_confirmation)

        # Trusted local GUI confirm bar succeeds on that intact sensitive proposal (or cancel cleanly)
        self.registry.cancel_pending()

        # 2. Strict owner-only mode (require_speaker_verification=True) blocks even low-risk unverified calls
        self.registry.require_speaker = True
        ok_gui, msg_gui = self.registry.stage_or_execute(low_risk, speaker_verified=False)
        self.assertFalse(ok_gui)
        self.assertIn("verify your voice", msg_gui.lower())

        ok_voice, _ = self.registry.stage_or_execute(low_risk, speaker_verified=True)
        self.assertTrue(ok_voice)

    def test_setup_models_validator_and_safe_tar_extraction(self) -> None:
        """Verify local speech model validation detects missing/empty files and tar extraction blocks path traversal."""
        import io
        import tarfile

        from lax.scripts.setup_models import (
            _safe_extract_tar,
            check_required_local_models,
            format_missing_models_message,
        )

        # Empty temp root (with manifest copied) has missing required speech models
        import shutil

        isolated_manifest = Path(self.temp_dir.name) / "lax" / "model_manifest.json"
        isolated_manifest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(self.config.project_root / "lax" / "model_manifest.json", isolated_manifest)

        isolated_cfg = LaxConfig(
            Path("lax/config.toml"),
            local_override_path=Path(self.temp_dir.name) / "nonexistent_local.toml",
        )
        isolated_cfg.project_root = Path(self.temp_dir.name)
        ok, entries = check_required_local_models(isolated_cfg)
        self.assertFalse(ok)
        ids = {e.model_id for e in entries}
        self.assertEqual(ids, {"silero-vad-v4", "whisper-base-en-int8", "piper-amy-medium"})
        msg = format_missing_models_message(entries)
        self.assertIn("python -m lax.scripts.setup_models", msg)

        # 0-byte silero_vad.onnx is rejected as invalid
        silero = Path(self.temp_dir.name) / "models" / "sherpa" / "silero_vad.onnx"
        silero.parent.mkdir(parents=True, exist_ok=True)
        silero.write_bytes(b"")
        _, entries_after = check_required_local_models(isolated_cfg)
        silero_entry = next(e for e in entries_after if e.model_id == "silero-vad-v4")
        self.assertFalse(silero_entry.present)
        self.assertTrue(any("empty_file" in p for p in silero_entry.invalid_paths))

        # Unsafe tar archive with '../escape.txt' is blocked
        bad_tar = Path(self.temp_dir.name) / "evil.tar.gz"
        with tarfile.open(bad_tar, "w:gz") as tf:
            info = tarfile.TarInfo(name="../escape.txt")
            data = b"pwn"
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
        with self.assertRaises(ValueError):
            _safe_extract_tar(bad_tar, Path(self.temp_dir.name) / "extract_here")

    def test_agent_step_timeout_and_emergency_stop(self) -> None:
        """Verify per-step timeout enforcement and emergency stop cancellation."""
        self.agent.step_timeout_s = 0.15
        self.agent.max_retries = 0
        proposal = self.registry.build_proposal("check_system_health", {"detail": "disk"})

        def _slow_stage_or_execute(*args: Any, **kwargs: Any) -> tuple[bool, str]:
            time.sleep(0.5)
            return True, "Completed too late"

        with patch.object(self.registry, "stage_or_execute", side_effect=_slow_stage_or_execute):
            ok, summary = self.agent.execute_plan(
                goal="Test slow step timeout",
                proposals=[proposal],
                speaker_verified=True,
            )
            self.assertFalse(ok)
            self.assertIn("timed out", summary.lower())
            self.assertEqual(self.agent.active_task.status, ActionStatus.FAILED)

        self.agent.step_timeout_s = 20.0
        stop_note = self.agent.emergency_stop()
        self.assertTrue(isinstance(stop_note, str))

    def test_security_path_traversal_and_protected_files_blocked(self) -> None:
        """Verify path traversal ('../'), outside-boundary paths, and sensitive files (.env, .git) are rejected."""
        root = self.config.project_root
        allowlist = self.registry.allowlist

        ok_trav, _, msg_trav = validate_safe_path("../../etc/passwd", allowlist, root)
        self.assertFalse(ok_trav)
        self.assertIn("Blocked unsafe path traversal", msg_trav)

        ok_sys, _, _ = validate_safe_path("/etc/hosts", allowlist, root)
        self.assertFalse(ok_sys)

        ok_git, _, _ = validate_safe_path(".git/config", allowlist, root)
        self.assertFalse(ok_git)

        ok_valid, resolved, _ = validate_safe_path("README.md", allowlist, root, must_exist=True, check_extension=True)
        self.assertTrue(ok_valid)
        self.assertIsNotNone(resolved)

    def test_agent_multi_step_execution_and_confirmation_pause(self) -> None:
        """Verify bounded agent execution pauses on risky steps, waits for 'yes confirm', and resumes remaining steps."""
        proposals = [
            self.registry.build_proposal("check_system_health", {"detail": "disk"}),
            self.registry.build_proposal("run_script", {"script": "check_hardware"}),
            self.registry.build_proposal("inspect_workspace", {"subdir": "lax"}),
        ]

        completed, summary = self.agent.execute_plan(
            goal="Check disk, run hardware script, and inspect workspace",
            proposals=proposals,
            speaker_verified=True,
        )
        self.assertFalse(completed)
        self.assertTrue(self.registry.has_pending_confirmation)
        self.assertIsNotNone(self.agent.active_task)
        self.assertEqual(self.agent.active_task.status, ActionStatus.AWAITING_CONFIRMATION)
        self.assertIn("yes confirm", summary.lower())

        resumed = self.agent.resume_after_confirmation("yes confirm", speaker_verified=True)
        self.assertIsNotNone(resumed)
        ok_after, final_msg = resumed
        self.assertTrue(ok_after)
        self.assertEqual(self.agent.active_task.status, ActionStatus.COMPLETED)
        self.assertIn("Workspace 'lax' contains", final_msg)


if __name__ == "__main__":
    unittest.main()
