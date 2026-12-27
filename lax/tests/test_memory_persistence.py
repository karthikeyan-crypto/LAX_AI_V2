from __future__ import annotations

import logging
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from lax.brain.persona import LaxMood, PersonaEngine
from lax.core.config import LaxConfig
from lax.memory.consolidation import MemoryConsolidator
from lax.memory.db import MemoryDatabase
from lax.memory.retrieval import MemoryRetriever

ROOT = Path(__file__).resolve().parents[2]


class MemoryPersistenceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.config = LaxConfig(ROOT / "lax" / "config.toml")
        self.config._data["memory"]["db_path"] = str(Path(self.temp_dir.name) / "memory.sqlite3")
        self.db = MemoryDatabase(self.config)
        self.retriever = MemoryRetriever(self.config, self.db)
        self.consolidator = MemoryConsolidator(self.db, self.retriever, Mock(), logging.getLogger(__name__))

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_explicit_nickname_is_cleaned_and_injected_for_unrelated_turns(self) -> None:
        self.assertEqual(
            self.consolidator.extract_immediate_facts("Please call me Karthi when we're relaxing."),
            1,
        )

        memories = self.retriever.retrieve_relevant("Hey, how are you?")
        self.assertIn("[preferred_name] Karthi", memories)
        self.assertNotIn("when we're", " ".join(memories))

        suffix = PersonaEngine._build_dynamic_turn_suffix(
            mood=LaxMood.PLAYFUL,
            detected_emotion="neutral",
            injected_memories=memories,
        )
        self.assertIn("Address the user as Karthi", suffix)
        self.assertIn("do not address them as 'user'", suffix.lower())

    def test_manually_saved_call_me_memory_is_used_after_restart(self) -> None:
        self.db.add_memory("Call me Karthi", category="manual", importance=0.9)

        restarted_db = MemoryDatabase(self.config)
        restarted_retriever = MemoryRetriever(self.config, restarted_db)
        memories = restarted_retriever.retrieve_relevant("Hello")

        self.assertIn("[preferred_name] Karthi", memories)


if __name__ == "__main__":
    unittest.main()
