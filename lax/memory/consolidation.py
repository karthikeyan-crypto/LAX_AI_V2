"""Idle-time memory consolidation (exclusively from Owner lines), rule-based fact extraction (preferences, nicknames, projects, important dates), and in-place memory updates/corrections."""

from __future__ import annotations

import logging
import re

from lax.brain.llm_client import LlamaServerClient
from lax.brain.persona import is_distress_message
from lax.memory.db import MemoryDatabase
from lax.memory.retrieval import MemoryRetriever

DIRECT_FACT_PATTERNS: tuple[tuple[str, float, re.Pattern[str]], ...] = (
    (
        "nickname",
        0.96,
        re.compile(
            r"\b(?:please\s+)?(?:call\s+me|address\s+me\s+as|my\s+nickname\s+is)\s+"
            r"([A-Za-z][A-Za-z0-9'-]*(?:\s+[A-Za-z][A-Za-z0-9'-]*){0,2}?)"
            r"(?=\s+(?:when|while|because|if|whenever|since|so|during|from|starting|going|for|in)\b|[,.!?;:]|$)",
            re.I,
        ),
    ),
    (
        "important_date",
        0.95,
        re.compile(
            r"\b(?:my\s+birthday|our\s+anniversary|my\s+(?:exam|deadline|interview|presentation|graduation))\s+is\s+(?:on\s+)?([^.!?]{3,70})",
            re.I,
        ),
    ),
    ("preference", 0.85, re.compile(r"\bi (?:really )?(?:love|like|prefer|enjoy|hate|dislike) ([^.!?]{3,80})", re.I)),
    (
        "project",
        0.90,
        re.compile(
            r"\b(?:i(?:'m| am) (?:working on|building|coding|studying|developing)|my (?:current )?project is) ([^.!?]{3,80})",
            re.I,
        ),
    ),
    ("personal", 0.92, re.compile(r"\bmy (?:name|favorite [a-z]+|job|goal|hobby|major) is ([^.!?]{2,80})", re.I)),
    ("explicit", 0.95, re.compile(r"^\s*(?:(?:lax|hey lax|please)\s*,?\s*)?remember (?:that )?([^.!?]{4,100})", re.I)),
)

# Conversational correction patterns ("Actually, I prefer green tea instead of coffee", "Correction: my exam is on Friday, not Thursday")
INSTEAD_OF_CORRECTION_RE = re.compile(
    r"\b(?:actually\s*,?\s*)?i\s+(?:really\s+)?(prefer|like|love|use|drink)\s+([^,.!?]{2,50}?)\s+(?:instead\s+of|not|rather\s+than)\s+([^,.!?]{2,50})",
    re.I,
)
EXPLICIT_CORRECTION_RE = re.compile(
    r"^\s*(?:(?:lax|hey lax)\s*,?\s*)?(?:correction|update (?:your )?memory|actually\s*,?\s*remember that)\s*[:,-]?\s*([^.!?]{4,110})",
    re.I,
)

# Anchored imperative forget pattern: requires explicit start-of-command ("forget that", "forget about <topic>")
# and never triggers on "don't forget that..." or "forget about it".
FORGET_VOICE_PATTERN = re.compile(
    r"^\s*(?:(?:lax|hey lax|please)\s*,?\s*)?(?:forget that|delete that memory|forget what i just said|forget about ([a-zA-Z0-9 _\-]{2,60}))\s*[.!]?\s*$",
    re.I,
)

# Statements targeting LAX or expressing self-deprecation/conversational filler must not be saved as preference facts
NON_FACT_TARGET_RE = re.compile(
    r"^(?:you|you\s+so\s+much|you\s+too|myself|my\s+life|being\s+here|it|that|this|when\s+you\b|how\s+you\b)$",
    re.I,
)

# Guard against persisting API keys, Bearer tokens, passwords, or private credentials in SQLite memory
SENSITIVE_CREDENTIAL_RE = re.compile(
    r"\b(?:lax_cloud_api_key|api[_-]?key|secret[_-]?key|access[_-]?token|bearer\s+[a-zA-Z0-9_\-\.]{8,}|"
    r"password\s*(?:is|=|:)|sk-[a-zA-Z0-9]{12,}|ghp_[a-zA-Z0-9]{12,})\b",
    re.I,
)


def contains_sensitive_credentials(text: str) -> bool:
    """Return True if the text appears to contain an API key, password, or bearer token."""
    return bool(SENSITIVE_CREDENTIAL_RE.search(text or ""))


class MemoryConsolidator:
    """Extracts facts and corrections in real time and summarizes older Owner chat turns during idle periods."""

    def __init__(
        self,
        db: MemoryDatabase,
        retriever: MemoryRetriever,
        llm_client: LlamaServerClient,
        logger: logging.Logger,
    ) -> None:
        self.db = db
        self.retriever = retriever
        self.llm_client = llm_client
        self.logger = logger
        self.min_rows: int = int(self.db.config.get("memory", "consolidation_min_rows", 6))

    def update_memory_with_fresh_embedding(
        self,
        memory_id: int,
        new_content: str,
        category: str | None = None,
    ) -> bool:
        """Update an existing memory record and recompute its embedding vector immediately."""
        cleaned = new_content.strip()
        if not cleaned or contains_sensitive_credentials(cleaned):
            return False
        emb = self.retriever.encode_for_storage(cleaned)
        return self.db.update_memory_content(
            memory_id=memory_id,
            new_content=cleaned,
            category=category,
            embedding_blob=emb,
        )

    def check_voice_forget_command(self, user_text: str) -> str | None:
        """If the user gives an explicit 'forget that' or 'forget about X' command, delete matching memory."""
        cleaned = user_text.strip()
        match = FORGET_VOICE_PATTERN.match(cleaned)
        if not match:
            return None
        topic = (match.group(1) or "").strip()
        if topic.lower() in ("it", "that", "this", "everything"):
            if topic.lower() == "it":
                return None
            topic = ""
        deleted_count = self.db.forget_matching_or_recent(topic)
        if deleted_count > 0:
            if topic:
                return f"Okay, I cleared what I had saved about {topic} from my memory."
            return "Got it—I erased that last memory from my database."
        return "I looked in my memory, but I didn't find anything matching that to delete."

    def extract_immediate_facts(self, user_text: str) -> int:
        """Fast heuristic extraction and in-place correction of owner preferences, nicknames, projects, and important dates."""
        cleaned = user_text.strip()
        if (
            not cleaned
            or contains_sensitive_credentials(cleaned)
            or is_distress_message(cleaned, self.retriever.embedder.max_cosine_similarity)
        ):
            return 0
        if "don't forget" in cleaned.lower() or "do not forget" in cleaned.lower():
            return 0

        saved = 0

        # 1. Check "instead of / not / rather than" preference corrections first
        corr_match = INSTEAD_OF_CORRECTION_RE.search(cleaned)
        if corr_match:
            verb = corr_match.group(1).lower()
            new_item = corr_match.group(2).strip()
            old_item = corr_match.group(3).strip()
            fact_text = f"Owner said: I {verb} {new_item} (updated from {old_item})"
            emb = self.retriever.encode_for_storage(fact_text)
            mem_id = self.db.upsert_or_correct_memory(
                content=fact_text,
                category="preference",
                importance=0.92,
                replace_topic=old_item,
                embedding_blob=emb,
            )
            if mem_id > 0:
                saved += 1
            return saved

        # 2. Check explicit "Correction: ..." or "Update your memory: ..."
        exp_corr = EXPLICIT_CORRECTION_RE.match(cleaned)
        if exp_corr:
            body = exp_corr.group(1).strip()
            not_split = re.split(r"\b(?:not|instead of)\b", body, flags=re.I)
            replace_t = not_split[1].strip() if len(not_split) > 1 else ""
            fact_text = f"Owner said: {body}"
            emb = self.retriever.encode_for_storage(fact_text)
            mem_id = self.db.upsert_or_correct_memory(
                content=fact_text,
                category="explicit",
                importance=0.95,
                replace_topic=replace_t,
                embedding_blob=emb,
            )
            if mem_id > 0:
                saved += 1
            return saved

        # 3. Extract direct facts (nicknames, important dates, projects, preferences, personal)
        for category, importance, pattern in DIRECT_FACT_PATTERNS:
            for match in pattern.finditer(cleaned):
                target_obj = (match.group(1) or "").strip()
                if NON_FACT_TARGET_RE.match(target_obj) or contains_sensitive_credentials(target_obj):
                    continue
                fact_body = match.group(0).strip()

                if category == "nickname":
                    content_str = f"Owner's preferred nickname is {target_obj}"
                    emb = self.retriever.encode_for_storage(content_str)
                    mem_id = self.db.upsert_or_correct_memory(
                        content=content_str,
                        category="nickname",
                        importance=importance,
                        singleton_prefix="Owner's preferred nickname is",
                        embedding_blob=emb,
                    )
                elif category == "important_date":
                    lower_body = fact_body.lower()
                    prefix = (
                        "Owner's birthday is"
                        if "birthday" in lower_body
                        else (
                            "Our anniversary is"
                            if "anniversary" in lower_body
                            else f"Owner's important date: {fact_body[:24]}"
                        )
                    )
                    content_str = (
                        f"{prefix} {target_obj}" if "important date:" not in prefix else f"Owner said: {fact_body}"
                    )
                    emb = self.retriever.encode_for_storage(content_str)
                    mem_id = self.db.upsert_or_correct_memory(
                        content=content_str,
                        category="important_date",
                        importance=importance,
                        singleton_prefix=prefix,
                        embedding_blob=emb,
                    )
                else:
                    content_str = f"Owner said: {fact_body}"
                    emb = self.retriever.encode_for_storage(content_str)
                    mem_id = self.db.add_memory(
                        content=content_str,
                        category=category,
                        importance=importance,
                        embedding_blob=emb,
                    )
                if mem_id > 0:
                    saved += 1
        return saved

    def run_idle_consolidation(self) -> int:
        """Summarize unconsolidated OWNER chat statements into durable facts while LAX is IDLE (ignoring LAX's own lines)."""
        rows = self.db.fetch_unconsolidated_chats(limit=24)
        if len(rows) < self.min_rows:
            return 0

        # Do not mark chats consolidated when LLM server is offline
        if not self.llm_client.is_healthy():
            return 0

        chat_ids = [r[0] for r in rows]
        # Filter strictly to role == 'user', non-distress, and non-credential lines
        owner_statements = [
            f"Owner: {msg}"
            for _, role, msg in rows
            if (
                role.lower() == "user"
                and len(msg.strip()) > 6
                and not is_distress_message(msg)
                and not contains_sensitive_credentials(msg)
            )
        ]

        if not owner_statements:
            self.db.mark_chats_consolidated(chat_ids)
            return 0

        transcript = "\n".join(owner_statements)
        prompt = [
            {
                "role": "system",
                "content": (
                    "Extract up to 2 durable facts about the Owner (preferences, nicknames, projects, important dates/events) "
                    "strictly from the Owner's statements below. Output one short bullet line per fact starting "
                    "with '- Owner '. If no durable facts exist, output 'NONE'."
                ),
            },
            {"role": "user", "content": transcript},
        ]
        summary_sentences = list(self.llm_client.stream_chat_sentences(prompt, temperature=0.2, max_tokens=80))
        full_text = "\n".join(summary_sentences).strip()

        lower_full = full_text.lower()
        if (
            not full_text
            or "trouble connecting to my local language server" in lower_full
            or "couldn't reach your instabox cloud language server" in lower_full
        ):
            return 0

        # Split both on newlines and inline '- Owner ' bullet markers in case sentence streaming merged lines
        candidate_lines = re.split(r"(?:\r?\n)+|(?<=[.!?])\s+(?=[-*•]\s+)|(?=\s+[-*•]\s+Owner\b)", full_text)

        facts_added = 0
        for line in candidate_lines:
            cleaned = line.strip().lstrip("-*•").strip()
            if (
                cleaned
                and cleaned.upper() != "NONE"
                and len(cleaned) > 10
                and "trouble connecting" not in cleaned.lower()
                and not contains_sensitive_credentials(cleaned)
            ):
                emb = self.retriever.encode_for_storage(cleaned)
                self.db.add_memory(
                    content=cleaned,
                    category="consolidated",
                    importance=0.65,
                    embedding_blob=emb,
                )
                facts_added += 1

        self.db.mark_chats_consolidated(chat_ids)
        self.logger.info("Idle consolidation processed %d chat rows (%d owner facts saved).", len(chat_ids), facts_added)
        return facts_added
