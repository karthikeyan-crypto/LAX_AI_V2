"""Explicit WhatsApp Confirmation State Machine, Unforgeable Local Tickets & Durable Send Journal.

Guarantees:
1. Every WhatsApp messaging flow progresses through explicit named states (`WhatsAppFlowState`)
   supporting multi-turn collection (missing recipient -> missing message -> duplicate selection ->
   prepared -> confirmation -> sending -> sent/unverified/cancelled/expired/failed).
2. Confirmation tickets (`LocalConfirmationTicket`) are signed with an in-memory per-process
   256-bit HMAC key that is NEVER exported, serialized to cloud prompts, or accepted from LLM output.
   A ticket is cryptographically bound to `(operation_id, recipient, phone, message_sha256, expires_at)`
   and is strictly single-use (consumed atomically right before send attempt).
3. A durable local send-operation journal (`WhatsAppSendJournal`) persists operation state transitions
   (`PREPARED`, `CONFIRMED`, `SEND_ATTEMPTED`, `SENT_VERIFIED`, `SEND_UNVERIFIED`, `FAILED`, `CANCELLED`)
   using SHA-256 content fingerprints and masked recipient hints (never storing plaintext private messages
   or WhatsApp credentials in logs or cloud context), preventing duplicate sends across timeouts and restarts.
"""

from __future__ import annotations

import enum
import hashlib
import hmac
import json
import os
import secrets
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from lax.automation.browser_policy import mask_recipient_for_log


class WhatsAppFlowState(str, enum.Enum):
    """Canonical multi-turn state machine for WhatsApp voice & desktop messaging."""

    IDLE = "IDLE"
    WAITING_FOR_APPLICATION = "WAITING_FOR_APPLICATION"
    WAITING_FOR_RECIPIENT = "WAITING_FOR_RECIPIENT"
    WAITING_FOR_CONTACT_SELECTION = "WAITING_FOR_CONTACT_SELECTION"
    WAITING_FOR_MESSAGE = "WAITING_FOR_MESSAGE"
    MESSAGE_PREPARED = "MESSAGE_PREPARED"
    WAITING_FOR_SEND_CONFIRMATION = "WAITING_FOR_SEND_CONFIRMATION"
    SENDING = "SENDING"
    SENT = "SENT"
    SEND_UNVERIFIED = "SEND_UNVERIFIED"
    CANCELLED = "CANCELLED"
    FAILED = "FAILED"
    EXPIRED = "EXPIRED"


class SendJournalStatus(str, enum.Enum):
    """Durable lifecycle statuses recorded in the local send-operation journal."""

    PREPARED = "PREPARED"
    CONFIRMED = "CONFIRMED"
    SEND_ATTEMPTED = "SEND_ATTEMPTED"
    SENT_VERIFIED = "SENT_VERIFIED"
    SEND_UNVERIFIED = "SEND_UNVERIFIED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


def _sha256_text(text: str) -> str:
    normalized = " ".join(str(text or "").strip().split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def _normalize_target_key(recipient: str, phone: str = "") -> str:
    digits = "".join(ch for ch in str(phone or "") if ch.isdigit())
    if len(digits) >= 7:
        return f"phone:{digits}"
    norm = " ".join(str(recipient or "").strip().split()).casefold()
    return f"name:{norm}"


def compute_operation_fingerprint(recipient: str, message: str, phone: str = "") -> str:
    """Compute a deterministic SHA-256 fingerprint binding target and normalized message body."""
    target = _normalize_target_key(recipient, phone)
    msg_norm = " ".join(str(message or "").strip().split())
    return hashlib.sha256(f"{target}|{msg_norm}".encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class LocalConfirmationTicket:
    """Single-use, locally HMAC-signed approval ticket bound to one exact WhatsApp send operation."""

    operation_id: str
    recipient: str
    phone: str
    message_sha256: str
    issued_at_wall: float
    expires_at_wall: float
    speaker_verified: bool
    input_source: str  # "voice" or "gui_confirm_bar"
    signature: str


class LocalConfirmationAuthority:
    """Issues and validates unforgeable local confirmation tickets strictly inside the local process.

    Cloud LLM responses, forged JSON payloads, stale/replayed approvals, or approvals whose
    recipient/phone/message differ by a single character are rejected deterministically.
    """

    def __init__(self) -> None:
        self._secret: bytes = secrets.token_bytes(32)
        self._lock = threading.Lock()
        self._consumed_operation_ids: set[str] = set()

    def _compute_sig(
        self,
        operation_id: str,
        recipient: str,
        phone: str,
        message_sha256: str,
        issued_at_wall: float,
        expires_at_wall: float,
        speaker_verified: bool,
        input_source: str,
    ) -> str:
        payload = (
            f"{operation_id}|{recipient.strip().casefold()}|{''.join(c for c in phone if c.isdigit())}|"
            f"{message_sha256}|{issued_at_wall:.3f}|{expires_at_wall:.3f}|"
            f"{int(speaker_verified)}|{input_source}"
        ).encode("utf-8")
        return hmac.new(self._secret, payload, hashlib.sha256).hexdigest()

    def issue_ticket(
        self,
        *,
        operation_id: str,
        recipient: str,
        phone: str,
        message: str,
        ttl_s: float,
        speaker_verified: bool,
        input_source: str,
    ) -> LocalConfirmationTicket:
        """Issue a fresh local approval ticket ONLY from a trusted local voice or inline GUI confirmation path."""
        if input_source not in ("voice", "gui_confirm_bar"):
            raise PermissionError(f"Untrusted confirmation input source '{input_source}' cannot approve sending.")
        now = time.time()
        expires = now + max(1.0, float(ttl_s))
        msg_hash = _sha256_text(message)
        sig = self._compute_sig(
            operation_id, recipient, phone, msg_hash, now, expires, speaker_verified, input_source
        )
        return LocalConfirmationTicket(
            operation_id=operation_id,
            recipient=recipient,
            phone=phone,
            message_sha256=msg_hash,
            issued_at_wall=now,
            expires_at_wall=expires,
            speaker_verified=speaker_verified,
            input_source=input_source,
            signature=sig,
        )

    def validate_and_consume(
        self,
        ticket: LocalConfirmationTicket | Any,
        *,
        operation_id: str,
        recipient: str,
        phone: str,
        message: str,
        require_speaker: bool = True,
    ) -> tuple[bool, str]:
        """Verify ticket authenticity, freshness, single-use status, speaker auth, and exact binding."""
        if not isinstance(ticket, LocalConfirmationTicket):
            return False, "Missing or forged confirmation ticket."

        if ticket.input_source not in ("voice", "gui_confirm_bar"):
            return False, "Confirmation did not originate from a trusted local input path."

        if require_speaker and ticket.input_source == "voice" and not ticket.speaker_verified:
            return False, "Speaker verification was not satisfied for voice confirmation; please click Confirm / Send on screen."

        expected_sig = self._compute_sig(
            ticket.operation_id,
            ticket.recipient,
            ticket.phone,
            ticket.message_sha256,
            ticket.issued_at_wall,
            ticket.expires_at_wall,
            ticket.speaker_verified,
            ticket.input_source,
        )
        if not hmac.compare_digest(ticket.signature, expected_sig):
            return False, "Confirmation signature check failed (forged or tampered ticket)."

        now = time.time()
        if now > ticket.expires_at_wall:
            return False, "Confirmation ticket has expired."

        if ticket.operation_id != operation_id:
            return False, "Confirmation ticket belongs to a different pending operation."

        if ticket.recipient.strip().casefold() != recipient.strip().casefold():
            return False, "Confirmation recipient does not match the prepared recipient."

        t_digits = "".join(c for c in ticket.phone if c.isdigit())
        p_digits = "".join(c for c in phone if c.isdigit())
        if t_digits != p_digits:
            return False, "Confirmation phone number does not match the prepared recipient phone."

        actual_msg_hash = _sha256_text(message)
        if not hmac.compare_digest(ticket.message_sha256, actual_msg_hash):
            return False, "Confirmation message hash does not match the prepared message text."

        with self._lock:
            if ticket.operation_id in self._consumed_operation_ids:
                return False, "Confirmation ticket was already used (replay blocked)."
            self._consumed_operation_ids.add(ticket.operation_id)

        return True, "OK"


@dataclass
class SendJournalEntry:
    """Privacy-preserving durable record of a WhatsApp send attempt (no plaintext message body persisted)."""

    operation_id: str
    fingerprint: str
    message_sha256: str
    recipient_hint: str
    phone_suffix: str
    status: str
    created_at: float
    updated_at: float
    delivery_note: str = ""


class WhatsAppSendJournal:
    """Atomic, durable local JSON journal preventing duplicate sends across timeouts and restarts."""

    def __init__(self, journal_path: Path, cooldown_s: float = 120.0, max_entries: int = 200) -> None:
        self.path = journal_path
        self.cooldown_s = max(10.0, float(cooldown_s))
        self.max_entries = max(20, int(max_entries))
        self._lock = threading.RLock()
        self._entries: dict[str, SendJournalEntry] = {}
        self._load()

    def _load(self) -> None:
        with self._lock:
            if not self.path.is_file():
                self._entries = {}
                return
            try:
                raw = json.loads(self.path.read_text(encoding="utf-8"))
                if not isinstance(raw, dict):
                    self._entries = {}
                    return
                loaded: dict[str, SendJournalEntry] = {}
                for op_id, item in raw.get("entries", {}).items():
                    if isinstance(item, dict):
                        loaded[op_id] = SendJournalEntry(
                            operation_id=str(item.get("operation_id", op_id)),
                            fingerprint=str(item.get("fingerprint", "")),
                            message_sha256=str(item.get("message_sha256", "")),
                            recipient_hint=str(item.get("recipient_hint", "unknown")),
                            phone_suffix=str(item.get("phone_suffix", "")),
                            status=str(item.get("status", SendJournalStatus.FAILED.value)),
                            created_at=float(item.get("created_at", 0.0)),
                            updated_at=float(item.get("updated_at", 0.0)),
                            delivery_note=str(item.get("delivery_note", "")),
                        )
                self._entries = loaded
            except Exception:
                # Fail safely without crashing startup on corrupted journal
                self._entries = {}

    def _persist(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Keep only the most recent `max_entries`
        sorted_items = sorted(self._entries.values(), key=lambda e: e.updated_at, reverse=True)[: self.max_entries]
        self._entries = {e.operation_id: e for e in sorted_items}
        payload = {
            "version": 1,
            "entries": {
                e.operation_id: {
                    "operation_id": e.operation_id,
                    "fingerprint": e.fingerprint,
                    "message_sha256": e.message_sha256,
                    "recipient_hint": e.recipient_hint,
                    "phone_suffix": e.phone_suffix,
                    "status": e.status,
                    "created_at": e.created_at,
                    "updated_at": e.updated_at,
                    "delivery_note": e.delivery_note,
                }
                for e in sorted_items
            },
        }
        tmp_path = self.path.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        try:
            if os.name != "nt":
                os.chmod(tmp_path, 0o600)
        except OSError:
            pass
        tmp_path.replace(self.path)

    def record_status(
        self,
        *,
        operation_id: str,
        recipient: str,
        message: str,
        status: SendJournalStatus,
        phone: str = "",
        delivery_note: str = "",
    ) -> SendJournalEntry:
        """Create or update an operation record atomically on disk before/after send transitions."""
        now = time.time()
        fp = compute_operation_fingerprint(recipient, message, phone)
        msg_hash = _sha256_text(message)
        digits = "".join(c for c in str(phone or "") if c.isdigit())
        phone_suffix = digits[-4:] if len(digits) >= 4 else ""

        with self._lock:
            existing = self._entries.get(operation_id)
            created_at = existing.created_at if existing is not None else now
            entry = SendJournalEntry(
                operation_id=operation_id,
                fingerprint=fp,
                message_sha256=msg_hash,
                recipient_hint=mask_recipient_for_log(recipient or phone),
                phone_suffix=phone_suffix,
                status=status.value,
                created_at=created_at,
                updated_at=now,
                delivery_note=delivery_note,
            )
            self._entries[operation_id] = entry
            self._persist()
            return entry

    def get_entry(self, operation_id: str) -> SendJournalEntry | None:
        with self._lock:
            return self._entries.get(operation_id)

    def find_blocking_duplicate(self, fingerprint: str) -> SendJournalEntry | None:
        """Block resending if an identical fingerprint is SENT_VERIFIED, SEND_ATTEMPTED, or SEND_UNVERIFIED within cooldown.

        Ambiguous (`SEND_ATTEMPTED` / `SEND_UNVERIFIED`) sends block automatic resends even longer
        (up to 10x cooldown) so restarts/timeouts NEVER trigger accidental duplicate messages.
        """
        now = time.time()
        with self._lock:
            for entry in sorted(self._entries.values(), key=lambda e: e.updated_at, reverse=True):
                if entry.fingerprint != fingerprint:
                    continue
                age = now - entry.updated_at
                if entry.status == SendJournalStatus.SENT_VERIFIED.value and age <= self.cooldown_s:
                    return entry
                if entry.status in (
                    SendJournalStatus.SEND_ATTEMPTED.value,
                    SendJournalStatus.SEND_UNVERIFIED.value,
                ) and age <= max(self.cooldown_s * 10.0, 900.0):
                    return entry
        return None

    def get_unresolved_operations(self) -> list[SendJournalEntry]:
        """Return operations left in SEND_ATTEMPTED or SEND_UNVERIFIED (e.g., after a crash or restart)."""
        with self._lock:
            return [
                e
                for e in sorted(self._entries.values(), key=lambda x: x.updated_at, reverse=True)
                if e.status in (SendJournalStatus.SEND_ATTEMPTED.value, SendJournalStatus.SEND_UNVERIFIED.value)
            ]


@dataclass
class PendingWhatsAppOperation:
    """Explicit multi-turn state object tracking a single WhatsApp voice/GUI messaging workflow."""

    operation_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    state: WhatsAppFlowState = WhatsAppFlowState.IDLE
    recipient: str = ""
    phone: str = ""
    message: str = ""
    attachment_path: str = ""
    candidates: list[dict[str, str]] = field(default_factory=list)
    created_at_mono: float = field(default_factory=time.monotonic)
    updated_at_mono: float = field(default_factory=time.monotonic)
    timeout_s: float = 45.0

    def touch(self) -> None:
        self.updated_at_mono = time.monotonic()

    def is_expired(self) -> bool:
        return (time.monotonic() - self.updated_at_mono) > self.timeout_s
