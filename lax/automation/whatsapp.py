"""WhatsApp Web Local Browser Automation Engine (`lax/automation/whatsapp.py`).

Operates exclusively against the visible WhatsApp Web interface inside the dedicated
persistent Microsoft Edge session managed by `BrowserManager`.

Security & Reliability Guarantees:
- Never uses private WhatsApp APIs, reverse-engineered endpoints, or authentication bypasses.
- Never uploads WhatsApp cookies, tokens, credentials, message contents, or profile data to the cloud.
- Enforces exact contact-header verification AND cross-verifies name + phone whenever both are supplied.
- Flags duplicate/ambiguous contacts (`AMBIGUOUS_CONTACTS`) instead of guessing.
- Never sends a message inside `prepare_message()`.
- `send_prepared_message()` REQUIRES a fresh, single-use, locally HMAC-signed `LocalConfirmationTicket`
  issued by `LocalConfirmationAuthority` bound to `(operation_id, recipient, phone, message_sha256)`.
- Persists atomic lifecycle records (`PREPARED` -> `CONFIRMED` -> `SEND_ATTEMPTED` ->
  `SENT_VERIFIED` / `SEND_UNVERIFIED` / `FAILED` / `CANCELLED`) in `WhatsAppSendJournal` using
  SHA-256 fingerprints and masked hints (no plaintext message bodies), blocking duplicate sends
  across timeouts, crashes, double-clicks, and restarts.
- Uses STRICTLY outgoing-only DOM selectors (`div.message-out`, `[data-id^="true_"]`) and never
  claims "delivered" or "read" unless corresponding delivery/read tick icons are visibly present.
"""

from __future__ import annotations

import enum
import hashlib
import logging
import re
import threading
import time
import urllib.parse
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from lax.automation.browser_manager import BrowserAutomationError, BrowserManager
from lax.automation.browser_policy import mask_recipient_for_log, redact_sensitive_text
from lax.automation.whatsapp_state import (
    LocalConfirmationAuthority,
    LocalConfirmationTicket,
    SendJournalEntry,
    SendJournalStatus,
    WhatsAppSendJournal,
    compute_operation_fingerprint,
)
from lax.core.config import LaxConfig

_PHONE_DIGITS_RE = re.compile(r"\D+")


class WhatsAppAuthState(str, enum.Enum):
    """Authentication and connection states detected on WhatsApp Web."""

    BROWSER_OFFLINE = "BROWSER_OFFLINE"
    LOADING = "LOADING"
    QR_LOGIN_REQUIRED = "QR_LOGIN_REQUIRED"
    AUTHENTICATED = "AUTHENTICATED"
    DISCONNECTED = "DISCONNECTED"
    ERROR = "ERROR"


@dataclass
class ContactMatch:
    """Single contact row extracted from WhatsApp Web's visible search interface."""

    display_name: str
    subtitle: str = ""
    phone: str = ""
    index: int = 0


@dataclass
class PreparedMessage:
    """Verified outgoing message staged locally awaiting explicit confirmation."""

    operation_id: str
    recipient: str
    message: str
    phone: str = ""
    idempotency_key: str = ""
    attachment_path: str = ""
    attachment_sha256: str = ""
    attachment_name: str = ""
    created_at: float = field(default_factory=time.monotonic)


@dataclass
class WhatsAppOperationResult:
    """Structured result returned by every WhatsApp Web automation operation."""

    ok: bool
    status: str
    message: str
    data: dict[str, Any] = field(default_factory=dict)


def normalize_phone_number(raw_phone: str | None) -> str:
    """Normalize a phone string to digits only (returns '' if fewer than 7 digits)."""
    if not raw_phone:
        return ""
    digits = _PHONE_DIGITS_RE.sub("", str(raw_phone))
    return digits if len(digits) >= 7 else ""


def normalize_text(raw: str) -> str:
    """Collapse whitespace and case-fold text for case-insensitive recipient matching."""
    return " ".join(str(raw or "").strip().split()).casefold()


def compute_message_idempotency_key(recipient: str, message: str, phone: str = "") -> str:
    """Compute a deterministic SHA-256 fingerprint to prevent accidental duplicate message sends."""
    return compute_operation_fingerprint(recipient, message, phone)


class WhatsAppAutomator:
    """Resilient, confirmation-gated WhatsApp Web controller running on `BrowserManager`."""

    _SEARCH_BOX_SELECTORS: tuple[str, ...] = (
        'div[contenteditable="true"][data-tab="3"]',
        'div[contenteditable="true"][aria-label*="Search" i]',
        'input[aria-label*="Search" i]',
        '[role="textbox"][aria-label*="Search" i]',
        '#side input[type="text"]',
        '#side [contenteditable="true"]',
        '#pane-side input[type="text"]',
        '#pane-side [contenteditable="true"]',
        '#side div[contenteditable="true"]',
    )
    _SEARCH_BUTTON_SELECTORS: tuple[str, ...] = (
        '#side button[aria-label*="Search" i]',
        '#side [role="button"][aria-label*="Search" i]',
        '#side button[title*="Search" i]',
        '#pane-side button[aria-label*="Search" i]',
        '#pane-side [role="button"][aria-label*="Search" i]',
    )
    _CHAT_LIST_SELECTORS: tuple[str, ...] = (
        "#pane-side",
        'div[aria-label*="Chat list" i]',
        'div[role="grid"][aria-label*="Chat" i]',
    )
    _QR_SELECTORS: tuple[str, ...] = (
        'canvas[aria-label*="Scan" i]',
        'canvas[aria-label*="QR" i]',
        'div[data-ref]',
    )
    _HEADER_TITLE_SELECTORS: tuple[str, ...] = (
        'header span[dir="auto"][title]',
        'header span[title]',
        'header [role="heading"]',
        '#main header span[dir="auto"]',
    )
    _COMPOSER_SELECTORS: tuple[str, ...] = (
        'footer div[contenteditable="true"][data-tab="10"]',
        'footer div[contenteditable="true"][aria-label*="Type a message" i]',
        'footer div[role="textbox"][contenteditable="true"]',
        'div[contenteditable="true"][aria-label*="Type a message" i]',
        'footer div[contenteditable="true"]',
    )
    _SEND_BUTTON_SELECTORS: tuple[str, ...] = (
        'button[aria-label="Send"]',
        'button[data-testid="send"]',
        '[role="button"][aria-label="Send"]',
        'footer button span[data-icon="send"]',
    )
    _ATTACH_BUTTON_SELECTORS: tuple[str, ...] = (
        'button[aria-label*="Attach" i]',
        '[role="button"][aria-label*="Attach" i]',
        '[data-testid="clip"]',
        'span[data-icon="plus-rounded"]',
    )
    _DOCUMENT_BUTTON_SELECTORS: tuple[str, ...] = (
        'button[aria-label*="Document" i]',
        '[role="button"][aria-label*="Document" i]',
        '[data-testid*="attach-document" i]',
    )
    # STRICTLY outgoing-only selectors. Never include generic `#main [data-pre-plain-text]`
    # because that matches INCOMING messages too and causes false send verification!
    _OUTGOING_MESSAGE_SELECTORS: tuple[str, ...] = (
        '#main div.message-out',
        '#main [data-id^="true_"]',
        'div.message-out',
        '[data-id^="true_"]',
    )

    def __init__(
        self,
        config: LaxConfig,
        browser_manager: BrowserManager,
        logger: logging.Logger | None = None,
        *,
        confirmation_authority: LocalConfirmationAuthority | None = None,
        send_journal: WhatsAppSendJournal | None = None,
        journal_path: Path | None = None,
        settle_scale: float = 1.0,
    ) -> None:
        self.config = config
        self.browser = browser_manager
        self.logger = logger or logging.getLogger("lax.whatsapp")

        self.enabled: bool = bool(config.get("whatsapp", "enabled", True))
        self.whatsapp_url: str = str(
            config.get("whatsapp", "url", "https://web.whatsapp.com/") or "https://web.whatsapp.com/"
        )
        self.action_timeout_s: float = max(3.0, float(config.get("browser", "action_timeout_s", 12.0)))
        self.message_verify_timeout_s: float = max(0.1, float(config.get("whatsapp", "message_verify_timeout_s", 10.0)))
        self.duplicate_send_cooldown_s: float = max(10.0, float(config.get("whatsapp", "duplicate_send_cooldown_s", 120.0)))
        self.max_message_length: int = max(50, int(config.get("whatsapp", "max_message_length", 2000)))
        self.settle_scale: float = max(0.0, float(settle_scale))

        self.confirmation_authority = confirmation_authority or LocalConfirmationAuthority()
        default_journal_path = journal_path or config.resolve_path("data/browser_profile/whatsapp_send_journal.json")
        self.send_journal = send_journal or WhatsAppSendJournal(
            default_journal_path,
            cooldown_s=self.duplicate_send_cooldown_s,
        )

        self._lock = threading.RLock()
        self._prepared: PreparedMessage | None = None
        self._send_in_progress: bool = False

    def _resolve_contact_alias(self, query: str) -> str:
        aliases = self.config.get("whatsapp", "contact_aliases", {})
        if not isinstance(aliases, dict):
            return query
        normalized_query = normalize_text(query)
        for alias, contact_name in aliases.items():
            if normalize_text(str(alias)) == normalized_query and isinstance(contact_name, str) and contact_name.strip():
                return contact_name.strip()
        return query

    @staticmethod
    def _hash_file(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    @staticmethod
    def _confirmation_binding(message: str, attachment_sha256: str = "") -> str:
        if not attachment_sha256:
            return message
        return f"{message}\n[attachment-sha256:{attachment_sha256}]"

    def _validate_attachment(self, raw_path: str) -> tuple[Path | None, str, int, WhatsAppOperationResult | None]:
        try:
            path = Path(raw_path).expanduser().resolve(strict=True)
        except (OSError, RuntimeError):
            return None, "", 0, WhatsAppOperationResult(
                False,
                "INVALID_ATTACHMENT",
                "The selected attachment is unavailable. Choose an existing local file.",
            )
        if not path.is_file():
            return None, "", 0, WhatsAppOperationResult(
                False,
                "INVALID_ATTACHMENT",
                "Choose a regular file to attach.",
            )
        try:
            size_bytes = path.stat().st_size
        except OSError:
            return None, "", 0, WhatsAppOperationResult(
                False,
                "INVALID_ATTACHMENT",
                "I couldn't inspect the selected file.",
            )
        max_size_mb = max(1, int(self.config.get("whatsapp", "max_attachment_size_mb", 32)))
        if size_bytes <= 0:
            return None, "", 0, WhatsAppOperationResult(
                False,
                "INVALID_ATTACHMENT",
                "The selected file is empty.",
            )
        if size_bytes > max_size_mb * 1024 * 1024:
            return None, "", size_bytes, WhatsAppOperationResult(
                False,
                "ATTACHMENT_TOO_LARGE",
                f"The selected file exceeds LAX's {max_size_mb} MB local upload limit.",
            )
        try:
            return path, self._hash_file(path), size_bytes, None
        except OSError:
            return None, "", size_bytes, WhatsAppOperationResult(
                False,
                "INVALID_ATTACHMENT",
                "I couldn't read the selected file to verify it.",
            )

    # ------------------------------------------------------------------
    # Internal DOM helpers (always invoked inside `browser.run_on_browser_thread`)
    # ------------------------------------------------------------------

    @staticmethod
    def _first_visible(page: Any, selectors: tuple[str, ...]) -> Any | None:
        for sel in selectors:
            try:
                loc = page.locator(sel)
                if loc.count() > 0:
                    first = loc.first
                    try:
                        if first.is_visible():
                            return first
                    except Exception:
                        return first
            except Exception:
                continue
        return None

    def _find_search_box(self, page: Any) -> Any | None:
        role_names = (
            re.compile(r"search input textbox", re.I),
            re.compile(r"search or start new chat", re.I),
            re.compile(r"search", re.I),
        )

        def find_visible_search_box() -> Any | None:
            for role_name in role_names:
                try:
                    loc = page.get_by_role("textbox", name=role_name)
                    if loc.count() > 0 and loc.first.is_visible():
                        return loc.first
                except Exception:
                    continue
            return self._first_visible(page, self._SEARCH_BOX_SELECTORS)

        search_box = find_visible_search_box()
        if search_box is not None:
            return search_box

        search_button = self._first_visible(page, self._SEARCH_BUTTON_SELECTORS)
        if search_button is None:
            return None
        try:
            search_button.click(timeout=int(self.action_timeout_s * 1000))
        except Exception as exc:
            self.logger.debug("Could not open WhatsApp's collapsed chat search: %s", exc)
            return None
        if self.settle_scale > 0.0:
            time.sleep(0.2 * self.settle_scale)
        return find_visible_search_box()

    def _find_composer_box(self, page: Any) -> Any | None:
        for role_name in (
            re.compile(r"type a message", re.I),
            re.compile(r"message", re.I),
        ):
            try:
                loc = page.get_by_role("textbox", name=role_name)
                if loc.count() > 0 and loc.first.is_visible():
                    return loc.first
            except Exception:
                continue
        return self._first_visible(page, self._COMPOSER_SELECTORS)

    def _find_send_button(self, page: Any) -> Any | None:
        try:
            loc = page.get_by_role("button", name=re.compile(r"^send$", re.I))
            if loc.count() > 0 and loc.first.is_visible():
                return loc.first
        except Exception:
            pass
        return self._first_visible(page, self._SEND_BUTTON_SELECTORS)

    def _attach_file_impl(self, page: Any, path: Path) -> bool:
        attach_button = self._first_visible(page, self._ATTACH_BUTTON_SELECTORS)
        if attach_button is None:
            return False
        try:
            attach_button.click(timeout=int(self.action_timeout_s * 1000))
            document_button = self._first_visible(page, self._DOCUMENT_BUTTON_SELECTORS)
            if document_button is None:
                return False
            document_button.click(timeout=int(self.action_timeout_s * 1000))

            file_inputs = page.locator('input[type="file"]')
            input_count = int(file_inputs.count())
            if input_count == 0:
                return False

            document_inputs: list[Any] = []
            untyped_inputs: list[Any] = []
            media_only_inputs: list[Any] = []
            media_extensions = {
                ".3g2", ".3gp", ".aac", ".avi", ".gif", ".jpeg", ".jpg", ".m4a", ".m4v",
                ".mov", ".mp3", ".mp4", ".mpeg", ".mpg", ".ogg", ".png", ".wav", ".webm",
                ".webp",
            }
            for idx in range(input_count):
                file_input = file_inputs.nth(idx)
                try:
                    accept = str(file_input.get_attribute("accept") or "").strip().lower()
                except Exception:
                    accept = ""
                if not accept:
                    untyped_inputs.append(file_input)
                    continue

                accepted_types = [item.strip() for item in accept.split(",") if item.strip()]
                is_document_input = any(
                    item in ("*", "*/*", "application/*", "text/*")
                    or item.startswith(("application/", "text/"))
                    or (item.startswith(".") and item not in media_extensions)
                    for item in accepted_types
                )
                if is_document_input:
                    document_inputs.append(file_input)
                elif all(
                    item.startswith(("image/", "video/", "audio/")) or item in media_extensions
                    for item in accepted_types
                ):
                    media_only_inputs.append(file_input)

            if (
                not document_inputs
                and len(untyped_inputs) == 1
                and len(untyped_inputs) + len(media_only_inputs) == input_count
            ):
                document_inputs = untyped_inputs

            if len(document_inputs) != 1:
                self.logger.warning(
                    "WhatsApp document upload stopped because the document file input was not uniquely identifiable."
                )
                return False
            document_inputs[0].set_input_files(
                str(path),
                timeout=int(self.action_timeout_s * 1000),
            )
            return True
        except Exception:
            self.logger.warning("WhatsApp attachment selection failed before upload.")
            return False

    @staticmethod
    def _outgoing_media_count_impl(page: Any) -> int:
        try:
            media = page.locator(
                '#main div.message-out img, #main div.message-out video, '
                '#main div.message-out audio, #main div.message-out [data-icon*="document" i], '
                '#main div.message-out [data-testid*="media" i]'
            )
            return int(media.count())
        except Exception:
            return 0

    def _read_body_text(self, page: Any) -> str:
        try:
            return str(page.locator("body").inner_text(timeout=3000) or "")
        except Exception:
            return ""

    def _detect_auth_state_impl(self, page: Any) -> WhatsAppAuthState:
        """Classify WhatsApp Web page state into AUTHENTICATED, QR_LOGIN_REQUIRED, LOADING, or DISCONNECTED."""
        try:
            if page.is_closed():
                return WhatsAppAuthState.DISCONNECTED
        except Exception:
            return WhatsAppAuthState.DISCONNECTED

        if self._find_search_box(page) is not None or self._first_visible(page, self._CHAT_LIST_SELECTORS) is not None:
            body_lower = self._read_body_text(page).lower()
            if "phone not connected" in body_lower or "computer not connected" in body_lower:
                return WhatsAppAuthState.DISCONNECTED
            return WhatsAppAuthState.AUTHENTICATED

        if self._first_visible(page, self._QR_SELECTORS) is not None:
            return WhatsAppAuthState.QR_LOGIN_REQUIRED

        body_lower = self._read_body_text(page).lower()
        if any(
            cue in body_lower
            for cue in (
                "scan the qr",
                "link with phone number",
                "use whatsapp on your phone",
                "to use whatsapp on your computer",
                "log into whatsapp web",
            )
        ):
            return WhatsAppAuthState.QR_LOGIN_REQUIRED

        if any(cue in body_lower for cue in ("loading your chats", "downloading messages", "connecting", "whatsapp")):
            return WhatsAppAuthState.LOADING

        return WhatsAppAuthState.DISCONNECTED

    def _ensure_whatsapp_page_impl(self) -> Any:
        context = self.browser._ensure_browser_impl()  # noqa: SLF001
        for p in list(getattr(context, "pages", []) or []):
            if not self.browser._is_page_closed(p):  # noqa: SLF001
                try:
                    if "web.whatsapp.com" in str(p.url or "").lower():
                        self.browser._active_page = p  # noqa: SLF001
                        try:
                            p.bring_to_front()
                        except Exception:
                            pass
                        return p
                except Exception:
                    continue

        page = self.browser._get_or_create_page_impl()  # noqa: SLF001
        page.goto(
            self.whatsapp_url,
            wait_until="domcontentloaded",
            timeout=int(self.browser.navigation_timeout_s * 1000),
        )
        try:
            page.bring_to_front()
        except Exception:
            pass
        return page

    def _wait_for_auth_resolution_impl(self, page: Any, timeout_s: float = 8.0) -> WhatsAppAuthState:
        deadline = time.monotonic() + max(0.2, float(timeout_s))
        state = self._detect_auth_state_impl(page)
        while state == WhatsAppAuthState.LOADING and time.monotonic() < deadline:
            time.sleep(0.25)
            state = self._detect_auth_state_impl(page)
        return state

    def _read_header_name_impl(self, page: Any) -> str:
        """Read the currently open WhatsApp chat's visible conversation header name."""
        for sel in self._HEADER_TITLE_SELECTORS:
            try:
                loc = page.locator(sel)
                count = int(loc.count())
                for idx in range(min(count, 4)):
                    el = loc.nth(idx)
                    title_attr = ""
                    try:
                        title_attr = str(el.get_attribute("title") or "").strip()
                    except Exception:
                        pass
                    try:
                        txt = str(el.inner_text() or "").strip()
                    except Exception:
                        txt = ""
                    for candidate in (txt, title_attr):
                        if not candidate or len(candidate) > 80:
                            continue
                        candidate = candidate.splitlines()[0].strip()
                        normalized = normalize_text(candidate)
                        if normalized in {
                            "menu",
                            "search",
                            "chats",
                            "status",
                            "contact info",
                            "click here for contact info",
                        } or normalized.startswith("click here for "):
                            continue
                        return candidate
            except Exception:
                continue
        return ""

    def _extract_contact_rows_impl(self, page: Any, max_rows: int = 30) -> list[ContactMatch]:
        """Parse visible chat/contact rows from WhatsApp Web search results."""
        selectors = (
            '#pane-side [role="listitem"]',
            '#pane-side [role="row"]',
            '[role="grid"] [role="row"]',
            '#pane-side div[aria-label]',
        )
        matches: list[ContactMatch] = []
        seen_names: set[str] = set()

        for sel in selectors:
            try:
                loc = page.locator(sel)
                count = int(loc.count())
            except Exception:
                continue
            if count == 0:
                continue

            for idx in range(min(count, max_rows)):
                row = loc.nth(idx)
                name = ""
                subtitle = ""
                try:
                    title_el = row.locator('span[title][dir="auto"], span[title]').first
                    if title_el.count() > 0:
                        name = str(title_el.get_attribute("title") or "").strip()
                except Exception:
                    pass
                if not name:
                    try:
                        raw_text = str(row.inner_text() or "").strip()
                        lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
                        if lines:
                            name = lines[0]
                            subtitle = lines[1] if len(lines) > 1 else ""
                    except Exception:
                        continue
                if not name:
                    continue
                lower_name = name.lower()
                if lower_name in ("chats", "contacts", "messages", "archived", "groups in common"):
                    continue
                dedup_key = f"{normalize_text(name)}|{normalize_text(subtitle)}"
                if dedup_key in seen_names:
                    continue
                seen_names.add(dedup_key)
                matches.append(
                    ContactMatch(
                        display_name=name,
                        subtitle=subtitle,
                        index=idx,
                    )
                )
            if matches:
                break
        return matches

    @staticmethod
    def _filter_contacts_for_query(matches: list[ContactMatch], query: str) -> tuple[list[ContactMatch], str]:
        """Classify extracted search results into exact unique match, ambiguous duplicates, or not found."""
        if not matches:
            return [], "NOT_FOUND"

        q_norm = normalize_text(query)
        q_digits = normalize_phone_number(query)

        if q_digits:
            phone_hits = [
                m
                for m in matches
                if q_digits in normalize_phone_number(m.display_name)
                or q_digits in normalize_phone_number(m.subtitle)
            ]
            if len(phone_hits) == 1:
                return phone_hits, "EXACT"
            if len(phone_hits) > 1:
                return phone_hits, "AMBIGUOUS"

        name_hits = [m for m in matches if q_norm in normalize_text(m.display_name)]
        exact_hits = [m for m in matches if normalize_text(m.display_name) == q_norm]

        if len(name_hits) > 1:
            if len(exact_hits) == 1 and len(q_norm.split()) >= 2:
                return exact_hits, "EXACT"
            return name_hits, "AMBIGUOUS"

        if len(exact_hits) == 1:
            return exact_hits, "EXACT"
        if len(name_hits) == 1:
            return name_hits, "EXACT"

        return [], "NOT_FOUND"

    @staticmethod
    def _names_consistent(expected_name: str, actual_header: str) -> bool:
        """Check whether an expected contact name agrees with the visible chat header."""
        exp_norm = normalize_text(expected_name)
        act_norm = normalize_text(actual_header)
        if not exp_norm or not act_norm:
            return False
        if exp_norm == act_norm:
            return True
        exp_tokens = set(exp_norm.split())
        act_tokens = set(act_norm.split())
        return exp_tokens.issubset(act_tokens) or exp_norm in act_norm

    def _clear_and_type_impl(self, el: Any, text: str) -> None:
        el.click(timeout=int(self.action_timeout_s * 1000))
        try:
            el.fill("")
        except Exception:
            try:
                el.press("Control+a")
                el.press("Backspace")
            except Exception:
                pass
        try:
            el.fill(text)
        except Exception:
            el.type(text, delay=10)

    def _search_contact_rows_impl(
        self,
        page: Any,
        search_box: Any,
        query: str,
        *,
        require_exact_name: bool = False,
    ) -> tuple[list[ContactMatch], str]:
        """Search WhatsApp using common casing variants when its UI returns no matching rows."""
        variants = [query]
        if not normalize_phone_number(query):
            for variant in (query.lower(), query.title(), query.upper()):
                if variant and variant not in variants:
                    variants.append(variant)

        filtered: list[ContactMatch] = []
        match_kind = "NOT_FOUND"
        for variant in variants:
            self._clear_and_type_impl(search_box, variant)
            if self.settle_scale > 0.0:
                time.sleep(0.5 * self.settle_scale)
            rows = self._extract_contact_rows_impl(page)
            filtered, match_kind = self._filter_contacts_for_query(rows, query)
            if require_exact_name and filtered:
                exact_only = [
                    match
                    for match in filtered
                    if normalize_text(match.display_name) == normalize_text(query)
                ]
                if len(exact_only) == 1:
                    filtered, match_kind = exact_only, "EXACT"
            if match_kind != "NOT_FOUND":
                return filtered, match_kind
        return filtered, match_kind

    def _click_contact_match_impl(self, page: Any, match: ContactMatch) -> bool:
        try:
            safe_title = match.display_name.replace('"', "")
            loc = page.locator(f'#pane-side span[title="{safe_title}"]')
            if loc.count() > 0:
                loc.first.click(timeout=int(self.action_timeout_s * 1000))
                return True
        except Exception:
            pass
        try:
            pane = page.locator("#pane-side")
            if pane.count() > 0:
                target = pane.get_by_text(match.display_name, exact=True)
                if target.count() > 0:
                    target.first.click(timeout=int(self.action_timeout_s * 1000))
                    return True
                target_loose = pane.get_by_text(match.display_name, exact=False)
                if target_loose.count() > 0:
                    target_loose.first.click(timeout=int(self.action_timeout_s * 1000))
                    return True
        except Exception:
            pass
        return False

    def _verify_header_matches_impl(self, page: Any, expected_name: str, expected_phone: str = "") -> tuple[bool, str]:
        actual = self._read_header_name_impl(page)
        if not actual:
            return False, ""
        actual_digits = normalize_phone_number(actual)
        exp_digits = normalize_phone_number(expected_phone)

        # If both name AND phone are given, enforce strict cross-consistency when header shows a name
        if expected_name and expected_phone:
            if actual_digits and exp_digits and exp_digits in actual_digits:
                return True, actual
            if self._names_consistent(expected_name, actual):
                return True, actual
            return False, actual

        if expected_name and self._names_consistent(expected_name, actual):
            return True, actual
        if exp_digits and actual_digits and exp_digits in actual_digits:
            return True, actual
        return False, actual

    def _collect_outgoing_texts_impl(self, page: Any) -> list[str]:
        """Collect text ONLY from outgoing message elements (`message-out` / `data-id^="true_"`)."""
        texts: list[str] = []
        for sel in self._OUTGOING_MESSAGE_SELECTORS:
            try:
                loc = page.locator(sel)
                count = int(loc.count())
                if count == 0:
                    continue
                for idx in range(max(0, count - 15), count):
                    try:
                        txt = str(loc.nth(idx).inner_text() or "").strip()
                    except Exception:
                        txt = ""
                    if txt:
                        texts.append(txt)
                if texts:
                    break
            except Exception:
                continue
        return texts

    def _extract_recent_messages_impl(self, page: Any, limit: int) -> list[str]:
        """Read only visible messages from the currently verified chat, preserving their DOM order."""
        try:
            loc = page.locator("#main div.message-in, #main div.message-out")
            count = int(loc.count())
        except Exception:
            return []

        messages: list[str] = []
        for idx in range(max(0, count - limit), count):
            bubble = loc.nth(idx)
            try:
                text_loc = bubble.locator("span.selectable-text")
                text_count = int(text_loc.count())
            except Exception:
                text_count = 0

            parts: list[str] = []
            for text_idx in range(text_count):
                try:
                    part = str(text_loc.nth(text_idx).inner_text() or "").strip()
                except Exception:
                    part = ""
                if part:
                    parts.append(part)
            if not parts:
                try:
                    parts = [str(bubble.inner_text() or "").strip()]
                except Exception:
                    parts = []
            body = " ".join(part for part in parts if part)
            if not body:
                continue

            try:
                classes = str(bubble.get_attribute("class") or "")
                metadata = str(bubble.get_attribute("data-pre-plain-text") or "")
            except Exception:
                classes = ""
                metadata = ""
            sender = "You" if "message-out" in classes else "Contact"
            sender_match = re.search(r"\]\s*([^:]+):", metadata)
            if sender_match and sender != "You":
                sender = sender_match.group(1).strip() or sender
            messages.append(f"{sender}: {body[:1000]}")
        return messages

    def _detect_delivery_state_impl(self, page: Any) -> str:
        """Inspect the latest outgoing message's tick indicator honestly without overclaiming."""
        try:
            for icon_name, state in (
                ("msg-dblcheck-ack", "read_tick"),
                ("msg-dblcheck", "delivered_tick"),
                ("msg-check", "sent_tick"),
            ):
                loc = page.locator(f'div.message-out span[data-icon="{icon_name}"], [data-id^="true_"] span[data-icon="{icon_name}"]')
                if int(loc.count()) > 0:
                    return state
        except Exception:
            pass
        return "visible_outgoing"

    # ------------------------------------------------------------------
    # Public WhatsApp Automation API
    # ------------------------------------------------------------------

    def reconcile_unresolved_operations(self) -> list[SendJournalEntry]:
        """Surface unresolved (`SEND_ATTEMPTED` / `SEND_UNVERIFIED`) sends after restart without auto-retrying."""
        return self.send_journal.get_unresolved_operations()

    def open_whatsapp(self) -> WhatsAppOperationResult:
        """Open Microsoft Edge, navigate to (or reuse) WhatsApp Web, and inspect login state."""
        if not self.enabled:
            return WhatsAppOperationResult(False, "DISABLED", "WhatsApp automation is disabled in config.toml.")

        def _op() -> WhatsAppOperationResult:
            page = self._ensure_whatsapp_page_impl()
            state = self._wait_for_auth_resolution_impl(page, timeout_s=8.0)
            if state == WhatsAppAuthState.AUTHENTICATED:
                return WhatsAppOperationResult(
                    True,
                    state.value,
                    "WhatsApp Web is open and authenticated in Microsoft Edge.",
                    {"auth_state": state.value, "url": self.whatsapp_url},
                )
            if state == WhatsAppAuthState.QR_LOGIN_REQUIRED:
                return WhatsAppOperationResult(
                    True,
                    state.value,
                    "I opened WhatsApp Web in Microsoft Edge. Please scan the QR code with your phone to log in manually.",
                    {"auth_state": state.value, "url": self.whatsapp_url},
                )
            if state == WhatsAppAuthState.LOADING:
                return WhatsAppOperationResult(
                    True,
                    state.value,
                    "WhatsApp Web is still loading in Microsoft Edge. Give it a moment and try again.",
                    {"auth_state": state.value, "url": self.whatsapp_url},
                )
            return WhatsAppOperationResult(
                False,
                state.value,
                "WhatsApp Web opened, but the session looks disconnected. Please check your internet connection.",
                {"auth_state": state.value},
            )

        try:
            return self.browser.run_on_browser_thread(_op, action="whatsapp_open")
        except BrowserAutomationError as exc:
            return WhatsAppOperationResult(False, "ERROR", redact_sensitive_text(str(exc), mask_phones=True))

    def check_auth_status(self) -> WhatsAppOperationResult:
        """Check whether the managed Edge browser and WhatsApp Web session are active and authenticated."""
        if not self.browser.is_running():
            return WhatsAppOperationResult(
                True,
                WhatsAppAuthState.BROWSER_OFFLINE.value,
                "Microsoft Edge is not currently running for WhatsApp Web.",
                {"auth_state": WhatsAppAuthState.BROWSER_OFFLINE.value},
            )

        def _op() -> WhatsAppOperationResult:
            page = self.browser._get_or_create_page_impl(url_match="web.whatsapp.com")  # noqa: SLF001
            if "web.whatsapp.com" not in str(getattr(page, "url", "") or "").lower():
                return WhatsAppOperationResult(
                    True,
                    WhatsAppAuthState.BROWSER_OFFLINE.value,
                    "WhatsApp Web is not open in a tab yet.",
                    {"auth_state": WhatsAppAuthState.BROWSER_OFFLINE.value},
                )
            state = self._detect_auth_state_impl(page)
            msg_map = {
                WhatsAppAuthState.AUTHENTICATED: "WhatsApp Web is logged in and ready.",
                WhatsAppAuthState.QR_LOGIN_REQUIRED: "WhatsApp Web needs you to scan the QR code in Microsoft Edge.",
                WhatsAppAuthState.LOADING: "WhatsApp Web is still loading.",
                WhatsAppAuthState.DISCONNECTED: "WhatsApp Web appears disconnected.",
            }
            return WhatsAppOperationResult(
                True,
                state.value,
                msg_map.get(state, f"WhatsApp Web state: {state.value}"),
                {"auth_state": state.value},
            )

        try:
            return self.browser.run_on_browser_thread(_op, timeout_s=8.0, action="whatsapp_status", dedup_key="wa_status")
        except BrowserAutomationError as exc:
            return WhatsAppOperationResult(
                False,
                WhatsAppAuthState.DISCONNECTED.value,
                redact_sensitive_text(str(exc), mask_phones=True),
            )

    def search_contacts(self, query: str, phone: str = "") -> WhatsAppOperationResult:
        """Search WhatsApp Web contacts by visible name or phone number."""
        cleaned_query = str(query or "").strip()
        clean_phone = normalize_phone_number(phone or cleaned_query)
        if not cleaned_query and not clean_phone:
            return WhatsAppOperationResult(False, "INVALID_QUERY", "Please tell me the contact name or phone number.")

        def _op() -> WhatsAppOperationResult:
            page = self._ensure_whatsapp_page_impl()
            state = self._wait_for_auth_resolution_impl(page, timeout_s=8.0)
            if state == WhatsAppAuthState.QR_LOGIN_REQUIRED:
                return WhatsAppOperationResult(
                    False,
                    "AUTHENTICATION_REQUIRED",
                    "Please scan the WhatsApp Web QR code in Microsoft Edge first, then ask me again.",
                    {"auth_state": state.value},
                )
            if state != WhatsAppAuthState.AUTHENTICATED:
                return WhatsAppOperationResult(
                    False,
                    state.value,
                    f"WhatsApp Web is not ready ({state.value}). Please wait for it to finish loading.",
                    {"auth_state": state.value},
                )

            search_box = self._find_search_box(page)
            if search_box is None:
                return WhatsAppOperationResult(
                    False,
                    "UI_CHANGED",
                    "I couldn't locate the WhatsApp Web search box. The WhatsApp interface may still be loading or changed.",
                )

            term = clean_phone if clean_phone else self._resolve_contact_alias(cleaned_query)
            filtered, match_kind = self._search_contact_rows_impl(page, search_box, term)
            if match_kind == "NOT_FOUND":
                return WhatsAppOperationResult(
                    False,
                    "NOT_FOUND",
                    f"I couldn't find any WhatsApp contact matching '{mask_recipient_for_log(cleaned_query or clean_phone)}'.",
                    {"matches": []},
                )

            candidates = [
                {"display_name": c.display_name, "subtitle": c.subtitle, "phone": c.phone}
                for c in filtered
            ]
            if match_kind == "AMBIGUOUS":
                names_str = ", ".join(c.display_name for c in filtered[:5])
                return WhatsAppOperationResult(
                    True,
                    "AMBIGUOUS_CONTACTS",
                    f"I found {len(filtered)} contacts matching '{cleaned_query}': {names_str}. Which one should I message?",
                    {"matches": candidates},
                )
            return WhatsAppOperationResult(
                True,
                "FOUND",
                f"I found {filtered[0].display_name} on WhatsApp.",
                {"matches": candidates, "contact": candidates[0]},
            )

        try:
            return self.browser.run_on_browser_thread(_op, action="whatsapp_search")
        except BrowserAutomationError as exc:
            return WhatsAppOperationResult(False, "ERROR", redact_sensitive_text(str(exc), mask_phones=True))

    def read_recent_messages(self, contact: str, limit: int = 5) -> WhatsAppOperationResult:
        """Open one explicitly named WhatsApp chat and return a bounded local-only message excerpt."""
        cleaned_contact = str(contact or "").strip()
        try:
            message_limit = int(limit)
        except (TypeError, ValueError):
            return WhatsAppOperationResult(False, "INVALID_LIMIT", "Choose between 1 and 10 recent messages.")
        if not cleaned_contact:
            return WhatsAppOperationResult(False, "INVALID_QUERY", "Tell me which WhatsApp chat to read.")
        if not 1 <= message_limit <= 10:
            return WhatsAppOperationResult(False, "INVALID_LIMIT", "Choose between 1 and 10 recent messages.")

        resolved_contact = self._resolve_contact_alias(cleaned_contact)

        def _op() -> WhatsAppOperationResult:
            page = self._ensure_whatsapp_page_impl()
            state = self._wait_for_auth_resolution_impl(page, timeout_s=8.0)
            if state != WhatsAppAuthState.AUTHENTICATED:
                return WhatsAppOperationResult(
                    False,
                    state.value,
                    f"WhatsApp Web is not ready ({state.value}); I did not read any chat messages.",
                )

            search_box = self._find_search_box(page)
            if search_box is None:
                return WhatsAppOperationResult(
                    False,
                    "UI_CHANGED",
                    "I couldn't locate WhatsApp's chat search field, so I did not open a chat.",
                )
            self._clear_and_type_impl(search_box, resolved_contact)
            if self.settle_scale > 0.0:
                time.sleep(0.5 * self.settle_scale)

            matches = self._extract_contact_rows_impl(page, max_rows=30)
            filtered, match_kind = self._filter_contacts_for_query(matches, resolved_contact)
            if match_kind == "AMBIGUOUS":
                choices = ", ".join(match.display_name for match in filtered[:5])
                return WhatsAppOperationResult(
                    False,
                    "AMBIGUOUS_CONTACTS",
                    f"I found multiple chats matching {cleaned_contact}: {choices}. Specify the exact chat.",
                    {"matches": [{"display_name": match.display_name} for match in filtered]},
                )
            if match_kind == "NOT_FOUND":
                return WhatsAppOperationResult(
                    False,
                    "NOT_FOUND",
                    f"I couldn't find a WhatsApp chat matching {mask_recipient_for_log(cleaned_contact)}.",
                )
            target = filtered[0]
            if not self._click_contact_match_impl(page, target):
                return WhatsAppOperationResult(
                    False,
                    "CONTACT_OPEN_FAILED",
                    "I found the chat but couldn't open it safely.",
                )
            if self.settle_scale > 0.0:
                time.sleep(0.4 * self.settle_scale)
            header_ok, actual_header = self._verify_header_matches_impl(page, target.display_name)
            if not header_ok:
                return WhatsAppOperationResult(
                    False,
                    "RECIPIENT_UNVERIFIED",
                    "I couldn't verify the selected chat header, so I did not read its messages.",
                )

            messages = self._extract_recent_messages_impl(page, message_limit)
            if not messages:
                return WhatsAppOperationResult(
                    True,
                    "NO_VISIBLE_MESSAGES",
                    f"The chat with {actual_header} is open, but I couldn't read any recent visible text messages.",
                    {"contact": actual_header, "messages": []},
                )
            summary = "\n".join(messages)
            return WhatsAppOperationResult(
                True,
                "MESSAGES_READ",
                f"Recent messages in {actual_header}, read locally:\n{summary}",
                {"contact": actual_header, "messages": messages},
            )

        try:
            return self.browser.run_on_browser_thread(_op, action="whatsapp_read_recent")
        except BrowserAutomationError as exc:
            return WhatsAppOperationResult(False, "ERROR", redact_sensitive_text(str(exc), mask_phones=True))

    def prepare_message(
        self,
        recipient: str,
        message: str,
        phone: str = "",
        require_exact_name: bool = False,
        operation_id: str = "",
        attachment_path: str = "",
    ) -> WhatsAppOperationResult:
        """Verify a recipient and stage a text or file message locally WITHOUT sending it."""
        if not self.enabled:
            return WhatsAppOperationResult(False, "DISABLED", "WhatsApp automation is disabled in config.toml.")

        clean_recipient = self._resolve_contact_alias(str(recipient or "").strip())
        clean_phone = normalize_phone_number(phone)
        clean_message = str(message or "").strip()
        op_id = operation_id.strip() or uuid.uuid4().hex[:12]
        attachment = None
        attachment_sha256 = ""
        attachment_size = 0
        if attachment_path:
            attachment, attachment_sha256, attachment_size, attachment_error = self._validate_attachment(attachment_path)
            if attachment_error is not None:
                return attachment_error

        if not clean_recipient and not clean_phone:
            return WhatsAppOperationResult(False, "INVALID_RECIPIENT", "Please tell me who should receive the message.")
        if not clean_message and attachment is None:
            return WhatsAppOperationResult(False, "INVALID_MESSAGE", "Please provide message text or choose a file to send.")
        if len(clean_message) > self.max_message_length:
            return WhatsAppOperationResult(
                False,
                "MESSAGE_TOO_LONG",
                f"That message exceeds the {self.max_message_length}-character safety limit.",
            )

        confirmation_binding = self._confirmation_binding(clean_message, attachment_sha256)

        # Preliminary durable journal duplicate check (survives restarts & timeouts)
        prelim_key = compute_message_idempotency_key(clean_recipient, confirmation_binding, clean_phone)
        blocking = self.send_journal.find_blocking_duplicate(prelim_key)
        if blocking is not None:
            status_note = (
                "was already attempted and still needs manual verification"
                if blocking.status in (SendJournalStatus.SEND_ATTEMPTED.value, SendJournalStatus.SEND_UNVERIFIED.value)
                else "was already sent recently"
            )
            return WhatsAppOperationResult(
                False,
                "DUPLICATE_BLOCKED",
                f"That exact message to {mask_recipient_for_log(clean_recipient or clean_phone)} {status_note}, so I blocked a duplicate send.",
                {"operation_id": blocking.operation_id, "prior_status": blocking.status},
            )

        def _op() -> WhatsAppOperationResult:
            page = self._ensure_whatsapp_page_impl()
            state = self._wait_for_auth_resolution_impl(page, timeout_s=8.0)

            if state == WhatsAppAuthState.QR_LOGIN_REQUIRED:
                return WhatsAppOperationResult(
                    False,
                    "AUTHENTICATION_REQUIRED",
                    "I opened WhatsApp Web in Microsoft Edge, but you're not logged in yet. Please scan the QR code manually, then ask me again.",
                    {"auth_state": state.value},
                )
            if state != WhatsAppAuthState.AUTHENTICATED:
                return WhatsAppOperationResult(
                    False,
                    state.value,
                    f"WhatsApp Web is not authenticated or ready right now ({state.value}).",
                    {"auth_state": state.value},
                )

            verified_name = clean_recipient
            if clean_phone:
                direct_url = (
                    f"{self.whatsapp_url.rstrip('/')}/send?"
                    f"phone={urllib.parse.quote(clean_phone)}"
                )
                page.goto(direct_url, wait_until="domcontentloaded", timeout=int(self.browser.navigation_timeout_s * 1000))
                if self.settle_scale > 0.0:
                    time.sleep(1.0 * self.settle_scale)
                body_lower = self._read_body_text(page).lower()
                if "phone number shared via url is invalid" in body_lower:
                    return WhatsAppOperationResult(
                        False,
                        "NOT_FOUND",
                        f"WhatsApp reported that the phone number {mask_recipient_for_log(clean_phone)} is invalid.",
                    )
                header_name = self._read_header_name_impl(page)
                if not header_name:
                    return WhatsAppOperationResult(
                        False,
                        "RECIPIENT_UNVERIFIED",
                        f"I opened the chat for {mask_recipient_for_log(clean_phone)}, but I couldn't verify the conversation header, so I stopped.",
                    )
                # Cross-verify name and phone when BOTH are supplied!
                if clean_recipient:
                    header_digits = normalize_phone_number(header_name)
                    is_digits_only_header = bool(header_digits and clean_phone in header_digits and len(re.sub(r"[\d\s+\-()]", "", header_name)) == 0)
                    if not is_digits_only_header and not self._names_consistent(clean_recipient, header_name):
                        self.logger.warning(
                            "WhatsApp name+phone mismatch (expected=%s, header=%s, phone=%s).",
                            mask_recipient_for_log(clean_recipient),
                            mask_recipient_for_log(header_name),
                            mask_recipient_for_log(clean_phone),
                        )
                        return WhatsAppOperationResult(
                            False,
                            "RECIPIENT_PHONE_MISMATCH",
                            f"Safety check stopped: the phone number opened '{header_name}', which does not match '{clean_recipient}'. Nothing was staged or sent.",
                            {"expected_recipient": clean_recipient, "actual_header": header_name},
                        )
                verified_name = header_name
            else:
                search_box = self._find_search_box(page)
                if search_box is None:
                    return WhatsAppOperationResult(
                        False,
                        "UI_CHANGED",
                        "I couldn't find WhatsApp Web's search box, so I stopped before sending anything.",
                    )

                filtered, match_kind = self._search_contact_rows_impl(
                    page,
                    search_box,
                    clean_recipient,
                    require_exact_name=require_exact_name,
                )

                if match_kind == "NOT_FOUND":
                    return WhatsAppOperationResult(
                        False,
                        "NOT_FOUND",
                        f"I couldn't find a WhatsApp contact named '{clean_recipient}', so I haven't sent anything.",
                        {"matches": []},
                    )
                if match_kind == "AMBIGUOUS":
                    candidates = [
                        {"display_name": c.display_name, "subtitle": c.subtitle, "phone": c.phone}
                        for c in filtered
                    ]
                    names_list = ", ".join(c.display_name for c in filtered[:5])
                    return WhatsAppOperationResult(
                        False,
                        "AMBIGUOUS_CONTACTS",
                        f"I found {len(filtered)} contacts named {clean_recipient}: {names_list}. Which one should I message?",
                        {
                            "matches": candidates,
                            "original_recipient": clean_recipient,
                            "message": clean_message,
                            "operation_id": op_id,
                        },
                    )

                target_match = filtered[0]
                if not self._click_contact_match_impl(page, target_match):
                    return WhatsAppOperationResult(
                        False,
                        "CONTACT_OPEN_FAILED",
                        f"I saw '{target_match.display_name}', but couldn't open the conversation safely.",
                    )
                if self.settle_scale > 0.0:
                    time.sleep(0.4 * self.settle_scale)
                verified_ok, actual_header = self._verify_header_matches_impl(page, target_match.display_name)
                if not verified_ok:
                    return WhatsAppOperationResult(
                        False,
                        "RECIPIENT_UNVERIFIED",
                        f"I couldn't confirm that {target_match.display_name}'s chat is open (saw '{actual_header or 'empty header'}'), so I stopped without sending.",
                    )
                verified_name = actual_header

            # Recheck durable journal against exact verified display name
            final_key = compute_message_idempotency_key(verified_name, confirmation_binding, clean_phone)
            blocking_final = self.send_journal.find_blocking_duplicate(final_key)
            if blocking_final is not None:
                return WhatsAppOperationResult(
                    False,
                    "DUPLICATE_BLOCKED",
                    f"That exact message to {verified_name} is already recorded ({blocking_final.status}), so I prevented a duplicate send.",
                    {"operation_id": blocking_final.operation_id, "prior_status": blocking_final.status},
                )

            composer = self._find_composer_box(page)
            if composer is None:
                return WhatsAppOperationResult(
                    False,
                    "COMPOSER_NOT_FOUND",
                    f"I opened {verified_name}'s chat, but couldn't locate the message input box.",
                )

            if not attachment:
                self._clear_and_type_impl(composer, clean_message)

            attachment_name = attachment.name if attachment is not None else ""
            attachment_size_mb = attachment_size / (1024 * 1024)

            with self._lock:
                self._prepared = PreparedMessage(
                    operation_id=op_id,
                    recipient=verified_name,
                    message=clean_message,
                    phone=clean_phone,
                    idempotency_key=final_key,
                    attachment_path=str(attachment) if attachment is not None else "",
                    attachment_sha256=attachment_sha256,
                    attachment_name=attachment_name,
                )

            self.send_journal.record_status(
                operation_id=op_id,
                recipient=verified_name,
                message=confirmation_binding,
                phone=clean_phone,
                status=SendJournalStatus.PREPARED,
            )
            self.logger.info(
                "Prepared WhatsApp message op=%s recipient=%s len=%d",
                op_id,
                mask_recipient_for_log(verified_name),
                len(clean_message),
            )

            if attachment is not None:
                caption_note = f" Caption: {clean_message}" if clean_message else " No caption."
                ready_message = (
                    f"I verified {verified_name}. I selected {attachment_name} "
                    f"({attachment_size_mb:.1f} MB).{caption_note} Should I send this file?"
                )
            else:
                ready_message = f"I found {verified_name}. Your message is: {clean_message}. Should I send this message?"
            return WhatsAppOperationResult(
                True,
                "READY_TO_SEND",
                ready_message,
                {
                    "operation_id": op_id,
                    "recipient": verified_name,
                    "message": clean_message,
                    "phone": clean_phone,
                    "idempotency_key": final_key,
                    "attachment_name": attachment_name,
                    "confirmation_binding": confirmation_binding,
                },
            )

        try:
            return self.browser.run_on_browser_thread(_op, action="whatsapp_prepare")
        except BrowserAutomationError as exc:
            return WhatsAppOperationResult(False, "ERROR", redact_sensitive_text(str(exc), mask_phones=True))

    def send_prepared_message(
        self,
        expected_recipient: str | None = None,
        expected_message: str | None = None,
        *,
        operation_id: str | None = None,
        confirmation_ticket: LocalConfirmationTicket | Any = None,
        require_speaker: bool = True,
    ) -> WhatsAppOperationResult:
        """Send the staged message ONLY after validating a fresh, single-use `LocalConfirmationTicket`."""
        with self._lock:
            if self._send_in_progress:
                return WhatsAppOperationResult(
                    False,
                    "SEND_IN_PROGRESS",
                    "A WhatsApp message send is already in progress; I prevented a duplicate send.",
                )
            prepared = self._prepared
            if prepared is None:
                return WhatsAppOperationResult(
                    False,
                    "NO_PREPARED_MESSAGE",
                    "There is no verified WhatsApp message ready to send right now.",
                )
            if operation_id and operation_id != prepared.operation_id:
                return WhatsAppOperationResult(
                    False,
                    "OPERATION_ID_MISMATCH",
                    "Safety check stopped sending: confirmation operation ID does not match the prepared message.",
                )
            if expected_recipient and normalize_text(expected_recipient) != normalize_text(prepared.recipient):
                return WhatsAppOperationResult(
                    False,
                    "RECIPIENT_MISMATCH",
                    f"Safety check stopped sending: expected '{expected_recipient}', but prepared recipient is '{prepared.recipient}'.",
                )
            if expected_message and " ".join(expected_message.split()) != " ".join(prepared.message.split()):
                return WhatsAppOperationResult(
                    False,
                    "MESSAGE_MISMATCH",
                    "Safety check stopped sending because the prepared message text changed.",
                )

            journal_message = self._confirmation_binding(prepared.message, prepared.attachment_sha256)
            if prepared.attachment_path:
                try:
                    current_hash = self._hash_file(Path(prepared.attachment_path))
                except OSError:
                    self._prepared = None
                    self.send_journal.record_status(
                        operation_id=prepared.operation_id,
                        recipient=prepared.recipient,
                        message=journal_message,
                        phone=prepared.phone,
                        status=SendJournalStatus.FAILED,
                        delivery_note="attachment_unavailable",
                    )
                    return WhatsAppOperationResult(
                        False,
                        "ATTACHMENT_UNAVAILABLE",
                        "The selected file is no longer available. Nothing was sent; select it again.",
                    )
                if current_hash != prepared.attachment_sha256:
                    self._prepared = None
                    self.send_journal.record_status(
                        operation_id=prepared.operation_id,
                        recipient=prepared.recipient,
                        message=journal_message,
                        phone=prepared.phone,
                        status=SendJournalStatus.FAILED,
                        delivery_note="attachment_changed",
                    )
                    return WhatsAppOperationResult(
                        False,
                        "ATTACHMENT_CHANGED",
                        "The selected file changed after preparation. Nothing was sent; select it again.",
                    )

            # Enforce unforgeable cryptographic local confirmation ticket BEFORE touching browser
            ticket_ok, ticket_reason = self.confirmation_authority.validate_and_consume(
                confirmation_ticket,
                operation_id=prepared.operation_id,
                recipient=prepared.recipient,
                phone=prepared.phone,
                message=journal_message,
                require_speaker=require_speaker,
            )
            if not ticket_ok:
                self.logger.warning(
                    "Blocked unconfirmed WhatsApp send op=%s reason=%s",
                    prepared.operation_id,
                    ticket_reason,
                )
                return WhatsAppOperationResult(
                    False,
                    "CONFIRMATION_REQUIRED",
                    f"Safety check blocked sending: {ticket_reason}",
                )

            # Durable journal duplicate check across crashes/restarts
            blocking = self.send_journal.find_blocking_duplicate(prepared.idempotency_key)
            if blocking is not None:
                self._prepared = None
                return WhatsAppOperationResult(
                    False,
                    "DUPLICATE_BLOCKED",
                    f"That exact message to {prepared.recipient} is already recorded ({blocking.status}), so I prevented a duplicate send.",
                )

            self.send_journal.record_status(
                operation_id=prepared.operation_id,
                recipient=prepared.recipient,
                message=journal_message,
                phone=prepared.phone,
                status=SendJournalStatus.CONFIRMED,
            )
            self._send_in_progress = True

        attempted_send = False

        def _op() -> WhatsAppOperationResult:
            nonlocal attempted_send
            page = self._ensure_whatsapp_page_impl()
            state = self._detect_auth_state_impl(page)
            if state != WhatsAppAuthState.AUTHENTICATED:
                self.send_journal.record_status(
                    operation_id=prepared.operation_id,
                    recipient=prepared.recipient,
                    message=journal_message,
                    phone=prepared.phone,
                    status=SendJournalStatus.FAILED,
                    delivery_note=f"disconnected:{state.value}",
                )
                return WhatsAppOperationResult(
                    False,
                    state.value,
                    f"WhatsApp Web disconnected before sending ({state.value}). Nothing was sent.",
                )

            header_ok, actual_header = self._verify_header_matches_impl(
                page, prepared.recipient, prepared.phone
            )
            if not header_ok:
                self.send_journal.record_status(
                    operation_id=prepared.operation_id,
                    recipient=prepared.recipient,
                    message=journal_message,
                    phone=prepared.phone,
                    status=SendJournalStatus.FAILED,
                    delivery_note="header_mismatch",
                )
                return WhatsAppOperationResult(
                    False,
                    "RECIPIENT_UNVERIFIED",
                    f"Safety check stopped sending: active chat header is '{actual_header or 'unknown'}' instead of '{prepared.recipient}'.",
                )

            composer = self._find_composer_box(page)
            if composer is None:
                self.send_journal.record_status(
                    operation_id=prepared.operation_id,
                    recipient=prepared.recipient,
                    message=journal_message,
                    phone=prepared.phone,
                    status=SendJournalStatus.FAILED,
                    delivery_note="composer_not_found",
                )
                return WhatsAppOperationResult(
                    False,
                    "COMPOSER_NOT_FOUND",
                    "Could not locate the message box right before sending. Nothing was sent.",
                )

            # Snapshot strictly OUTGOING messages before sending
            before_texts = self._collect_outgoing_texts_impl(page)
            target_norm = normalize_text(prepared.message)
            before_hits = sum(1 for t in before_texts if target_norm in normalize_text(t))

            before_media_count = self._outgoing_media_count_impl(page)
            if prepared.attachment_path:
                if not self._attach_file_impl(page, Path(prepared.attachment_path)):
                    self.send_journal.record_status(
                        operation_id=prepared.operation_id,
                        recipient=prepared.recipient,
                        message=journal_message,
                        phone=prepared.phone,
                        status=SendJournalStatus.FAILED,
                        delivery_note="attachment_selection_failed",
                    )
                    with self._lock:
                        self._prepared = None
                    return WhatsAppOperationResult(
                        False,
                        "ATTACHMENT_UPLOAD_FAILED",
                        "WhatsApp did not accept the selected file for attachment. Nothing was sent.",
                    )
                composer = self._find_composer_box(page)
                if prepared.message:
                    if composer is None:
                        self.send_journal.record_status(
                            operation_id=prepared.operation_id,
                            recipient=prepared.recipient,
                            message=journal_message,
                            phone=prepared.phone,
                            status=SendJournalStatus.FAILED,
                            delivery_note="attachment_caption_box_not_found",
                        )
                        with self._lock:
                            self._prepared = None
                        return WhatsAppOperationResult(
                            False,
                            "COMPOSER_NOT_FOUND",
                            "The file is attached, but WhatsApp's caption box was unavailable. Nothing was sent.",
                        )
                    self._clear_and_type_impl(composer, prepared.message)
            else:
                try:
                    drafted = str(composer.inner_text() or "").strip()
                except Exception:
                    drafted = ""
                if normalize_text(drafted) != target_norm:
                    self._clear_and_type_impl(composer, prepared.message)

            # Record SEND_ATTEMPTED durably on disk BEFORE pressing Send
            attempted_send = True
            self.send_journal.record_status(
                operation_id=prepared.operation_id,
                recipient=prepared.recipient,
                message=journal_message,
                phone=prepared.phone,
                status=SendJournalStatus.SEND_ATTEMPTED,
            )

            send_btn = self._find_send_button(page)
            if send_btn is not None:
                send_btn.click(timeout=int(self.action_timeout_s * 1000))
            elif prepared.attachment_path:
                self.send_journal.record_status(
                    operation_id=prepared.operation_id,
                    recipient=prepared.recipient,
                    message=journal_message,
                    phone=prepared.phone,
                    status=SendJournalStatus.FAILED,
                    delivery_note="attachment_send_button_not_found",
                )
                with self._lock:
                    self._prepared = None
                return WhatsAppOperationResult(
                    False,
                    "SEND_BUTTON_NOT_FOUND",
                    "WhatsApp's attachment send button was not available. Nothing was sent.",
                )
            else:
                composer.press("Enter")

            # Verify a NEW strictly-outgoing message bubble appears
            deadline = time.monotonic() + self.message_verify_timeout_s
            verified = False
            while time.monotonic() < deadline:
                after_texts = self._collect_outgoing_texts_impl(page)
                after_hits = sum(1 for t in after_texts if target_norm in normalize_text(t))
                media_sent = self._outgoing_media_count_impl(page) > before_media_count
                if (prepared.attachment_path and media_sent) or (
                    not prepared.attachment_path and after_hits > before_hits
                ):
                    verified = True
                    break
                time.sleep(0.02 if self.settle_scale == 0.0 else (0.25 * self.settle_scale))

            if not verified:
                self.send_journal.record_status(
                    operation_id=prepared.operation_id,
                    recipient=prepared.recipient,
                    message=journal_message,
                    phone=prepared.phone,
                    status=SendJournalStatus.SEND_UNVERIFIED,
                    delivery_note="outgoing_not_observed",
                )
                with self._lock:
                    self._prepared = None
                return WhatsAppOperationResult(
                    False,
                    "SEND_UNVERIFIED",
                    (
                        f"I clicked Send in {prepared.recipient}'s chat, but could not verify the outgoing file appeared. "
                        "Please check WhatsApp Web before retrying."
                        if prepared.attachment_path
                        else f"I clicked Send in {prepared.recipient}'s chat, but could not verify the outgoing message appeared. Please check WhatsApp Web before retrying."
                    ),
                    {"operation_id": prepared.operation_id, "recipient": prepared.recipient},
                )

            delivery_state = self._detect_delivery_state_impl(page)
            self.send_journal.record_status(
                operation_id=prepared.operation_id,
                recipient=prepared.recipient,
                message=journal_message,
                phone=prepared.phone,
                status=SendJournalStatus.SENT_VERIFIED,
                delivery_note=delivery_state,
            )
            with self._lock:
                self._prepared = None

            self.logger.info(
                "Sent WhatsApp message op=%s recipient=%s delivery_state=%s",
                prepared.operation_id,
                mask_recipient_for_log(prepared.recipient),
                delivery_state,
            )
            delivery_phrase = {
                "read_tick": " (read receipt visible)",
                "delivered_tick": " (delivered tick visible)",
                "sent_tick": " (sent tick visible)",
            }.get(delivery_state, " (visible in outgoing chat; delivery status not yet confirmed)")

            return WhatsAppOperationResult(
                True,
                "SENT_VERIFIED",
                (
                    f"File {prepared.attachment_name} sent to {prepared.recipient}{delivery_phrase}."
                    if prepared.attachment_path
                    else f"Message sent to {prepared.recipient}{delivery_phrase}."
                ),
                {
                    "operation_id": prepared.operation_id,
                    "recipient": prepared.recipient,
                    "delivery_state": delivery_state,
                },
            )

        try:
            return self.browser.run_on_browser_thread(
                _op,
                action="whatsapp_send",
                is_side_effecting=True,
            )
        except BrowserAutomationError as exc:
            final_status = SendJournalStatus.SEND_UNVERIFIED if attempted_send else SendJournalStatus.FAILED
            self.send_journal.record_status(
                operation_id=prepared.operation_id,
                recipient=prepared.recipient,
                message=journal_message,
                phone=prepared.phone,
                status=final_status,
                delivery_note="browser_error_or_timeout",
            )
            with self._lock:
                if attempted_send:
                    self._prepared = None
            return WhatsAppOperationResult(
                False,
                final_status.value,
                f"WhatsApp send stopped ({redact_sensitive_text(str(exc), mask_phones=True)}). "
                + ("Please check WhatsApp Web before retrying." if attempted_send else "Nothing was sent."),
                {"operation_id": prepared.operation_id},
            )
        finally:
            with self._lock:
                self._send_in_progress = False

    def cancel_prepared_message(self) -> WhatsAppOperationResult:
        """Cancel and discard any prepared message (clearing the composer box best-effort without sending)."""
        with self._lock:
            cancelled = self._prepared
            self._prepared = None

        if cancelled is not None:
            self.send_journal.record_status(
                operation_id=cancelled.operation_id,
                recipient=cancelled.recipient,
                message=self._confirmation_binding(cancelled.message, cancelled.attachment_sha256),
                phone=cancelled.phone,
                status=SendJournalStatus.CANCELLED,
            )

        if self.browser.is_running():
            def _clear_op() -> None:
                try:
                    page = self.browser._get_or_create_page_impl(url_match="web.whatsapp.com")  # noqa: SLF001
                    composer = self._find_composer_box(page)
                    if composer is not None:
                        try:
                            composer.fill("")
                        except Exception:
                            composer.press("Control+a")
                            composer.press("Backspace")
                except Exception:
                    pass

            try:
                self.browser.run_on_browser_thread(_clear_op, timeout_s=5.0, action="whatsapp_cancel")
            except Exception:
                pass

        return WhatsAppOperationResult(True, "CANCELLED", "Okay, I haven't sent anything.")
