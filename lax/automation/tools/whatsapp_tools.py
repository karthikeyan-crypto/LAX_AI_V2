"""Tool wrappers bridging `BrowserManager` and `WhatsAppAutomator` into LAX's `ToolRegistry`.

Enforces:
- Single lazy persistent Microsoft Edge session per process (4 GB RAM friendly).
- Centralized `BrowserExecutionPolicy` blocking generic `read_page`, `click_element`, `fill_field`,
  `press_key`, `evaluate_js`, `dump_cookies`, and `/send?phone=` deep links on WhatsApp Web.
- Mandatory `LocalConfirmationTicket` forwarding on `send_whatsapp_message_detailed()`.
- No unsanitized webpage text or WhatsApp message bodies exposed to cloud context.
"""

from __future__ import annotations

import logging
import threading
from typing import Any

from lax.automation.browser_manager import BrowserAutomationError, BrowserManager
from lax.automation.browser_policy import BrowserExecutionPolicy, BrowserPolicyViolation, redact_sensitive_text
from lax.automation.whatsapp import WhatsAppAutomator, WhatsAppOperationResult
from lax.automation.whatsapp_state import LocalConfirmationTicket, SendJournalEntry
from lax.core.config import LaxConfig

_SERVICE_LOCK = threading.RLock()
_BROWSER_MANAGER: BrowserManager | None = None
_WHATSAPP_AUTOMATOR: WhatsAppAutomator | None = None
_LOGGER = logging.getLogger("lax.whatsapp.tools")


def get_browser_manager(config: LaxConfig) -> BrowserManager:
    """Return the shared lazy `BrowserManager` singleton for persistent Edge reuse."""
    global _BROWSER_MANAGER
    with _SERVICE_LOCK:
        if _BROWSER_MANAGER is None:
            _BROWSER_MANAGER = BrowserManager(config, logger=logging.getLogger("lax.browser"))
        return _BROWSER_MANAGER


def get_whatsapp_automator(config: LaxConfig) -> WhatsAppAutomator:
    """Return the shared lazy `WhatsAppAutomator` bound to the shared `BrowserManager`."""
    global _WHATSAPP_AUTOMATOR
    with _SERVICE_LOCK:
        if _WHATSAPP_AUTOMATOR is None:
            bm = get_browser_manager(config)
            _WHATSAPP_AUTOMATOR = WhatsAppAutomator(config, bm, logger=logging.getLogger("lax.whatsapp"))
        return _WHATSAPP_AUTOMATOR


def set_browser_services_for_testing(
    browser_manager: BrowserManager | None = None,
    whatsapp_automator: WhatsAppAutomator | None = None,
) -> None:
    """Inject mock or isolated `BrowserManager` / `WhatsAppAutomator` instances in automated tests."""
    global _BROWSER_MANAGER, _WHATSAPP_AUTOMATOR
    with _SERVICE_LOCK:
        _BROWSER_MANAGER = browser_manager
        _WHATSAPP_AUTOMATOR = whatsapp_automator


def shutdown_browser_services() -> None:
    """Cleanly stop the dedicated Playwright thread and close the managed Edge context on exit."""
    global _BROWSER_MANAGER, _WHATSAPP_AUTOMATOR
    with _SERVICE_LOCK:
        bm = _BROWSER_MANAGER
        _BROWSER_MANAGER = None
        _WHATSAPP_AUTOMATOR = None
    if bm is not None:
        try:
            bm.shutdown()
        except Exception as exc:
            _LOGGER.debug("Ignoring error shutting down BrowserManager: %s", exc)


# ------------------------------------------------------------------
# WhatsApp Web tool functions
# ------------------------------------------------------------------


def open_edge_browser(config: LaxConfig) -> tuple[bool, str]:
    """Open or focus the persistent local Microsoft Edge session."""
    try:
        info = get_browser_manager(config).ensure_browser()
        return True, f"Microsoft Edge is open with your persistent LAX profile ({info['user_data_dir']})."
    except BrowserAutomationError as exc:
        return False, redact_sensitive_text(str(exc), mask_phones=True)


def open_whatsapp_web(config: LaxConfig) -> tuple[bool, str]:
    """Open Microsoft Edge, navigate to WhatsApp Web, and report authentication state."""
    res = get_whatsapp_automator(config).open_whatsapp()
    return res.ok, res.message


def check_whatsapp_status(config: LaxConfig) -> tuple[bool, str]:
    """Check whether WhatsApp Web is loaded, awaiting QR login, or authenticated."""
    res = get_whatsapp_automator(config).check_auth_status()
    return res.ok, res.message


def reconcile_whatsapp_unresolved(config: LaxConfig) -> list[SendJournalEntry]:
    """Inspect unresolved durable WhatsApp send records without auto-retrying."""
    return get_whatsapp_automator(config).reconcile_unresolved_operations()


def search_whatsapp_contact_detailed(
    config: LaxConfig,
    contact: str,
    phone: str = "",
) -> WhatsAppOperationResult:
    """Search WhatsApp Web contacts and return structured matches (handling duplicate names)."""
    return get_whatsapp_automator(config).search_contacts(query=contact, phone=phone)


def read_whatsapp_recent_detailed(
    config: LaxConfig,
    contact: str,
    limit: int = 5,
) -> WhatsAppOperationResult:
    """Read a bounded excerpt from one named chat locally; message text is not sent to the cloud LLM."""
    return get_whatsapp_automator(config).read_recent_messages(contact=contact, limit=limit)


def prepare_whatsapp_message_detailed(
    config: LaxConfig,
    recipient: str,
    message: str,
    phone: str = "",
    require_exact_name: bool = False,
    operation_id: str = "",
    attachment_path: str = "",
) -> WhatsAppOperationResult:
    """Prepare and verify a WhatsApp message without sending it."""
    return get_whatsapp_automator(config).prepare_message(
        recipient=recipient,
        message=message,
        phone=phone,
        require_exact_name=require_exact_name,
        operation_id=operation_id,
        attachment_path=attachment_path,
    )


def send_whatsapp_message_detailed(
    config: LaxConfig,
    recipient: str,
    message: str,
    *,
    operation_id: str | None = None,
    confirmation_ticket: LocalConfirmationTicket | Any = None,
    require_speaker: bool = True,
) -> WhatsAppOperationResult:
    """Send the prepared WhatsApp message ONLY with a valid, fresh `LocalConfirmationTicket`."""
    return get_whatsapp_automator(config).send_prepared_message(
        expected_recipient=recipient,
        expected_message=message,
        operation_id=operation_id,
        confirmation_ticket=confirmation_ticket,
        require_speaker=require_speaker,
    )


def cancel_whatsapp_message(config: LaxConfig) -> tuple[bool, str]:
    """Discard any drafted/prepared WhatsApp message without sending."""
    res = get_whatsapp_automator(config).cancel_prepared_message()
    return res.ok, res.message


# ------------------------------------------------------------------
# Extensible persistent-browser tool wrapper (policy-enforced)
# ------------------------------------------------------------------


def run_managed_browser_action(
    config: LaxConfig,
    action: str,
    args: dict[str, Any],
    allowlist: dict[str, Any],
) -> tuple[bool, str]:
    """Execute an allowlisted persistent-Edge action with centralized domain policy enforcement."""
    from lax.automation.tools import validate_allowlisted_url

    allowed_browser_actions = set(allowlist.get("browser_actions", []))
    act = str(action or "").strip().lower()

    # Always enforce policy even if someone sneaks an action into allowlist.json
    policy = BrowserExecutionPolicy(allowlist)
    bm = get_browser_manager(config)
    bm.update_allowlist(allowlist)

    if act in ("evaluate_js", "run_js", "script", "dom_action", "dump_cookies", "get_storage"):
        return False, f"Blocked by local security policy: '{act}' is permanently disabled."

    if act not in allowed_browser_actions:
        return False, f"Browser action '{act}' is not in your approved browser allowlist."

    try:
        if act == "open_browser":
            return open_edge_browser(config)

        if act == "open_url":
            raw_url = str(args.get("url") or args.get("target") or "").strip()
            sites = allowlist.get("websites", {})
            if raw_url.lower() in sites:
                raw_url = str(sites[raw_url.lower()]["url"])
            policy.enforce_generic_action("open_url", target_url=raw_url, caller_scope="generic_browser")
            ok_url, reason = validate_allowlisted_url(raw_url, allowlist, allow_explicit_local_entry=False)
            if not ok_url:
                return False, f"Blocked unapproved URL: {reason}"
            res = bm.open_url(raw_url, open_in_new_tab=bool(args.get("new_tab", False)))
            return True, f"Opened '{res['title'] or res['url']}' in Microsoft Edge."

        if act == "search_google":
            q = str(args.get("query") or "").strip()
            if not q:
                return False, "Please provide a Google search query."
            bm.search_google(q)
            return True, f"I searched Google for '{q}' in Microsoft Edge."

        if act == "read_page":
            max_chars = max(100, min(2000, int(args.get("max_chars", 600))))
            info = bm.read_page_summary(max_chars=max_chars, caller_scope="generic_browser")
            return True, f"Page '{info['title'] or info['url']}': {info['text']}"

        if act == "click_element":
            role = str(args.get("role") or "button").strip()
            name = str(args.get("name") or "").strip()
            if not name:
                return False, "Please specify the accessible name of the element to click."
            bm.click_accessible(role=role, name=name, caller_scope="generic_browser")
            return True, f"Clicked {role} '{name}' in Microsoft Edge."

        if act == "fill_field":
            label = str(args.get("label") or "").strip()
            value = str(args.get("value") or "")
            if not label:
                return False, "Please specify the form field label."
            bm.fill_accessible(label=label, value=value, caller_scope="generic_browser")
            return True, f"Filled field '{label}' in Microsoft Edge."

        if act == "press_key":
            key = str(args.get("key") or args.get("name") or "").strip()
            if not key:
                return False, "Please specify the key to press."
            bm.press_key(key=key, caller_scope="generic_browser")
            return True, f"Pressed key '{key}' in Microsoft Edge."

        if act == "switch_tab":
            target = args.get("tab") if args.get("tab") is not None else args.get("target", 0)
            info = bm.switch_tab(target)
            return True, f"Switched to tab '{info['title'] or info['url']}'."

        if act == "list_tabs":
            tabs = bm.list_tabs()
            if not tabs:
                return True, "No Edge tabs are currently open."
            summary = "; ".join(f"{t.index + 1}: {t.title or t.url}" for t in tabs[:6])
            return True, f"Open Edge tabs: {summary}."

        if act == "close_browser":
            bm.close_browser()
            return True, "I closed the managed Microsoft Edge session (your saved WhatsApp login profile is preserved)."

    except BrowserPolicyViolation as exc:
        return False, f"Blocked by local security policy: {exc}"
    except BrowserAutomationError as exc:
        return False, redact_sensitive_text(str(exc), mask_phones=True)

    return False, f"Unsupported browser action '{act}'."
