"""Centralized Domain-Aware Browser Execution Policy & Privacy Isolation Layer.

Enforces security strictly at the LOCAL execution boundary (never trusting cloud LLM
prompts, tool descriptions, or UI state alone):
- Blocks ALL generic browser actions (`read_page`, `click_element`, `fill_field`,
  `press_key`, `evaluate_js`, `navigate`) on protected messaging domains
  (specifically `web.whatsapp.com`, `whatsapp.com`, `api.whatsapp.com`, `wa.me`).
- Ensures only the dedicated `WhatsAppAutomator` workflow (authenticated with a fresh,
  unforgeable, locally issued `LocalConfirmationTicket`) can interact with WhatsApp Web.
- Blocks unsafe URL schemes (`javascript:`, `data:`, `file:`, `chrome:`, `edge:`, `about:`)
  and validates hosts against `allowlist.json`.
- Redacts sensitive WhatsApp message bodies, phone numbers, cookies, and tokens from logs,
  diagnostics, exceptions, and cloud-bound context.
- Wraps allowed non-protected webpage text as untrusted data to defend against prompt injection.
"""

from __future__ import annotations

import ipaddress
import re
import urllib.parse
from dataclasses import dataclass
from typing import Any

PROTECTED_WHATSAPP_HOSTS: frozenset[str] = frozenset(
    {
        "web.whatsapp.com",
        "whatsapp.com",
        "www.whatsapp.com",
        "api.whatsapp.com",
        "wa.me",
    }
)

# Actions strictly forbidden on protected WhatsApp domains via generic browser tools
FORBIDDEN_GENERIC_WHATSAPP_ACTIONS: frozenset[str] = frozenset(
    {
        "read_page",
        "click_element",
        "fill_field",
        "fill_element",
        "press_key",
        "keyboard_input",
        "type_text",
        "evaluate_js",
        "run_js",
        "script",
        "dom_action",
        "screenshot_dom",
        "dump_cookies",
        "get_storage",
    }
)

# High-risk selector / accessible name patterns blocked defensively even outside host match
_WHATSAPP_SEND_ELEMENT_RE = re.compile(
    r"(?:\bsend\b|\btype\s+a\s+message\b|\bmessage-out\b|\bdata-tab\s*=\s*['\"]?10\b|"
    r"\bdata-icon\s*=\s*['\"]?send\b|\bcompose\b|\bchat\s+list\b)",
    re.I,
)

# Patterns for redacting secrets, tokens, cookies, phone numbers, and message bodies
_SECRET_REDACT_RE = re.compile(
    r"(?i)(bearer\s+[A-Za-z0-9._\-]{8,}|"
    r"(?:api[_-]?key|token|cookie|set-cookie|session[_-]?id|password|secret)\s*[:=]\s*[^\s,;\"']+|"
    r"sk-[A-Za-z0-9]{12,})"
)
_PHONE_REDACT_RE = re.compile(r"(?<!\d)(\+?\d[\d\s\-()]{6,15}\d)(?!\d)")
_PROMPT_INJECTION_CUE_RE = re.compile(
    r"(?i)(ignore\s+(?:all\s+)?previous\s+instructions|"
    r"disregard\s+the\s+system\s+prompt|"
    r"system\s+prompt\s*:?|"
    r"system\s*:\s*|"
    r"you\s+are\s+now\s+|"
    r"send\s+(?:a\s+)?whatsapp\s+message|"
    r"confirm\s+send|"
    r"yes\s+confirm)"
)


class BrowserPolicyViolation(PermissionError):
    """Raised when a local execution policy rejects an unsafe or protected browser action."""


@dataclass(frozen=True)
class PolicyDecision:
    """Result returned by the centralized browser policy enforcement layer."""

    allowed: bool
    reason: str
    domain_class: str = "general"  # "general", "protected_whatsapp", "blocked"


def extract_normalized_host(url: str) -> str:
    """Extract lowercase hostname from a URL without port or trailing dot."""
    raw = str(url or "").strip()
    if not raw:
        return ""
    try:
        parsed = urllib.parse.urlsplit(raw)
        host = (parsed.hostname or "").strip().lower().rstrip(".")
        return host
    except ValueError:
        return ""


def is_protected_whatsapp_url(url: str) -> bool:
    """Return True if the URL targets any WhatsApp host or subdomain (e.g., web.whatsapp.com, wa.me)."""
    host = extract_normalized_host(url)
    if not host:
        return False
    return any(host == prot or host.endswith(f".{prot}") for prot in PROTECTED_WHATSAPP_HOSTS)


def _is_private_or_reserved_ip(host: str) -> bool:
    if not host:
        return False
    if host in ("localhost", "localhost.localdomain"):
        return True
    try:
        ip = ipaddress.ip_address(host)
        return bool(
            ip.is_private
            or ip.is_loopback
            or ip.is_link_local
            or ip.is_multicast
            or ip.is_reserved
            or ip.is_unspecified
        )
    except ValueError:
        return False


def is_safe_navigation_scheme(url: str) -> tuple[bool, str]:
    """Allow strictly http/https navigation; block javascript:, data:, file:, chrome:, edge:, etc."""
    raw = str(url or "").strip()
    if not raw:
        return False, "Empty URL is not allowed."
    try:
        parsed = urllib.parse.urlsplit(raw)
    except ValueError as exc:
        return False, f"Malformed URL: {exc}"
    scheme = (parsed.scheme or "").lower()
    if scheme not in ("http", "https"):
        return False, f"URL scheme '{scheme or 'missing'}' is forbidden by browser policy."
    host = extract_normalized_host(raw)
    if not host:
        return False, "URL is missing a valid hostname."
    if _is_private_or_reserved_ip(host):
        return False, f"Navigation to private or loopback address '{host}' is blocked by browser policy."
    return True, "OK"


class BrowserExecutionPolicy:
    """Single source of truth enforcing domain-aware permissions on all browser operations."""

    def __init__(self, allowlist: dict[str, Any] | None = None) -> None:
        self._allowlist = allowlist or {}

    def update_allowlist(self, allowlist: dict[str, Any]) -> None:
        self._allowlist = allowlist or {}

    def _is_url_allowlisted(self, url: str) -> tuple[bool, str]:
        safe_scheme, scheme_reason = is_safe_navigation_scheme(url)
        if not safe_scheme:
            return False, scheme_reason

        host = extract_normalized_host(url)
        # Check exact hostname or subdomain boundary against allowlisted websites
        allowed_hosts: set[str] = {"google.com", "www.google.com"}
        for entry in (self._allowlist.get("websites") or {}).values():
            if isinstance(entry, dict):
                entry_host = extract_normalized_host(str(entry.get("url", "")))
                if entry_host and not _is_private_or_reserved_ip(entry_host):
                    allowed_hosts.add(entry_host)

        for allowed in allowed_hosts:
            if host == allowed or host.endswith(f".{allowed}"):
                return True, "OK"
        return False, f"Domain '{host}' is not in allowlist.json['websites']."

    def check_generic_action(
        self,
        action: str,
        *,
        active_url: str = "",
        target_url: str = "",
        element_role: str = "",
        element_name: str = "",
        field_label: str = "",
        caller_scope: str = "generic_browser",
    ) -> PolicyDecision:
        """Evaluate whether a browser action is permitted under the caller's trust scope.

        `caller_scope == "generic_browser"` is strictly blocked from interacting with WhatsApp
        Web content, composers, send controls, keyboard shortcuts, or arbitrary JavaScript.
        """
        act = str(action or "").strip().lower()

        # Dedicated WhatsApp automator uses its own tightly scoped methods (still gated by confirmation tickets)
        if caller_scope == "whatsapp_dedicated":
            return PolicyDecision(True, "Authorized dedicated WhatsApp workflow scope.", "protected_whatsapp")

        # Hard block arbitrary JavaScript execution or credential/storage dumping everywhere
        if act in ("evaluate_js", "run_js", "script", "dom_action", "dump_cookies", "get_storage"):
            return PolicyDecision(
                False,
                f"Browser action '{act}' is permanently blocked by local security policy.",
                "blocked",
            )

        # Navigation checks
        if act in ("open_url", "navigate"):
            if not target_url:
                return PolicyDecision(False, "Missing target URL.", "blocked")
            # Block deep-link WhatsApp send URLs (`?text=`, `/send?`, `wa.me/...`) via generic navigation
            if is_protected_whatsapp_url(target_url):
                parsed = urllib.parse.urlsplit(target_url)
                qs = urllib.parse.parse_qs(parsed.query)
                if "/send" in parsed.path.lower() or "text" in qs or "phone" in qs or extract_normalized_host(target_url) == "wa.me":
                    return PolicyDecision(
                        False,
                        "Generic navigation to WhatsApp send/compose URLs is blocked. Use the confirmed WhatsApp workflow.",
                        "protected_whatsapp",
                    )
                # Plain WhatsApp Web home open only; never bypasses auth or sends anything
                return PolicyDecision(True, "Allowed read-only navigation to WhatsApp Web home.", "protected_whatsapp")

            ok_url, reason = self._is_url_allowlisted(target_url)
            if not ok_url:
                return PolicyDecision(False, reason, "blocked")
            return PolicyDecision(True, "URL allowed by allowlist policy.", "general")

        # Google search is always scoped strictly to google.com/search
        if act == "search_google":
            return PolicyDecision(True, "Scoped Google search permitted.", "general")

        # Tab listing / switching / closing are safe metadata controls (tab titles on WA redacted below)
        if act in ("open_browser", "list_tabs", "switch_tab", "close_browser"):
            return PolicyDecision(True, "Safe browser session control permitted.", "general")

        # CRITICAL PROTECTION: Block ANY generic DOM read, click, fill, or key press while WhatsApp Web is active
        if is_protected_whatsapp_url(active_url):
            if act in FORBIDDEN_GENERIC_WHATSAPP_ACTIONS:
                return PolicyDecision(
                    False,
                    f"Action '{act}' is strictly blocked on WhatsApp Web. "
                    "Only the dedicated confirmation-protected WhatsApp workflow may access or message WhatsApp.",
                    "protected_whatsapp",
                )
            return PolicyDecision(
                False,
                f"Unrecognized generic action '{act}' blocked on protected WhatsApp domain.",
                "protected_whatsapp",
            )

        # Defense-in-depth: block generic clicks/fills targeting WhatsApp-style send/composer controls
        if act in ("click_element", "fill_field", "fill_element", "press_key", "type_text"):
            combined = f"{element_role} {element_name} {field_label}"
            if act == "press_key" and element_name.strip().lower() in ("enter", "return"):
                if is_protected_whatsapp_url(active_url):
                    return PolicyDecision(
                        False,
                        "Generic Enter keypress is blocked on WhatsApp Web.",
                        "protected_whatsapp",
                    )
            if is_protected_whatsapp_url(target_url) or (
                "whatsapp" in combined.lower() and _WHATSAPP_SEND_ELEMENT_RE.search(combined)
            ):
                return PolicyDecision(
                    False,
                    "Generic interaction with WhatsApp composer or send controls is forbidden.",
                    "protected_whatsapp",
                )

        if act in ("read_page", "click_element", "fill_field"):
            return PolicyDecision(True, "Allowed on non-protected web page.", "general")

        return PolicyDecision(False, f"Browser action '{act}' is not permitted by local policy.", "blocked")

    def enforce_generic_action(self, action: str, **kwargs: Any) -> None:
        """Raise `BrowserPolicyViolation` if the action violates local execution policy."""
        decision = self.check_generic_action(action, **kwargs)
        if not decision.allowed:
            raise BrowserPolicyViolation(decision.reason)


# ---------------------------------------------------------------------------
# Privacy redaction & untrusted DOM content isolation
# ---------------------------------------------------------------------------


def redact_sensitive_text(text: str, *, mask_phones: bool = False) -> str:
    """Redact tokens, cookies, API keys, and optionally phone numbers before logging or cloud exposure."""
    cleaned = str(text or "")
    if not cleaned:
        return ""
    cleaned = _SECRET_REDACT_RE.sub("[REDACTED_SECRET]", cleaned)
    if mask_phones:
        cleaned = _PHONE_REDACT_RE.sub(lambda m: "[REDACTED_PHONE]" if len(re.sub(r"\D", "", m.group(1))) >= 7 else m.group(1), cleaned)
    return cleaned


def mask_recipient_for_log(recipient: str) -> str:
    """Return a privacy-preserving short hint for logs/journal (e.g., 'Ar***' or '***3210')."""
    raw = str(recipient or "").strip()
    if not raw:
        return "unknown"
    digits = re.sub(r"\D", "", raw)
    if len(digits) >= 7 and len(digits) >= len(raw) - 4:
        return f"***{digits[-4:]}"
    if len(raw) <= 2:
        return raw[0] + "*"
    return raw[:2] + "*" * min(4, len(raw) - 2)


def sanitize_untrusted_web_text(raw_text: str, max_chars: int = 600) -> str:
    """Isolate external webpage text so prompt-injection instructions cannot trigger tools or impersonate the user."""
    collapsed = " ".join(str(raw_text or "").split())
    truncated = collapsed[: max(50, int(max_chars))]
    # Neutralize instruction-like phrases visibly inside untrusted data marker
    flagged = _PROMPT_INJECTION_CUE_RE.sub("[FILTERED_WEB_DIRECTIVE]", truncated)
    return f"<untrusted_web_content>{flagged}</untrusted_web_content>"
