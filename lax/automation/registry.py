"""Rule-first intent matcher + grammar-constrained LLM tool registry enforcing allowlist, exact confirmation, 15s expiry, and speaker verification."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from lax.automation.audit import AutomationAuditLogger
from lax.automation.browser_policy import mask_recipient_for_log, redact_sensitive_text
from lax.automation.tools import (
    adjust_windows_volume,
    apply_approved_file_patch,
    check_application_running,
    check_system_health,
    close_allowlisted_application,
    copy_or_move_safe_file,
    create_or_write_safe_file,
    create_safe_folder,
    inspect_project_workspace,
    lightweight_browser_search_or_extract,
    mute_windows_volume,
    open_allowlisted_application,
    open_allowlisted_folder,
    open_allowlisted_website,
    perform_desktop_action,
    read_safe_file,
    run_allowlisted_script,
    run_developer_check,
    search_local_files,
    set_windows_volume,
    terminate_active_tool_subprocesses,
    validate_allowlisted_url,
    validate_safe_path,
)
from lax.automation.tools.whatsapp_tools import (
    cancel_whatsapp_message,
    check_whatsapp_status,
    get_whatsapp_automator,
    open_whatsapp_web,
    prepare_whatsapp_message_detailed,
    read_whatsapp_recent_detailed,
    run_managed_browser_action,
    search_whatsapp_contact_detailed,
    send_whatsapp_message_detailed,
)
from lax.automation.whatsapp_state import (
    LocalConfirmationTicket,
    PendingWhatsAppOperation,
    WhatsAppFlowState,
)
from lax.brain.llm_client import LlamaServerClient
from lax.core.config import LaxConfig

# Volume commands are matched locally and deterministically; no LLM is needed.
# Keep the target explicit so unrelated uses of the word "volume" do not trigger actions.
_VOLUME_TARGET = (
    r"(?:(?:the|my)\s+)?"
    r"(?:(?:laptop|computer|system|windows|speaker|master)\s+)*"
    r"(?:master\s+)?volume"
)
_VOLUME_SMALL_NUMBER = (
    r"(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|"
    r"eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|"
    r"eighteen|nineteen)"
)
_VOLUME_TENS = r"(?:twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)"
_VOLUME_NUMBER = rf"(?:\d{{1,3}}|one\s+hundred|{_VOLUME_TENS}(?:\s+{_VOLUME_SMALL_NUMBER})?|{_VOLUME_SMALL_NUMBER})"

VOLUME_SET_RE = re.compile(
    rf"\b(?:set|turn|change|adjust|make|put)\s+{_VOLUME_TARGET}"
    rf"\s+(?:(?:to|at|down\s+to|up\s+to)\s+)?({_VOLUME_NUMBER})\s*%?\b",
    re.I,
)
VOLUME_PRESET_RE = re.compile(
    rf"\b(?:set|turn|change|adjust|make|put)\s+{_VOLUME_TARGET}"
    r"\s+(?:(?:to|at)\s+)?(low|quiet|quieter|medium|normal|high|loud|louder|maximum|max|minimum|min)\b",
    re.I,
)
VOLUME_UP_RE = re.compile(
    rf"\b(?:increase|raise|boost)\s+{_VOLUME_TARGET}\b|"
    rf"\bturn\s+{_VOLUME_TARGET}\s+up\b|\bvolume\s+up\b",
    re.I,
)
VOLUME_DOWN_RE = re.compile(
    rf"\b(?:decrease|lower|reduce)\s+{_VOLUME_TARGET}\b|"
    rf"\bturn\s+{_VOLUME_TARGET}\s+down\b|\bvolume\s+down\b",
    re.I,
)
VOLUME_MUTE_RE = re.compile(
    r"\b(mute|unmute)\s+(?:(?:the|my)\s+)?"
    r"(?:(?:laptop|computer|system|windows)\s+)?"
    r"(?:master\s+)?(?:volume|audio|sound|speakers?|laptop|computer|system)\b",
    re.I,
)
VOLUME_TOGGLE_RE = re.compile(
    r"\bturn\s+(off|on)\s+(?:(?:the|my)\s+)?"
    r"(?:(?:laptop|computer|system|windows)\s+)?(?:volume|audio|sound|speakers?)\b|"
    r"\bturn\s+(?:(?:the|my)\s+)?(?:volume|audio|sound|speakers?)\s+(off|on)\b",
    re.I,
)

# Guard regexes preventing negative commands ("Don't open Chrome") or hypothetical questions ("Should I open Chrome?")
# from triggering tool proposals.
NEGATIVE_INSTRUCTION_RE = re.compile(
    r"\b(?:don't|do\s+not|never|stop|avoid|refrain\s+from|please\s+don't|please\s+do\s+not|"
    r"i\s+told\s+you\s+not\s+to|do\s+not\s+ever)\s+"
    r"(?:ever\s+)?"
    r"(?:open|opening|launch|launching|start|starting|close|closing|quit|quitting|exit|exiting|terminate|terminating|"
    r"run|running|execute|executing|set|setting|change|changing|adjust|adjusting|turn|turning|mute|muting|"
    r"unmute|unmuting|create|creating|write|writing|delete|deleting|copy|copying|move|moving|rename|renaming|"
    r"patch|patching|apply|applying|take|taking|minimize|minimizing|maximize|maximizing|switch|switching|"
    r"search|searching|browse|browsing|send|sending|message|messaging|text|texting|whatsapp)\b",
    re.I,
)

HYPOTHETICAL_QUESTION_RE = re.compile(
    r"^\s*(?:(?:hey\s+lax|lax)\s*,?\s*)?"
    r"(?:should\s+(?:i|we)|what\s+(?:happens|would\s+happen)\s+if\s+(?:i|we|you)|"
    r"what\s+if\s+(?:i|we|you)|why\s+(?:would|should)\s+(?:i|we|someone|you)|"
    r"is\s+it\s+(?:safe|okay|good|bad|fine)\s+to|how\s+(?:do|can|would)\s+i|"
    r"tell\s+me\s+what\s+happens\s+if|do\s+you\s+think\s+i\s+should|would\s+it\s+be\s+bad\s+to)\b",
    re.I,
)


_NEGATED_CLAUSE_RE = re.compile(
    r"\b(?:is|are|was|were)\s+(?:not\s+allowed|forbidden|blocked|disabled)\b|"
    r"\b(?:do\s+not|don't|never|avoid|skip)\s+(?:open|launch|use|run|close|send|search|delete|touch)\b",
    re.I,
)


def strip_negated_clauses(user_text: str) -> str:
    """Remove negated sentence clauses (e.g., 'Open Chrome is not allowed. Use Edge...') while keeping valid ones.

    Pure negative commands ('Don't open Chrome.') reduce to '' so zero tools execute.
    """
    cleaned = user_text.strip()
    if not cleaned:
        return ""
    if HYPOTHETICAL_QUESTION_RE.search(cleaned):
        return ""
    clauses = re.split(r"(?<=[.!;])\s+", cleaned)
    if len(clauses) <= 1:
        if NEGATIVE_INSTRUCTION_RE.search(cleaned) or _NEGATED_CLAUSE_RE.search(cleaned):
            return ""
        return cleaned
    kept = [
        c.strip()
        for c in clauses
        if c.strip() and not NEGATIVE_INSTRUCTION_RE.search(c) and not _NEGATED_CLAUSE_RE.search(c)
    ]
    return " ".join(kept).strip()


def is_negative_or_hypothetical_instruction(user_text: str) -> bool:
    """Return True if the entire utterance is a negative command or hypothetical question."""
    cleaned = user_text.strip()
    if not cleaned:
        return False
    if HYPOTHETICAL_QUESTION_RE.search(cleaned):
        return True
    if not strip_negated_clauses(cleaned):
        return True
    return False


def _parse_volume_number(raw: str) -> int:
    """Convert a numeric or spoken English volume level (for example, 'twenty five') to int."""
    cleaned = raw.strip().lower()
    if cleaned.isdigit():
        return int(cleaned)
    small = {
        "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4,
        "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
        "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13,
        "fourteen": 14, "fifteen": 15, "sixteen": 16,
        "seventeen": 17, "eighteen": 18, "nineteen": 19,
    }
    tens = {
        "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
        "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
    }
    if cleaned == "one hundred":
        return 100
    if cleaned in small:
        return small[cleaned]
    parts = cleaned.split()
    if len(parts) == 2 and parts[0] in tens and parts[1] in small and small[parts[1]] < 10:
        return tens[parts[0]] + small[parts[1]]
    if cleaned in tens:
        return tens[cleaned]
    raise ValueError(f"Unrecognized volume level: {raw}")


def _volume_preset_level(raw: str) -> int:
    """Map natural-language volume presets to predictable Windows volume percentages."""
    presets = {
        "quiet": 10, "quieter": 10, "low": 20,
        "medium": 50, "normal": 50,
        "high": 80, "loud": 80, "louder": 80,
        "max": 100, "maximum": 100,
        "min": 0, "minimum": 0,
    }
    return presets[raw.lower()]


APP_ALIAS_MAP: dict[str, str] = {
    "notepad": "notepad",
    "text editor": "notepad",
    "calculator": "calculator",
    "calc": "calculator",
    "explorer": "explorer",
    "file explorer": "explorer",
    "vs code": "vscode",
    "vscode": "vscode",
    "visual studio code": "vscode",
    "chrome": "chrome",
    "google chrome": "chrome",
    "edge": "edge",
    "microsoft edge": "edge",
    "terminal": "terminal",
    "windows terminal": "terminal",
    "task manager": "task_manager",
    "task_manager": "task_manager",
}

OPEN_APP_RE = re.compile(
    r"\b(?:open|launch|start)\s+(vs\s*code|vscode|visual\s+studio\s+code|notepad|calculator|calc|explorer|file\s+explorer|chrome|google\s+chrome|edge|microsoft\s+edge|terminal|windows\s+terminal|task[ _]manager)\b",
    re.I,
)
CLOSE_APP_RE = re.compile(
    r"\b(?:close|quit|exit|terminate)\s+(vs\s*code|vscode|visual\s+studio\s+code|notepad|calculator|calc|chrome|google\s+chrome|edge|microsoft\s+edge|terminal)\b",
    re.I,
)
CHECK_APP_RE = re.compile(
    r"\b(?:is|check\s+if|check\s+whether)\s+(vs\s*code|vscode|notepad|calculator|chrome|edge|terminal|task[ _]manager)\s+(?:is\s+)?running\b",
    re.I,
)
OPEN_FOLDER_RE = re.compile(
    r"\b(?:open|show)\s+(?:my\s+)?(lax\s+project|coding\s+workspace|project\s+folder|documents|desktop|downloads)(?:\s+folder)?\b",
    re.I,
)
OPEN_SITE_RE = re.compile(
    r"\b(?:open|go\s+to|browse)\s+(github|python[ _]docs|huggingface|stackoverflow|local[ _]docs)\b",
    re.I,
)
WEB_SEARCH_RE = re.compile(
    r"\b(?:search\s+the\s+web\s+for|web\s+search\s+for|search\s+online\s+for|look\s+up\s+online)\s+([^.!?]{2,80})",
    re.I,
)
RUN_SCRIPT_RE = re.compile(
    r"\b(?:run|execute)\s+(?:script\s+)?(check_hardware|list_cloud_models)\b",
    re.I,
)
SCREENSHOT_RE = re.compile(r"\b(?:take\s+a\s+screenshot|capture\s+screen)\b", re.I)
WINDOW_ACTION_RE = re.compile(
    r"\b(minimize\s+all\s+windows|show\s+desktop|maximize\s+(?:the\s+)?window|minimize\s+(?:the\s+)?window|switch\s+windows?)\b",
    re.I,
)
SYS_HEALTH_RE = re.compile(
    r"\b(?:check|what(?:'s|\s+is))\s+(?:my\s+)?(cpu\s+usage|ram\s+usage|memory\s+usage|disk\s+space|free\s+disk\s+space|system\s+health|high[\s\-]resource\s+apps?|top\s+processes)\b",
    re.I,
)
DEV_CHECK_RE = re.compile(
    r"\b(inspect\s+(?:the\s+)?(?:project|workspace)|run\s+(?:the\s+)?tests|run\s+pytest|check\s+syntax|inspect\s+(?:the\s+)?errors|check\s+git\s+status|git\s+status|git\s+diff)\b",
    re.I,
)
CREATE_FOLDER_RE = re.compile(
    r"\bcreate\s+(?:a\s+)?(?:new\s+)?folder\s+(?:named|called)\s+([a-zA-Z0-9_\-/\\]+)",
    re.I,
)
READ_FILE_RE = re.compile(
    r"\b(?:read|summarize|inspect)\s+(?:the\s+)?file\s+([a-zA-Z0-9_.\-/\\]+)",
    re.I,
)

SEARCH_TRIGGER_RE = re.compile(r"\b(?:search|find|look\s+for)\b", re.I)
SEARCH_FILLER_WORDS = {
    "search", "find", "look", "looking", "for", "the", "my", "a", "an",
    "file", "files", "document", "documents", "named", "called", "in",
    "on", "computer", "folders", "please", "lax", "hey",
}

# Exact full-utterance confirmation and cancellation regexes (prevents "I'm not sure" or "okay never mind" from confirming!)
EXACT_CONFIRM_RE = re.compile(
    r"^\s*(?:yes|yes\s+please|yes\s+confirm|confirm|confirm\s+action|approve|do\s+it|go\s+ahead)\s*[.!]?\s*$",
    re.I,
)
EXACT_WHATSAPP_CONFIRM_RE = re.compile(
    r"^\s*(?:yes|yes\s+please|yes\s+confirm|yes,?\s+send\s+it|send\s+it|send\s+the\s+message|"
    r"confirm|confirm\s+send|go\s+ahead(?:\s+and\s+send\s+it)?|approve|send)\s*[.!]?\s*$",
    re.I,
)
EXACT_CANCEL_RE = re.compile(
    r"^\s*(?:no|no\s+thanks|no\s+cancel|no,?\s+don't(?:\s+send\s+it)?|cancel|cancel\s+it|"
    r"don't\s+send(?:\s+it)?|do\s+not\s+send(?:\s+it)?|stop|abort|never\s*mind|don't|do\s+not)\s*[.!]?\s*$",
    re.I,
)

# WhatsApp & Managed Browser deterministic extraction patterns (fallback when cloud planner is offline)
WHATSAPP_CUE_RE = re.compile(r"\bwhats\s*app\b|\bwa\s+web\b", re.I)
WHATSAPP_STATUS_RE = re.compile(
    r"\b(?:is|check\s+(?:if|whether)?)\s+whats\s*app(?:\s+web)?\s*(?:status|logged\s+in|authenticated|connected|ready)?\b|"
    r"\bwhats\s*app\s+status\b",
    re.I,
)
GOOGLE_SEARCH_RE = re.compile(r"\b(?:search\s+google\s+for|google\s+search(?:\s+for)?|google)\s+([^.!?]{2,120})", re.I)
SWITCH_TAB_RE = re.compile(r"\bswitch\s+(?:to\s+)?(?:the\s+)?(.+?)\s+tab\b", re.I)
LIST_TABS_RE = re.compile(r"\b(?:list|show|what\s+are)\s+(?:the\s+)?(?:open\s+)?(?:browser\s+|edge\s+)?tabs\b", re.I)
READ_PAGE_RE = re.compile(r"\bread\s+(?:this|the\s+current|the\s+active)\s+(?:web\s*)?page\b", re.I)
CLOSE_MANAGED_EDGE_RE = re.compile(r"\bclose\s+(?:the\s+)?managed\s+(?:edge|browser)\b", re.I)
PHONE_EXTRACT_RE = re.compile(r"(?<!\w)(\+?\d[\d\s\-()]{6,18}\d)(?!\w)")


def _clean_contact_name(raw: str) -> str:
    cleaned = re.sub(r"\s+", " ", raw.strip(" ,.!?:;\"'"))
    cleaned = re.sub(r"^(?:to|on|in|for|my|the|contact|named|called)\s+", "", cleaned, flags=re.I)
    cleaned = re.sub(r"\s+(?:on|in|via|using)\s+whats\s*app.*$", "", cleaned, flags=re.I)
    cleaned = re.sub(r"\s+a\s+message.*$", "", cleaned, flags=re.I)
    return cleaned.strip(" ,.!?:;\"'")


def _clean_message_body(raw: str) -> str:
    cleaned = raw.strip(" \t\n\"'")
    cleaned = re.sub(
        r"^(?:saying|that|tell\s+(?:him|her|them)|"
        r"send\s+(?:(?:it|that)\s+)?(?:to\s+)?(?:him|her|them)|"
        r"(?:message|text)\s+(?:him|her|them)|"
        r"message\s+(?:is|reads)|text\s+(?:is|reads)|"
        r"with(?:\s+the)?\s+(?:message|text))\s*[:,\-]?\s*",
        "",
        cleaned,
        flags=re.I,
    )
    return cleaned.strip(" \t\n\"'")


def extract_whatsapp_intent(user_text: str) -> dict[str, Any] | None:
    """Parse single or compound WhatsApp Web instructions into a structured intent dict.

    Supports examples such as:
    - "Open WhatsApp and send Arun a message. Tell him I'll reach college at 9:30."
    - "Send Arun a message saying I'm busy."
    - "Message Arun on WhatsApp: I'm on my way."
    - "Open Edge, open WhatsApp, find Arun and send him a message."
    - "Send +91 9876543210 a WhatsApp message saying hello."
    - "Find Arun on WhatsApp"
    - "Open WhatsApp"
    """
    cleaned = user_text.strip()
    if not cleaned:
        return None
    lower = cleaned.lower()

    has_whatsapp = bool(WHATSAPP_CUE_RE.search(cleaned))
    has_send_phrase = bool(re.search(r"\b(?:send|message|text)\b", cleaned, re.I))
    has_direct_message_request = bool(
        re.search(
            r"^\s*(?:please\s+)?(?:message|text)\s+(?!me\b|this\b|that\b|is\b|was\b)[\w+]",
            cleaned,
            re.I,
        )
    )
    has_message_context = bool(
        re.search(r"\b(?:a\s+message|a\s+text|tell\s+(?:him|her|them)|saying|as)\b", cleaned, re.I)
    )
    if not has_whatsapp and not (has_send_phrase and (has_message_context or has_direct_message_request)):
        return None

    # Status check (when not asking to send a message)
    if has_whatsapp and re.search(r"\b(?:read|show|review)\b.*\b(?:messages?|chat|conversation)\b", cleaned, re.I):
        recipient_match = re.search(
            r"\b(?:messages?|chat|conversation)\b.*?\b(?:from|with|in)\s+([^,.!?]+)",
            cleaned,
            re.I | re.S,
        )
        if not recipient_match:
            return {"intent": "read_recent_messages", "recipient": "", "limit": 5}
        recipient = _clean_contact_name(recipient_match.group(1))
        if not recipient:
            return {"intent": "read_recent_messages", "recipient": "", "limit": 5}
        count_match = re.search(r"\b(?:last|recent|latest)\s+(\d{1,2})\b", cleaned, re.I)
        limit = int(count_match.group(1)) if count_match else 5
        return {"intent": "read_recent_messages", "recipient": recipient, "limit": limit}

    if has_whatsapp and not has_send_phrase and WHATSAPP_STATUS_RE.search(cleaned):
        return {"intent": "status", "recipient": "", "phone": "", "message": ""}

    # Extract optional phone number
    phone_match = PHONE_EXTRACT_RE.search(cleaned)
    phone_val = re.sub(r"\D+", "", phone_match.group(1)) if phone_match else ""
    if len(phone_val) < 7:
        phone_val = ""

    # Pattern 1: Sentence split with "Tell him/her/them ..." or "Say ..." or colon message
    recipient = ""
    message = ""

    # Split message tail on explicit markers first
    msg_split_patterns = (
        re.compile(
            r"^(?P<head>.*?)[.!?]?\s+\b(?:tell\s+(?:him|her|them)|say\s+to\s+(?:him|her|them))\s+(?:that\s+)?(?P<msg>.+)$",
            re.I | re.S,
        ),
        re.compile(
            r"^(?P<head>.*?)\s+\b(?:saying|as|with(?:\s+the)?\s+(?:message|text))\s+(?:that\s+)?(?P<msg>.+)$",
            re.I | re.S,
        ),
        re.compile(
            r"^(?P<head>[^:]{4,120}?):\s*(?P<msg>.+)$",
            re.I | re.S,
        ),
    )

    head_text = cleaned
    for pat in msg_split_patterns:
        m = pat.search(cleaned)
        if m:
            head_text = m.group("head").strip()
            message = _clean_message_body(m.group("msg"))
            break

    # Extract recipient from head_text
    recipient_patterns = (
        re.compile(r"\bsend\s+(?P<rcp>[^,.!?]{1,50}?)\s+(?:a\s+)?(?:whats\s*app\s+)?(?:message|text)\b", re.I),
        re.compile(r"\bsend\s+(?:a\s+)?(?:whats\s*app\s+)?(?:message|text)\s+to\s+(?P<rcp>[^,.!?]{1,50}?)(?:\s+(?:on|in|via)\s+whats\s*app|\s+that|\s*$)", re.I),
        re.compile(r"\b(?:message|text)\s+(?P<rcp>[^,.!?]{1,50}?)(?:\s+(?:on|in|via)\s+whats\s*app|\s+that|\s*$)", re.I),
        re.compile(r"\b(?:find|search(?:\s+for)?|open(?:\s+chat\s+with)?|contact)\s+(?P<rcp>[^,.!?]{1,50}?)(?:\s+(?:on|in)\s+whats\s*app|\s+and\s+send|\s*$)", re.I),
    )
    for pat in recipient_patterns:
        m = pat.search(head_text)
        if m:
            cand = _clean_contact_name(m.group("rcp"))
            if cand and cand.lower() not in ("whatsapp", "wa", "edge", "microsoft edge", "browser", "a", "him", "her", "them"):
                recipient = cand
                break

    if phone_val and not recipient:
        recipient = phone_val

    if has_send_phrase and recipient and message:
        return {"intent": "send_message", "recipient": recipient, "phone": phone_val, "message": message}

    if has_send_phrase and recipient and not message:
        return {"intent": "find_then_ask_message", "recipient": recipient, "phone": phone_val, "message": ""}

    if has_whatsapp and recipient and re.search(r"\b(?:find|search|look\s+up|open\s+chat)\b", lower):
        return {"intent": "search_contact", "recipient": recipient, "phone": phone_val, "message": ""}

    # Bare "Send a WhatsApp message" -> ask who first (multi-turn Example B)
    if has_whatsapp and has_send_phrase and not recipient and not message:
        return {"intent": "ask_recipient", "recipient": "", "phone": "", "message": ""}

    if has_whatsapp:
        return {"intent": "open", "recipient": "", "phone": "", "message": ""}

    return None


def normalize_app_key(raw_name: str) -> str:
    """Map natural-language application aliases like 'VS Code' or 'Google Chrome' to allowlist keys."""
    cleaned = re.sub(r"\s+", " ", raw_name.strip().lower())
    if cleaned in APP_ALIAS_MAP:
        return APP_ALIAS_MAP[cleaned]
    return cleaned.replace(" ", "_")


def extract_file_search_query(user_text: str) -> str | None:
    """Extract the target filename from natural queries like 'search for the file budget' or 'search my files for invoice.pdf'."""
    lower = user_text.lower()
    if not ("file" in lower or "document" in lower) or not SEARCH_TRIGGER_RE.search(lower):
        return None
    tokens = re.findall(r"[a-zA-Z0-9_.\-]+", user_text)
    meaningful = [
        t.strip(".")
        for t in tokens
        if t.strip(".").lower() not in SEARCH_FILLER_WORDS and len(t.strip(".")) >= 2
    ]
    if not meaningful:
        return None
    return meaningful[-1]


@dataclass
class AutomationProposal:
    """Represents a matched tool call ready for execution or user confirmation."""

    tool_name: str
    args: dict[str, Any]
    is_risky: bool
    summary_prompt: str
    created_at: float = field(default_factory=time.monotonic)


@dataclass
class PendingWhatsAppDisambiguation:
    """Stores ambiguous WhatsApp contact matches awaiting explicit user choice."""

    original_recipient: str
    candidates: list[dict[str, str]]
    message: str
    phone: str = ""
    attachment_path: str = ""
    created_at: float = field(default_factory=time.monotonic)


class ToolRegistry:
    """Matches single and multi-step automation intents, enforces allowlist & path boundaries, and manages confirmation."""

    def __init__(self, config: LaxConfig, audit_logger: AutomationAuditLogger) -> None:
        self.config = config
        self.audit = audit_logger
        self.enabled: bool = bool(self.config.get("automation", "enabled", True))
        self.require_speaker: bool = bool(self.config.get("automation", "require_speaker_verification", False))
        self.require_speaker_for_sensitive: bool = bool(
            self.config.get("automation", "require_speaker_for_sensitive", True)
        )
        self.require_speaker_for_whatsapp_send: bool = bool(
            self.config.get("automation", "require_speaker_for_whatsapp_send", True)
        )
        self.require_confirm: bool = bool(self.config.get("automation", "require_confirmation_for_risky", True))
        self.confirmation_timeout_s: float = float(self.config.get("automation", "confirmation_timeout_s", 15.0))
        self.whatsapp_confirmation_timeout_s: float = float(
            self.config.get("whatsapp", "confirmation_timeout_s", 45.0)
        )
        self.file_search_timeout_s: float = float(self.config.get("automation", "file_search_timeout_s", 2.0))
        self.file_search_max_files: int = int(self.config.get("automation", "file_search_max_files", 2500))

        self.allowlist_path: Path = self.config.resolve_path(
            self.config.get("automation", "allowlist_path", "lax/automation/allowlist.json")
        )
        self.allowlist: dict[str, Any] = self._load_allowlist()
        self._pending_proposal: AutomationProposal | None = None
        self._pending_disambiguation: PendingWhatsAppDisambiguation | None = None
        self._pending_wa_op: PendingWhatsAppOperation | None = None
        self._pending_remaining_steps: list[AutomationProposal] = []

    def _load_allowlist(self) -> dict[str, Any]:
        if not self.allowlist_path.is_file():
            return {}
        return json.loads(self.allowlist_path.read_text(encoding="utf-8"))

    def terminate_active_subprocesses(self) -> tuple[int, int]:
        """Terminate any interruptible child processes spawned by tool execution."""
        return terminate_active_tool_subprocesses()

    def validate_tool_arguments(self, proposal: AutomationProposal) -> tuple[bool, str]:
        """Strictly validate tool argument types, ranges, and malformed payloads before execution."""
        t = proposal.tool_name
        a = proposal.args
        if not isinstance(a, dict):
            return False, "Tool arguments must be a dictionary."

        for k, v in a.items():
            if isinstance(v, str) and "\x00" in v:
                return False, f"Null byte detected in argument '{k}'."

        if t == "set_volume":
            lvl = a.get("level")
            if isinstance(lvl, bool) or not isinstance(lvl, (int, float)):
                return False, "Volume 'level' must be a number between 0 and 100."
            if int(lvl) < 0 or int(lvl) > 100:
                return False, f"Volume 'level' {lvl} is out of valid range 0..100."
            return True, "OK"

        if t == "adjust_volume":
            delta = a.get("delta")
            if isinstance(delta, bool) or not isinstance(delta, (int, float)):
                return False, "Volume 'delta' must be an integer."
            if int(delta) < -100 or int(delta) > 100:
                return False, f"Volume 'delta' {delta} is out of valid range -100..100."
            return True, "OK"

        if t == "mute_volume":
            if not isinstance(a.get("mute"), bool):
                return False, "'mute' argument must be a boolean."
            return True, "OK"

        if t == "search_files":
            q = a.get("query")
            if not isinstance(q, str) or not q.strip() or len(q.strip()) > 120:
                return False, "'query' must be a non-empty string up to 120 characters."
            return True, "OK"

        if t == "check_system_health":
            detail = str(a.get("detail", "summary")).lower()
            if detail not in ("summary", "disk", "top_processes", "processes", "high_resource"):
                return False, f"Unsupported system health detail '{detail}'."
            return True, "OK"

        if t == "inspect_workspace":
            subdir = a.get("subdir", "")
            if not isinstance(subdir, str) or ".." in Path(subdir).parts:
                return False, "Invalid workspace 'subdir'."
            return True, "OK"

        if t in ("open_app", "close_app", "check_app_running"):
            app_val = a.get("app")
            if not isinstance(app_val, str) or not app_val.strip() or len(app_val) > 64:
                return False, "'app' must be a valid application name string."
            return True, "OK"

        if t in ("open_website", "open_folder", "run_script", "desktop_action", "developer_check"):
            return True, "OK"

        if t in ("create_folder", "read_file"):
            p = a.get("path")
            if not isinstance(p, str) or not p.strip() or len(p) > 260:
                return False, "'path' must be a valid non-empty string."
            return True, "OK"

        if t == "create_file":
            p = a.get("path")
            c = a.get("content", "")
            if not isinstance(p, str) or not p.strip() or len(p) > 260:
                return False, "'path' must be a valid non-empty string."
            if not isinstance(c, str) or len(c) > 256 * 1024:
                return False, "'content' must be a string up to 256 KB."
            return True, "OK"

        if t in ("copy_file", "move_file"):
            src = a.get("src")
            dst = a.get("dst")
            if not isinstance(src, str) or not src.strip() or not isinstance(dst, str) or not dst.strip():
                return False, "Both 'src' and 'dst' file paths must be non-empty strings."
            return True, "OK"

        if t == "apply_file_patch":
            p = a.get("path")
            tgt = a.get("target")
            rep = a.get("replacement")
            if not isinstance(p, str) or not isinstance(tgt, str) or not isinstance(rep, str) or not tgt:
                return False, "'path', 'target', and 'replacement' must be valid strings."
            return True, "OK"

        if t == "browser_action":
            act = str(a.get("action", "")).lower()
            if act == "web_search":
                q = a.get("query", "")
                return (
                    (True, "OK")
                    if isinstance(q, str) and bool(q.strip()) and len(q) <= 200
                    else (False, "Invalid search query.")
                )
            if act == "extract_page":
                target = str(a.get("target") or a.get("query") or "").strip()
                if not target:
                    return False, "Missing 'target' URL or allowlist site key."
                sites = self.allowlist.get("websites", {})
                if target.lower() in sites:
                    return True, "OK"
                return validate_allowlisted_url(target, self.allowlist, allow_explicit_local_entry=False)
            return False, f"Unsupported browser_action '{act}'."

        if t in ("whatsapp_open", "whatsapp_status"):
            return True, "OK"

        if t == "whatsapp_search_contact":
            contact = str(a.get("contact") or a.get("recipient") or "").strip()
            phone = str(a.get("phone") or "").strip()
            if not contact and not phone:
                return False, "WhatsApp contact search requires a 'contact' name or 'phone' number."
            if len(contact) > 100 or len(phone) > 32:
                return False, "Contact query or phone number is too long."
            return True, "OK"

        if t == "whatsapp_read_recent":
            contact = str(a.get("contact") or "").strip()
            try:
                limit = int(a.get("limit", 5))
            except (TypeError, ValueError):
                return False, "Recent WhatsApp message count must be between 1 and 10."
            if not contact:
                return False, "Tell me which WhatsApp chat to read."
            if len(contact) > 100:
                return False, "WhatsApp chat name is too long."
            if not 1 <= limit <= 10:
                return False, "Recent WhatsApp message count must be between 1 and 10."
            return True, "OK"

        if t in ("whatsapp_prepare_message", "whatsapp_send_message"):
            if t == "whatsapp_prepare_message" and a.get("ask_recipient"):
                return True, "OK"
            if t == "whatsapp_prepare_message" and a.get("attachment_path"):
                return False, "WhatsApp attachments must be selected through LAX's local file picker."
            rcp = str(a.get("recipient") or a.get("contact") or "").strip()
            phone = str(a.get("phone") or "").strip()
            msg = str(a.get("message") or "").strip()
            max_len = int(self.config.get("whatsapp", "max_message_length", 2000))
            if not rcp and not phone:
                return False, "WhatsApp message requires a 'recipient' name or 'phone' number."
            if not msg and not (t == "whatsapp_send_message" and a.get("attachment_name")):
                return False, "WhatsApp message requires non-empty 'message' text."
            if len(msg) > max_len:
                return False, f"WhatsApp message exceeds max length ({max_len} characters)."
            return True, "OK"

        if t == "browser_managed":
            act = str(a.get("action", "")).strip().lower()
            allowed_ba = set(self.allowlist.get("browser_actions", []))
            if act not in allowed_ba:
                return False, f"Browser action '{act}' is not in allowlist.json['browser_actions']."
            if act == "open_url":
                target = str(a.get("url") or a.get("target") or "").strip()
                if not target:
                    return False, "Missing 'url' for open_url."
                sites = self.allowlist.get("websites", {})
                if target.lower() in sites:
                    return True, "OK"
                return validate_allowlisted_url(target, self.allowlist, allow_explicit_local_entry=False)
            if act == "search_google":
                q = str(a.get("query") or "").strip()
                return (True, "OK") if (q and len(q) <= 200) else (False, "Invalid Google search query.")
            return True, "OK"

        return False, f"Unknown tool '{t}'."

    def is_proposal_allowlisted(self, proposal: AutomationProposal) -> bool:
        """Return True if the proposed tool and target exist in allowlist.json, have valid arguments, and pass path boundary checks."""
        valid_args, _ = self.validate_tool_arguments(proposal)
        if not valid_args:
            return False

        t = proposal.tool_name
        a = proposal.args
        root = self.config.project_root

        if t in (
            "set_volume",
            "adjust_volume",
            "mute_volume",
            "search_files",
            "check_system_health",
            "inspect_workspace",
        ):
            return True
        if t in ("open_app", "check_app_running"):
            app_key = normalize_app_key(str(a.get("app", "")))
            a["app"] = app_key
            return app_key in self.allowlist.get("applications", {})
        if t == "close_app":
            app_key = normalize_app_key(str(a.get("app", "")))
            a["app"] = app_key
            app_cfg = self.allowlist.get("applications", {}).get(app_key, {})
            return bool(app_cfg) and bool(app_cfg.get("can_close", False))
        if t == "open_website":
            return str(a.get("site", "")).lower() in self.allowlist.get("websites", {})
        if t == "open_folder":
            f_key = str(a.get("folder", "")).strip().lower().replace(" ", "_")
            if f_key in self.allowlist.get("folders", {}):
                return True
            ok, _, _ = validate_safe_path(str(a.get("folder", "")), self.allowlist, root, must_exist=True)
            return ok
        if t == "run_script":
            return str(a.get("script", "")).lower() in self.allowlist.get("scripts", {})
        if t == "desktop_action":
            return str(a.get("action", "")) in self.allowlist.get("desktop_actions", [])
        if t == "create_folder":
            ok, _, _ = validate_safe_path(str(a.get("path", "")), self.allowlist, root, must_exist=False)
            return ok
        if t in ("create_file", "read_file"):
            ok, _, _ = validate_safe_path(
                str(a.get("path", "")), self.allowlist, root, must_exist=(t == "read_file"), check_extension=True
            )
            return ok
        if t in ("copy_file", "move_file"):
            ok1, _, _ = validate_safe_path(
                str(a.get("src", "")), self.allowlist, root, must_exist=True, check_extension=True
            )
            ok2, _, _ = validate_safe_path(
                str(a.get("dst", "")), self.allowlist, root, must_exist=False, check_extension=True
            )
            return ok1 and ok2
        if t == "developer_check":
            return str(a.get("check", "")).lower() in (
                "pytest",
                "test",
                "tests",
                "unittest",
                "syntax",
                "compile",
                "check_errors",
                "git_status",
                "git_diff",
                "git_log",
            )
        if t == "apply_file_patch":
            ok, _, _ = validate_safe_path(
                str(a.get("path", "")), self.allowlist, root, must_exist=True, check_extension=True
            )
            return ok and bool(a.get("target"))
        if t == "browser_action":
            act = str(a.get("action", "")).lower()
            if act == "web_search":
                return bool(str(a.get("query", "")).strip())
            if act == "extract_page":
                target = str(a.get("target") or a.get("query") or "").strip()
                sites = self.allowlist.get("websites", {})
                if target.lower() in sites:
                    return True
                ok_url, _ = validate_allowlisted_url(target, self.allowlist, allow_explicit_local_entry=False)
                return ok_url
        if t in (
            "whatsapp_open",
            "whatsapp_status",
            "whatsapp_search_contact",
            "whatsapp_read_recent",
            "whatsapp_prepare_message",
            "whatsapp_send_message",
        ):
            return bool(self.config.get("whatsapp", "enabled", True)) and bool(self.config.get("browser", "enabled", True))
        if t == "browser_managed":
            return bool(self.config.get("browser", "enabled", True))
        return False

    def _active_confirmation_timeout_s(self, proposal: AutomationProposal | None) -> float:
        if proposal is not None and proposal.tool_name == "whatsapp_send_message":
            return self.whatsapp_confirmation_timeout_s
        return self.confirmation_timeout_s

    @property
    def has_pending_whatsapp_flow(self) -> bool:
        """Return True if an explicit multi-turn WhatsApp state machine operation is active and unexpired."""
        if self._pending_wa_op is None:
            return False
        if self._pending_wa_op.state in (
            WhatsAppFlowState.IDLE,
            WhatsAppFlowState.SENT,
            WhatsAppFlowState.SEND_UNVERIFIED,
            WhatsAppFlowState.CANCELLED,
            WhatsAppFlowState.FAILED,
            WhatsAppFlowState.EXPIRED,
        ):
            return False
        if self._pending_wa_op.is_expired():
            expired_op = self._pending_wa_op
            expired_op.state = WhatsAppFlowState.EXPIRED
            self._pending_wa_op = None
            self._pending_disambiguation = None
            if self._pending_proposal is not None and self._pending_proposal.tool_name == "whatsapp_send_message":
                self._pending_proposal = None
            self._pending_remaining_steps.clear()
            cancel_whatsapp_message(self.config)
            self.audit.record(
                "whatsapp_flow",
                {"operation_id": expired_op.operation_id, "recipient": mask_recipient_for_log(expired_op.recipient)},
                False,
                False,
                True,
                "EXPIRED_WHATSAPP_FLOW_TIMEOUT",
            )
            return False
        return True

    @property
    def whatsapp_flow_state(self) -> WhatsAppFlowState:
        if not self.has_pending_whatsapp_flow or self._pending_wa_op is None:
            return WhatsAppFlowState.IDLE
        return self._pending_wa_op.state

    @property
    def pending_operation_id(self) -> str:
        if self.has_pending_whatsapp_flow and self._pending_wa_op is not None:
            return self._pending_wa_op.operation_id
        return ""

    @property
    def has_pending_disambiguation(self) -> bool:
        """Return True if duplicate WhatsApp contacts are awaiting user selection and have not expired."""
        if self._pending_disambiguation is None:
            return False
        if (time.monotonic() - self._pending_disambiguation.created_at) > self.whatsapp_confirmation_timeout_s:
            expired = self._pending_disambiguation
            self._pending_disambiguation = None
            self._pending_wa_op = None
            self._pending_remaining_steps.clear()
            self.audit.record(
                "whatsapp_disambiguation",
                {"recipient": mask_recipient_for_log(expired.original_recipient), "candidates": len(expired.candidates)},
                False,
                False,
                True,
                "EXPIRED_DISAMBIGUATION_TIMEOUT",
            )
            return False
        return True

    @property
    def has_pending_confirmation(self) -> bool:
        """Return True if a risky action is awaiting confirmation and has not expired."""
        if self._pending_proposal is None:
            return False
        timeout_s = self._active_confirmation_timeout_s(self._pending_proposal)
        if (time.monotonic() - self._pending_proposal.created_at) > timeout_s:
            expired = self._pending_proposal
            self._pending_proposal = None
            self._pending_remaining_steps.clear()
            if expired.tool_name == "whatsapp_send_message":
                self._pending_wa_op = None
                cancel_whatsapp_message(self.config)
            safe_args = (
                {"recipient": mask_recipient_for_log(str(expired.args.get("recipient", "")))}
                if expired.tool_name == "whatsapp_send_message"
                else expired.args
            )
            self.audit.record(
                expired.tool_name,
                safe_args,
                False,
                False,
                self.is_proposal_allowlisted(expired),
                "EXPIRED_CONFIRMATION_TIMEOUT",
            )
            return False
        return True

    @property
    def has_pending_interaction(self) -> bool:
        """Return True if a risky confirmation, duplicate selection, or multi-turn WhatsApp prompt is pending."""
        return self.has_pending_confirmation or self.has_pending_disambiguation or self.has_pending_whatsapp_flow

    def cancel_pending(self) -> None:
        """Emergency stop / barge-in clear of any pending confirmation, disambiguation, WhatsApp flow, or queued steps."""
        had_whatsapp = (
            (self._pending_proposal is not None and self._pending_proposal.tool_name == "whatsapp_send_message")
            or (self._pending_disambiguation is not None)
            or (self._pending_wa_op is not None)
        )
        self._pending_proposal = None
        self._pending_disambiguation = None
        if self._pending_wa_op is not None:
            self._pending_wa_op.state = WhatsAppFlowState.CANCELLED
        self._pending_wa_op = None
        self._pending_remaining_steps.clear()
        if had_whatsapp:
            cancel_whatsapp_message(self.config)

    def build_proposal(self, tool_name: str, args: dict[str, Any]) -> AutomationProposal:
        """Create an AutomationProposal with accurate local risk classification (never trusting cloud LLM risk claims)."""
        t = tool_name.strip()
        a = dict(args) if isinstance(args, dict) else {}

        is_risky = False
        summary = f"Execute {t}"

        if t == "set_volume":
            summary = f"Set volume to {a.get('level', 50)}%"
        elif t == "adjust_volume":
            delta = int(a.get("delta", 10)) if isinstance(a.get("delta"), (int, float)) else 10
            summary = f"{'Increase' if delta >= 0 else 'Decrease'} volume by {abs(delta)}%"
        elif t == "mute_volume":
            summary = f"{'Mute' if a.get('mute', True) else 'Unmute'} audio"
        elif t == "open_app":
            app_key = normalize_app_key(str(a.get("app", "")))
            a["app"] = app_key
            app_cfg = self.allowlist.get("applications", {}).get(app_key, {})
            is_risky = bool(app_cfg.get("risky", False))
            summary = f"Open application '{app_key}'"
        elif t == "close_app":
            app_key = normalize_app_key(str(a.get("app", "")))
            a["app"] = app_key
            is_risky = True
            summary = f"Close application '{app_key}'"
        elif t == "check_app_running":
            app_key = normalize_app_key(str(a.get("app", "")))
            a["app"] = app_key
            summary = f"Check if '{app_key}' is running"
        elif t == "open_folder":
            summary = f"Open folder '{a.get('folder', '')}'"
        elif t == "open_website":
            site_key = str(a.get("site", "")).lower().replace(" ", "_")
            a["site"] = site_key
            site_cfg = self.allowlist.get("websites", {}).get(site_key, {})
            is_risky = bool(site_cfg.get("risky", False))
            summary = f"Open website '{site_key}'"
        elif t == "run_script":
            s_key = str(a.get("script", "")).lower()
            a["script"] = s_key
            s_cfg = self.allowlist.get("scripts", {}).get(s_key, {})
            is_risky = bool(s_cfg.get("risky", True))
            summary = f"Run approved script '{s_key}'"
        elif t == "desktop_action":
            act = str(a.get("action", ""))
            summary = f"Perform desktop action '{act}'"
        elif t == "search_files":
            summary = f"Search local files for '{a.get('query', '')}'"
        elif t == "check_system_health":
            summary = f"Check system {a.get('detail', 'health')}"
        elif t == "create_folder":
            summary = f"Create folder '{a.get('path', '')}'"
        elif t == "create_file":
            ok_p, resolved_p, _ = validate_safe_path(
                str(a.get("path", "")), self.allowlist, self.config.project_root
            )
            if ok_p and resolved_p is not None and resolved_p.exists():
                is_risky = True
                a["overwrite"] = True
                summary = f"Overwrite existing file '{resolved_p.name}'"
            else:
                summary = f"Create file '{a.get('path', '')}'"
        elif t == "read_file":
            summary = f"Read file '{a.get('path', '')}'"
        elif t == "copy_file":
            ok_d, resolved_d, _ = validate_safe_path(
                str(a.get("dst", "")), self.allowlist, self.config.project_root
            )
            if ok_d and resolved_d is not None and resolved_d.exists():
                is_risky = True
                a["overwrite"] = True
                summary = f"Copy '{a.get('src', '')}' and overwrite existing file '{resolved_d.name}'"
            else:
                summary = f"Copy '{a.get('src', '')}' to '{a.get('dst', '')}'"
        elif t == "move_file":
            is_risky = True
            ok_d, resolved_d, _ = validate_safe_path(
                str(a.get("dst", "")), self.allowlist, self.config.project_root
            )
            if ok_d and resolved_d is not None and resolved_d.exists():
                a["overwrite"] = True
                summary = f"Move '{a.get('src', '')}' and overwrite existing file '{resolved_d.name}'"
            else:
                summary = f"Move/rename '{a.get('src', '')}' to '{a.get('dst', '')}'"
        elif t == "inspect_workspace":
            summary = "Inspect coding workspace structure"
        elif t == "developer_check":
            summary = f"Run developer check '{a.get('check', 'syntax')}'"
        elif t == "apply_file_patch":
            is_risky = True
            summary = f"Apply code fix to '{a.get('path', '')}'"
        elif t == "browser_action":
            summary = f"Browser {a.get('action', 'web_search')} for '{a.get('query') or a.get('target', '')}'"
        elif t == "whatsapp_open":
            summary = "Open WhatsApp Web in Microsoft Edge"
        elif t == "whatsapp_status":
            summary = "Check WhatsApp Web login status"
        elif t == "whatsapp_search_contact":
            contact = str(a.get("contact") or a.get("recipient") or a.get("phone") or "").strip()
            a["contact"] = contact
            summary = f"Find '{contact}' on WhatsApp"
        elif t == "whatsapp_read_recent":
            contact = str(a.get("contact") or "").strip()
            limit = a.get("limit", 5)
            summary = f"Read the {limit} most recent messages in '{contact}' locally"
        elif t == "whatsapp_prepare_message":
            rcp = str(a.get("recipient") or a.get("contact") or "").strip()
            a["recipient"] = rcp
            summary = f"Prepare WhatsApp message to '{rcp}'"
        elif t == "whatsapp_send_message":
            # Mandatory local safety rule: sending a WhatsApp message is ALWAYS risky and requires confirmation.
            rcp = str(a.get("recipient") or a.get("contact") or "").strip()
            msg_body = str(a.get("message") or "").strip()
            a["recipient"] = rcp
            a["message"] = msg_body
            is_risky = True
            summary = f"Send WhatsApp message to {rcp}: {msg_body}"
        elif t == "browser_managed":
            summary = f"Edge browser action '{a.get('action', '')}'"

        return AutomationProposal(t, a, is_risky, summary)

    def match_multi_step_rules(self, user_text: str) -> list[AutomationProposal]:
        """Extract one or more deterministic tool proposals in sequence from natural requests."""
        if not self.enabled:
            return []

        cleaned = strip_negated_clauses(user_text.strip())
        if not cleaned or is_negative_or_hypothetical_instruction(cleaned):
            return []

        proposals: list[AutomationProposal] = []

        # 0. WhatsApp Web single & compound instructions (handled first so "open Edge, open WhatsApp, send Arun..." doesn't spawn duplicate Edge tabs)
        wa_intent = extract_whatsapp_intent(cleaned)
        if wa_intent is not None:
            kind = wa_intent["intent"]
            if kind == "read_recent_messages":
                proposals.append(
                    self.build_proposal(
                        "whatsapp_read_recent",
                        {"contact": wa_intent["recipient"], "limit": wa_intent["limit"]},
                    )
                )
                return proposals
            if kind == "send_message":
                proposals.append(
                    self.build_proposal(
                        "whatsapp_prepare_message",
                        {
                            "recipient": wa_intent["recipient"],
                            "message": wa_intent["message"],
                            "phone": wa_intent["phone"],
                        },
                    )
                )
                return proposals
            if kind == "ask_recipient":
                proposals.append(
                    self.build_proposal("whatsapp_prepare_message", {"recipient": "", "message": "", "ask_recipient": True})
                )
                return proposals
            if kind == "find_then_ask_message":
                proposals.append(
                    self.build_proposal(
                        "whatsapp_search_contact",
                        {
                            "contact": wa_intent["recipient"],
                            "phone": wa_intent["phone"],
                            "ask_for_message": True,
                        },
                    )
                )
                return proposals
            if kind == "search_contact":
                proposals.append(
                    self.build_proposal(
                        "whatsapp_search_contact",
                        {"contact": wa_intent["recipient"], "phone": wa_intent["phone"]},
                    )
                )
                return proposals
            if kind == "status":
                proposals.append(self.build_proposal("whatsapp_status", {}))
                return proposals
            if kind == "open":
                proposals.append(self.build_proposal("whatsapp_open", {}))
                return proposals

        # 0b. Extensible persistent Edge browser commands (allow compound e.g. "Use Edge, search for Python docs")
        m_google = GOOGLE_SEARCH_RE.search(cleaned)
        if m_google:
            proposals.append(
                self.build_proposal("browser_managed", {"action": "search_google", "query": m_google.group(1).strip()})
            )
            return proposals
        if re.search(r"\b(?:use|open|launch)\s+(?:microsoft\s+)?edge\b.*\bsearch(?:\s+for)?\s+([^.!?]{2,120})", cleaned, re.I):
            m_edge_s = re.search(r"\bsearch(?:\s+for)?\s+([^.!?]{2,120})", cleaned, re.I)
            if m_edge_s:
                proposals.append(
                    self.build_proposal(
                        "browser_managed",
                        {"action": "search_google", "query": m_edge_s.group(1).strip()},
                    )
                )
                return proposals
        if LIST_TABS_RE.search(cleaned):
            proposals.append(self.build_proposal("browser_managed", {"action": "list_tabs"}))
        m_tab = SWITCH_TAB_RE.search(cleaned)
        if m_tab:
            proposals.append(
                self.build_proposal("browser_managed", {"action": "switch_tab", "tab": m_tab.group(1).strip()})
            )
        if READ_PAGE_RE.search(cleaned):
            proposals.append(self.build_proposal("browser_managed", {"action": "read_page"}))
        if CLOSE_MANAGED_EDGE_RE.search(cleaned):
            proposals.append(self.build_proposal("browser_managed", {"action": "close_browser"}))
        if proposals:
            return proposals

        # 1. Multi-app opening: e.g. "Open VS Code, Notepad and Chrome"
        if re.search(r"\b(?:open|launch|start)\b", cleaned, re.I):
            app_pattern = re.compile(
                r"\b(vs\s*code|vscode|visual\s+studio\s+code|notepad|calculator|calc|explorer|file\s+explorer|chrome|google\s+chrome|edge|microsoft\s+edge|terminal|windows\s+terminal|task[ _]manager)\b",
                re.I,
            )
            if not CLOSE_APP_RE.search(cleaned) and not CHECK_APP_RE.search(cleaned):
                seen_apps: list[str] = []
                for m in app_pattern.finditer(cleaned):
                    ak = normalize_app_key(m.group(1))
                    if ak not in seen_apps:
                        seen_apps.append(ak)
                for ak in seen_apps:
                    proposals.append(self.build_proposal("open_app", {"app": ak}))

        # 2. Close app
        for m in CLOSE_APP_RE.finditer(cleaned):
            proposals.append(self.build_proposal("close_app", {"app": normalize_app_key(m.group(1))}))

        # 3. Check app running
        for m in CHECK_APP_RE.finditer(cleaned):
            proposals.append(self.build_proposal("check_app_running", {"app": normalize_app_key(m.group(1))}))

        # 4. Open project / user folder
        for m in OPEN_FOLDER_RE.finditer(cleaned):
            raw_f = m.group(1).lower()
            f_key = "lax_project" if ("project" in raw_f or "workspace" in raw_f) else raw_f.strip()
            proposals.append(self.build_proposal("open_folder", {"folder": f_key}))

        # 5. Volume controls
        m_vol = VOLUME_SET_RE.search(cleaned)
        if m_vol:
            lvl = max(0, min(100, _parse_volume_number(m_vol.group(1))))
            proposals.append(self.build_proposal("set_volume", {"level": lvl}))
        else:
            m_preset = VOLUME_PRESET_RE.search(cleaned)
            if m_preset:
                lvl = _volume_preset_level(m_preset.group(1))
                proposals.append(self.build_proposal("set_volume", {"level": lvl}))
            elif VOLUME_UP_RE.search(cleaned):
                proposals.append(self.build_proposal("adjust_volume", {"delta": 10}))
            elif VOLUME_DOWN_RE.search(cleaned):
                proposals.append(self.build_proposal("adjust_volume", {"delta": -10}))

        m_mute = VOLUME_MUTE_RE.search(cleaned)
        if m_mute:
            is_mute = m_mute.group(1).lower() == "mute"
            proposals.append(self.build_proposal("mute_volume", {"mute": is_mute}))
        else:
            m_toggle = VOLUME_TOGGLE_RE.search(cleaned)
            if m_toggle:
                toggle_word = (m_toggle.group(1) or m_toggle.group(2)).lower()
                proposals.append(self.build_proposal("mute_volume", {"mute": toggle_word == "off"}))

        # 6. Open website
        for m in OPEN_SITE_RE.finditer(cleaned):
            site_key = m.group(1).lower().replace(" ", "_")
            proposals.append(self.build_proposal("open_website", {"site": site_key}))

        # 7. Web search
        m_web = WEB_SEARCH_RE.search(cleaned)
        if m_web:
            proposals.append(
                self.build_proposal("browser_action", {"action": "web_search", "query": m_web.group(1).strip()})
            )

        # 8. System health checks (CPU / RAM / Disk / Top processes)
        for m in SYS_HEALTH_RE.finditer(cleaned):
            target = m.group(1).lower()
            if "disk" in target:
                detail = "disk"
            elif "resource" in target or "process" in target:
                detail = "top_processes"
            else:
                detail = "summary"
            proposals.append(self.build_proposal("check_system_health", {"detail": detail}))

        # 9. Developer workspace & checks
        for m in DEV_CHECK_RE.finditer(cleaned):
            phrase = m.group(1).lower()
            if "inspect" in phrase and ("project" in phrase or "workspace" in phrase):
                proposals.append(self.build_proposal("inspect_workspace", {"subdir": ""}))
            elif "test" in phrase or "pytest" in phrase:
                proposals.append(self.build_proposal("developer_check", {"check": "unittest"}))
            elif "syntax" in phrase or "error" in phrase:
                proposals.append(self.build_proposal("developer_check", {"check": "syntax"}))
            elif "git" in phrase:
                chk = "git_diff" if "diff" in phrase else "git_status"
                proposals.append(self.build_proposal("developer_check", {"check": chk}))

        # 10. File & folder operations
        m_mkdir = CREATE_FOLDER_RE.search(cleaned)
        if m_mkdir:
            proposals.append(self.build_proposal("create_folder", {"path": m_mkdir.group(1).strip()}))

        m_read = READ_FILE_RE.search(cleaned)
        if m_read:
            proposals.append(self.build_proposal("read_file", {"path": m_read.group(1).strip()}))

        # 11. Run script
        for m in RUN_SCRIPT_RE.finditer(cleaned):
            proposals.append(self.build_proposal("run_script", {"script": m.group(1).lower()}))

        # 12. Desktop & window actions
        if SCREENSHOT_RE.search(cleaned):
            proposals.append(self.build_proposal("desktop_action", {"action": "take_screenshot"}))

        for m in WINDOW_ACTION_RE.finditer(cleaned):
            w_act = m.group(1).lower()
            if "all" in w_act or "desktop" in w_act:
                proposals.append(self.build_proposal("desktop_action", {"action": "minimize_all_windows"}))
            elif "maximize" in w_act:
                proposals.append(self.build_proposal("desktop_action", {"action": "maximize_active_window"}))
            elif "minimize" in w_act:
                proposals.append(self.build_proposal("desktop_action", {"action": "minimize_active_window"}))
            elif "switch" in w_act:
                proposals.append(self.build_proposal("desktop_action", {"action": "switch_window"}))

        # 13. Local file search
        file_query = extract_file_search_query(cleaned)
        if file_query and not m_web:
            proposals.append(self.build_proposal("search_files", {"query": file_query}))

        return proposals

    def match_intent(self, user_text: str, llm_client: LlamaServerClient | None = None) -> AutomationProposal | None:
        """Match single computer action intent with rules first; fall back to JSON-schema LLM if an action verb is present."""
        if not self.enabled:
            return None

        cleaned = user_text.strip()
        if is_negative_or_hypothetical_instruction(cleaned):
            return None

        rule_matches = self.match_multi_step_rules(cleaned)
        if rule_matches:
            return rule_matches[0]

        action_verbs = (
            "set volume", "change volume", "open ", "launch ", "close ", "search file",
            "find file", "run script", "screenshot", "minimize", "maximize", "create folder",
            "create file", "read file", "rename file", "copy file", "move file", "check cpu",
            "check ram", "disk space", "run tests", "git status",
        )
        if llm_client is not None and any(v in cleaned.lower() for v in action_verbs) and llm_client.is_healthy():
            sys_prompt = self.get_tool_schema_prompt()
            structured = llm_client.generate_structured_tool_call(sys_prompt, cleaned)
            if structured:
                t_name = str(structured.get("tool", ""))
                t_args = dict(structured.get("args", {})) if isinstance(structured.get("args"), dict) else {}
                proposal = self.build_proposal(t_name, t_args)
                if self.is_proposal_allowlisted(proposal):
                    return proposal

        return None

    @staticmethod
    def get_tool_schema_prompt() -> str:
        """Return compact tool catalog description for structured LLM tool selection & multi-step planning."""
        return (
            "Map the user request to approved local tools ONLY. Available tools:\n"
            "- 'open_app' ({app: 'notepad'|'calculator'|'explorer'|'vscode'|'chrome'|'edge'|'terminal'|'task_manager'})\n"
            "- 'close_app' ({app: str})\n"
            "- 'check_app_running' ({app: str})\n"
            "- 'open_folder' ({folder: 'lax_project'|'documents'|'desktop'|'downloads' or relative path})\n"
            "- 'open_website' ({site: 'github'|'python_docs'|'huggingface'|'stackoverflow'|'local_docs'})\n"
            "- 'set_volume' ({level: int 0-100})\n"
            "- 'adjust_volume' ({delta: int})\n"
            "- 'mute_volume' ({mute: bool})\n"
            "- 'check_system_health' ({detail: 'summary'|'disk'|'top_processes'})\n"
            "- 'search_files' ({query: str})\n"
            "- 'create_folder' ({path: str})\n"
            "- 'create_file' ({path: str, content: str})\n"
            "- 'read_file' ({path: str})\n"
            "- 'copy_file' ({src: str, dst: str})\n"
            "- 'move_file' ({src: str, dst: str})\n"
            "- 'inspect_workspace' ({subdir: str})\n"
            "- 'developer_check' ({check: 'unittest'|'syntax'|'git_status'|'git_diff'})\n"
            "- 'apply_file_patch' ({path: str, target: str, replacement: str})\n"
            "- 'run_script' ({script: 'check_hardware'|'list_cloud_models'})\n"
            "- 'desktop_action' ({action: 'minimize_all_windows'|'maximize_active_window'|'minimize_active_window'|'switch_window'|'take_screenshot'})\n"
            "- 'browser_action' ({action: 'web_search'|'extract_page', query: str, target: str})\n"
            "- 'whatsapp_open' ({}) — open Microsoft Edge with persistent profile and navigate to WhatsApp Web\n"
            "- 'whatsapp_status' ({}) — check if WhatsApp Web is authenticated or awaiting QR login\n"
            "- 'whatsapp_search_contact' ({contact: str, phone?: str}) — search contact on WhatsApp Web\n"
            "- 'whatsapp_read_recent' ({contact: str, limit?: int}) — locally read up to 10 visible messages from one explicitly named chat; message text never enters cloud context\n"
            "- 'whatsapp_prepare_message' ({recipient: str, message: str, phone?: str}) — verify recipient, draft message, and request user confirmation before sending\n"
            "- 'whatsapp_send_message' ({recipient: str, message: str, phone?: str}) — ALWAYS requires local recipient verification and explicit user confirmation\n"
            "- 'browser_managed' ({action: 'open_browser'|'open_url'|'search_google'|'read_page'|'click_element'|'fill_field'|'switch_tab'|'list_tabs'|'close_browser', ...})"
        )

    def _stage_whatsapp_prepare_result(
        self,
        proposal: AutomationProposal,
        speaker_verified: bool,
        remaining_steps: list[AutomationProposal] | None,
        require_exact_name: bool = False,
        operation_id: str = "",
    ) -> tuple[bool, str]:
        """Run local WhatsApp preparation & header verification; drive explicit `PendingWhatsAppOperation` state."""
        recipient = str(proposal.args.get("recipient") or proposal.args.get("contact") or "").strip()
        message = str(proposal.args.get("message") or "").strip()
        phone = str(proposal.args.get("phone") or "").strip()
        attachment_path = str(proposal.args.get("attachment_path") or "").strip()

        # Multi-turn Example B: user said "Send a WhatsApp message" with no recipient yet
        if proposal.args.get("ask_recipient") and not recipient and not phone:
            self._pending_wa_op = PendingWhatsAppOperation(
                state=WhatsAppFlowState.WAITING_FOR_RECIPIENT,
                timeout_s=self.whatsapp_confirmation_timeout_s,
            )
            self._pending_remaining_steps = list(remaining_steps or [])
            return False, "Who should I message on WhatsApp?"

        op = (
            self._pending_wa_op
            if (self._pending_wa_op is not None and (not operation_id or self._pending_wa_op.operation_id == operation_id))
            else PendingWhatsAppOperation(
                operation_id=operation_id or "",
                recipient=recipient,
                phone=phone,
                message=message,
                timeout_s=self.whatsapp_confirmation_timeout_s,
            )
        )
        if not op.operation_id:
            op = PendingWhatsAppOperation(
                recipient=recipient,
                phone=phone,
                message=message,
                timeout_s=self.whatsapp_confirmation_timeout_s,
            )
        op.recipient = recipient
        op.phone = phone
        op.message = message
        op.attachment_path = attachment_path
        op.touch()

        res = prepare_whatsapp_message_detailed(
            self.config,
            recipient=recipient,
            message=message,
            phone=phone,
            require_exact_name=require_exact_name,
            operation_id=op.operation_id,
            attachment_path=attachment_path,
        )

        if res.status == "AMBIGUOUS_CONTACTS":
            candidates = list(res.data.get("matches", []))
            op.state = WhatsAppFlowState.WAITING_FOR_CONTACT_SELECTION
            op.candidates = candidates
            op.touch()
            self._pending_wa_op = op
            self._pending_disambiguation = PendingWhatsAppDisambiguation(
                original_recipient=recipient,
                candidates=candidates,
                message=message,
                phone=phone,
                attachment_path=attachment_path,
            )
            self._pending_remaining_steps = list(remaining_steps or [])
            self.audit.record(
                proposal.tool_name,
                {"operation_id": op.operation_id, "recipient": mask_recipient_for_log(recipient), "match_count": len(candidates)},
                speaker_verified,
                False,
                True,
                "AWAITING_CONTACT_DISAMBIGUATION",
            )
            return False, res.message

        if res.status == "READY_TO_SEND":
            verified_recipient = str(res.data.get("recipient") or recipient)
            verified_message = str(res.data.get("message") or message)
            verified_phone = str(res.data.get("phone") or phone)
            verified_op_id = str(res.data.get("operation_id") or op.operation_id)

            op.operation_id = verified_op_id
            op.recipient = verified_recipient
            op.phone = verified_phone
            op.message = verified_message
            op.state = WhatsAppFlowState.WAITING_FOR_SEND_CONFIRMATION
            op.touch()
            self._pending_wa_op = op

            send_proposal = self.build_proposal(
                "whatsapp_send_message",
                {
                    "recipient": verified_recipient,
                    "message": verified_message,
                    "phone": verified_phone,
                    "operation_id": verified_op_id,
                    "confirmation_binding": str(res.data.get("confirmation_binding") or verified_message),
                    "attachment_name": str(res.data.get("attachment_name") or ""),
                },
            )
            self._pending_proposal = send_proposal
            self._pending_remaining_steps = list(remaining_steps or [])
            self.audit.record(
                proposal.tool_name,
                {
                    "operation_id": verified_op_id,
                    "recipient": mask_recipient_for_log(verified_recipient),
                    "message_len": len(verified_message),
                },
                speaker_verified,
                False,
                True,
                "READY_AWAITING_SEND_CONFIRMATION",
            )
            return False, res.message

        op.state = WhatsAppFlowState.FAILED
        self._pending_wa_op = None
        self.audit.record(
            proposal.tool_name,
            {"operation_id": op.operation_id, "recipient": mask_recipient_for_log(recipient), "status": res.status},
            speaker_verified,
            False,
            True,
            f"PREPARE_STOPPED:{res.status}",
        )
        return False, res.message

    def prepare_local_whatsapp_attachment(
        self,
        path: str,
        recipient: str,
        caption: str = "",
    ) -> tuple[bool, str]:
        """Stage a file selected through the local GUI picker, then require the normal verified send confirmation."""
        if self.has_pending_interaction:
            return False, "Finish or cancel the current WhatsApp action before preparing another attachment."
        clean_path = str(path or "").strip()
        clean_recipient = str(recipient or "").strip()
        if not clean_path or not clean_recipient:
            return False, "Choose a file and specify one WhatsApp contact or group."
        proposal = AutomationProposal(
            tool_name="whatsapp_prepare_message",
            args={
                "recipient": clean_recipient,
                "message": str(caption or "").strip(),
                "attachment_path": clean_path,
            },
            is_risky=False,
            summary_prompt=f"Prepare a WhatsApp file attachment for {mask_recipient_for_log(clean_recipient)}",
        )
        return self._stage_whatsapp_prepare_result(
            proposal,
            speaker_verified=False,
            remaining_steps=None,
        )

    def stage_or_execute(
        self,
        proposal: AutomationProposal,
        speaker_verified: bool,
        remaining_steps: list[AutomationProposal] | None = None,
    ) -> tuple[bool, str]:
        """Enforce speaker verification, recipient verification, and risky-action confirmation before running any tool."""
        allowlisted = self.is_proposal_allowlisted(proposal)
        if self.require_speaker and not speaker_verified:
            safe_args = (
                {"recipient": mask_recipient_for_log(str(proposal.args.get("recipient", "")))}
                if proposal.tool_name.startswith("whatsapp_")
                else proposal.args
            )
            self.audit.record(proposal.tool_name, safe_args, False, False, allowlisted, "DENIED_SPEAKER_UNVERIFIED")
            return False, "I can only perform computer actions when I verify your voice."

        if not allowlisted:
            safe_args = (
                {
                    "recipient": mask_recipient_for_log(
                        str(proposal.args.get("recipient") or proposal.args.get("contact") or "")
                    ),
                    "message_len": len(str(proposal.args.get("message") or "")),
                }
                if proposal.tool_name.startswith("whatsapp_")
                else proposal.args
            )
            self.audit.record(proposal.tool_name, safe_args, speaker_verified, False, False, "DENIED_NOT_IN_ALLOWLIST")
            return False, f"Sorry, '{proposal.tool_name}' with those parameters is not in my allowlist or authorized folders."

        # WhatsApp sending ALWAYS passes through local preparation + header verification + ticketed confirmation.
        # Even if the cloud LLM emits `whatsapp_send_message` directly, it can NEVER skip confirmation!
        if proposal.tool_name in ("whatsapp_prepare_message", "whatsapp_send_message"):
            return self._stage_whatsapp_prepare_result(proposal, speaker_verified, remaining_steps)

        if self.require_confirm and proposal.is_risky:
            self._pending_proposal = proposal
            self._pending_remaining_steps = list(remaining_steps or [])
            return (
                False,
                f"Just to be safe—do you want me to {proposal.summary_prompt}? Say 'yes confirm' within {int(self.confirmation_timeout_s)} seconds or click Confirm on screen.",
            )

        return self._execute_now(proposal, speaker_verified=speaker_verified, user_confirmed=True)

    def pop_pending_remaining_steps(self) -> list[AutomationProposal]:
        """Retrieve and clear any remaining multi-step actions queued behind a confirmed risky action."""
        steps = list(self._pending_remaining_steps)
        self._pending_remaining_steps.clear()
        return steps

    def _resolve_disambiguation_choice(
        self,
        reply_text: str,
        disambig: PendingWhatsAppDisambiguation,
    ) -> str | None:
        cleaned = re.sub(r"\s+", " ", reply_text.strip(" ,.!?:;\"'")).casefold()
        if not cleaned:
            return None
        names = [str(c.get("display_name", "")).strip() for c in disambig.candidates if c.get("display_name")]

        for n in names:
            if n.casefold() == cleaned:
                return n

        partial_hits = [n for n in names if cleaned in n.casefold()]
        if len(partial_hits) == 1:
            return partial_hits[0]

        ordinals = {"first": 0, "1": 0, "one": 0, "second": 1, "2": 1, "two": 1, "third": 2, "3": 2, "three": 2}
        for token, idx in ordinals.items():
            if cleaned == token or cleaned == f"the {token}" or cleaned == f"number {token}":
                if idx < len(names):
                    return names[idx]
        return None

    def handle_confirmation_reply(
        self,
        reply_text: str,
        speaker_verified: bool,
        *,
        input_source: str = "voice",
        expected_operation_id: str | None = None,
    ) -> tuple[bool, str] | None:
        """Process replies for multi-turn WhatsApp states, duplicate selection, and ticketed confirmation."""
        cleaned = reply_text.strip()
        normalized_source = (
            "gui_confirm_bar"
            if input_source in ("gui_confirm_bar", "gui_confirm_modal")
            else ("voice" if input_source == "voice" else "untrusted")
        )

        # 0. Multi-turn WAITING_FOR_RECIPIENT or WAITING_FOR_MESSAGE states
        if self.has_pending_whatsapp_flow and self._pending_wa_op is not None:
            wa_op = self._pending_wa_op
            if wa_op.state == WhatsAppFlowState.WAITING_FOR_RECIPIENT:
                if EXACT_CANCEL_RE.match(cleaned):
                    wa_op.state = WhatsAppFlowState.CANCELLED
                    self._pending_wa_op = None
                    return False, "Okay, I cancelled sending the WhatsApp message."
                if self.require_speaker and not speaker_verified:
                    wa_op.state = WhatsAppFlowState.CANCELLED
                    self._pending_wa_op = None
                    return False, "I couldn't verify your voice, so I cancelled sending."
                rcp = _clean_contact_name(cleaned)
                if not rcp:
                    wa_op.state = WhatsAppFlowState.CANCELLED
                    self._pending_wa_op = None
                    return False, "I didn't catch the contact name, so I cancelled sending."
                wa_op.recipient = rcp
                wa_op.state = WhatsAppFlowState.WAITING_FOR_MESSAGE
                wa_op.touch()
                return False, f"What would you like me to tell {rcp}?"

            if wa_op.state == WhatsAppFlowState.WAITING_FOR_MESSAGE:
                if EXACT_CANCEL_RE.match(cleaned):
                    wa_op.state = WhatsAppFlowState.CANCELLED
                    self._pending_wa_op = None
                    return False, "Okay, I haven't sent anything."
                if self.require_speaker and not speaker_verified:
                    wa_op.state = WhatsAppFlowState.CANCELLED
                    self._pending_wa_op = None
                    return False, "I couldn't verify your voice, so I cancelled sending."
                parsed_request = extract_whatsapp_intent(cleaned)
                if parsed_request and parsed_request.get("intent") == "send_message":
                    recipient = str(parsed_request.get("recipient") or wa_op.recipient)
                    phone = str(parsed_request.get("phone") or wa_op.phone)
                    msg_body = str(parsed_request.get("message") or "").strip()
                    if msg_body:
                        prep_prop = self.build_proposal(
                            "whatsapp_prepare_message",
                            {"recipient": recipient, "message": msg_body, "phone": phone},
                        )
                        return self._stage_whatsapp_prepare_result(
                            prep_prop,
                            speaker_verified=speaker_verified,
                            remaining_steps=list(self._pending_remaining_steps),
                            operation_id=wa_op.operation_id,
                        )
                msg_body = _clean_message_body(cleaned)
                if not msg_body:
                    wa_op.state = WhatsAppFlowState.CANCELLED
                    self._pending_wa_op = None
                    return False, "I didn't catch the message text, so I haven't sent anything."
                queued = list(self._pending_remaining_steps)
                prep_prop = self.build_proposal(
                    "whatsapp_prepare_message",
                    {"recipient": wa_op.recipient, "message": msg_body, "phone": wa_op.phone},
                )
                return self._stage_whatsapp_prepare_result(
                    prep_prop,
                    speaker_verified=speaker_verified,
                    remaining_steps=queued,
                    operation_id=wa_op.operation_id,
                )

        # 1. Duplicate WhatsApp contact disambiguation
        if self.has_pending_disambiguation and self._pending_disambiguation is not None:
            disambig = self._pending_disambiguation
            op_id = self._pending_wa_op.operation_id if self._pending_wa_op is not None else ""
            if EXACT_CANCEL_RE.match(cleaned):
                self._pending_disambiguation = None
                self._pending_wa_op = None
                self._pending_remaining_steps.clear()
                cancel_whatsapp_message(self.config)
                self.audit.record(
                    "whatsapp_disambiguation",
                    {"operation_id": op_id, "recipient": mask_recipient_for_log(disambig.original_recipient)},
                    speaker_verified,
                    False,
                    True,
                    "CANCELLED_BY_OWNER",
                )
                return False, "Okay, I haven't sent anything."

            chosen = self._resolve_disambiguation_choice(cleaned, disambig)
            if chosen is None:
                self._pending_disambiguation = None
                self._pending_wa_op = None
                self._pending_remaining_steps.clear()
                return False, "I couldn't tell which contact you meant, so I haven't sent anything."

            queued = list(self._pending_remaining_steps)
            self._pending_disambiguation = None
            prep_prop = self.build_proposal(
                "whatsapp_prepare_message",
                {
                    "recipient": chosen,
                    "message": disambig.message,
                    "phone": disambig.phone,
                    "attachment_path": disambig.attachment_path,
                }
                if disambig.attachment_path
                else {"recipient": chosen, "message": disambig.message, "phone": disambig.phone},
            )
            ok_prep, prep_msg = self._stage_whatsapp_prepare_result(
                prep_prop,
                speaker_verified=speaker_verified,
                remaining_steps=queued,
                require_exact_name=True,
                operation_id=op_id,
            )
            if not ok_prep and self.has_pending_confirmation:
                return False, f"The message is: {disambig.message}. Should I send it to {chosen}?"
            return ok_prep, prep_msg

        # 2. Risky-action confirmation (including ticketed WhatsApp send approval)
        if not self.has_pending_confirmation or self._pending_proposal is None:
            return None

        proposal = self._pending_proposal
        is_whatsapp_send = proposal.tool_name == "whatsapp_send_message"
        allowlisted = self.is_proposal_allowlisted(proposal)
        confirm_re = EXACT_WHATSAPP_CONFIRM_RE if is_whatsapp_send else EXACT_CONFIRM_RE
        pending_op_id = str(proposal.args.get("operation_id") or "")

        # Reject stale or mismatched operation_id from inline GUI buttons
        if is_whatsapp_send and expected_operation_id and pending_op_id and expected_operation_id != pending_op_id:
            self.audit.record(
                "whatsapp_send_message",
                {"expected_op": expected_operation_id, "active_op": pending_op_id},
                speaker_verified,
                False,
                allowlisted,
                "DENIED_STALE_OPERATION_ID",
            )
            return False, "That confirmation button expired or belonged to another message, so nothing was sent."

        if confirm_re.match(cleaned):
            if (
                is_whatsapp_send
                and normalized_source == "voice"
                and self.require_speaker_for_whatsapp_send
                and not speaker_verified
            ):
                self.audit.record(
                    proposal.tool_name,
                    {"operation_id": pending_op_id},
                    False,
                    True,
                    allowlisted,
                    "DENIED_VOICE_CONFIRMATION_UNVERIFIED",
                )
                return (
                    False,
                    "For your security, an unverified voice cannot send a WhatsApp message. "
                    "Please click 'Confirm / Send' on screen, or click 'Cancel'.",
                )

            if (
                not is_whatsapp_send
                and normalized_source != "gui_confirm_bar"
                and (self.require_speaker or self.require_speaker_for_sensitive)
                and not speaker_verified
            ):
                self.audit.record(
                    proposal.tool_name,
                    proposal.args,
                    False,
                    True,
                    allowlisted,
                    "DENIED_CONFIRMATION_SPEAKER_UNVERIFIED",
                )
                return (
                    False,
                    "For your security, an unverified voice or keyboard reply cannot confirm this sensitive action. "
                    "Please click 'Confirm' on screen, or click 'Cancel'.",
                )

            self._pending_proposal = None

            if is_whatsapp_send:
                if normalized_source not in ("voice", "gui_confirm_bar"):
                    self._pending_wa_op = None
                    cancel_whatsapp_message(self.config)
                    return False, "WhatsApp sending can only be confirmed via verified voice or the inline confirmation bar."
                automator = get_whatsapp_automator(self.config)
                ticket = automator.confirmation_authority.issue_ticket(
                    operation_id=pending_op_id,
                    recipient=str(proposal.args.get("recipient") or ""),
                    phone=str(proposal.args.get("phone") or ""),
                    message=str(
                        proposal.args.get("confirmation_binding")
                        or proposal.args.get("message")
                        or ""
                    ),
                    ttl_s=min(15.0, self.whatsapp_confirmation_timeout_s),
                    speaker_verified=speaker_verified,
                    input_source=normalized_source,
                )
                if self._pending_wa_op is not None:
                    self._pending_wa_op.state = WhatsAppFlowState.SENDING
                ok_send, msg_send = self._execute_now(
                    proposal,
                    speaker_verified=speaker_verified or (normalized_source == "gui_confirm_bar"),
                    user_confirmed=True,
                    confirmation_ticket=ticket,
                )
                self._pending_wa_op = None
                return ok_send, msg_send

            return self._execute_now(
                proposal,
                speaker_verified=speaker_verified or (normalized_source == "gui_confirm_bar"),
                user_confirmed=True,
            )

        if EXACT_CANCEL_RE.match(cleaned):
            self._pending_proposal = None
            self._pending_remaining_steps.clear()
            if is_whatsapp_send:
                self._pending_wa_op = None
                cancel_whatsapp_message(self.config)
            self.audit.record(
                proposal.tool_name,
                {"operation_id": pending_op_id} if is_whatsapp_send else proposal.args,
                speaker_verified,
                False,
                allowlisted,
                "CANCELLED_BY_OWNER",
            )
            return False, "Okay, I haven't sent anything." if is_whatsapp_send else "Okay, I cancelled that action."

        self._pending_proposal = None
        self._pending_remaining_steps.clear()
        if is_whatsapp_send:
            self._pending_wa_op = None
            cancel_whatsapp_message(self.config)
        self.audit.record(
            proposal.tool_name,
            {"operation_id": pending_op_id} if is_whatsapp_send else proposal.args,
            speaker_verified,
            False,
            allowlisted,
            "CANCELLED_AMBIGUOUS_REPLY",
        )
        return (
            False,
            "Since that wasn't an exact confirmation, I haven't sent the message."
            if is_whatsapp_send
            else "Since that wasn't an exact confirmation, I cancelled the pending action to stay safe.",
        )

    def _execute_now(
        self,
        proposal: AutomationProposal,
        speaker_verified: bool,
        user_confirmed: bool,
        *,
        confirmation_ticket: LocalConfirmationTicket | None = None,
    ) -> tuple[bool, str]:
        """Execute an allowlisted tool and write a redacted audit log entry."""
        t = proposal.tool_name
        a = proposal.args
        allowlisted = self.is_proposal_allowlisted(proposal)
        root = self.config.project_root
        ok = False
        msg = "That action is not on my allowlist."

        if t == "set_volume":
            ok, msg = set_windows_volume(int(a.get("level", 50)))
        elif t == "adjust_volume":
            ok, msg = adjust_windows_volume(int(a.get("delta", 0)))
        elif t == "mute_volume":
            ok, msg = mute_windows_volume(bool(a.get("mute", True)))
        elif t == "open_app":
            ok, msg = open_allowlisted_application(str(a.get("app", "")), self.allowlist)
        elif t == "close_app":
            ok, msg = close_allowlisted_application(str(a.get("app", "")), self.allowlist)
        elif t == "check_app_running":
            ok, msg = check_application_running(str(a.get("app", "")), self.allowlist)
        elif t == "open_folder":
            ok, msg = open_allowlisted_folder(str(a.get("folder", "")), self.allowlist, root)
        elif t == "open_website":
            ok, msg = open_allowlisted_website(str(a.get("site", "")), self.allowlist)
        elif t == "search_files":
            ok, msg = search_local_files(
                str(a.get("query", "")),
                self.allowlist,
                timeout_s=self.file_search_timeout_s,
                max_visited_files=self.file_search_max_files,
            )
        elif t == "check_system_health":
            ok, msg = check_system_health(str(a.get("detail", "summary")))
        elif t == "create_folder":
            ok, msg = create_safe_folder(str(a.get("path", "")), self.allowlist, root)
        elif t == "create_file":
            ok, msg = create_or_write_safe_file(
                str(a.get("path", "")),
                str(a.get("content", "")),
                self.allowlist,
                root,
                allow_overwrite=user_confirmed and bool(a.get("overwrite", False)),
            )
        elif t == "read_file":
            max_b = int(self.config.get("automation", "max_read_bytes", 32768))
            ok, msg = read_safe_file(str(a.get("path", "")), self.allowlist, root, max_bytes=max_b)
        elif t == "copy_file":
            ok, msg = copy_or_move_safe_file(
                str(a.get("src", "")),
                str(a.get("dst", "")),
                self.allowlist,
                root,
                move=False,
                allow_overwrite=user_confirmed and bool(a.get("overwrite", False)),
            )
        elif t == "move_file":
            ok, msg = copy_or_move_safe_file(
                str(a.get("src", "")),
                str(a.get("dst", "")),
                self.allowlist,
                root,
                move=True,
                allow_overwrite=user_confirmed,
            )
        elif t == "inspect_workspace":
            ok, msg = inspect_project_workspace(root, str(a.get("subdir", "")))
        elif t == "developer_check":
            ok, msg = run_developer_check(str(a.get("check", "syntax")), root)
        elif t == "apply_file_patch":
            ok, msg = apply_approved_file_patch(
                str(a.get("path", "")),
                str(a.get("target", "")),
                str(a.get("replacement", "")),
                self.allowlist,
                root,
            )
        elif t == "run_script":
            ok, msg = run_allowlisted_script(str(a.get("script", "")), self.allowlist, root)
        elif t == "desktop_action":
            save_dir = self.config.resolve_path("data/screenshots")
            ok, msg = perform_desktop_action(str(a.get("action", "")), self.allowlist, save_dir)
        elif t == "browser_action":
            ok, msg = lightweight_browser_search_or_extract(
                str(a.get("action", "web_search")),
                str(a.get("query") or a.get("target", "")),
                self.allowlist,
            )
        elif t == "whatsapp_open":
            ok, msg = open_whatsapp_web(self.config)
        elif t == "whatsapp_status":
            ok, msg = check_whatsapp_status(self.config)
        elif t == "whatsapp_search_contact":
            res = search_whatsapp_contact_detailed(
                self.config,
                contact=str(a.get("contact") or a.get("recipient") or ""),
                phone=str(a.get("phone") or ""),
            )
            ok = res.ok
            msg = res.message
            if ok and res.status == "FOUND" and a.get("ask_for_message"):
                found_name = str(res.data.get("contact", {}).get("display_name") or a.get("contact"))
                self._pending_wa_op = PendingWhatsAppOperation(
                    state=WhatsAppFlowState.WAITING_FOR_MESSAGE,
                    recipient=found_name,
                    phone=str(a.get("phone") or ""),
                    timeout_s=self.whatsapp_confirmation_timeout_s,
                )
                msg = f"I found {found_name} on WhatsApp. What message would you like me to send?"
        elif t == "whatsapp_read_recent":
            res = read_whatsapp_recent_detailed(
                self.config,
                contact=str(a.get("contact") or ""),
                limit=int(a.get("limit", 5)),
            )
            ok = res.ok
            msg = res.message
        elif t == "whatsapp_send_message":
            if not user_confirmed or confirmation_ticket is None:
                ok, msg = False, "Safety check blocked sending: a fresh local confirmation ticket is required."
            else:
                res = send_whatsapp_message_detailed(
                    self.config,
                    recipient=str(a.get("recipient") or ""),
                    message=str(a.get("message") or ""),
                    operation_id=str(a.get("operation_id") or "") or None,
                    confirmation_ticket=confirmation_ticket,
                    require_speaker=self.require_speaker_for_whatsapp_send,
                )
                ok = res.ok
                msg = res.message
        elif t == "browser_managed":
            ok, msg = run_managed_browser_action(
                self.config,
                action=str(a.get("action") or ""),
                args=a,
                allowlist=self.allowlist,
            )

        audit_args = (
            {
                "operation_id": str(a.get("operation_id", "")),
                "recipient": mask_recipient_for_log(str(a.get("recipient") or a.get("contact") or "")),
            }
            if t.startswith("whatsapp_")
            else a
        )
        safe_outcome_msg = (
            "whatsapp_operation_completed" if (t in ("whatsapp_send_message", "whatsapp_read_recent") and ok)
            else redact_sensitive_text(msg, mask_phones=True)
        )
        outcome_tag = f"{'EXECUTED_OK' if ok else 'EXECUTION_FAILED'}:{safe_outcome_msg}"
        self.audit.record(
            tool_name=t,
            args=audit_args,
            speaker_verified=speaker_verified,
            confirmed=user_confirmed,
            allowed=allowlisted,
            outcome=outcome_tag,
        )
        return ok, msg
