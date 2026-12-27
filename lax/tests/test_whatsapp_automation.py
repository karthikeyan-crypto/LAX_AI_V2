"""Comprehensive Mocked Test Suite for Local Edge & WhatsApp Web Automation (`lax/tests/test_whatsapp_automation.py`).

Tests all safety, resilience, planning, disambiguation, confirmation, and duplicate-prevention
guarantees WITHOUT ever launching a real browser or sending any real WhatsApp messages.
"""

from __future__ import annotations

import logging
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

from lax.automation.audit import AutomationAuditLogger
from lax.automation.browser_manager import (
    BrowserManager,
    EdgeNotFoundError,
    detect_edge_executable,
)
from lax.automation.registry import (
    ToolRegistry,
    extract_whatsapp_intent,
    is_negative_or_hypothetical_instruction,
)
from lax.automation.tools.whatsapp_tools import (
    run_managed_browser_action,
    set_browser_services_for_testing,
)
from lax.automation.whatsapp import (
    WhatsAppAuthState,
    WhatsAppAutomator,
    compute_message_idempotency_key,
    normalize_phone_number,
)
from lax.brain.agent import ActionStatus, AgentOrchestrator
from lax.brain.context import ConversationContext
from lax.brain.emotion import EmotionEstimator
from lax.brain.llm_client import LlamaServerClient
from lax.brain.persona import PersonaEngine
from lax.core.config import LaxConfig
from lax.memory.db import MemoryDatabase
from lax.memory.retrieval import MemoryRetriever

# ---------------------------------------------------------------------------
# Lightweight Fake Playwright DOM for deterministic, zero-network unit tests
# ---------------------------------------------------------------------------


class _FakeElement:
    def __init__(
        self,
        *,
        text: str = "",
        title: str = "",
        visible: bool = True,
        on_click: Any = None,
        on_fill: Any = None,
        on_press: Any = None,
        on_type: Any = None,
        on_file: Any = None,
        children: dict[str, list[_FakeElement]] | None = None,
        attributes: dict[str, str] | None = None,
    ) -> None:
        self._text = text
        self._title = title
        self._visible = visible
        self._on_click = on_click
        self._on_fill = on_fill
        self._on_press = on_press
        self._on_type = on_type
        self._on_file = on_file
        self._children = children or {}
        self._attributes = attributes or {}
        self.clicks = 0
        self.fills: list[str] = []
        self.presses: list[str] = []
        self.typed: list[str] = []

    def is_visible(self) -> bool:
        return self._visible

    def inner_text(self, timeout: int | None = None) -> str:
        return self._text

    def get_attribute(self, name: str) -> str | None:
        if name == "title":
            return self._title
        return self._attributes.get(name)

    def click(self, timeout: int | None = None) -> None:
        self.clicks += 1
        if callable(self._on_click):
            self._on_click(self)

    def fill(self, value: str, timeout: int | None = None) -> None:
        self._text = value
        self.fills.append(value)
        if callable(self._on_fill):
            self._on_fill(value)

    def press(self, key: str) -> None:
        self.presses.append(key)
        if callable(self._on_press):
            self._on_press(key)

    def type(self, value: str, delay: int = 0) -> None:
        self._text = value
        self.typed.append(value)
        if callable(self._on_type):
            self._on_type(value)

    def set_input_files(self, files: str, timeout: int | None = None) -> None:
        if callable(self._on_file):
            self._on_file(files)

    def locator(self, selector: str) -> _FakeLocator:
        if selector in self._children:
            return _FakeLocator(self._children[selector])
        # Handle combined title selector used by contact row parser
        for key, items in self._children.items():
            if key in selector:
                return _FakeLocator(items)
        return _FakeLocator([])


class _FakeLocator:
    def __init__(self, items: list[_FakeElement]) -> None:
        self._items = list(items)

    def count(self) -> int:
        return len(self._items)

    @property
    def first(self) -> _FakeElement:
        if not self._items:
            raise AssertionError("Attempted to access .first on empty locator")
        return self._items[0]

    def nth(self, idx: int) -> _FakeElement:
        return self._items[idx]

    def inner_text(self, timeout: int | None = None) -> str:
        return self._items[0].inner_text(timeout=timeout) if self._items else ""

    def get_by_text(self, text: str, exact: bool = False) -> _FakeLocator:
        matched: list[_FakeElement] = []
        for el in self._items:
            el_txt = el._title or el._text
            if exact and el_txt == text:
                matched.append(el)
            elif not exact and text.lower() in el_txt.lower():
                matched.append(el)
        return _FakeLocator(matched)


class _FakeWhatsAppPage:
    """Programmable fake Playwright Page modeling WhatsApp Web & general browsing."""

    def __init__(self, url: str = "about:blank", title: str = "New Tab") -> None:
        self.url = url
        self._title = title
        self._closed = False
        self.goto_calls: list[str] = []
        self.brought_to_front = 0

        # WhatsApp simulation state
        self.auth_mode: str = "authenticated"  # "authenticated", "qr", "loading", "disconnected"
        self.body_text: str = ""
        self.contacts: list[dict[str, str]] = []
        self.active_header: str = ""
        self.header_override_on_open: str | None = None
        self.outgoing_messages: list[str] = []
        self.append_outgoing_on_send: bool = True
        self.invalid_phone: bool = False
        self.send_button_present: bool = True
        self.search_box_present: bool = True
        self.search_box_tab3: bool = True
        self.search_box_labelled: bool = True
        self.search_button_present: bool = False
        self.case_sensitive_search: bool = False
        self.composer_present: bool = True
        self.clicked_contacts: list[str] = []
        self.search_queries: list[str] = []
        self.messages: list[dict[str, str]] = []
        self.selected_attachment_path = ""
        self.attachment_ready = False
        self.outgoing_media_count = 0

        self.search_el = _FakeElement(
            text="",
            on_fill=self._on_search_fill,
            on_type=self._on_search_fill,
        )
        self.search_button_el = _FakeElement(on_click=self._on_search_button_click)
        self.composer_el = _FakeElement(
            text="",
            on_press=self._on_composer_press,
        )
        self.send_btn_el = _FakeElement(
            text="Send",
            on_click=self._on_send_click,
        )
        self.attach_btn_el = _FakeElement()
        self.document_btn_el = _FakeElement()
        self.file_input_el = _FakeElement(on_file=self._on_file_selected)
        self.file_input_elements = [self.file_input_el]

    def _on_search_fill(self, val: str) -> None:
        self.search_queries.append(val)

    def _on_file_selected(self, path: str) -> None:
        self.selected_attachment_path = path
        self.attachment_ready = True

    def _on_search_button_click(self, _el: _FakeElement) -> None:
        self.search_box_present = True

    def _on_send_click(self, _el: _FakeElement) -> None:
        if self.append_outgoing_on_send and self.composer_el._text:
            self.outgoing_messages.append(self.composer_el._text)
            self.composer_el._text = ""
        if self.append_outgoing_on_send and self.attachment_ready:
            self.outgoing_media_count += 1
            self.attachment_ready = False

    def _on_composer_press(self, key: str) -> None:
        if key == "Enter" and self.append_outgoing_on_send and self.composer_el._text:
            self.outgoing_messages.append(self.composer_el._text)
            self.composer_el._text = ""

    def is_closed(self) -> bool:
        return self._closed

    def title(self) -> str:
        return self._title

    def goto(self, url: str, wait_until: str = "domcontentloaded", timeout: int = 30000) -> None:
        self.url = url
        self.goto_calls.append(url)
        if "web.whatsapp.com" in url:
            self._title = "WhatsApp"
            if "/send?phone=" in url:
                if self.invalid_phone:
                    self.body_text = "Phone number shared via url is invalid."
                    self.active_header = ""
                else:
                    phone_part = url.split("phone=", 1)[1].split("&", 1)[0]
                    self.active_header = self.header_override_on_open or f"+{phone_part}"
        elif "google.com/search" in url:
            self._title = "Google Search"

    def bring_to_front(self) -> None:
        self.brought_to_front += 1

    def get_by_role(self, role: str, name: Any = None) -> _FakeLocator:
        name_str = name.pattern if hasattr(name, "pattern") else str(name or "")
        if role == "textbox":
            if (
                "search" in name_str.lower()
                and self.auth_mode == "authenticated"
                and self.search_box_present
                and self.search_box_labelled
            ):
                return _FakeLocator([self.search_el])
            if "message" in name_str.lower() and self.auth_mode == "authenticated" and self.composer_present:
                return _FakeLocator([self.composer_el])
            return _FakeLocator([])
        if role == "button":
            if "send" in name_str.lower():
                if self.auth_mode == "authenticated" and self.send_button_present:
                    return _FakeLocator([self.send_btn_el])
                return _FakeLocator([])
            return _FakeLocator([_FakeElement(text=name_str)])
        return _FakeLocator([])

    def get_by_label(self, label: str) -> _FakeLocator:
        return _FakeLocator([_FakeElement(text=label)])

    def locator(self, selector: str) -> _FakeLocator:
        if "input[type=\"file\"]" in selector:
            return _FakeLocator(self.file_input_elements)
        if "Attach" in selector or "clip" in selector:
            return _FakeLocator([self.attach_btn_el])
        if "Document" in selector or "attach-document" in selector:
            return _FakeLocator([self.document_btn_el])
        if "message-out img" in selector or "message-out video" in selector:
            return _FakeLocator(
                [_FakeElement() for _ in range(self.outgoing_media_count)]
            )
        if selector == "body":
            if self.invalid_phone:
                txt = "Phone number shared via url is invalid."
            elif self.auth_mode == "qr":
                txt = "To use WhatsApp on your computer, scan the QR code."
            elif self.auth_mode == "loading":
                txt = "Loading your chats... WhatsApp"
            elif self.auth_mode == "disconnected":
                txt = self.body_text or "Computer not connected"
            else:
                txt = self.body_text or "WhatsApp Web active"
            return _FakeLocator([_FakeElement(text=txt)])

        if "message-in" in selector and "message-out" in selector:
            rows = []
            for item in self.messages:
                direction = item.get("direction", "in")
                rows.append(
                    _FakeElement(
                        text=item.get("text", ""),
                        children={"span.selectable-text": [_FakeElement(text=item.get("text", ""))]},
                        attributes={
                            "class": "message-out" if direction == "out" else "message-in",
                            "data-pre-plain-text": item.get("metadata", ""),
                        },
                    )
                )
            return _FakeLocator(rows)

        # QR code canvas check
        if "canvas" in selector or "data-ref" in selector:
            if self.auth_mode == "qr":
                return _FakeLocator([_FakeElement(text="QR")])
            return _FakeLocator([])

        # Search button and search box selectors
        if "button" in selector and "Search" in selector:
            if self.auth_mode == "authenticated" and self.search_button_present:
                return _FakeLocator([self.search_button_el])
            return _FakeLocator([])
        if 'data-tab="3"' in selector:
            if self.auth_mode == "authenticated" and self.search_box_present and self.search_box_tab3:
                return _FakeLocator([self.search_el])
            return _FakeLocator([])
        if "Search" in selector and "#pane-side" not in selector and "#side" not in selector:
            if self.auth_mode == "authenticated" and self.search_box_present and self.search_box_labelled:
                return _FakeLocator([self.search_el])
            return _FakeLocator([])
        if ("#side" in selector or "#pane-side" in selector) and (
            'input[type="text"]' in selector or '[contenteditable="true"]' in selector
        ):
            if self.auth_mode == "authenticated" and self.search_box_present:
                return _FakeLocator([self.search_el])
            return _FakeLocator([])

        # Chat list
        if selector == "#pane-side" or "Chat list" in selector or 'role="grid"' in selector and 'role="row"' not in selector:
            if self.auth_mode == "authenticated":
                if selector == "#pane-side":
                    # Support pane.get_by_text(...) via _FakeElement list
                    return _FakeLocator(
                        [
                            _FakeElement(
                                text=c["display_name"],
                                title=c["display_name"],
                                on_click=lambda _el, nm=c["display_name"]: self._select_contact(nm),
                            )
                            for c in self.contacts
                        ]
                    )
                return _FakeLocator([_FakeElement(text="chats")])
            return _FakeLocator([])

        # Contact rows inside search results
        if '#pane-side [role="listitem"]' in selector or '#pane-side [role="row"]' in selector:
            rows: list[_FakeElement] = []
            contacts = self.contacts
            if self.case_sensitive_search:
                query = self.search_el._text
                contacts = [c for c in contacts if query in c["display_name"]]
            for c in contacts:
                title_span = _FakeElement(
                    text=c["display_name"],
                    title=c["display_name"],
                    on_click=lambda _el, nm=c["display_name"]: self._select_contact(nm),
                )
                row_el = _FakeElement(
                    text=f"{c['display_name']}\n{c.get('subtitle', '')}".strip(),
                    title=c["display_name"],
                    children={'span[title]': [title_span]},
                )
                rows.append(row_el)
            return _FakeLocator(rows)

        # Clicking exact title span in #pane-side
        if selector.startswith('#pane-side span[title="'):
            wanted = selector.split('title="', 1)[1].rsplit('"', 1)[0]
            matches = [
                _FakeElement(
                    text=c["display_name"],
                    title=c["display_name"],
                    on_click=lambda _el, nm=c["display_name"]: self._select_contact(nm),
                )
                for c in self.contacts
                if c["display_name"] == wanted
            ]
            return _FakeLocator(matches)

        # Conversation header
        if selector.startswith("header ") or selector.startswith("#main header"):
            if self.active_header:
                return _FakeLocator([_FakeElement(text=self.active_header, title=self.active_header)])
            return _FakeLocator([])

        # Composer box
        if 'data-tab="10"' in selector or "Type a message" in selector or "footer div" in selector:
            if self.auth_mode == "authenticated" and self.composer_present:
                return _FakeLocator([self.composer_el])
            return _FakeLocator([])

        # Send button
        if 'aria-label="Send"' in selector or 'data-testid="send"' in selector or 'data-icon="send"' in selector:
            if self.auth_mode == "authenticated" and self.send_button_present:
                return _FakeLocator([self.send_btn_el])
            return _FakeLocator([])

        # Outgoing messages (exclude delivery tick icon probes)
        if ("message-out" in selector or 'data-id^="true_"' in selector) and "data-icon=" not in selector:
            return _FakeLocator([_FakeElement(text=m) for m in self.outgoing_messages])

        return _FakeLocator([])

    def _select_contact(self, name: str) -> None:
        self.clicked_contacts.append(name)
        if self.header_override_on_open is not None:
            self.active_header = self.header_override_on_open
        else:
            self.active_header = name


class _FakeContext:
    def __init__(self, initial_page: _FakeWhatsAppPage | None = None) -> None:
        self._pages: list[_FakeWhatsAppPage] = [initial_page or _FakeWhatsAppPage()]
        self.closed = False
        self.disconnected = False
        self.default_timeout_ms = 0
        self.default_nav_timeout_ms = 0

    @property
    def pages(self) -> list[_FakeWhatsAppPage]:
        if self.disconnected:
            raise RuntimeError("Target page, context or browser has been closed")
        return list(self._pages)

    def new_page(self) -> _FakeWhatsAppPage:
        p = _FakeWhatsAppPage()
        self._pages.append(p)
        return p

    def set_default_timeout(self, ms: int) -> None:
        self.default_timeout_ms = ms

    def set_default_navigation_timeout(self, ms: int) -> None:
        self.default_nav_timeout_ms = ms

    def close(self) -> None:
        self.closed = True


class _FakePlaywright:
    def __init__(self, context_factory: Any) -> None:
        self._context_factory = context_factory
        self.launch_calls: list[dict[str, Any]] = []
        self.stopped = False
        self.chromium = self

    def start(self) -> _FakePlaywright:
        return self

    def launch_persistent_context(self, **kwargs: Any) -> _FakeContext:
        self.launch_calls.append(dict(kwargs))
        return self._context_factory()

    def stop(self) -> None:
        self.stopped = True


# ---------------------------------------------------------------------------
# Test Suite
# ---------------------------------------------------------------------------


class TestWhatsAppAndEdgeAutomation(unittest.TestCase):
    """Covers all 14 required mocked automation scenarios for Edge & WhatsApp Web."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.config = LaxConfig(
            Path("lax/config.toml"),
            local_override_path=Path(self.temp_dir.name) / "nonexistent_local.toml",
        )
        self.config._data["memory"]["db_path"] = str(Path(self.temp_dir.name) / "mem.sqlite3")
        self.config._data["automation"]["audit_log_path"] = str(Path(self.temp_dir.name) / "audit.jsonl")
        self.config._data["browser"]["user_data_dir"] = str(Path(self.temp_dir.name) / "edge_profile")
        self.config._data["whatsapp"]["message_verify_timeout_s"] = 2.0
        self.config._data["whatsapp"]["duplicate_send_cooldown_s"] = 120.0

        self.logger = logging.getLogger("lax.test.whatsapp")
        self.page = _FakeWhatsAppPage()
        self.contexts: list[_FakeContext] = []

        def _ctx_factory() -> _FakeContext:
            ctx = _FakeContext(self.page)
            self.contexts.append(ctx)
            return ctx

        self.fake_pw = _FakePlaywright(_ctx_factory)
        self.browser = BrowserManager(
            self.config,
            logger=self.logger,
            playwright_factory=lambda: self.fake_pw,
            edge_detector=lambda _cfg: r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        )
        self.automator = WhatsAppAutomator(
            self.config,
            self.browser,
            logger=self.logger,
            journal_path=Path(self.temp_dir.name) / "whatsapp_send_journal.json",
            settle_scale=0.0,
        )
        set_browser_services_for_testing(self.browser, self.automator)

        self.audit = AutomationAuditLogger(self.config)
        self.registry = ToolRegistry(self.config, self.audit)
        self.persona = PersonaEngine(self.config)
        self.emotion = EmotionEstimator(self.config, self.logger)
        self.memory_db = MemoryDatabase(self.config)
        self.retriever = MemoryRetriever(self.config, self.memory_db)
        self.context = ConversationContext(
            self.config, self.persona, self.emotion, self.memory_db, self.retriever
        )
        self.llm_client = LlamaServerClient(self.config, self.logger)
        self.agent = AgentOrchestrator(self.config, self.registry, self.llm_client, self.context, self.logger)

    def tearDown(self) -> None:
        try:
            self.browser.shutdown()
        finally:
            set_browser_services_for_testing(None, None)
            self.temp_dir.cleanup()

    def _issue_ticket(
        self,
        prep_res: Any,
        recipient: str,
        message: str,
        *,
        phone: str = "",
        speaker_verified: bool = True,
        input_source: str = "voice",
    ) -> tuple[str, Any]:
        op_id = str((prep_res.data or {}).get("operation_id") or "")
        if not op_id and self.automator._prepared is not None:
            op_id = self.automator._prepared.operation_id
        ticket = self.automator.confirmation_authority.issue_ticket(
            operation_id=op_id,
            recipient=recipient,
            phone=phone,
            message=message,
            ttl_s=30.0,
            speaker_verified=speaker_verified,
            input_source=input_source,
        )
        return op_id, ticket

    # 1. Edge detection
    def test_01_edge_detection_and_missing_edge_error(self) -> None:
        fake_edge = Path(self.temp_dir.name) / "msedge.exe"
        fake_edge.write_bytes(b"MZ")

        # Configured override path wins
        found_override = detect_edge_executable(str(fake_edge))
        self.assertEqual(found_override, str(fake_edge.resolve()))

        # Standard Windows env directory lookup
        win_root = Path(self.temp_dir.name) / "pf86"
        win_edge = win_root / "Microsoft" / "Edge" / "Application" / "msedge.exe"
        win_edge.parent.mkdir(parents=True, exist_ok=True)
        win_edge.write_bytes(b"MZ")
        with patch.dict(
            "os.environ",
            {"ProgramFiles(x86)": str(win_root), "ProgramFiles": "", "LocalAppData": ""},
            clear=False,
        ), patch("shutil.which", return_value=None):
            self.assertEqual(detect_edge_executable(""), str(win_edge))

        # PATH fallback lookup
        with patch.dict(
            "os.environ",
            {"ProgramFiles(x86)": "", "ProgramFiles": "", "LocalAppData": ""},
            clear=False,
        ), patch("shutil.which", side_effect=lambda name: str(fake_edge) if name == "msedge.exe" else None):
            self.assertEqual(detect_edge_executable(""), str(fake_edge))

        # Missing Edge raises clear EdgeNotFoundError on launch
        missing_bm = BrowserManager(
            self.config,
            logger=self.logger,
            playwright_factory=lambda: self.fake_pw,
            edge_detector=lambda _cfg: None,
        )
        try:
            with self.assertRaises(EdgeNotFoundError):
                missing_bm.ensure_browser()
        finally:
            missing_bm.shutdown()

    # 2. Browser initialization & persistent profile reuse
    def test_02_browser_initialization_persistent_headed_and_reuse(self) -> None:
        info1 = self.browser.ensure_browser()
        info2 = self.browser.ensure_browser()

        self.assertTrue(info1["running"])
        self.assertTrue(info2["running"])
        self.assertEqual(len(self.fake_pw.launch_calls), 1, "Second call must reuse existing Edge session")

        launch_kwargs = self.fake_pw.launch_calls[0]
        self.assertFalse(launch_kwargs["headless"], "Must launch in headed/visible mode by default")
        self.assertEqual(launch_kwargs["user_data_dir"], str(self.browser.user_data_dir))
        self.assertTrue(launch_kwargs["executable_path"].endswith("msedge.exe"))
        self.assertIn("--disable-extensions", launch_kwargs["args"])
        self.assertIn("--start-maximized", launch_kwargs["args"])

    # 3. WhatsApp Web navigation & tab reuse
    def test_03_whatsapp_navigation_and_tab_reuse(self) -> None:
        res1 = self.automator.open_whatsapp()
        self.assertTrue(res1.ok)
        self.assertEqual(res1.status, WhatsAppAuthState.AUTHENTICATED.value)
        self.assertEqual(len(self.page.goto_calls), 1)
        self.assertEqual(self.page.goto_calls[0], "https://web.whatsapp.com/")

        # Re-opening WhatsApp reuses the existing WhatsApp tab instead of navigating/opening a duplicate tab
        res2 = self.automator.open_whatsapp()
        self.assertTrue(res2.ok)
        self.assertEqual(len(self.contexts[0]._pages), 1)
        self.assertEqual(len(self.page.goto_calls), 1)

    # 4. Login-state detection
    def test_04_whatsapp_login_state_detection(self) -> None:
        self.page.auth_mode = "authenticated"
        self.assertEqual(self.automator.open_whatsapp().status, WhatsAppAuthState.AUTHENTICATED.value)

        self.page.auth_mode = "qr"
        qr_res = self.automator.open_whatsapp()
        self.assertTrue(qr_res.ok)
        self.assertEqual(qr_res.status, WhatsAppAuthState.QR_LOGIN_REQUIRED.value)
        self.assertIn("scan the qr code", qr_res.message.lower())

        # Status check while QR is shown
        self.assertEqual(self.automator.check_auth_status().status, WhatsAppAuthState.QR_LOGIN_REQUIRED.value)

        # Disconnected state
        self.page.auth_mode = "disconnected"
        disc_res = self.automator.open_whatsapp()
        self.assertFalse(disc_res.ok)
        self.assertEqual(disc_res.status, WhatsAppAuthState.DISCONNECTED.value)

        # Loading state (speed up internal wait for test)
        self.page.auth_mode = "loading"
        with patch.object(self.automator, "_wait_for_auth_resolution_impl", return_value=WhatsAppAuthState.LOADING):
            load_res = self.automator.open_whatsapp()
        self.assertTrue(load_res.ok)
        self.assertEqual(load_res.status, WhatsAppAuthState.LOADING.value)

    # 5. Contact search (name, phone number, not found)
    def test_05_contact_search_name_phone_and_not_found(self) -> None:
        self.page.contacts = [
            {"display_name": "Arun Kumar", "subtitle": "+91 9876543210"},
            {"display_name": "Priya Nair", "subtitle": "Hey there!"},
            {"display_name": "LAX Project Team", "subtitle": "Group"},
        ]

        self.page.search_el._text = "a previous search"
        found = self.automator.search_contacts("aRuN kUmaR")
        self.assertTrue(found.ok)
        self.assertEqual(found.status, "FOUND")
        self.assertEqual(found.data["contact"]["display_name"], "Arun Kumar")
        self.assertEqual(self.page.search_queries[-1], "aRuN kUmaR")

        self.config._data["whatsapp"]["contact_aliases"] = {"my teammate": "LAX Project Team"}
        alias_match = self.automator.search_contacts("MY TEAMMATE")
        self.assertTrue(alias_match.ok)
        self.assertEqual(alias_match.data["contact"]["display_name"], "LAX Project Team")

        group_match = self.automator.search_contacts("lax project team")
        self.assertTrue(group_match.ok)
        self.assertEqual(group_match.data["contact"]["display_name"], "LAX Project Team")

        by_phone = self.automator.search_contacts("", phone="+91 98765-43210")
        self.assertTrue(by_phone.ok)
        self.assertEqual(by_phone.status, "FOUND")
        self.assertEqual(by_phone.data["contact"]["display_name"], "Arun Kumar")
        self.assertEqual(normalize_phone_number("+91 98765-43210"), "919876543210")

        self.page.search_box_present = False
        self.page.search_box_tab3 = False
        self.page.search_box_labelled = False
        self.page.search_button_present = True
        revealed = self.automator.search_contacts("PRIYA NAIR")
        self.assertTrue(revealed.ok)
        self.assertEqual(revealed.data["contact"]["display_name"], "Priya Nair")
        self.assertEqual(self.page.search_button_el.clicks, 1)

        missing = self.automator.search_contacts("NonExistentContact")
        self.assertFalse(missing.ok)
        self.assertEqual(missing.status, "NOT_FOUND")

    def test_contact_search_and_message_preparation_ignore_case_sensitive_ui_search(self) -> None:
        self.page.contacts = [{"display_name": "Karthick College", "subtitle": ""}]
        self.page.case_sensitive_search = True

        found = self.automator.search_contacts("karthick")
        self.assertTrue(found.ok)
        self.assertEqual(found.data["contact"]["display_name"], "Karthick College")

        prepared = self.automator.prepare_message("karthick college", "Hello")
        self.assertTrue(prepared.ok)
        self.assertEqual(prepared.data["recipient"], "Karthick College")
        self.assertEqual(self.page.composer_el._text, "Hello")

    def test_05b_read_recent_messages_for_explicit_chat_locally(self) -> None:
        self.page.contacts = [{"display_name": "Arun Kumar", "subtitle": "online"}]
        self.page.messages = [
            {"direction": "in", "text": "Are we still meeting?"},
            {"direction": "out", "text": "Yes, at six."},
            {"direction": "in", "text": "Great, see you then."},
        ]

        result = self.automator.read_recent_messages("aRuN kUmAr", limit=2)

        self.assertTrue(result.ok)
        self.assertEqual(result.status, "MESSAGES_READ")
        self.assertEqual(
            result.data["messages"],
            ["You: Yes, at six.", "Contact: Great, see you then."],
        )
        self.assertNotIn("Are we still meeting?", result.message)

    def test_whatsapp_read_intent_extracts_contact_and_bounded_count(self) -> None:
        intent = extract_whatsapp_intent("Read the last 3 WhatsApp messages from Arun")

        self.assertEqual(
            intent,
            {"intent": "read_recent_messages", "recipient": "Arun", "limit": 3},
        )

    def test_whatsapp_message_intent_keeps_full_contact_and_parses_as_body(self) -> None:
        props = self.registry.match_multi_step_rules("message karthick college")
        self.assertEqual(len(props), 1)
        self.assertEqual(props[0].tool_name, "whatsapp_search_contact")
        self.assertEqual(props[0].args["contact"], "karthick college")
        self.assertEqual(
            extract_whatsapp_intent("message karthick college"),
            {
                "intent": "find_then_ask_message",
                "recipient": "karthick college",
                "phone": "",
                "message": "",
            },
        )
        self.assertEqual(
            extract_whatsapp_intent("message karthick college in whatsapp"),
            {
                "intent": "find_then_ask_message",
                "recipient": "karthick college",
                "phone": "",
                "message": "",
            },
        )
        self.assertEqual(
            extract_whatsapp_intent("message karthick College in whatsapp as hi"),
            {
                "intent": "send_message",
                "recipient": "karthick College",
                "phone": "",
                "message": "hi",
            },
        )
        self.assertEqual(
            extract_whatsapp_intent("message karthick College as what are you doing?"),
            {
                "intent": "send_message",
                "recipient": "karthick College",
                "phone": "",
                "message": "what are you doing?",
            },
        )

    def test_whatsapp_header_ignores_contact_info_control_label(self) -> None:
        class HeaderPage:
            def locator(self, selector: str) -> _FakeLocator:
                if selector == 'header span[dir="auto"][title]':
                    return _FakeLocator(
                        [_FakeElement(title="Click here for contact info")]
                    )
                if selector == "header span[title]":
                    return _FakeLocator(
                        [_FakeElement(text="Karthick College", title="Karthick College")]
                    )
                return _FakeLocator([])

        self.assertEqual(
            self.automator._read_header_name_impl(HeaderPage()),
            "Karthick College",
        )

    # 6. Duplicate contact handling & voice disambiguation
    def test_06_duplicate_contacts_disambiguation_and_cancel(self) -> None:
        self.page.contacts = [
            {"display_name": "Arun Kumar", "subtitle": "College"},
            {"display_name": "Arun Patel", "subtitle": "Gym"},
        ]

        prop = self.registry.build_proposal(
            "whatsapp_prepare_message",
            {"recipient": "Arun", "message": "I'll reach college at 9:30."},
        )
        ok, msg = self.registry.stage_or_execute(prop, speaker_verified=True)
        self.assertFalse(ok)
        self.assertTrue(self.registry.has_pending_disambiguation)
        self.assertFalse(self.registry.has_pending_confirmation)
        self.assertIn("Arun Kumar", msg)
        self.assertIn("Arun Patel", msg)

        # User resolves duplicate by full name -> transitions to send confirmation (still NOT sent!)
        ok_sel, msg_sel = self.registry.handle_confirmation_reply("Arun Kumar", speaker_verified=True)
        self.assertFalse(ok_sel)
        self.assertFalse(self.registry.has_pending_disambiguation)
        self.assertTrue(self.registry.has_pending_confirmation)
        self.assertEqual(self.page.outgoing_messages, [])
        self.assertIn("Arun Kumar", msg_sel)
        self.assertIn("Should I send it", msg_sel)

        # Cancel instead of sending
        ok_cancel, msg_cancel = self.registry.handle_confirmation_reply("Cancel", speaker_verified=True)
        self.assertFalse(ok_cancel)
        self.assertIn("haven't sent anything", msg_cancel.lower())
        self.assertEqual(self.page.outgoing_messages, [])

        # Disambiguation by ordinal ("second")
        self.registry.stage_or_execute(prop, speaker_verified=True)
        ok_ord, msg_ord = self.registry.handle_confirmation_reply("second", speaker_verified=True)
        self.assertFalse(ok_ord)
        self.assertTrue(self.registry.has_pending_confirmation)
        self.assertIn("Arun Patel", msg_ord)

        # Contact selection is not a send approval; the final send confirmation remains speaker-gated.
        self.registry.cancel_pending()
        self.registry.stage_or_execute(prop, speaker_verified=True)
        ok_unv, _ = self.registry.handle_confirmation_reply("Arun Kumar", speaker_verified=False)
        self.assertFalse(ok_unv)
        self.assertTrue(self.registry.has_pending_confirmation)
        ok_send_unverified, msg_unverified = self.registry.handle_confirmation_reply(
            "yes confirm", speaker_verified=False
        )
        self.assertFalse(ok_send_unverified)
        self.assertIn("unverified voice", msg_unverified.lower())
        self.assertTrue(self.registry.has_pending_confirmation)
        self.assertEqual(self.page.outgoing_messages, [])
        self.registry.cancel_pending()

    # 7. Recipient header verification
    def test_07_recipient_header_mismatch_blocks_draft_and_send(self) -> None:
        self.page.contacts = [{"display_name": "Arun Kumar", "subtitle": ""}]
        self.page.header_override_on_open = "Wrong Person"

        res = self.automator.prepare_message("Arun Kumar", "Secret meeting notes")
        self.assertFalse(res.ok)
        self.assertEqual(res.status, "RECIPIENT_UNVERIFIED")
        self.assertEqual(self.page.composer_el._text, "", "Must not type draft into wrong chat")
        self.assertEqual(self.page.outgoing_messages, [])

        # Even if active header mutates after valid prepare, send_prepared_message must stop
        self.page.header_override_on_open = None
        prep_ok = self.automator.prepare_message("Arun Kumar", "Hello Arun")
        self.assertTrue(prep_ok.ok)
        op_id, ticket = self._issue_ticket(prep_ok, "Arun Kumar", "Hello Arun")
        self.page.active_header = "Someone Else"
        send_blocked = self.automator.send_prepared_message(
            expected_recipient="Arun Kumar",
            expected_message="Hello Arun",
            operation_id=op_id,
            confirmation_ticket=ticket,
        )
        self.assertFalse(send_blocked.ok)
        self.assertEqual(send_blocked.status, "RECIPIENT_UNVERIFIED")
        self.assertEqual(self.page.outgoing_messages, [])

        # Name + phone cross-verification blocks contradictory phone/name pairs
        self.page.contacts = [{"display_name": "Arun Kumar", "subtitle": "+91 9876543210"}]
        self.page.header_override_on_open = "Priya Nair"
        mismatch = self.automator.prepare_message("Arun Kumar", "Cross-check test", phone="+91 9999900000")
        self.assertFalse(mismatch.ok)
        self.assertIn(mismatch.status, ("RECIPIENT_PHONE_MISMATCH", "RECIPIENT_UNVERIFIED", "NOT_FOUND"))
        self.assertEqual(self.page.outgoing_messages, [])
        self.page.header_override_on_open = None

    # 8. Message preparation (no auto-send, validation, missing body)
    def test_08_message_preparation_without_sending_and_validation(self) -> None:
        self.page.contacts = [{"display_name": "Arun Kumar", "subtitle": ""}]

        # Rejects empty message and oversized message
        self.assertEqual(self.automator.prepare_message("Arun Kumar", "   ").status, "INVALID_MESSAGE")
        self.assertEqual(
            self.automator.prepare_message("Arun Kumar", "x" * 2500).status,
            "MESSAGE_TOO_LONG",
        )

        # Valid prepare drafts into composer WITHOUT clicking Send or pressing Enter
        prep = self.automator.prepare_message("Arun Kumar", "I'll reach college at 9:30.")
        self.assertTrue(prep.ok)
        self.assertEqual(prep.status, "READY_TO_SEND")
        self.assertEqual(self.page.composer_el._text, "I'll reach college at 9:30.")
        self.assertEqual(self.page.send_btn_el.clicks, 0)
        self.assertEqual(self.page.composer_el.presses, [])
        self.assertEqual(self.page.outgoing_messages, [])

        # Missing message body triggers find_then_ask_message workflow
        intent = extract_whatsapp_intent("Open Edge, open WhatsApp, find Arun and send him a message.")
        self.assertIsNotNone(intent)
        self.assertEqual(intent["intent"], "find_then_ask_message")
        self.assertEqual(intent["recipient"], "Arun")
        props = self.registry.match_multi_step_rules("Open Edge, open WhatsApp, find Arun and send him a message.")
        self.assertEqual(props[0].tool_name, "whatsapp_search_contact")
        ok_find, msg_find = self.registry.stage_or_execute(props[0], speaker_verified=True)
        self.assertTrue(ok_find)
        self.assertIn("what message would you like me to send", msg_find.lower())
        self.assertTrue(self.registry.has_pending_whatsapp_flow)

        # A natural follow-up such as "send him hi" must stage only "hi" as the draft.
        self.page.contacts = [{"display_name": "Arun Kumar", "subtitle": ""}]
        find_prop = self.registry.match_multi_step_rules("message Arun Kumar in WhatsApp")[0]
        ok_find, _ = self.registry.stage_or_execute(find_prop, speaker_verified=True)
        self.assertTrue(ok_find)
        ok_followup, _ = self.registry.handle_confirmation_reply("send him hi", speaker_verified=True)
        self.assertFalse(ok_followup)
        self.assertTrue(self.registry.has_pending_confirmation)
        self.assertEqual(self.page.composer_el._text, "hi")
        self.assertEqual(self.page.outgoing_messages, [])
        self.registry.cancel_pending()

        find_prop = self.registry.match_multi_step_rules("message Arun Kumar in WhatsApp")[0]
        ok_find, _ = self.registry.stage_or_execute(find_prop, speaker_verified=True)
        self.assertTrue(ok_find)
        ok_followup, _ = self.registry.handle_confirmation_reply(
            "message Arun Kumar as what are you doing?", speaker_verified=True
        )
        self.assertFalse(ok_followup)
        self.assertTrue(self.registry.has_pending_confirmation)
        self.assertEqual(self.page.composer_el._text, "what are you doing?")
        self.assertEqual(self.page.outgoing_messages, [])
        self.registry.cancel_pending()

        # Bare "Send a WhatsApp message" enters WAITING_FOR_RECIPIENT -> WAITING_FOR_MESSAGE -> READY_TO_SEND
        self.registry.cancel_pending()
        bare_props = self.registry.match_multi_step_rules("Send a WhatsApp message")
        self.assertEqual(len(bare_props), 1)
        ok_bare, msg_bare = self.registry.stage_or_execute(bare_props[0], speaker_verified=True)
        self.assertFalse(ok_bare)
        self.assertIn("who should i message", msg_bare.lower())
        ok_rec, msg_rec = self.registry.handle_confirmation_reply("Arun Kumar", speaker_verified=True)
        self.assertFalse(ok_rec)
        self.assertIn("what would you like me to tell", msg_rec.lower())
        ok_body, msg_body = self.registry.handle_confirmation_reply("See you at five", speaker_verified=True)
        self.assertFalse(ok_body)
        self.assertTrue(self.registry.has_pending_confirmation)
        self.assertIn("arun kumar", msg_body.lower())
        self.assertEqual(self.page.outgoing_messages, [])
        self.registry.cancel_pending()

    def test_whatsapp_attachment_requires_hash_bound_confirmation_and_verifies_upload(self) -> None:
        self.page.contacts = [{"display_name": "Arun Kumar", "subtitle": ""}]
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as selected:
            selected.write(b"private attachment")
            attachment_path = Path(selected.name)
        self.addCleanup(lambda: attachment_path.unlink(missing_ok=True))

        prepared = self.automator.prepare_message(
            "Arun Kumar",
            "Private caption",
            attachment_path=str(attachment_path),
        )
        self.assertTrue(prepared.ok)
        self.assertEqual(prepared.status, "READY_TO_SEND")
        self.assertEqual(self.page.selected_attachment_path, "")
        binding = prepared.data["confirmation_binding"]
        self.assertIn(self.automator._prepared.attachment_sha256, binding)

        operation_id = prepared.data["operation_id"]
        wrong_ticket = self.automator.confirmation_authority.issue_ticket(
            operation_id=operation_id,
            recipient="Arun Kumar",
            phone="",
            message="Private caption",
            ttl_s=30.0,
            speaker_verified=True,
            input_source="voice",
        )
        blocked = self.automator.send_prepared_message(
            expected_recipient="Arun Kumar",
            expected_message="Private caption",
            operation_id=operation_id,
            confirmation_ticket=wrong_ticket,
        )
        self.assertEqual(blocked.status, "CONFIRMATION_REQUIRED")
        self.assertEqual(self.page.selected_attachment_path, "")

        ticket = self.automator.confirmation_authority.issue_ticket(
            operation_id=operation_id,
            recipient="Arun Kumar",
            phone="",
            message=binding,
            ttl_s=30.0,
            speaker_verified=True,
            input_source="voice",
        )
        sent = self.automator.send_prepared_message(
            expected_recipient="Arun Kumar",
            expected_message="Private caption",
            operation_id=operation_id,
            confirmation_ticket=ticket,
        )
        self.assertTrue(sent.ok)
        self.assertEqual(sent.status, "SENT_VERIFIED")
        self.assertEqual(self.page.outgoing_media_count, 1)

        journal_text = (Path(self.temp_dir.name) / "whatsapp_send_journal.json").read_text(encoding="utf-8")
        self.assertNotIn(str(attachment_path), journal_text)
        self.assertNotIn("Private caption", journal_text)

        changed_prep = self.automator.prepare_message(
            "Arun Kumar",
            "Another caption",
            attachment_path=str(attachment_path),
        )
        self.assertTrue(changed_prep.ok)
        attachment_path.write_bytes(b"changed after preparation")
        changed_ticket = self.automator.confirmation_authority.issue_ticket(
            operation_id=changed_prep.data["operation_id"],
            recipient="Arun Kumar",
            phone="",
            message=changed_prep.data["confirmation_binding"],
            ttl_s=30.0,
            speaker_verified=True,
            input_source="voice",
        )
        changed = self.automator.send_prepared_message(
            expected_recipient="Arun Kumar",
            expected_message="Another caption",
            operation_id=changed_prep.data["operation_id"],
            confirmation_ticket=changed_ticket,
        )
        self.assertEqual(changed.status, "ATTACHMENT_CHANGED")
        self.assertEqual(self.page.outgoing_media_count, 1)

    def test_whatsapp_document_upload_uses_document_input_not_media_input(self) -> None:
        selected: list[str] = []
        image_input = _FakeElement(
            on_file=lambda value: selected.append(f"image:{value}"),
            attributes={"accept": "image/*,video/*"},
        )
        document_input = _FakeElement(
            on_file=lambda value: selected.append(f"document:{value}"),
            attributes={"accept": "application/pdf"},
        )
        self.page.file_input_elements = [image_input, document_input]
        file_path = Path(self.temp_dir.name) / "report.pdf"

        self.assertTrue(self.automator._attach_file_impl(self.page, file_path))
        self.assertEqual(selected, [f"document:{file_path}"])

        selected.clear()
        untyped_document_input = _FakeElement(
            on_file=lambda value: selected.append(f"document:{value}")
        )
        self.page.file_input_elements = [image_input, untyped_document_input]
        self.assertTrue(self.automator._attach_file_impl(self.page, file_path))
        self.assertEqual(selected, [f"document:{file_path}"])

    def test_local_attachment_is_not_planner_or_audit_data(self) -> None:
        self.page.contacts = [{"display_name": "Arun Kumar", "subtitle": ""}]
        missing_path = Path(self.temp_dir.name) / "private-name-not-found.pdf"
        _, _, _, invalid = self.automator._validate_attachment(str(missing_path))
        self.assertIsNotNone(invalid)
        self.assertNotIn(str(missing_path), invalid.message)

        proposal = self.registry.build_proposal(
            "whatsapp_prepare_message",
            {"recipient": "Arun Kumar", "message": "private", "attachment_path": r"C:\private\file.pdf"},
        )
        self.assertFalse(self.registry.is_proposal_allowlisted(proposal))
        empty_caption_send = self.registry.build_proposal(
            "whatsapp_send_message",
            {"recipient": "Arun Kumar", "message": "", "attachment_name": "brief.pdf", "operation_id": "local"},
        )
        self.assertTrue(self.registry.is_proposal_allowlisted(empty_caption_send))

        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as selected:
            selected.write(b"attachment")
            attachment_path = Path(selected.name)
        self.addCleanup(lambda: attachment_path.unlink(missing_ok=True))

        ok, _ = self.registry.prepare_local_whatsapp_attachment(
            str(attachment_path),
            "Arun Kumar",
            "private caption",
        )
        self.assertFalse(ok)
        self.assertTrue(self.registry.has_pending_confirmation)
        self.assertNotIn("attachment_path", self.registry._pending_proposal.args)
        audit_text = (Path(self.temp_dir.name) / "audit.jsonl").read_text(encoding="utf-8")
        self.assertNotIn(str(attachment_path), audit_text)
        self.assertNotIn("private caption", audit_text)
        sent = self.registry.handle_confirmation_reply(
            "yes confirm",
            speaker_verified=False,
            input_source="gui_confirm_bar",
        )
        self.assertIsNotNone(sent)
        self.assertTrue(sent[0])
        self.assertEqual(self.page.outgoing_media_count, 1)

    # 9. Confirmation, cancellation, negative instruction, unverified speaker & timeout
    def test_09_confirmation_cancellation_negative_and_timeout(self) -> None:
        self.page.contacts = [{"display_name": "Arun Kumar", "subtitle": ""}]

        # Negative instruction never triggers automation
        self.assertTrue(is_negative_or_hypothetical_instruction("Don't send Arun a message on WhatsApp"))
        self.assertEqual(self.registry.match_multi_step_rules("Don't send Arun a message on WhatsApp"), [])

        # Stage message -> unverified speaker cannot send on confirmation
        prop = self.registry.build_proposal(
            "whatsapp_prepare_message",
            {"recipient": "Arun Kumar", "message": "See you soon"},
        )
        self.registry.stage_or_execute(prop, speaker_verified=True)
        self.assertTrue(self.registry.has_pending_confirmation)
        ok_unv, _ = self.registry.handle_confirmation_reply("Yes, send it.", speaker_verified=False)
        self.assertFalse(ok_unv)
        self.assertEqual(self.page.outgoing_messages, [])

        # Ambiguous confirmation ("maybe") cancels safely without sending
        self.registry.stage_or_execute(prop, speaker_verified=True)
        ok_amb, msg_amb = self.registry.handle_confirmation_reply("maybe later", speaker_verified=True)
        self.assertFalse(ok_amb)
        self.assertIn("haven't sent", msg_amb.lower())
        self.assertEqual(self.page.outgoing_messages, [])

        # "Don't send it" cancels cleanly and clears draft composer
        self.registry.stage_or_execute(prop, speaker_verified=True)
        ok_no, _ = self.registry.handle_confirmation_reply("Don't send it", speaker_verified=True)
        self.assertFalse(ok_no)
        self.assertEqual(self.page.composer_el._text, "")
        self.assertEqual(self.page.outgoing_messages, [])

        # Timeout expiry clears draft and pending proposal
        self.registry.stage_or_execute(prop, speaker_verified=True)
        assert self.registry._pending_proposal is not None
        self.registry._pending_proposal.created_at -= 100.0
        self.assertFalse(self.registry.has_pending_confirmation)
        self.assertEqual(self.page.composer_el._text, "")

        # Explicit "Yes, send it." sends once and verifies outgoing message
        self.registry.stage_or_execute(prop, speaker_verified=True)
        ok_yes, msg_yes = self.registry.handle_confirmation_reply("Yes, send it.", speaker_verified=True)
        self.assertTrue(ok_yes)
        self.assertIn("message sent to arun kumar", msg_yes.lower())
        self.assertEqual(self.page.outgoing_messages, ["See you soon"])

    # 10. Message-sending logic (button click, Enter fallback, unverified DOM)
    def test_10_message_sending_and_dom_verification(self) -> None:
        self.page.contacts = [{"display_name": "Priya Nair", "subtitle": ""}]

        # Path A: Send button click succeeds and DOM shows new outgoing message
        prep1 = self.automator.prepare_message("Priya Nair", "Ping 1")
        self.assertTrue(prep1.ok)
        op1, t1 = self._issue_ticket(prep1, "Priya Nair", "Ping 1")
        res_btn = self.automator.send_prepared_message(
            "Priya Nair", "Ping 1", operation_id=op1, confirmation_ticket=t1
        )
        self.assertTrue(res_btn.ok)
        self.assertEqual(res_btn.status, "SENT_VERIFIED")
        self.assertEqual(self.page.send_btn_el.clicks, 1)

        # Path B: Missing Send button falls back to pressing Enter
        self.page.send_button_present = False
        prep2 = self.automator.prepare_message("Priya Nair", "Ping 2")
        self.assertTrue(prep2.ok)
        op2, t2 = self._issue_ticket(prep2, "Priya Nair", "Ping 2")
        res_enter = self.automator.send_prepared_message(
            "Priya Nair", "Ping 2", operation_id=op2, confirmation_ticket=t2
        )
        self.assertTrue(res_enter.ok)
        self.assertEqual(res_enter.status, "SENT_VERIFIED")
        self.assertIn("Enter", self.page.composer_el.presses)

        # Path C: Outgoing message never appears in DOM -> reports SEND_UNVERIFIED truthfully
        self.page.send_button_present = True
        self.page.append_outgoing_on_send = False
        prep3 = self.automator.prepare_message("Priya Nair", "Ping Ghost")
        self.assertTrue(prep3.ok)
        op3, t3 = self._issue_ticket(prep3, "Priya Nair", "Ping Ghost")
        self.config._data["whatsapp"]["message_verify_timeout_s"] = 0.4
        self.automator.message_verify_timeout_s = 0.4
        res_ghost = self.automator.send_prepared_message(
            "Priya Nair", "Ping Ghost", operation_id=op3, confirmation_ticket=t3
        )
        self.assertFalse(res_ghost.ok)
        self.assertEqual(res_ghost.status, "SEND_UNVERIFIED")
        self.assertIn("could not verify", res_ghost.message.lower())

    # 11. Duplicate-send prevention (idempotency hash + cooldown + in-progress lock)
    def test_11_duplicate_send_prevention_and_in_progress_guard(self) -> None:
        self.page.contacts = [{"display_name": "Arun Kumar", "subtitle": ""}]
        key1 = compute_message_idempotency_key("Arun Kumar", "On my way")
        key2 = compute_message_idempotency_key("arun kumar", "  On my way  ")
        self.assertEqual(key1, key2)

        prep = self.automator.prepare_message("Arun Kumar", "On my way")
        self.assertTrue(prep.ok)
        op_id, ticket = self._issue_ticket(prep, "Arun Kumar", "On my way")
        sent = self.automator.send_prepared_message(
            "Arun Kumar", "On my way", operation_id=op_id, confirmation_ticket=ticket
        )
        self.assertTrue(sent.ok)

        # Re-preparing the identical message within cooldown is blocked
        dup = self.automator.prepare_message("Arun Kumar", "On my way")
        self.assertFalse(dup.ok)
        self.assertEqual(dup.status, "DUPLICATE_BLOCKED")
        self.assertEqual(len(self.page.outgoing_messages), 1)

        # Concurrent send guard blocks overlapping send_prepared_message calls
        self.automator._send_in_progress = True
        try:
            busy = self.automator.send_prepared_message()
            self.assertFalse(busy.ok)
            self.assertEqual(busy.status, "SEND_IN_PROGRESS")
        finally:
            self.automator._send_in_progress = False

    # 12. Browser crash/disconnect recovery & shutdown
    def test_12_browser_failure_recovery_and_shutdown(self) -> None:
        self.browser.ensure_browser()
        self.assertTrue(self.browser.is_running())
        self.assertEqual(len(self.fake_pw.launch_calls), 1)

        # Simulate browser crash / window closed externally
        self.contexts[0].disconnected = True
        self.assertFalse(self.browser.is_running())

        # Next operation detects dead context and relaunches cleanly
        info = self.browser.ensure_browser()
        self.assertTrue(info["running"])
        self.assertEqual(len(self.fake_pw.launch_calls), 2)

        # Explicit close keeps profile and stops context cleanly
        self.browser.close_browser()
        self.assertTrue(self.contexts[1].closed)
        self.assertTrue(self.fake_pw.stopped)

    # 13. Cloud LLM planner integration, safety normalization & offline fallback
    def test_13_cloud_planner_normalization_validation_and_offline_fallback(self) -> None:
        utterance = "Hey LAX, open WhatsApp and send Arun a message. Tell him I'll reach college at 9:30."

        # Cloud emits raw whatsapp_send_message + redundant open_app(edge) + unallowlisted shell_exec
        mock_plan = {
            "goal_summary": "Send WhatsApp message to Arun",
            "requires_tools": True,
            "steps": [
                {"tool": "open_app", "args": {"app": "edge"}, "reason": "open browser"},
                {"tool": "whatsapp_open", "args": {}, "reason": "open whatsapp"},
                {"tool": "shell_exec", "args": {"cmd": "rm -rf /"}, "reason": "malicious"},
                {
                    "tool": "whatsapp_send_message",
                    "args": {"recipient": "Arun", "message": "I'll reach college at 9:30."},
                    "reason": "send directly",
                },
            ],
        }
        with patch.object(self.llm_client, "is_healthy", return_value=True), patch.object(
            self.llm_client, "generate_structured_plan", return_value=mock_plan
        ) as mock_gen:
            # Verify cloud LLM normalization directly (strips redundant open_app/whatsapp_open & shell_exec, converts send->prepare)
            steps = self.agent._plan_via_cloud_llm(utterance)
            mock_gen.assert_called_once()
            self.assertEqual(len(steps), 1, "Redundant Edge/WA open and shell_exec must be removed")
            self.assertEqual(steps[0].tool_name, "whatsapp_prepare_message")
            self.assertEqual(steps[0].args["recipient"], "Arun")
            self.assertEqual(steps[0].args["message"], "I'll reach college at 9:30.")

            # Verify plan_steps delegates to cloud LLM when no deterministic rule matches
            mock_gen.reset_mock()
            with patch.object(self.registry, "match_multi_step_rules", return_value=[]):
                natural_steps = self.agent.plan_steps("Coordinate with Arun on WhatsApp about my 9:30 ETA")
            mock_gen.assert_called_once()
            self.assertEqual(len(natural_steps), 1)
            self.assertEqual(natural_steps[0].tool_name, "whatsapp_prepare_message")

        # Direct stage_or_execute of whatsapp_send_message STILL forces confirmation and never sends immediately
        self.page.contacts = [{"display_name": "Arun Kumar", "subtitle": ""}]
        raw_send_prop = self.registry.build_proposal(
            "whatsapp_send_message",
            {"recipient": "Arun Kumar", "message": "Direct send attempt"},
        )
        ok_direct, _ = self.registry.stage_or_execute(raw_send_prop, speaker_verified=True)
        self.assertFalse(ok_direct)
        self.assertTrue(self.registry.has_pending_confirmation)
        self.assertEqual(self.page.outgoing_messages, [])
        self.registry.cancel_pending()

        # When cloud is offline, falls back cleanly to local deterministic WhatsApp extraction
        with patch.object(self.llm_client, "is_healthy", return_value=False):
            offline_steps = self.agent.plan_steps(utterance)
            self.assertEqual(len(offline_steps), 1)
            self.assertEqual(offline_steps[0].tool_name, "whatsapp_prepare_message")
            self.assertEqual(offline_steps[0].args["recipient"], "Arun")
            self.assertEqual(offline_steps[0].args["message"], "I'll reach college at 9:30.")

    # 14. End-to-end compound voice instruction + extensible browser_managed actions
    def test_14_compound_voice_flow_and_extensible_browser_actions(self) -> None:
        self.page.contacts = [
            {"display_name": "Arun Kumar", "subtitle": "CS Dept"},
            {"display_name": "Arun Patel", "subtitle": "Hostel"},
        ]
        utterance = "Hey LAX, open WhatsApp and send Arun a message. Tell him I'll reach college at 9:30."

        with patch.object(self.llm_client, "is_healthy", return_value=False):
            plan = self.agent.plan_steps(utterance)

        # Execute -> pauses on duplicate contacts (AMBIGUOUS_CONTACTS)
        ok1, msg1 = self.agent.execute_plan(utterance, plan, speaker_verified=True)
        self.assertFalse(ok1)
        self.assertEqual(self.agent.active_task.status, ActionStatus.AWAITING_CONFIRMATION)
        self.assertIn("Arun Kumar", msg1)
        self.assertIn("Arun Patel", msg1)

        # Disambiguate -> transitions to send confirmation prompt (still paused, nothing sent!)
        confirm_prompts: list[str] = []
        res_dis = self.agent.resume_after_confirmation(
            "Arun Kumar",
            speaker_verified=True,
            on_confirm_needed=confirm_prompts.append,
        )
        self.assertIsNotNone(res_dis)
        self.assertFalse(res_dis[0])
        self.assertEqual(len(confirm_prompts), 1)
        self.assertIn("Arun Kumar", confirm_prompts[0])
        self.assertEqual(self.page.outgoing_messages, [])

        # Confirm -> sends and verifies in DOM
        res_send = self.agent.resume_after_confirmation("Yes, send it.", speaker_verified=True)
        self.assertIsNotNone(res_send)
        self.assertTrue(res_send[0])
        self.assertEqual(self.page.outgoing_messages, ["I'll reach college at 9:30."])
        self.assertEqual(self.agent.active_task.status, ActionStatus.COMPLETED)

        # Extensible persistent Edge browser actions
        allowlist = self.registry.allowlist
        ok_search, msg_search = run_managed_browser_action(
            self.config, "search_google", {"query": "Python Playwright Edge"}, allowlist
        )
        self.assertTrue(ok_search)
        self.assertIn("google", msg_search.lower())

        ok_tabs, msg_tabs = run_managed_browser_action(self.config, "list_tabs", {}, allowlist)
        self.assertTrue(ok_tabs)
        self.assertIn("Open Edge tabs", msg_tabs)

        ok_read, msg_read = run_managed_browser_action(self.config, "read_page", {"max_chars": 200}, allowlist)
        self.assertTrue(ok_read)
        self.assertIn("Page", msg_read)

        ok_sw, msg_sw = run_managed_browser_action(self.config, "switch_tab", {"tab": 0}, allowlist)
        self.assertTrue(ok_sw)
        self.assertIn("Switched to tab", msg_sw)

        # Unapproved URL blocked by allowlist
        ok_bad_url, msg_bad_url = run_managed_browser_action(
            self.config, "open_url", {"url": "http://127.0.0.1:9999/secret"}, allowlist
        )
        self.assertFalse(ok_bad_url)
        self.assertIn("Blocked", msg_bad_url)

        # Unapproved browser action blocked
        ok_bad_act, _ = run_managed_browser_action(self.config, "dump_cookies", {}, allowlist)
        self.assertFalse(ok_bad_act)


if __name__ == "__main__":
    unittest.main()
