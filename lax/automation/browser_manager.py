"""Persistent Local Microsoft Edge Browser Manager for LAX (`lax/automation/browser_manager.py`).

Uses Python Playwright (`sync_api`) connected to a locally installed Microsoft Edge binary
with a dedicated persistent user-data profile (`data/browser_profile/edge_lax`, local-only & git-ignored).

Key engineering & security properties for a 4 GB RAM Intel Core i3 Windows laptop:
- Never downloads a separate Chromium binary when Microsoft Edge is installed locally.
- Runs in visible (headed) mode so the user can monitor actions and complete manual QR login.
- Reuses a single persistent Edge context and tab(s) across commands instead of spawning new browsers.
- Executes all Playwright calls on a single dedicated daemon thread (`LAX-Browser`) with operation IDs,
  deadlines, stale-command skipping, non-side-effecting dedup coalescing, and `UNKNOWN` tracking for
  timed-out side-effecting operations.
- Enforces `BrowserExecutionPolicy` locally on every generic action (blocking reads, clicks, fills,
  keypresses, JS evaluation, cookie dumping, and `/send?` deep links on protected WhatsApp domains).
- Redacts protected WhatsApp tab titles and sanitizes external webpage text as untrusted data.
- Never transfers cookies, tokens, credentials, or browser profile data to the cloud.
"""

from __future__ import annotations

import logging
import os
import queue
import shutil
import threading
import time
import urllib.parse
import uuid
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, TypeVar

from lax.automation.browser_policy import (
    BrowserExecutionPolicy,
    BrowserPolicyViolation,
    is_protected_whatsapp_url,
    redact_sensitive_text,
    sanitize_untrusted_web_text,
)
from lax.core.config import LaxConfig

T = TypeVar("T")

_WINDOWS_EDGE_CANDIDATES: tuple[tuple[str, ...], ...] = (
    ("Microsoft", "Edge", "Application", "msedge.exe"),
)

_LOW_MEMORY_EDGE_ARGS: tuple[str, ...] = (
    "--no-first-run",
    "--no-default-browser-check",
    "--disable-background-networking",
    "--disable-component-update",
    "--disable-sync",
    "--disable-extensions",
    "--disable-features=TranslateUI,msEdgeSidebarV2",
    "--metrics-recording-only",
)


class BrowserAutomationError(RuntimeError):
    """Base error raised for local browser automation failures."""


class EdgeNotFoundError(BrowserAutomationError):
    """Raised when Microsoft Edge cannot be detected on the local machine."""


class PlaywrightUnavailableError(BrowserAutomationError):
    """Raised when the Python Playwright package is not installed."""


def detect_edge_executable(configured_path: str = "") -> str | None:
    """Detect the locally installed Microsoft Edge executable without downloading Chromium."""
    override = configured_path.strip().strip('"')
    if override:
        candidate = Path(override).expanduser()
        if candidate.is_file():
            return str(candidate.resolve())

    env_roots = [
        os.environ.get("ProgramFiles(x86)", ""),
        os.environ.get("ProgramFiles", ""),
        os.environ.get("LocalAppData", ""),
    ]
    for root in env_roots:
        if not root:
            continue
        for rel_parts in _WINDOWS_EDGE_CANDIDATES:
            cand = Path(root).joinpath(*rel_parts)
            if cand.is_file():
                return str(cand)

    for binary_name in ("msedge.exe", "msedge", "microsoft-edge", "microsoft-edge-stable"):
        found = shutil.which(binary_name)
        if found:
            return str(found)

    mac_edge = Path("/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge")
    if mac_edge.is_file():
        return str(mac_edge)

    return None


@dataclass
class BrowserTabInfo:
    """Lightweight summary of an open tab in the managed Edge session."""

    index: int
    title: str
    url: str


@dataclass
class BrowserOperationRecord:
    """Audit & health record for a single operation executed on the browser worker thread."""

    op_id: str
    action: str
    deadline_monotonic: float
    is_side_effecting: bool
    status: str = "QUEUED"  # QUEUED | RUNNING | COMPLETED | FAILED | CANCELLED | TIMED_OUT | UNKNOWN
    duration_ms: float = 0.0
    error: str = ""


@dataclass
class BrowserStatus:
    """Current lifecycle and worker health snapshot for the managed local Edge browser."""

    running: bool
    edge_path: str | None
    user_data_dir: str
    headless: bool
    tabs: list[BrowserTabInfo] = field(default_factory=list)
    last_error: str = ""
    worker_alive: bool = False
    startup_ms: float = 0.0
    last_operation_ms: float = 0.0
    unknown_side_effects: int = 0
    stale_commands_skipped: int = 0
    coalesced_commands: int = 0


class _WorkerCommand:
    """Single thread-affine task dispatched to the dedicated `LAX-Browser` Playwright thread."""

    def __init__(
        self,
        fn: Callable[[], Any],
        *,
        action: str = "custom",
        deadline_monotonic: float = 0.0,
        is_side_effecting: bool = False,
        dedup_key: str | None = None,
    ) -> None:
        self.op_id = uuid.uuid4().hex[:12]
        self.fn = fn
        self.action = action
        self.deadline_monotonic = deadline_monotonic
        self.is_side_effecting = is_side_effecting
        self.dedup_key = dedup_key
        self.cancelled = False
        self.started = False
        self.done = threading.Event()
        self.result: Any = None
        self.error: BaseException | None = None
        self.record = BrowserOperationRecord(
            op_id=self.op_id,
            action=action,
            deadline_monotonic=deadline_monotonic,
            is_side_effecting=is_side_effecting,
        )


class BrowserManager:
    """Manages a single persistent, policy-enforced Microsoft Edge session via Python Playwright."""

    def __init__(
        self,
        config: LaxConfig,
        logger: logging.Logger | None = None,
        playwright_factory: Callable[[], Any] | None = None,
        edge_detector: Callable[[str], str | None] | None = None,
        policy: BrowserExecutionPolicy | None = None,
    ) -> None:
        self.config = config
        self.logger = logger or logging.getLogger("lax.browser")
        self._playwright_factory = playwright_factory
        self._edge_detector = edge_detector or detect_edge_executable
        self.policy = policy or BrowserExecutionPolicy()

        self.enabled: bool = bool(config.get("browser", "enabled", True))
        self.configured_executable: str = str(config.get("browser", "executable_path", "") or "")
        self.preferred_browser: str = str(config.get("browser", "preferred_browser", "msedge") or "msedge")
        self.user_data_dir: Path = config.resolve_path(
            str(config.get("browser", "user_data_dir", "data/browser_profile/edge_lax"))
        )
        self.headless: bool = bool(config.get("browser", "headless", False))
        self.startup_timeout_s: float = max(5.0, float(config.get("browser", "startup_timeout_s", 25.0)))
        self.action_timeout_s: float = max(3.0, float(config.get("browser", "action_timeout_s", 12.0)))
        self.navigation_timeout_s: float = max(5.0, float(config.get("browser", "navigation_timeout_s", 30.0)))
        self.low_memory_args: bool = bool(config.get("browser", "low_memory_args", True))

        # Playwright objects — owned strictly by `_worker_thread`
        self._playwright: Any = None
        self._context: Any = None
        self._active_page: Any = None
        self._edge_path: str | None = None
        self._last_error: str = ""

        # Worker thread, health & metrics
        self._cmd_queue: queue.Queue[_WorkerCommand | None] = queue.Queue()
        self._worker_lock = threading.Lock()
        self._worker_thread: threading.Thread | None = None
        self._stopping = False
        self._pending_dedup: dict[str, _WorkerCommand] = {}
        self._recent_ops: deque[BrowserOperationRecord] = deque(maxlen=50)
        self.startup_ms: float = 0.0
        self.last_operation_ms: float = 0.0
        self.unknown_side_effects: int = 0
        self.stale_commands_skipped: int = 0
        self.coalesced_commands: int = 0

    def update_allowlist(self, allowlist: dict[str, Any]) -> None:
        """Refresh the local domain policy from `allowlist.json`."""
        self.policy.update_allowlist(allowlist)

    def _default_playwright_factory(self) -> Any:
        try:
            from playwright.sync_api import sync_playwright  # type: ignore[import-not-found]
        except ImportError as exc:
            raise PlaywrightUnavailableError(
                "Python Playwright is not installed. Run: pip install playwright"
            ) from exc
        return sync_playwright()

    def _ensure_worker_thread(self) -> None:
        with self._worker_lock:
            if self._stopping:
                raise BrowserAutomationError("BrowserManager is shutting down.")
            if self._worker_thread is None or not self._worker_thread.is_alive():
                self._worker_thread = threading.Thread(
                    target=self._worker_loop,
                    name="LAX-Browser",
                    daemon=True,
                )
                self._worker_thread.start()

    def _worker_loop(self) -> None:
        while True:
            cmd = self._cmd_queue.get()
            if cmd is None:
                self._close_browser_impl()
                return

            with self._worker_lock:
                if cmd.dedup_key and self._pending_dedup.get(cmd.dedup_key) is cmd:
                    self._pending_dedup.pop(cmd.dedup_key, None)
                if cmd.cancelled or (cmd.deadline_monotonic > 0.0 and time.monotonic() > cmd.deadline_monotonic):
                    cmd.record.status = "CANCELLED"
                    self.stale_commands_skipped += 1
                    self._recent_ops.append(cmd.record)
                    cmd.error = BrowserAutomationError(
                        f"Stale browser command '{cmd.action}' ({cmd.op_id}) was skipped before execution."
                    )
                    cmd.done.set()
                    continue
                cmd.started = True
                cmd.record.status = "RUNNING"

            t0 = time.monotonic()
            try:
                cmd.result = cmd.fn()
                elapsed_ms = (time.monotonic() - t0) * 1000.0
                cmd.record.duration_ms = elapsed_ms
                self.last_operation_ms = elapsed_ms
                if cmd.record.status != "UNKNOWN":
                    cmd.record.status = "COMPLETED"
            except BaseException as exc:  # noqa: BLE001
                elapsed_ms = (time.monotonic() - t0) * 1000.0
                cmd.record.duration_ms = elapsed_ms
                self.last_operation_ms = elapsed_ms
                safe_err = redact_sensitive_text(str(exc), mask_phones=True)
                self._last_error = safe_err
                cmd.record.status = "FAILED"
                cmd.record.error = safe_err
                cmd.error = exc
            finally:
                with self._worker_lock:
                    self._recent_ops.append(cmd.record)
                cmd.done.set()

    def run_on_browser_thread(
        self,
        fn: Callable[[], T],
        timeout_s: float | None = None,
        *,
        action: str = "custom",
        is_side_effecting: bool = False,
        dedup_key: str | None = None,
    ) -> T:
        """Execute `fn` on the dedicated Playwright worker thread with deadline and timeout protection."""
        if not self.enabled:
            raise BrowserAutomationError("Local browser automation is disabled in config.toml ([browser].enabled = false).")

        wait_s = max(0.2, float(timeout_s if timeout_s is not None else (self.startup_timeout_s + self.navigation_timeout_s)))
        deadline = time.monotonic() + wait_s

        self._ensure_worker_thread()

        cmd: _WorkerCommand | None = None
        if dedup_key and not is_side_effecting:
            with self._worker_lock:
                existing = self._pending_dedup.get(dedup_key)
                if existing is not None and not existing.done.is_set() and not existing.cancelled:
                    cmd = existing
                    self.coalesced_commands += 1

        if cmd is None:
            cmd = _WorkerCommand(
                fn,
                action=action,
                deadline_monotonic=deadline,
                is_side_effecting=is_side_effecting,
                dedup_key=dedup_key if not is_side_effecting else None,
            )
            with self._worker_lock:
                if cmd.dedup_key:
                    self._pending_dedup[cmd.dedup_key] = cmd
            self._cmd_queue.put(cmd)

        if not cmd.done.wait(timeout=wait_s):
            with self._worker_lock:
                if not cmd.started:
                    cmd.cancelled = True
                    cmd.record.status = "CANCELLED"
                    if cmd.dedup_key and self._pending_dedup.get(cmd.dedup_key) is cmd:
                        self._pending_dedup.pop(cmd.dedup_key, None)
                    raise BrowserAutomationError(
                        f"Browser operation '{action}' ({cmd.op_id}) timed out in queue after {wait_s:.1f}s and was cancelled."
                    )
                if cmd.is_side_effecting:
                    cmd.record.status = "UNKNOWN"
                    self.unknown_side_effects += 1
                    raise BrowserAutomationError(
                        f"Browser operation '{action}' ({cmd.op_id}) timed out while executing; status is UNKNOWN. "
                        "Verify the visible browser window before retrying."
                    )
                cmd.record.status = "TIMED_OUT"
                raise BrowserAutomationError(
                    f"Browser operation '{action}' ({cmd.op_id}) timed out after {wait_s:.1f}s."
                )

        if cmd.error is not None:
            raise cmd.error
        return cmd.result  # type: ignore[no-any-return]

    def get_recent_operations(self) -> list[BrowserOperationRecord]:
        with self._worker_lock:
            return list(self._recent_ops)

    def _is_context_alive_impl(self) -> bool:
        if self._context is None:
            return False
        try:
            _ = list(self._context.pages)
            return True
        except Exception as exc:
            self.logger.warning("Managed Edge browser session disconnected: %s", redact_sensitive_text(str(exc), mask_phones=True))
            self._context = None
            self._active_page = None
            return False

    def _build_launch_args(self) -> list[str]:
        args: list[str] = []
        if self.low_memory_args:
            args.extend(_LOW_MEMORY_EDGE_ARGS)
        if not self.headless:
            args.append("--start-maximized")
        return args

    def _ensure_browser_impl(self) -> Any:
        """Start Microsoft Edge with a persistent profile or reuse the already-running context."""
        if self._is_context_alive_impl():
            return self._context

        edge_path = self._edge_detector(self.configured_executable)
        if not edge_path and self.preferred_browser.lower() == "msedge":
            raise EdgeNotFoundError(
                "Microsoft Edge was not found on this computer. Install Microsoft Edge or set "
                "[browser].executable_path in lax/config.local.toml."
            )
        self._edge_path = edge_path

        self.user_data_dir.mkdir(parents=True, exist_ok=True)
        self.logger.info(
            "Launching persistent Microsoft Edge session (executable=%s, profile=%s, headless=%s).",
            edge_path or "channel:msedge",
            self.user_data_dir,
            self.headless,
        )

        t0 = time.monotonic()
        if self._playwright is None:
            factory = self._playwright_factory or self._default_playwright_factory
            pw_cm = factory()
            self._playwright = pw_cm.start() if hasattr(pw_cm, "start") else pw_cm

        launch_kwargs: dict[str, Any] = {
            "user_data_dir": str(self.user_data_dir),
            "headless": self.headless,
            "args": self._build_launch_args(),
            "timeout": int(self.startup_timeout_s * 1000),
            "no_viewport": not self.headless,
        }
        if edge_path:
            launch_kwargs["executable_path"] = edge_path
        else:
            launch_kwargs["channel"] = "msedge"

        try:
            self._context = self._playwright.chromium.launch_persistent_context(**launch_kwargs)
        except Exception as exc:
            self._context = None
            self._active_page = None
            safe_exc = redact_sensitive_text(str(exc), mask_phones=True)
            self._last_error = safe_exc
            raise BrowserAutomationError(
                f"Failed to launch Microsoft Edge via Playwright ({safe_exc}). "
                "If Edge is already using this profile, close the conflicting window and retry."
            ) from exc

        try:
            self._context.set_default_timeout(int(self.action_timeout_s * 1000))
            self._context.set_default_navigation_timeout(int(self.navigation_timeout_s * 1000))
        except Exception:
            pass

        pages = list(getattr(self._context, "pages", []) or [])
        self._active_page = pages[0] if pages else self._context.new_page()
        self._last_error = ""
        self.startup_ms = (time.monotonic() - t0) * 1000.0
        return self._context

    def _get_or_create_page_impl(self, url_match: str | None = None) -> Any:
        context = self._ensure_browser_impl()
        pages = [p for p in list(getattr(context, "pages", []) or []) if not self._is_page_closed(p)]

        if url_match:
            needle = url_match.lower()
            for p in pages:
                try:
                    if needle in str(p.url or "").lower():
                        self._active_page = p
                        return p
                except Exception:
                    continue

        if self._active_page is not None and not self._is_page_closed(self._active_page):
            return self._active_page

        if pages:
            self._active_page = pages[0]
            return self._active_page

        self._active_page = context.new_page()
        return self._active_page

    def _current_active_url_impl(self) -> str:
        if self._active_page is not None and not self._is_page_closed(self._active_page):
            try:
                return str(self._active_page.url or "")
            except Exception:
                return ""
        return ""

    @staticmethod
    def _is_page_closed(page: Any) -> bool:
        try:
            return bool(page.is_closed())
        except Exception:
            return True

    @staticmethod
    def _sanitize_tab_info(idx: int, title: str, url: str) -> BrowserTabInfo:
        """Redact private WhatsApp tab titles (which can contain contact names or unread counts)."""
        if is_protected_whatsapp_url(url):
            return BrowserTabInfo(index=idx, title="WhatsApp Web (protected)", url="https://web.whatsapp.com/")
        return BrowserTabInfo(index=idx, title=redact_sensitive_text(title), url=url)

    def _close_browser_impl(self) -> None:
        if self._context is not None:
            try:
                self._context.close()
            except Exception as exc:
                self.logger.debug("Ignoring error closing browser context: %s", exc)
            self._context = None
            self._active_page = None
        if self._playwright is not None:
            try:
                self._playwright.stop()
            except Exception as exc:
                self.logger.debug("Ignoring error stopping Playwright: %s", exc)
            self._playwright = None

    # ------------------------------------------------------------------
    # Public thread-safe, policy-enforced API
    # ------------------------------------------------------------------

    def is_running(self) -> bool:
        if self._worker_thread is None or not self._worker_thread.is_alive():
            return False
        try:
            return self.run_on_browser_thread(
                self._is_context_alive_impl,
                timeout_s=4.0,
                action="health_check",
                dedup_key="health_check",
            )
        except Exception:
            return False

    def ensure_browser(self) -> dict[str, Any]:
        """Launch (or reuse) the persistent Microsoft Edge browser session."""

        def _op() -> dict[str, Any]:
            self._ensure_browser_impl()
            page = self._get_or_create_page_impl()
            try:
                page.bring_to_front()
            except Exception:
                pass
            url = str(getattr(page, "url", "") or "")
            return {
                "running": True,
                "edge_path": self._edge_path or "channel:msedge",
                "user_data_dir": str(self.user_data_dir),
                "url": "https://web.whatsapp.com/" if is_protected_whatsapp_url(url) else url,
                "startup_ms": round(self.startup_ms, 1),
            }

        return self.run_on_browser_thread(
            _op,
            timeout_s=self.startup_timeout_s + 5.0,
            action="open_browser",
            dedup_key="open_browser",
        )

    def get_status(self) -> BrowserStatus:
        """Inspect current browser status, worker health, and redacted tabs without launching Edge."""
        worker_alive = bool(self._worker_thread is not None and self._worker_thread.is_alive())
        if not worker_alive:
            return BrowserStatus(
                running=False,
                edge_path=self._edge_detector(self.configured_executable),
                user_data_dir=str(self.user_data_dir),
                headless=self.headless,
                tabs=[],
                last_error=self._last_error,
                worker_alive=False,
                startup_ms=self.startup_ms,
                last_operation_ms=self.last_operation_ms,
                unknown_side_effects=self.unknown_side_effects,
                stale_commands_skipped=self.stale_commands_skipped,
                coalesced_commands=self.coalesced_commands,
            )

        def _op() -> BrowserStatus:
            alive = self._is_context_alive_impl()
            tabs: list[BrowserTabInfo] = []
            if alive and self._context is not None:
                for idx, p in enumerate(list(getattr(self._context, "pages", []) or [])):
                    if self._is_page_closed(p):
                        continue
                    try:
                        title = str(p.title() or "")
                    except Exception:
                        title = ""
                    try:
                        url = str(p.url or "")
                    except Exception:
                        url = ""
                    tabs.append(self._sanitize_tab_info(idx, title, url))
            return BrowserStatus(
                running=alive,
                edge_path=self._edge_path or self._edge_detector(self.configured_executable),
                user_data_dir=str(self.user_data_dir),
                headless=self.headless,
                tabs=tabs,
                last_error=self._last_error,
                worker_alive=True,
                startup_ms=self.startup_ms,
                last_operation_ms=self.last_operation_ms,
                unknown_side_effects=self.unknown_side_effects,
                stale_commands_skipped=self.stale_commands_skipped,
                coalesced_commands=self.coalesced_commands,
            )

        return self.run_on_browser_thread(_op, timeout_s=5.0, action="status", dedup_key="status")

    def open_url(
        self,
        url: str,
        reuse_tab_match: str | None = None,
        open_in_new_tab: bool = False,
        wait_until: str = "domcontentloaded",
        *,
        caller_scope: str = "generic_browser",
    ) -> dict[str, str]:
        """Navigate to `url` inside persistent Edge after enforcing domain-aware policy."""
        self.policy.enforce_generic_action("open_url", target_url=url, caller_scope=caller_scope)

        def _op() -> dict[str, str]:
            context = self._ensure_browser_impl()
            page = None
            if reuse_tab_match:
                needle = reuse_tab_match.lower()
                for existing in list(getattr(context, "pages", []) or []):
                    if not self._is_page_closed(existing):
                        try:
                            if needle in str(existing.url or "").lower():
                                page = existing
                                break
                        except Exception:
                            continue

            already_on_target = False
            if page is not None:
                already_on_target = True
                self._active_page = page
            elif open_in_new_tab:
                page = context.new_page()
                self._active_page = page
            else:
                page = self._get_or_create_page_impl()

            if not already_on_target or url.rstrip("/") != str(getattr(page, "url", "") or "").rstrip("/"):
                page.goto(url, wait_until=wait_until, timeout=int(self.navigation_timeout_s * 1000))

            try:
                page.bring_to_front()
            except Exception:
                pass
            final_url = str(getattr(page, "url", url) or url)
            if is_protected_whatsapp_url(final_url):
                return {"url": "https://web.whatsapp.com/", "title": "WhatsApp Web (protected)"}
            try:
                title = str(page.title() or "")
            except Exception:
                title = ""
            return {"url": final_url, "title": title}

        return self.run_on_browser_thread(
            _op,
            timeout_s=self.startup_timeout_s + self.navigation_timeout_s + 5.0,
            action="open_url",
        )

    def search_google(self, query: str) -> dict[str, str]:
        """Open a Google search inside the managed persistent Edge browser."""
        encoded = urllib.parse.quote_plus(query.strip())
        target = f"https://www.google.com/search?q={encoded}"
        return self.open_url(target, reuse_tab_match="google.com/search")

    def read_page_summary(self, max_chars: int = 800, *, caller_scope: str = "generic_browser") -> dict[str, str]:
        """Read sanitized visible text from a non-protected webpage (STRICTLY BLOCKED on WhatsApp Web)."""

        def _op() -> dict[str, str]:
            page = self._get_or_create_page_impl()
            url = str(getattr(page, "url", "") or "")
            self.policy.enforce_generic_action("read_page", active_url=url, caller_scope=caller_scope)
            try:
                title = str(page.title() or "")
            except Exception:
                title = ""
            try:
                raw_text = str(page.locator("body").inner_text(timeout=int(self.action_timeout_s * 1000)) or "")
            except Exception:
                raw_text = ""
            return {
                "url": url,
                "title": redact_sensitive_text(title),
                "text": sanitize_untrusted_web_text(raw_text, max_chars=max_chars),
            }

        return self.run_on_browser_thread(_op, timeout_s=self.action_timeout_s + 5.0, action="read_page")

    def click_accessible(
        self,
        role: str,
        name: str,
        *,
        caller_scope: str = "generic_browser",
    ) -> dict[str, str]:
        """Click an element by ARIA role/name (STRICTLY BLOCKED on WhatsApp Web via generic scope)."""

        def _op() -> dict[str, str]:
            page = self._get_or_create_page_impl()
            url = str(getattr(page, "url", "") or "")
            self.policy.enforce_generic_action(
                "click_element",
                active_url=url,
                element_role=role,
                element_name=name,
                caller_scope=caller_scope,
            )
            locator = page.get_by_role(role, name=name)
            locator.first.click(timeout=int(self.action_timeout_s * 1000))
            return {"role": role, "name": name, "url": str(getattr(page, "url", "") or "")}

        return self.run_on_browser_thread(
            _op,
            timeout_s=self.action_timeout_s + 5.0,
            action="click_element",
            is_side_effecting=True,
        )

    def fill_accessible(
        self,
        label: str,
        value: str,
        *,
        caller_scope: str = "generic_browser",
    ) -> dict[str, str]:
        """Fill a form field by accessible label (STRICTLY BLOCKED on WhatsApp Web via generic scope)."""

        def _op() -> dict[str, str]:
            page = self._get_or_create_page_impl()
            url = str(getattr(page, "url", "") or "")
            self.policy.enforce_generic_action(
                "fill_field",
                active_url=url,
                field_label=label,
                caller_scope=caller_scope,
            )
            locator = page.get_by_label(label)
            locator.first.fill(value, timeout=int(self.action_timeout_s * 1000))
            return {"label": label, "url": str(getattr(page, "url", "") or "")}

        return self.run_on_browser_thread(
            _op,
            timeout_s=self.action_timeout_s + 5.0,
            action="fill_field",
            is_side_effecting=True,
        )

    def press_key(self, key: str, *, caller_scope: str = "generic_browser") -> dict[str, str]:
        """Generic key press — strictly blocked on WhatsApp Web to prevent Enter-key send bypass."""

        def _op() -> dict[str, str]:
            page = self._get_or_create_page_impl()
            url = str(getattr(page, "url", "") or "")
            self.policy.enforce_generic_action(
                "press_key",
                active_url=url,
                element_name=key,
                caller_scope=caller_scope,
            )
            page.keyboard.press(key)
            return {"key": key, "url": url}

        return self.run_on_browser_thread(
            _op,
            timeout_s=self.action_timeout_s + 5.0,
            action="press_key",
            is_side_effecting=True,
        )

    def evaluate_js(self, script: str, *, caller_scope: str = "generic_browser") -> Any:
        """Arbitrary JavaScript evaluation is permanently disabled by local security policy."""
        self.policy.enforce_generic_action("evaluate_js", caller_scope=caller_scope)
        raise BrowserPolicyViolation("Arbitrary JavaScript evaluation is disabled.")

    def switch_tab(self, index_or_match: str | int) -> dict[str, str]:
        """Switch active focus to an open tab by 0-based index or URL/title substring."""

        def _op() -> dict[str, str]:
            context = self._ensure_browser_impl()
            pages = [p for p in list(getattr(context, "pages", []) or []) if not self._is_page_closed(p)]
            if not pages:
                raise BrowserAutomationError("No open browser tabs are available.")

            target = None
            if isinstance(index_or_match, int) or (isinstance(index_or_match, str) and index_or_match.strip().isdigit()):
                idx = int(index_or_match)
                if 0 <= idx < len(pages):
                    target = pages[idx]
            else:
                needle = str(index_or_match).strip().lower()
                for p in pages:
                    try:
                        url = str(p.url or "").lower()
                        title = "whatsapp web" if is_protected_whatsapp_url(url) else str(p.title() or "").lower()
                        if needle in title or needle in url:
                            target = p
                            break
                    except Exception:
                        continue

            if target is None:
                raise BrowserAutomationError(f"Could not find a browser tab matching '{index_or_match}'.")

            self._active_page = target
            try:
                target.bring_to_front()
            except Exception:
                pass
            url = str(getattr(target, "url", "") or "")
            if is_protected_whatsapp_url(url):
                return {"url": "https://web.whatsapp.com/", "title": "WhatsApp Web (protected)"}
            return {"url": url, "title": redact_sensitive_text(str(target.title() or ""))}

        return self.run_on_browser_thread(_op, timeout_s=self.action_timeout_s + 5.0, action="switch_tab")

    def list_tabs(self) -> list[BrowserTabInfo]:
        return self.get_status().tabs

    def close_browser(self) -> None:
        """Close the managed Edge context while keeping the persistent profile intact on disk."""
        if self._worker_thread is None or not self._worker_thread.is_alive():
            return
        self.run_on_browser_thread(self._close_browser_impl, timeout_s=10.0, action="close_browser")

    def shutdown(self) -> None:
        """Cleanly terminate the dedicated Playwright thread and close browser resources."""
        with self._worker_lock:
            self._stopping = True
            worker = self._worker_thread
        if worker is not None and worker.is_alive():
            self._cmd_queue.put(None)
            worker.join(timeout=8.0)
        with self._worker_lock:
            self._worker_thread = None
            self._stopping = False
        time.sleep(0.0)
