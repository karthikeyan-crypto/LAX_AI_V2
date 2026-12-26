"""Hybrid Cloud-First + Local-Fallback LLM Client (`LlamaServerClient`).

Supports:
- Primary Cloud LLM on InstaBox (`Qwen2.5-3B-Instruct Q4_K_M`, `Granite-3.3-2B-Instruct Q4_K_M`,
  or `Granite-4.2-3B Q4_K_M`) over authenticated Bearer token (`LAX_CLOUD_ENDPOINT`, `LAX_CLOUD_API_KEY`).
- Lazy Local CPU Fallback (`Qwen2.5-0.5B-Instruct Q4_K_M` on `127.0.0.1:8080`) with Win32 Job Object
  lifecycle binding that stays stopped when cloud inference is healthy to save ~700-900 MB RAM on the
  4 GB RAM Windows laptop.
- Explicit `ProviderState` state machine (`CLOUD_READY`, `CLOUD_UNAVAILABLE`, `LOCAL_STARTING`,
  `LOCAL_READY`, `REQUEST_IN_PROGRESS`, `RECOVERING`, `ERROR`).
- Per-request isolated cancellation (`RequestContext`) so barge-in or cancelling one request never
  corrupts concurrent or subsequent requests, and active local requests are never killed mid-flight
  during cloud recovery.
- Dual HTTP transport (`requests` when installed, or Python stdlib `urllib.request` fallback).
"""

from __future__ import annotations

import ctypes
import enum
import itertools
import json
import logging
import os
import re
import ssl
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, Any, Iterator

try:
    import requests
except ImportError:  # pragma: no cover
    requests = None  # type: ignore[assignment]

from lax.core.config import LaxConfig

# Split on sentence-ending punctuation, avoiding splitting right after "..." ellipsis
SENTENCE_SPLIT_RE = re.compile(r"(?<!\.\.)(?<=[.!?])\s+")

# Strip emojis / pictographs before sending text to Piper TTS while allowing normal ASCII + Latin punctuation
EMOJI_STRIP_RE = re.compile(
    "["
    "\U0001F300-\U0001FAFF"
    "\U00002600-\U000027BF"
    "\U0000FE00-\U0000FE0F"
    "\U0000200D"
    "]+",
    flags=re.UNICODE,
)


class ProviderState(str, enum.Enum):
    """Explicit lifecycle states for the Hybrid Cloud + Local Fallback LLM client."""

    CLOUD_READY = "CLOUD_READY"
    CLOUD_UNAVAILABLE = "CLOUD_UNAVAILABLE"
    LOCAL_STARTING = "LOCAL_STARTING"
    LOCAL_READY = "LOCAL_READY"
    REQUEST_IN_PROGRESS = "REQUEST_IN_PROGRESS"
    RECOVERING = "RECOVERING"
    ERROR = "ERROR"


class CloudAuthenticationError(RuntimeError):
    """Raised when the cloud gateway returns HTTP 401 or 403 so retries are skipped immediately."""


@dataclass
class RequestContext:
    """Per-request isolated cancellation and socket state."""

    request_id: int
    provider: str
    cancel_event: threading.Event = field(default_factory=threading.Event)
    active_resp: Any = None
    lock: threading.Lock = field(default_factory=threading.Lock)

    def set_response(self, resp: Any) -> None:
        with self.lock:
            self.active_resp = resp
        if self.cancel_event.is_set():
            self.close_response()

    def close_response(self) -> None:
        with self.lock:
            resp = self.active_resp
            self.active_resp = None
        if resp is not None:
            try:
                resp.close()
            except Exception:
                pass

    def cancel(self) -> None:
        self.cancel_event.set()
        self.close_response()


TOOL_CALL_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "tool": {"type": "string"},
        "args": {"type": "object"},
    },
    "required": ["tool", "args"],
    "additionalProperties": False,
}

AGENT_PLAN_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "goal_summary": {"type": "string"},
        "requires_tools": {"type": "boolean"},
        "steps": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "tool": {"type": "string"},
                    "args": {"type": "object"},
                    "reason": {"type": "string"},
                },
                "required": ["tool", "args"],
                "additionalProperties": False,
            },
        },
        "direct_response": {"type": "string"},
    },
    "required": ["goal_summary", "requires_tools", "steps"],
    "additionalProperties": False,
}


def sanitize_for_tts(text: str) -> str:
    """Strip emojis and normalize whitespace before passing a sentence to Piper TTS."""
    no_emoji = EMOJI_STRIP_RE.sub("", text)
    return re.sub(r"\s+", " ", no_emoji).strip()


def _bind_process_to_win32_kill_on_close_job(proc: subprocess.Popen[bytes], logger: logging.Logger) -> int | None:
    """Bind a child process on Windows to a Job Object with JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE (0x2000)."""
    if sys.platform != "win32" or not hasattr(ctypes, "windll"):
        return None
    try:
        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        job_handle = kernel32.CreateJobObjectW(None, None)
        if not job_handle:
            return None

        class JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
            _fields_ = [
                ("PerProcessUserTimeLimit", ctypes.c_int64),
                ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", ctypes.c_uint32),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", ctypes.c_uint32),
                ("Affinity", ctypes.c_size_t),
                ("PriorityClass", ctypes.c_uint32),
                ("SchedulingClass", ctypes.c_uint32),
            ]

        class IO_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("ReadOperationCount", ctypes.c_uint64),
                ("WriteOperationCount", ctypes.c_uint64),
                ("OtherOperationCount", ctypes.c_uint64),
                ("ReadTransferCount", ctypes.c_uint64),
                ("WriteTransferCount", ctypes.c_uint64),
                ("OtherTransferCount", ctypes.c_uint64),
            ]

        class JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
            _fields_ = [
                ("BasicLimitInformation", JOBOBJECT_BASIC_LIMIT_INFORMATION),
                ("IoInfo", IO_COUNTERS),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t),
            ]

        info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        info.BasicLimitInformation.LimitFlags = 0x00002000
        res = kernel32.SetInformationJobObject(
            job_handle,
            9,
            ctypes.byref(info),
            ctypes.sizeof(info),
        )
        if not res:
            kernel32.CloseHandle(job_handle)
            return None

        proc_handle = int(proc._handle)  # type: ignore[attr-defined]
        if not kernel32.AssignProcessToJobObject(job_handle, proc_handle):
            kernel32.CloseHandle(job_handle)
            return None

        logger.info("Bound llama-server (PID=%d) to Win32 Kill-On-Close Job Object.", proc.pid)
        return int(job_handle)
    except Exception as exc:
        logger.warning("Could not bind llama-server to Win32 Job Object: %s", exc)
        return None


def _build_ssl_context(verify_tls: bool) -> ssl.SSLContext:
    if verify_tls:
        return ssl.create_default_context()
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    return ctx


class LlamaServerClient:
    """Hybrid Cloud-First + Lazy Local-Fallback LLM Client with explicit ProviderState and request isolation."""

    def __init__(self, config: LaxConfig, logger: logging.Logger) -> None:
        self.config = config
        self.logger = logger
        self._proc: subprocess.Popen[bytes] | None = None
        self._job_handle: int | None = None
        self._log_fp: IO[bytes] | None = None

        self._state_lock = threading.RLock()
        self._request_id_counter = itertools.count(1)
        self._active_requests: dict[int, RequestContext] = {}
        self._latest_request_id: int = 0
        self._active_local_requests: int = 0
        self._pending_local_shutdown_on_idle: bool = False

        self._session = requests.Session() if requests is not None else None
        self.min_sentence_chars: int = int(self.config.get("llm", "min_sentence_chars", 18))
        self.min_sentence_words: int = int(self.config.get("llm", "min_sentence_words", 3))

        # Local fallback settings (strictly bound to loopback)
        host: str = str(self.config.get("llm", "host", "127.0.0.1"))
        port: int = int(self.config.get("llm", "port", 8080))
        if host not in ("127.0.0.1", "localhost"):
            raise ValueError("Local llama-server host must be 127.0.0.1 or localhost.")
        self.base_url: str = f"http://{host}:{port}"

        # Hybrid & Cloud settings (Cloud-Only by default on 4 GB RAM laptop)
        self.provider_mode: str = str(self.config.get("llm", "provider_mode", "cloud")).lower()
        self.enable_local_fallback: bool = bool(
            self.config.get("llm", "enable_local_fallback", self.provider_mode in ("hybrid", "local"))
        )
        self.start_local_on_boot: bool = bool(self.config.get("llm", "start_local_on_boot", False))
        self.stop_local_when_cloud_recovers: bool = bool(
            self.config.get("llm", "stop_local_when_cloud_recovers", True)
        )

        self._cloud_health_cached: bool = False
        self._cloud_health_checked_at: float = 0.0
        self.last_active_provider: str = "none"
        self.last_error: str = ""
        self.provider_state: ProviderState = ProviderState.CLOUD_UNAVAILABLE
        self.last_ttft_s: float = 0.0
        self.last_tokens_per_sec: float = 0.0

    def is_local_fallback_allowed(self) -> bool:
        """Return True only when local LLM fallback is explicitly enabled by configuration."""
        if self.provider_mode == "cloud":
            return False
        if self.provider_mode == "local":
            return True
        return self.provider_mode == "hybrid" and self.enable_local_fallback

    def get_connection_status(self) -> dict[str, Any]:
        """Return structured connection and provider status for GUI and diagnostics."""
        endpoint, _ = self.get_cloud_endpoint_and_key()
        return {
            "provider_mode": self.provider_mode,
            "provider_state": self.provider_state.value,
            "cloud_configured": bool(endpoint),
            "cloud_healthy": self._cloud_health_cached,
            "local_fallback_enabled": self.is_local_fallback_allowed(),
            "local_running": self._proc is not None and self._proc.poll() is None,
            "last_active_provider": self.last_active_provider,
            "last_error": self.last_error,
            "last_ttft_s": round(self.last_ttft_s, 3),
            "last_tokens_per_sec": round(self.last_tokens_per_sec, 2),
        }

    def _set_provider_state(self, new_state: ProviderState) -> None:
        with self._state_lock:
            if self.provider_state != new_state:
                self.logger.debug("LLM ProviderState transition: %s -> %s", self.provider_state.value, new_state.value)
                self.provider_state = new_state

    def _register_request(self, provider: str, request_id: int | None = None) -> RequestContext:
        with self._state_lock:
            rid = request_id if request_id is not None else next(self._request_id_counter)
            ctx = RequestContext(request_id=rid, provider=provider)
            self._active_requests[rid] = ctx
            self._latest_request_id = rid
            if provider == "local":
                self._active_local_requests += 1
            self._set_provider_state(ProviderState.REQUEST_IN_PROGRESS)
            return ctx

    def _unregister_request(self, ctx: RequestContext) -> None:
        should_stop_local = False
        with self._state_lock:
            self._active_requests.pop(ctx.request_id, None)
            if ctx.provider == "local":
                self._active_local_requests = max(0, self._active_local_requests - 1)
                if self._active_local_requests == 0 and self._pending_local_shutdown_on_idle:
                    self._pending_local_shutdown_on_idle = False
                    should_stop_local = True

            if not self._active_requests:
                if self.last_active_provider == "cloud" and self._cloud_health_cached:
                    self._set_provider_state(ProviderState.CLOUD_READY)
                elif self.last_active_provider == "local":
                    self._set_provider_state(ProviderState.LOCAL_READY)
                elif self._cloud_health_cached:
                    self._set_provider_state(ProviderState.CLOUD_READY)

        if should_stop_local:
            self.logger.info(
                "Active local request completed after cloud recovery; stopping local fallback server now."
            )
            self.stop_local_server()
            self._set_provider_state(ProviderState.CLOUD_READY)

    def allocate_request_id(self) -> int:
        """Allocate a unique request ID that the caller can track and pass to cancel_generation(request_id)."""
        with self._state_lock:
            return next(self._request_id_counter)

    def get_cloud_endpoint_and_key(self) -> tuple[str, str]:
        """Read cloud endpoint URL and API key strictly from environment variables (never hardcoded)."""
        if not bool(self.config.get("cloud_llm", "enabled", True)):
            return "", ""
        ep_env = str(self.config.get("cloud_llm", "endpoint_env", "LAX_CLOUD_ENDPOINT"))
        key_env = str(self.config.get("cloud_llm", "api_key_env", "LAX_CLOUD_API_KEY"))
        endpoint = os.environ.get(ep_env, "").strip().rstrip("/")
        api_key = os.environ.get(key_env, "").strip()
        if endpoint and bool(self.config.get("cloud_llm", "enforce_https_remote", True)):
            try:
                import urllib.parse

                parsed = urllib.parse.urlsplit(endpoint)
                scheme = (parsed.scheme or "").lower()
                host = (parsed.hostname or "").lower()
                is_loopback = host in ("127.0.0.1", "localhost", "::1")
                if scheme == "http" and not is_loopback:
                    self.last_error = (
                        f"Refused insecure plain HTTP cloud endpoint '{host}'. "
                        "Use https:// (or set [cloud_llm].enforce_https_remote = false only on a private trusted VPN)."
                    )
                    self.logger.error(self.last_error)
                    return "", ""
            except ValueError:
                return "", ""
        return endpoint, api_key

    def is_cloud_configured(self) -> bool:
        """Return True if cloud mode is enabled and LAX_CLOUD_ENDPOINT is set in the environment."""
        if self.provider_mode == "local":
            return False
        endpoint, _ = self.get_cloud_endpoint_and_key()
        return bool(endpoint)

    def _cloud_headers(self) -> dict[str, str]:
        _, api_key = self.get_cloud_endpoint_and_key()
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        return headers

    def _http_get_status(
        self,
        url: str,
        headers: dict[str, str] | None = None,
        timeout: float = 3.0,
        verify_tls: bool = True,
    ) -> int:
        """Perform an HTTP GET and return status code using either requests or stdlib urllib."""
        hdrs = headers or {}
        if self._session is not None:
            resp = self._session.get(url, headers=hdrs, timeout=timeout, verify=verify_tls)
            return int(resp.status_code)

        req = urllib.request.Request(url, headers=hdrs, method="GET")
        context = _build_ssl_context(verify_tls) if url.lower().startswith("https://") else None
        try:
            with urllib.request.urlopen(req, timeout=timeout, context=context) as resp:
                return int(resp.status)
        except urllib.error.HTTPError as http_err:
            return int(http_err.code)

    def _http_post_json(
        self,
        url: str,
        headers: dict[str, str],
        payload: dict[str, Any],
        timeout: tuple[float, float] | float,
        verify_tls: bool = True,
    ) -> dict[str, Any]:
        """Perform a non-streaming HTTP POST and return parsed JSON response."""
        timeout_val = max(timeout) if isinstance(timeout, tuple) else float(timeout)
        if self._session is not None:
            resp = self._session.post(
                url,
                headers=headers,
                json=payload,
                timeout=timeout,
                verify=verify_tls,
            )
            resp.encoding = "utf-8"
            if resp.status_code in (401, 403):
                raise CloudAuthenticationError(f"HTTP {resp.status_code} Unauthorized from {url}")
            resp.raise_for_status()
            data = resp.json()
            if not isinstance(data, dict):
                raise ValueError("Expected JSON object response from LLM server.")
            return data

        raw_body = json.dumps(payload).encode("utf-8")
        req_headers = dict(headers)
        req_headers["Content-Type"] = "application/json"
        req_headers["Content-Length"] = str(len(raw_body))
        req = urllib.request.Request(url, data=raw_body, headers=req_headers, method="POST")
        context = _build_ssl_context(verify_tls) if url.lower().startswith("https://") else None
        try:
            with urllib.request.urlopen(req, timeout=timeout_val, context=context) as resp:
                body_bytes = resp.read()
                data = json.loads(body_bytes.decode("utf-8"))
                if not isinstance(data, dict):
                    raise ValueError("Expected JSON object response from LLM server.")
                return data
        except urllib.error.HTTPError as http_err:
            if http_err.code in (401, 403):
                raise CloudAuthenticationError(f"HTTP {http_err.code} Unauthorized from {url}") from http_err
            raise

    def is_cloud_healthy(self, force_refresh: bool = False) -> bool:
        """Check whether the InstaBox cloud inference endpoint is reachable and healthy (with TTL cache)."""
        if not self.is_cloud_configured():
            return False
        now = time.monotonic()
        ttl = float(self.config.get("cloud_llm", "health_cache_ttl_s", 15.0))
        if not force_refresh and self._cloud_health_checked_at > 0.0 and (now - self._cloud_health_checked_at) < ttl:
            return self._cloud_health_cached

        endpoint, _ = self.get_cloud_endpoint_and_key()
        connect_timeout = float(self.config.get("cloud_llm", "connect_timeout_s", 4.0))
        verify_tls = bool(self.config.get("cloud_llm", "verify_tls", True))

        healthy = False
        for health_path in ("/health", "/v1/models"):
            try:
                status = self._http_get_status(
                    f"{endpoint}{health_path}",
                    headers=self._cloud_headers(),
                    timeout=connect_timeout,
                    verify_tls=verify_tls,
                )
                if status == 200:
                    healthy = True
                    break
                if status in (401, 403):
                    self.last_error = f"Cloud health check unauthorized (HTTP {status}). Check LAX_CLOUD_API_KEY."
                    break
            except Exception as exc:
                self.last_error = f"Cloud health check failed: {exc}"

        self._cloud_health_cached = healthy
        self._cloud_health_checked_at = now
        if healthy:
            if self.stop_local_when_cloud_recovers and self._proc is not None:
                with self._state_lock:
                    active_local = self._active_local_requests
                    if active_local > 0:
                        self._pending_local_shutdown_on_idle = True
                        self._set_provider_state(ProviderState.RECOVERING)
                        self.logger.info(
                            "Cloud LLM recovered while %d local request(s) in progress; deferring local shutdown.",
                            active_local,
                        )
                    else:
                        self.logger.info("Cloud LLM recovered; stopping local fallback llama-server to free RAM.")
                if active_local == 0:
                    self.stop_local_server()
                    self._set_provider_state(ProviderState.CLOUD_READY)
            else:
                with self._state_lock:
                    if not self._active_requests:
                        self._set_provider_state(ProviderState.CLOUD_READY)
        else:
            with self._state_lock:
                if not self._active_requests and self.last_active_provider != "local":
                    self._set_provider_state(ProviderState.CLOUD_UNAVAILABLE)
        return healthy

    def is_local_healthy(self) -> bool:
        """Check whether local llama-server /health at 127.0.0.1:port returns 200 OK."""
        try:
            status = self._http_get_status(f"{self.base_url}/health", timeout=1.0, verify_tls=True)
            if status == 200:
                with self._state_lock:
                    if not self._active_requests:
                        self._set_provider_state(ProviderState.LOCAL_READY)
                return True
            return False
        except Exception:
            return False

    def start_server(self) -> bool:
        """Initialize the configured provider without starting a local LLM in cloud-only mode."""
        if self.provider_mode in ("hybrid", "cloud") and self.is_cloud_healthy(force_refresh=True):
            self.last_active_provider = "cloud"
            self._set_provider_state(ProviderState.CLOUD_READY)
            self.logger.info("Cloud LLM endpoint is healthy; local speech-only mode active on laptop.")
            return True

        if not self.is_local_fallback_allowed():
            self._set_provider_state(ProviderState.CLOUD_UNAVAILABLE)
            self.logger.warning(
                "Cloud LLM endpoint is unavailable and local LLM fallback is disabled (provider_mode=%s, enable_local_fallback=%s).",
                self.provider_mode,
                self.enable_local_fallback,
            )
            return False

        if self.provider_mode == "hybrid" and not self.start_local_on_boot and self.is_cloud_configured():
            self._set_provider_state(ProviderState.CLOUD_UNAVAILABLE)
            self.logger.info(
                "Cloud endpoint configured but currently unreachable; local fallback will start lazily on first turn."
            )
            return False

        return self.start_local_server()

    def start_local_server(self) -> bool:
        """Launch local llama-server.exe redirecting stderr to a log file so OS pipe buffers never deadlock."""
        if not self.is_local_fallback_allowed():
            self.logger.info("Skipping start_local_server() because local fallback is disabled.")
            return False

        if self.is_local_healthy():
            self.last_active_provider = "local"
            self._set_provider_state(ProviderState.LOCAL_READY)
            self.logger.info("Local llama-server is already running at %s", self.base_url)
            return True

        self._set_provider_state(ProviderState.LOCAL_STARTING)
        server_bin: Path = self.config.resolve_path(
            self.config.get("llm", "server_binary", "models/llama/llama-server.exe")
        )
        model_path: Path = self.config.resolve_path(
            self.config.get("llm", "model_path", "models/llama/qwen2.5-0.5b-instruct-q4_k_m.gguf")
        )

        if not server_bin.is_file() or not model_path.is_file():
            self._set_provider_state(ProviderState.ERROR)
            self.logger.warning(
                "Local llama-server binary (%s) or GGUF model (%s) not found on disk.",
                server_bin,
                model_path,
            )
            return False

        host: str = str(self.config.get("llm", "host", "127.0.0.1"))
        port: int = int(self.config.get("llm", "port", 8080))
        ctx_size: int = int(self.config.get("llm", "ctx_size", 1536))
        threads: int = int(self.config.get("llm", "threads", 2))
        batch_size: int = int(self.config.get("llm", "batch_size", 128))

        log_dir: Path = self.config.resolve_path(self.config.get("app", "log_dir", "data/logs"))
        log_dir.mkdir(parents=True, exist_ok=True)
        server_log_path: Path = log_dir / "llama_server.log"
        self._log_fp = server_log_path.open("ab")

        cmd: list[str] = [
            str(server_bin),
            "--model",
            str(model_path),
            "--host",
            host,
            "--port",
            str(port),
            "--ctx-size",
            str(ctx_size),
            "--parallel",
            "1",
            "--threads",
            str(threads),
            "--batch-size",
            str(batch_size),
            "--n-gpu-layers",
            "0",
        ]

        self.logger.info("Starting local fallback llama-server (logging to %s): %s", server_log_path, " ".join(cmd))
        self._proc = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=self._log_fp,
        )
        self._job_handle = _bind_process_to_win32_kill_on_close_job(self._proc, self.logger)

        deadline = time.monotonic() + 45.0
        while time.monotonic() < deadline:
            if self._proc.poll() is not None:
                self._set_provider_state(ProviderState.ERROR)
                self.logger.error("Local llama-server exited prematurely. Check %s", server_log_path)
                return False
            if self.is_local_healthy():
                self.last_active_provider = "local"
                self._set_provider_state(ProviderState.LOCAL_READY)
                self.logger.info("Local fallback llama-server ready at %s", self.base_url)
                return True
            time.sleep(0.25)

        self._set_provider_state(ProviderState.ERROR)
        self.logger.error("Timed out waiting for local llama-server readiness.")
        return False

    def stop_local_server(self) -> None:
        """Stop the managed local llama-server subprocess and free its RAM (unless a local request is active)."""
        with self._state_lock:
            if self._active_local_requests > 0:
                self._pending_local_shutdown_on_idle = True
                self.logger.info(
                    "Deferring stop_local_server() until %d active local request(s) finish.",
                    self._active_local_requests,
                )
                return

        if self._proc and self._proc.poll() is None:
            self.logger.info("Stopping local llama-server process (PID %d)...", self._proc.pid)
            self._proc.terminate()
            try:
                self._proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                self._proc.kill()
        self._proc = None
        if self._job_handle is not None and sys.platform == "win32" and hasattr(ctypes, "windll"):
            try:
                ctypes.windll.kernel32.CloseHandle(self._job_handle)  # type: ignore[attr-defined]
            except Exception:
                pass
            self._job_handle = None
        if self._log_fp is not None:
            try:
                self._log_fp.close()
            except Exception:
                pass
            self._log_fp = None

    def stop_server(self) -> None:
        """Cancel all active generations and stop the local llama-server subprocess immediately."""
        self.cancel_generation()
        with self._state_lock:
            self._active_local_requests = 0
            self._pending_local_shutdown_on_idle = False
        self.stop_local_server()

    def is_healthy(self) -> bool:
        """Return True if the active cloud LLM (or opt-in local fallback) is available."""
        if self.provider_mode in ("hybrid", "cloud") and self.is_cloud_healthy():
            self.last_active_provider = "cloud"
            return True
        if self.is_local_fallback_allowed():
            if self.is_local_healthy():
                self.last_active_provider = "local"
                return True
            server_bin = self.config.resolve_path(
                self.config.get("llm", "server_binary", "models/llama/llama-server.exe")
            )
            model_path = self.config.resolve_path(
                self.config.get("llm", "model_path", "models/llama/qwen2.5-0.5b-instruct-q4_k_m.gguf")
            )
            if server_bin.is_file() and model_path.is_file():
                return self.start_local_server()
        return False

    def cancel_generation(self, request_id: int | None = None) -> None:
        """Cancel a specific in-flight request by `request_id`, or all currently in-flight requests if None."""
        with self._state_lock:
            if request_id is not None:
                ctx = self._active_requests.get(request_id)
                targets = [ctx] if ctx is not None else []
            else:
                targets = list(self._active_requests.values())

        for ctx in targets:
            ctx.cancel()

    def _iter_sse_lines(
        self,
        url: str,
        headers: dict[str, str],
        payload: dict[str, Any],
        timeout: tuple[float, float] | float,
        verify_tls: bool,
        req_ctx: RequestContext,
    ) -> Iterator[str]:
        """Yield raw SSE lines from either `requests.Session` or stdlib `urllib.request.urlopen`."""
        if req_ctx.cancel_event.is_set():
            return

        if self._session is not None:
            with self._session.post(
                url,
                headers=headers,
                json=payload,
                stream=True,
                timeout=timeout,
                verify=verify_tls,
            ) as resp:
                resp.encoding = "utf-8"
                req_ctx.set_response(resp)
                if resp.status_code in (401, 403):
                    raise CloudAuthenticationError(f"HTTP {resp.status_code} Unauthorized from {url}")
                resp.raise_for_status()
                for raw_line in resp.iter_lines(decode_unicode=True):
                    if req_ctx.cancel_event.is_set():
                        return
                    if not raw_line:
                        continue
                    yield (
                        raw_line.strip()
                        if isinstance(raw_line, str)
                        else raw_line.decode("utf-8", errors="replace").strip()
                    )
            return

        # Standard-library urllib fallback
        timeout_val = max(timeout) if isinstance(timeout, tuple) else float(timeout)
        raw_body = json.dumps(payload).encode("utf-8")
        req_headers = dict(headers)
        req_headers["Content-Type"] = "application/json"
        req_headers["Content-Length"] = str(len(raw_body))
        req = urllib.request.Request(url, data=raw_body, headers=req_headers, method="POST")
        context = _build_ssl_context(verify_tls) if url.lower().startswith("https://") else None
        try:
            with urllib.request.urlopen(req, timeout=timeout_val, context=context) as resp:
                req_ctx.set_response(resp)
                while not req_ctx.cancel_event.is_set():
                    raw_line = resp.readline()
                    if not raw_line:
                        break
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if line:
                        yield line
        except urllib.error.HTTPError as http_err:
            if http_err.code in (401, 403):
                raise CloudAuthenticationError(f"HTTP {http_err.code} Unauthorized from {url}") from http_err
            raise

    def _stream_from_endpoint(
        self,
        url: str,
        headers: dict[str, str],
        payload: dict[str, Any],
        timeout: tuple[float, float] | float,
        req_ctx: RequestContext,
        verify_tls: bool = True,
    ) -> Iterator[str]:
        """Internal SSE sentence streamer with fragment merging, TTFT/TPS tracking, and per-request cancellation."""
        buffer: str = ""
        pending_fragment: str = ""
        t_start = time.monotonic()
        t_first_token: float | None = None
        token_events: int = 0

        try:
            for line in self._iter_sse_lines(
                url=url,
                headers=headers,
                payload=payload,
                timeout=timeout,
                verify_tls=verify_tls,
                req_ctx=req_ctx,
            ):
                if req_ctx.cancel_event.is_set():
                    self.logger.info("LLM streaming cancelled mid-reply (request_id=%d).", req_ctx.request_id)
                    return

                if not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break

                try:
                    chunk = json.loads(data_str)
                except json.JSONDecodeError:
                    continue

                if not isinstance(chunk, dict):
                    continue
                choices = chunk.get("choices", [])
                if not choices or not isinstance(choices, list):
                    continue
                first_choice = choices[0] if isinstance(choices[0], dict) else {}
                delta = first_choice.get("delta", {}) if isinstance(first_choice.get("delta"), dict) else {}
                token_text: str = delta.get("content") or ""
                if not token_text:
                    continue

                if t_first_token is None:
                    t_first_token = time.monotonic()
                    self.last_ttft_s = t_first_token - t_start
                token_events += 1

                buffer += token_text
                parts = SENTENCE_SPLIT_RE.split(buffer)
                if len(parts) > 1:
                    for candidate in parts[:-1]:
                        piece = candidate.strip()
                        if not piece:
                            continue
                        combined = f"{pending_fragment} {piece}".strip() if pending_fragment else piece
                        if (
                            combined.endswith("...")
                            or len(combined) < self.min_sentence_chars
                            or len(combined.split()) < self.min_sentence_words
                        ):
                            pending_fragment = combined
                        else:
                            pending_fragment = ""
                            yield combined
                    buffer = parts[-1]

            if not req_ctx.cancel_event.is_set():
                tail = f"{pending_fragment} {buffer}".strip() if pending_fragment else buffer.strip()
                if tail:
                    yield tail
        finally:
            elapsed = max(0.001, time.monotonic() - (t_first_token or t_start))
            if token_events > 0:
                self.last_tokens_per_sec = token_events / elapsed
            req_ctx.close_response()

    def stream_chat_sentences(
        self,
        messages: list[dict[str, str]],
        temperature: float | None = None,
        max_tokens: int | None = None,
        request_id: int | None = None,
    ) -> Iterator[str]:
        """Stream UTF-8 LLM sentences from Cloud primary (or opt-in local fallback if enabled)."""
        # 1. Try Cloud Primary if enabled & configured
        if self.provider_mode in ("hybrid", "cloud") and self.is_cloud_configured():
            endpoint, _ = self.get_cloud_endpoint_and_key()
            cloud_url = f"{endpoint}/v1/chat/completions"
            connect_t = float(self.config.get("cloud_llm", "connect_timeout_s", 4.0))
            read_t = float(self.config.get("cloud_llm", "read_timeout_s", 35.0))
            max_retries = int(self.config.get("cloud_llm", "max_retries", 2))
            backoff_s = float(self.config.get("cloud_llm", "retry_backoff_s", 0.4))
            verify_tls = bool(self.config.get("cloud_llm", "verify_tls", True))

            cloud_payload: dict[str, Any] = {
                "model": str(self.config.get("cloud_llm", "model_name", "qwen2.5-3b-instruct-q4_k_m.gguf")),
                "messages": messages,
                "temperature": (
                    temperature
                    if temperature is not None
                    else float(self.config.get("cloud_llm", "temperature", 0.65))
                ),
                "top_p": float(self.config.get("cloud_llm", "top_p", 0.9)),
                "max_tokens": (
                    max_tokens
                    if max_tokens is not None
                    else int(self.config.get("cloud_llm", "max_tokens", 320))
                ),
                "stream": True,
                "cache_prompt": True,
            }

            cloud_ctx = self._register_request(provider="cloud", request_id=request_id)
            try:
                for attempt in range(max_retries + 1):
                    if cloud_ctx.cancel_event.is_set():
                        return
                    emitted_any = False
                    try:
                        for sentence in self._stream_from_endpoint(
                            cloud_url,
                            headers=self._cloud_headers(),
                            payload=cloud_payload,
                            timeout=(connect_t, read_t),
                            req_ctx=cloud_ctx,
                            verify_tls=verify_tls,
                        ):
                            emitted_any = True
                            self.last_active_provider = "cloud"
                            self._cloud_health_cached = True
                            self._cloud_health_checked_at = time.monotonic()
                            yield sentence
                        if emitted_any:
                            if self.stop_local_when_cloud_recovers and self._proc is not None:
                                self.stop_local_server()
                            return
                        if cloud_ctx.cancel_event.is_set():
                            return
                        raise RuntimeError("Cloud stream returned empty completion.")
                    except CloudAuthenticationError as auth_exc:
                        self.last_error = f"Cloud LLM authentication failed: {auth_exc}"
                        self.logger.error(self.last_error)
                        break
                    except Exception as exc:
                        if cloud_ctx.cancel_event.is_set():
                            return
                        self.last_error = f"Cloud LLM error (attempt {attempt + 1}): {exc}"
                        self.logger.warning(self.last_error)
                        if emitted_any:
                            self._cloud_health_cached = False
                            self._cloud_health_checked_at = time.monotonic()
                            return
                        if attempt < max_retries:
                            sleep_t = backoff_s * (2**attempt)
                            time.sleep(sleep_t)
            finally:
                was_cancelled = cloud_ctx.cancel_event.is_set()
                self._unregister_request(cloud_ctx)

            if was_cancelled:
                return

            self._cloud_health_cached = False
            self._cloud_health_checked_at = time.monotonic()
            self._set_provider_state(ProviderState.CLOUD_UNAVAILABLE)
            if not self.is_local_fallback_allowed():
                yield (
                    "Cloud reasoning on InstaBox is currently unreachable. "
                    "My local voice pipeline and deterministic system tools are still active."
                )
                return
            self.logger.info("Cloud LLM unreachable; failing over to opt-in local Qwen fallback.")
        elif not self.is_local_fallback_allowed():
            self._set_provider_state(ProviderState.CLOUD_UNAVAILABLE)
            yield (
                "Cloud reasoning is not configured (set LAX_CLOUD_ENDPOINT and LAX_CLOUD_API_KEY). "
                "My local voice pipeline and deterministic system tools are still active."
            )
            return

        # 2. Opt-in Local Fallback (never reached in default cloud-only mode)
        if not self.is_local_healthy() and not self.start_local_server():
            self._set_provider_state(ProviderState.ERROR)
            yield "I'm having trouble connecting to my local language server right now."
            return

        local_url = f"{self.base_url}/v1/chat/completions"
        local_payload: dict[str, Any] = {
            "messages": messages,
            "temperature": (
                temperature if temperature is not None else float(self.config.get("llm", "temperature", 0.72))
            ),
            "top_p": float(self.config.get("llm", "top_p", 0.9)),
            "max_tokens": max_tokens if max_tokens is not None else int(self.config.get("llm", "max_tokens", 160)),
            "stream": True,
            "cache_prompt": bool(self.config.get("llm", "cache_prompt", True)),
        }
        timeout_s: float = float(self.config.get("llm", "request_timeout_s", 45.0))

        local_ctx = self._register_request(provider="local", request_id=request_id)
        try:
            for sentence in self._stream_from_endpoint(
                local_url,
                headers={"Content-Type": "application/json"},
                payload=local_payload,
                timeout=timeout_s,
                req_ctx=local_ctx,
                verify_tls=True,
            ):
                self.last_active_provider = "local"
                yield sentence
        except Exception as exc:
            if local_ctx.cancel_event.is_set():
                self.logger.info("Local LLM socket closed during barge-in cancel.")
                return
            self.last_error = f"Local llama-server streaming error: {exc}"
            self.logger.error(self.last_error)
            self._set_provider_state(ProviderState.ERROR)
            yield "I'm having trouble connecting to my local language server right now."
        finally:
            self._unregister_request(local_ctx)

    def _post_structured_json(
        self,
        system_prompt: str,
        user_text: str,
        schema_name: str,
        schema_obj: dict[str, Any],
        max_tokens: int = 256,
    ) -> dict[str, Any] | None:
        """Request grammar/JSON-schema constrained output from Cloud primary (or opt-in Local fallback)."""
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_text},
        ]
        response_format = {
            "type": "json_schema",
            "json_schema": {
                "name": schema_name,
                "strict": True,
                "schema": schema_obj,
            },
        }

        # 1. Cloud Primary
        if self.provider_mode in ("hybrid", "cloud") and self.is_cloud_configured():
            endpoint, _ = self.get_cloud_endpoint_and_key()
            connect_t = float(self.config.get("cloud_llm", "connect_timeout_s", 4.0))
            read_t = float(self.config.get("cloud_llm", "read_timeout_s", 35.0))
            verify_tls = bool(self.config.get("cloud_llm", "verify_tls", True))
            cloud_payload: dict[str, Any] = {
                "model": str(self.config.get("cloud_llm", "model_name", "qwen2.5-3b-instruct-q4_k_m.gguf")),
                "messages": messages,
                "temperature": 0.1,
                "max_tokens": max_tokens,
                "stream": False,
                "cache_prompt": True,
                "response_format": response_format,
            }
            cloud_ctx = self._register_request(provider="cloud")
            try:
                data = self._http_post_json(
                    f"{endpoint}/v1/chat/completions",
                    headers=self._cloud_headers(),
                    payload=cloud_payload,
                    timeout=(connect_t, read_t),
                    verify_tls=verify_tls,
                )
                content = data["choices"][0]["message"]["content"]
                parsed = json.loads(content)
                if isinstance(parsed, dict):
                    self.last_active_provider = "cloud"
                    self._cloud_health_cached = True
                    self._cloud_health_checked_at = time.monotonic()
                    return parsed
            except Exception as exc:
                self.last_error = f"Cloud structured JSON generation failed: {exc}"
                self.logger.warning("Cloud structured JSON generation failed: %s", exc)
            finally:
                self._unregister_request(cloud_ctx)

        # 2. Opt-in Local Fallback
        if self.is_local_fallback_allowed():
            if not self.is_local_healthy() and not self.start_local_server():
                return None
            local_payload: dict[str, Any] = {
                "messages": messages,
                "temperature": 0.1,
                "max_tokens": max_tokens,
                "stream": False,
                "cache_prompt": True,
                "response_format": response_format,
            }
            local_ctx = self._register_request(provider="local")
            try:
                data = self._http_post_json(
                    f"{self.base_url}/v1/chat/completions",
                    headers={"Content-Type": "application/json"},
                    payload=local_payload,
                    timeout=15.0,
                    verify_tls=True,
                )
                content = data["choices"][0]["message"]["content"]
                parsed = json.loads(content)
                if isinstance(parsed, dict):
                    self.last_active_provider = "local"
                    return parsed
            except Exception as exc:
                self.last_error = f"Local structured JSON generation failed: {exc}"
                self.logger.warning("Local structured JSON generation failed: %s", exc)
            finally:
                self._unregister_request(local_ctx)
        return None

    def generate_structured_tool_call(
        self,
        system_prompt: str,
        user_text: str,
    ) -> dict[str, Any] | None:
        """Request a single grammar/JSON-schema constrained tool call."""
        parsed = self._post_structured_json(
            system_prompt=system_prompt,
            user_text=user_text,
            schema_name="tool_call",
            schema_obj=TOOL_CALL_JSON_SCHEMA,
            max_tokens=128,
        )
        if parsed and isinstance(parsed.get("tool"), str) and isinstance(parsed.get("args"), dict):
            return parsed
        return None

    def generate_structured_plan(
        self,
        system_prompt: str,
        user_text: str,
    ) -> dict[str, Any] | None:
        """Request a multi-step agent plan constrained to AGENT_PLAN_JSON_SCHEMA."""
        parsed = self._post_structured_json(
            system_prompt=system_prompt,
            user_text=user_text,
            schema_name="agent_plan",
            schema_obj=AGENT_PLAN_JSON_SCHEMA,
            max_tokens=320,
        )
        if parsed and "steps" in parsed and isinstance(parsed.get("steps"), list):
            return parsed
        return None
