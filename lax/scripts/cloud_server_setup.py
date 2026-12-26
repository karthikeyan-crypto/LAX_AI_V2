"""InstaBox Cloud LLM Server & Authenticated Bearer-Token Gateway Setup Script.

Deploys the primary cloud LLM (`Qwen2.5-3B-Instruct Q4_K_M`, `Granite-3.3-2B-Instruct Q4_K_M`,
or `Granite-4.2-3B Q4_K_M`) on a 4-vCPU / 8 GB RAM InstaBox cloud instance using `llama-server`
(llama.cpp), wrapped in a lightweight, multi-threaded Python HTTP gateway that enforces
`Authorization: Bearer <LAX_CLOUD_API_KEY>` on all incoming requests.

Usage on InstaBox (Linux 4 vCPU / 8 GB RAM):
    1. List supported models:
       python3 -m lax.scripts.cloud_server_setup --list-models
    2. Download model only (atomic .part download + GGUF header validation):
       python3 -m lax.scripts.cloud_server_setup --model qwen2.5-3b --download-only --model-dir models/cloud
    3. Start authenticated gateway + internal llama-server:
       export LAX_CLOUD_API_KEY="your-strong-random-token-at-least-16-chars"
       python3 -m lax.scripts.cloud_server_setup \\
           --model qwen2.5-3b \\
           --model-dir models/cloud \\
           --llama-bin ./llama-server \\
           --public-host 0.0.0.0 \\
           --public-port 8443 \\
           --internal-port 18080 \\
           --threads 4 \\
           --ctx-size 4096
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import http.client
import json
import os
import shutil
import signal
import ssl
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

RECOMMENDED_CLOUD_MODELS: dict[str, dict[str, str]] = {
    "qwen2.5-3b": {
        "key": "qwen2.5-3b",
        "name": "Qwen2.5-3B-Instruct (Q4_K_M) [Recommended Primary]",
        "filename": "qwen2.5-3b-instruct-q4_k_m.gguf",
        "url": "https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/resolve/main/qwen2.5-3b-instruct-q4_k_m.gguf",
        "est_ram_gb": "~2.6 GB RSS (4096 ctx)",
        "min_size_bytes": str(100 * 1024 * 1024),  # 100 MB sanity floor for real GGUF
        "license": "Apache-2.0",
        "sha256": "",
    },
    "granite-3.3-2b": {
        "key": "granite-3.3-2b",
        "name": "IBM Granite-3.3-2B-Instruct (Q4_K_M) [Verified Secondary Candidate]",
        "filename": "granite-3.3-2b-instruct-Q4_K_M.gguf",
        "url": "https://huggingface.co/ibm-granite/granite-3.3-2b-instruct-GGUF/resolve/main/granite-3.3-2b-instruct-Q4_K_M.gguf",
        "est_ram_gb": "~1.9 GB RSS (4096 ctx)",
        "min_size_bytes": str(100 * 1024 * 1024),
        "license": "Apache-2.0",
        "sha256": "",
    },
}

UNVERIFIED_MODEL_ALIASES: dict[str, str] = {
    "granite-4.2-3b": (
        "No official IBM 'granite-4.2-3b-instruct-GGUF' artifact exists on Hugging Face (ibm-granite). "
        "Earlier builds mistakenly mapped 'granite-4.2-3b' to Granite 3.3 2B. "
        "Please use verified '--model qwen2.5-3b' or '--model granite-3.3-2b', or pass an explicit path to a custom .gguf file."
    ),
    "granite-4.2-3b-q4_k_m.gguf": (
        "No official IBM 'granite-4.2-3b-Q4_K_M.gguf' artifact exists on Hugging Face (ibm-granite). "
        "Use '--model qwen2.5-3b' or '--model granite-3.3-2b'."
    ),
}

GGUF_MAGIC_BYTES: bytes = b"GGUF"
MAX_REQUEST_BODY_BYTES: int = 256 * 1024  # 256 KB max prompt payload


def compute_sha256(file_path: Path) -> str:
    """Compute hex SHA-256 digest of a file in 1 MB chunks."""
    digest = hashlib.sha256()
    with file_path.open("rb") as fp:
        while True:
            chunk = fp.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest().lower()


def validate_gguf_file(
    file_path: Path,
    check_min_size: bool = False,
    min_size_bytes: int = 16,
    expected_sha256: str = "",
) -> tuple[bool, str]:
    """Verify that a GGUF file exists, starts with the 'GGUF' 4-byte magic header, meets minimum size, and optionally matches SHA-256."""
    if not file_path.is_file():
        return False, f"File does not exist: {file_path}"
    try:
        stat_size = file_path.stat().st_size
        effective_min = max(16, min_size_bytes if check_min_size else 16)
        if stat_size < effective_min:
            return False, f"File is truncated or too small ({stat_size} bytes < {effective_min} bytes): {file_path}"
        with file_path.open("rb") as fp:
            magic = fp.read(4)
        if magic != GGUF_MAGIC_BYTES:
            return False, f"Invalid GGUF magic header ({magic!r} != b'GGUF') in {file_path}"
        if expected_sha256.strip():
            actual_sha = compute_sha256(file_path)
            if actual_sha != expected_sha256.strip().lower():
                return False, f"SHA-256 mismatch ({actual_sha} != {expected_sha256.strip().lower()}) in {file_path}"
        return True, "Valid GGUF model file."
    except OSError as exc:
        return False, f"OS error reading {file_path}: {exc}"


def check_system_resources(
    target_dir: Path,
    min_free_disk_gb: float = 2.5,
    min_ram_gb: float = 3.5,
) -> tuple[bool, list[str]]:
    """Inspect free disk space and Linux MemAvailable (when present) before downloading or serving."""
    warnings: list[str] = []
    ok = True
    try:
        probe = target_dir if target_dir.exists() else target_dir.parent
        usage = shutil.disk_usage(probe)
        free_gb = usage.free / (1024 ** 3)
        if free_gb < min_free_disk_gb:
            warnings.append(f"Low disk space: {free_gb:.2f} GB free (< {min_free_disk_gb:.1f} GB recommended).")
            ok = False
    except OSError as exc:
        warnings.append(f"Could not measure free disk space: {exc}")

    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        try:
            for line in meminfo.read_text(encoding="utf-8").splitlines():
                if line.startswith("MemAvailable:"):
                    kb = int(line.split()[1])
                    avail_gb = kb / (1024 ** 2)
                    if avail_gb < min_ram_gb:
                        warnings.append(
                            f"Low available RAM: {avail_gb:.2f} GB available (< {min_ram_gb:.1f} GB recommended for Q4_K_M)."
                        )
                    break
        except Exception:
            pass
    return ok, warnings


def validate_chat_completion_payload(parsed_path: str, req_json: dict[str, Any]) -> tuple[bool, str]:
    """Validate basic JSON schema for `/v1/chat/completions` and `/completion` requests."""
    if parsed_path == "/v1/chat/completions":
        messages = req_json.get("messages")
        if not isinstance(messages, list) or len(messages) == 0:
            return False, "'messages' must be a non-empty array of {role, content} objects."
        for idx, msg in enumerate(messages):
            if not isinstance(msg, dict):
                return False, f"messages[{idx}] must be an object."
            role = msg.get("role")
            content = msg.get("content")
            if not isinstance(role, str) or role not in ("system", "user", "assistant", "tool"):
                return False, f"messages[{idx}].role must be one of system/user/assistant/tool."
            if not isinstance(content, str):
                return False, f"messages[{idx}].content must be a string."
        return True, "OK"

    if parsed_path == "/completion":
        prompt = req_json.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            return False, "'prompt' must be a non-empty string."
        return True, "OK"

    return False, f"Unsupported endpoint: {parsed_path}"


def resolve_model_selection(model_arg: str, model_dir: Path) -> tuple[dict[str, str], Path]:
    """Resolve `--model` argument as either a verified model key, verified filename, or explicit file path."""
    cleaned = model_arg.strip()
    lower_key = cleaned.lower()

    if lower_key in UNVERIFIED_MODEL_ALIASES:
        raise ValueError(UNVERIFIED_MODEL_ALIASES[lower_key])

    # 1. Exact model key match (e.g. 'qwen2.5-3b')
    if lower_key in RECOMMENDED_CLOUD_MODELS:
        meta = RECOMMENDED_CLOUD_MODELS[lower_key]
        return meta, (model_dir / meta["filename"]).resolve()

    # 2. Match by canonical filename
    for key, meta in RECOMMENDED_CLOUD_MODELS.items():
        if meta["filename"].lower() == lower_key:
            return meta, (model_dir / meta["filename"]).resolve()

    # 3. Direct file path
    candidate_path = Path(cleaned)
    if not candidate_path.is_absolute() and not candidate_path.exists():
        in_model_dir = model_dir / candidate_path.name
        if in_model_dir.exists():
            candidate_path = in_model_dir
    resolved_path = candidate_path.resolve()
    custom_meta = {
        "key": resolved_path.stem,
        "name": f"Custom GGUF ({resolved_path.name})",
        "filename": resolved_path.name,
        "url": "",
        "est_ram_gb": "Custom",
        "min_size_bytes": "16",
        "license": "Custom",
        "sha256": "",
    }
    return custom_meta, resolved_path


def download_model_atomically(
    meta: dict[str, str],
    dest_path: Path,
    force: bool = False,
    timeout_s: float = 120.0,
    expected_sha256: str = "",
) -> Path:
    """Download a GGUF model atomically to `<dest_path>.part`, validate its GGUF header (and optional SHA-256), and rename."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    sha_to_check = expected_sha256.strip() or meta.get("sha256", "").strip()
    if dest_path.is_file() and not force:
        min_bytes = int(meta.get("min_size_bytes", "16") or "16")
        valid, reason = validate_gguf_file(
            dest_path,
            check_min_size=(min_bytes > 16),
            min_size_bytes=min_bytes,
            expected_sha256=sha_to_check,
        )
        if valid:
            print(f"[*] Existing GGUF verified: {dest_path} ({dest_path.stat().st_size / (1024 * 1024):.1f} MB)")
            return dest_path
        print(f"[!] Existing model file failed validation ({reason}); re-downloading...")

    url = meta.get("url", "").strip()
    if not url:
        raise RuntimeError(
            f"Cannot download custom model '{dest_path.name}' automatically because no download URL is registered."
        )

    part_path = dest_path.with_suffix(dest_path.suffix + ".part")
    if part_path.exists():
        try:
            part_path.unlink()
        except OSError:
            pass

    print(f"[*] Downloading {meta['name']}")
    print(f"    URL : {url}")
    print(f"    Dest: {dest_path}")

    req = urllib.request.Request(url, headers={"User-Agent": "LAX-Cloud-Setup/2.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            content_length_hdr = resp.headers.get("Content-Length")
            expected_bytes = int(content_length_hdr) if (content_length_hdr and content_length_hdr.isdigit()) else 0
            bytes_written = 0
            last_report = time.monotonic()

            with part_path.open("wb") as out_fp:
                while True:
                    chunk = resp.read(1024 * 1024)  # 1 MB chunks
                    if not chunk:
                        break
                    out_fp.write(chunk)
                    bytes_written += len(chunk)
                    now = time.monotonic()
                    if now - last_report >= 2.0:
                        if expected_bytes > 0:
                            pct = (bytes_written / expected_bytes) * 100.0
                            print(
                                f"    Downloaded {bytes_written / (1024 * 1024):.1f} / "
                                f"{expected_bytes / (1024 * 1024):.1f} MB ({pct:.1f}%)",
                                flush=True,
                            )
                        else:
                            print(f"    Downloaded {bytes_written / (1024 * 1024):.1f} MB...", flush=True)
                        last_report = now

            if expected_bytes > 0 and bytes_written != expected_bytes:
                raise RuntimeError(
                    f"Incomplete download: received {bytes_written} bytes, expected {expected_bytes} bytes."
                )

        min_bytes = int(meta.get("min_size_bytes", "16") or "16")
        valid, reason = validate_gguf_file(
            part_path,
            check_min_size=(min_bytes > 16),
            min_size_bytes=min_bytes,
            expected_sha256=sha_to_check,
        )
        if not valid:
            raise RuntimeError(f"Downloaded file failed GGUF integrity check: {reason}")

        part_path.replace(dest_path)
        print(f"[+] Download complete and verified: {dest_path} ({dest_path.stat().st_size / (1024 * 1024):.1f} MB)")
        return dest_path
    except Exception:
        if part_path.exists():
            try:
                part_path.unlink()
            except OSError:
                pass
        raise


def wait_for_internal_llama_ready(
    internal_host: str,
    internal_port: int,
    proc: subprocess.Popen[bytes] | None,
    timeout_s: float = 90.0,
) -> bool:
    """Poll internal llama-server `/health` endpoint until HTTP 200 OK or process failure."""
    deadline = time.monotonic() + timeout_s
    health_url = f"http://{internal_host}:{internal_port}/health"
    while time.monotonic() < deadline:
        if proc is not None and proc.poll() is not None:
            return False
        try:
            req = urllib.request.Request(health_url, method="GET")
            with urllib.request.urlopen(req, timeout=1.5) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(0.25)
    return False


class AuthenticatedLlamaGatewayHandler(BaseHTTPRequestHandler):
    """Reverse-proxy HTTP handler that validates Bearer token auth and streams from local llama-server."""

    internal_host: str = "127.0.0.1"
    internal_port: int = 18080
    expected_api_key: str = ""
    served_model_name: str = "qwen2.5-3b-instruct-q4_k_m.gguf"
    upstream_timeout_s: float = 60.0

    # Ensure HTTP/1.1 keep-alive / streaming compatibility
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:
        """Log gateway requests without ever printing Authorization headers or bearer tokens."""
        sys.stderr.write(f"[LAX-Cloud-Gateway] {self.address_string()} - {format % args}\n")

    def _send_json_response(self, status_code: int, payload: dict[str, Any]) -> None:
        raw = json.dumps(payload).encode("utf-8")
        try:
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _check_auth(self) -> bool:
        """Constant-time Bearer token check; never logs token contents."""
        if not self.expected_api_key:
            self._send_json_response(500, {"error": "Server LAX_CLOUD_API_KEY not configured."})
            return False
        auth_header = self.headers.get("Authorization", "")
        if not auth_header.startswith("Bearer "):
            self._send_json_response(401, {"error": "Unauthorized: missing Bearer token."})
            return False
        provided = auth_header[7:].strip()
        if not provided or not hmac.compare_digest(provided, self.expected_api_key):
            self._send_json_response(401, {"error": "Unauthorized: invalid Bearer token."})
            return False
        return True

    def do_GET(self) -> None:
        if not self._check_auth():
            return

        parsed_path = urllib.parse.urlsplit(self.path).path
        if parsed_path not in ("/health", "/v1/models"):
            self._send_json_response(404, {"error": f"Endpoint not found: {parsed_path}"})
            return

        conn: http.client.HTTPConnection | None = None
        try:
            conn = http.client.HTTPConnection(self.internal_host, self.internal_port, timeout=10.0)
            conn.request("GET", self.path, headers={"Accept": "application/json"})
            upstream = conn.getresponse()
            body = upstream.read()

            if parsed_path == "/health" and upstream.status == 200:
                payload = {
                    "status": "ok",
                    "model": self.served_model_name,
                    "upstream_status": upstream.status,
                }
                self._send_json_response(200, payload)
                return

            self.send_response(upstream.status)
            self.send_header("Content-Type", upstream.getheader("Content-Type", "application/json"))
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as exc:
            self._send_json_response(502, {"error": f"Upstream llama-server unreachable: {exc}"})
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass

    def do_POST(self) -> None:
        if not self._check_auth():
            return

        parsed_path = urllib.parse.urlsplit(self.path).path
        if parsed_path not in ("/v1/chat/completions", "/completion"):
            self._send_json_response(404, {"error": f"POST endpoint not supported: {parsed_path}"})
            return

        raw_content_length = self.headers.get("Content-Length")
        if raw_content_length is None:
            self._send_json_response(400, {"error": "Missing Content-Length header."})
            return

        try:
            content_length = int(raw_content_length.strip())
            if content_length <= 0:
                raise ValueError("Content-Length must be positive")
        except ValueError:
            self._send_json_response(400, {"error": "Invalid Content-Length header."})
            return

        if content_length > MAX_REQUEST_BODY_BYTES:
            self._send_json_response(
                413,
                {"error": f"Payload too large ({content_length} bytes > {MAX_REQUEST_BODY_BYTES} bytes limit)."},
            )
            return

        try:
            body = self.rfile.read(content_length)
            req_json = json.loads(body.decode("utf-8"))
            if not isinstance(req_json, dict):
                raise ValueError("JSON root must be an object.")
        except Exception as exc:
            self._send_json_response(400, {"error": f"Malformed JSON request body: {exc}"})
            return

        valid_schema, schema_err = validate_chat_completion_payload(parsed_path, req_json)
        if not valid_schema:
            self._send_json_response(400, {"error": f"Invalid request schema: {schema_err}"})
            return

        is_stream = bool(req_json.get("stream", False))

        conn: http.client.HTTPConnection | None = None
        try:
            conn = http.client.HTTPConnection(
                self.internal_host,
                self.internal_port,
                timeout=self.upstream_timeout_s,
            )
            conn.request(
                "POST",
                self.path,
                body=body,
                headers={
                    "Content-Type": "application/json",
                    "Content-Length": str(len(body)),
                },
            )
            upstream = conn.getresponse()

            if is_stream and upstream.status == 200:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()

                while True:
                    line = upstream.fp.readline()
                    if not line:
                        break
                    self.wfile.write(line)
                    self.wfile.flush()
            else:
                resp_body = upstream.read()
                self.send_response(upstream.status)
                self.send_header("Content-Type", upstream.getheader("Content-Type", "application/json"))
                self.send_header("Content-Length", str(len(resp_body)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(resp_body)
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            # Client disconnected early (e.g., barge-in cancellation on laptop)
            pass
        except TimeoutError as exc:
            self._send_json_response(504, {"error": f"Upstream llama-server timed out: {exc}"})
        except Exception as exc:
            self._send_json_response(502, {"error": f"Upstream llama-server error: {exc}"})
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass


def print_model_recommendations() -> None:
    """Print supported InstaBox cloud GGUF models and hardware footprints."""
    print("\n" + "=" * 86)
    print("LAX CLOUD LLM RECOMMENDATIONS (FOR INSTABOX 4 vCPU / 8 GB RAM)")
    print("=" * 86)
    for key, info in RECOMMENDED_CLOUD_MODELS.items():
        print(f"Key        : {key}")
        print(f"Model      : {info['name']}")
        print(f"Filename   : {info['filename']}")
        print(f"RAM Usage  : {info['est_ram_gb']}")
        print(f"Download   : {info['url']}")
        print("-" * 86)


def find_llama_server_binary(requested_bin: str) -> Path | None:
    """Resolve the llama-server executable from an explicit path or system PATH."""
    candidate = Path(requested_bin)
    if candidate.is_file():
        return candidate.resolve()
    which_match = shutil.which(requested_bin)
    if which_match:
        return Path(which_match).resolve()
    return None


def build_arg_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser with all documented flags."""
    parser = argparse.ArgumentParser(
        description="Deploy Qwen2.5-3B or Granite-3.3-2B on InstaBox with Bearer token authentication."
    )
    parser.add_argument(
        "--list-models",
        action="store_true",
        help="Show recommended cloud GGUF models and download URLs for 4 vCPU / 8 GB RAM.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="qwen2.5-3b",
        help=(
            "Model identifier ('qwen2.5-3b', 'granite-3.3-2b', 'granite-4.2-3b') "
            "or path to a .gguf file (default: qwen2.5-3b)."
        ),
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path("models/cloud"),
        help="Directory to store/load cloud GGUF model files (default: models/cloud).",
    )
    parser.add_argument(
        "--download-only",
        action="store_true",
        help="Download and verify the selected GGUF model in --model-dir, then exit without starting the server.",
    )
    parser.add_argument(
        "--auto-download",
        action="store_true",
        help="Automatically download the GGUF model if it is not present in --model-dir before starting.",
    )
    parser.add_argument(
        "--llama-bin",
        "--llama-server",
        dest="llama_bin",
        type=str,
        default="./llama-server",
        help="Path to llama-server binary on InstaBox (default: ./llama-server).",
    )
    parser.add_argument(
        "--public-host",
        type=str,
        default="0.0.0.0",
        help="Public bind address for the authenticated gateway (default: 0.0.0.0).",
    )
    parser.add_argument(
        "--public-port",
        type=int,
        default=8443,
        help="Public bind port for the authenticated gateway (default: 8443).",
    )
    parser.add_argument(
        "--internal-port",
        type=int,
        default=18080,
        help="Internal loopback port for llama-server (default: 18080).",
    )
    parser.add_argument(
        "--ctx-size",
        type=int,
        default=4096,
        help="Context window size in tokens (default: 4096).",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=4,
        help="Number of CPU threads for 4-vCPU InstaBox (default: 4).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=512,
        help="Prompt processing batch size (default: 512).",
    )
    parser.add_argument(
        "--startup-timeout",
        type=float,
        default=90.0,
        help="Seconds to wait for internal llama-server /health readiness (default: 90.0).",
    )
    parser.add_argument(
        "--tls-cert",
        type=Path,
        default=None,
        help="Path to PEM TLS certificate for HTTPS termination on the gateway.",
    )
    parser.add_argument(
        "--tls-key",
        type=Path,
        default=None,
        help="Path to PEM TLS private key paired with --tls-cert.",
    )
    parser.add_argument(
        "--allow-http-behind-proxy",
        action="store_true",
        help="Allow plain HTTP binding on a non-loopback host when terminating TLS at Caddy/Nginx/Cloudflare Tunnel.",
    )
    return parser


def terminate_process_cleanly(proc: subprocess.Popen[bytes] | None) -> None:
    """Terminate a child process cleanly with 5-second timeout before SIGKILL."""
    if proc is None or proc.poll() is not None:
        return
    try:
        proc.terminate()
        proc.wait(timeout=5.0)
    except subprocess.TimeoutExpired:
        try:
            proc.kill()
            proc.wait(timeout=2.0)
        except Exception:
            pass
    except Exception:
        pass


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.list_models:
        print_model_recommendations()
        return 0

    model_dir: Path = args.model_dir.resolve()
    model_meta, model_path = resolve_model_selection(args.model, model_dir)

    if args.download_only:
        try:
            download_model_atomically(model_meta, model_path)
            return 0
        except Exception as exc:
            print(f"[ERROR] Failed to download model '{args.model}': {exc}", file=sys.stderr)
            return 1

    api_key = os.environ.get("LAX_CLOUD_API_KEY", "").strip()
    if not api_key or len(api_key) < 16:
        print(
            "[ERROR] Please set a strong LAX_CLOUD_API_KEY environment variable (at least 16 characters).",
            file=sys.stderr,
        )
        return 1

    if not model_path.is_file():
        if args.auto_download and model_meta.get("url"):
            try:
                download_model_atomically(model_meta, model_path)
            except Exception as exc:
                print(f"[ERROR] Auto-download failed: {exc}", file=sys.stderr)
                return 1
        else:
            print(
                f"[ERROR] GGUF model not found at {model_path}.\n"
                f"Run with --download-only first or pass --auto-download (or --list-models to see download URLs).",
                file=sys.stderr,
            )
            return 1

    res_ok, res_warnings = check_system_resources(model_dir)
    for w in res_warnings:
        print(f"[WARNING] {w}", file=sys.stderr)
    if not res_ok and not model_path.is_file():
        print("[ERROR] Insufficient free disk space for cloud model download.", file=sys.stderr)
        return 1

    min_bytes = int(model_meta.get("min_size_bytes", "16") or "16")
    valid_gguf, reason = validate_gguf_file(
        model_path,
        check_min_size=(min_bytes > 16),
        min_size_bytes=min_bytes,
        expected_sha256=model_meta.get("sha256", ""),
    )
    if not valid_gguf:
        print(f"[ERROR] Invalid or corrupted GGUF model file ({reason}).", file=sys.stderr)
        return 1

    # Refuse plain HTTP Bearer auth on non-loopback bind unless TLS cert/key OR explicit reverse-proxy flag is provided
    is_loopback_bind = args.public_host.strip().lower() in ("127.0.0.1", "localhost", "::1")
    has_tls = args.tls_cert is not None or args.tls_key is not None
    if has_tls and (args.tls_cert is None or args.tls_key is None):
        print("[ERROR] Both --tls-cert and --tls-key must be provided together.", file=sys.stderr)
        return 1
    if not is_loopback_bind and not has_tls and not args.allow_http_behind_proxy:
        print(
            "[ERROR] Refusing to expose Bearer-authenticated gateway over plain HTTP on non-loopback host "
            f"'{args.public_host}'. Supply --tls-cert/--tls-key, bind to 127.0.0.1, or pass "
            "--allow-http-behind-proxy if terminating TLS at Caddy/Nginx/Cloudflare Tunnel.",
            file=sys.stderr,
        )
        return 1

    llama_bin_path = find_llama_server_binary(args.llama_bin)
    if llama_bin_path is None:
        print(
            f"[ERROR] llama-server binary not found at '{args.llama_bin}'. "
            "Pass --llama-bin /path/to/llama-server.",
            file=sys.stderr,
        )
        return 1

    if args.public_port == args.internal_port:
        print("[ERROR] --public-port and --internal-port must be different ports.", file=sys.stderr)
        return 1

    served_alias = model_meta["filename"]
    cmd = [
        str(llama_bin_path),
        "--model",
        str(model_path),
        "--alias",
        served_alias,
        "--host",
        "127.0.0.1",
        "--port",
        str(args.internal_port),
        "--ctx-size",
        str(args.ctx_size),
        "--threads",
        str(args.threads),
        "--parallel",
        "1",
        "--batch-size",
        str(args.batch_size),
        "--n-gpu-layers",
        "0",
    ]

    log_dir = Path("data/logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    llama_log_path = log_dir / "cloud_llama_server.log"
    llama_log_fp = llama_log_path.open("ab")

    print(f"[*] Starting internal llama-server on 127.0.0.1:{args.internal_port} (model={served_alias})...")
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=llama_log_fp)

    try:
        if not wait_for_internal_llama_ready(
            internal_host="127.0.0.1",
            internal_port=args.internal_port,
            proc=proc,
            timeout_s=args.startup_timeout,
        ):
            exit_code = proc.poll()
            print(
                f"[ERROR] Internal llama-server failed to become healthy within {args.startup_timeout:.1f}s "
                f"(exit_code={exit_code}). Check {llama_log_path}.",
                file=sys.stderr,
            )
            return 1

        AuthenticatedLlamaGatewayHandler.internal_host = "127.0.0.1"
        AuthenticatedLlamaGatewayHandler.internal_port = args.internal_port
        AuthenticatedLlamaGatewayHandler.expected_api_key = api_key
        AuthenticatedLlamaGatewayHandler.served_model_name = served_alias

        gateway = ThreadingHTTPServer((args.public_host, args.public_port), AuthenticatedLlamaGatewayHandler)
        scheme = "http"
        if args.tls_cert is not None and args.tls_key is not None:
            tls_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            tls_ctx.minimum_version = ssl.TLSVersion.TLSv1_2
            tls_ctx.load_cert_chain(certfile=str(args.tls_cert), keyfile=str(args.tls_key))
            gateway.socket = tls_ctx.wrap_socket(gateway.socket, server_side=True)
            scheme = "https"

        def _handle_signal(signum: int, _frame: Any) -> None:
            print(f"\n[*] Signal {signum} received; shutting down gateway and llama-server...")
            threading.Thread(target=gateway.shutdown, daemon=True).start()

        signal.signal(signal.SIGINT, _handle_signal)
        if hasattr(signal, "SIGTERM"):
            signal.signal(signal.SIGTERM, _handle_signal)

        print(
            f"[+] Internal llama-server is healthy.\n"
            f"[+] LAX Authenticated Cloud Gateway listening on {scheme}://{args.public_host}:{args.public_port}"
        )
        if scheme == "http" and not is_loopback_bind:
            print("    (Running behind explicit --allow-http-behind-proxy; ensure external HTTPS TLS is enforced!)")
        gateway.serve_forever()
    except KeyboardInterrupt:
        print("\n[*] Shutting down LAX Cloud Gateway and internal llama-server...")
    finally:
        terminate_process_cleanly(proc)
        try:
            llama_log_fp.close()
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
