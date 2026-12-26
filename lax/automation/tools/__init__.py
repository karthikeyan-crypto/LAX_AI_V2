"""Approved Windows automation tools using pycaw, os.startfile, subprocess, webbrowser, pathlib, and pyautogui (last resort).

Includes:
- Strict workspace and user-folder path boundary validation (`validate_safe_path`).
- Exact hostname-boundary URL validation and SSRF/private-network redirect blocking (`validate_allowlisted_url`).
- Active tool subprocess registry (`terminate_active_tool_subprocesses`) for honest emergency-stop termination.
- Targeted process termination with `psutil.wait_procs` verification.
"""

from __future__ import annotations

import ipaddress
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import webbrowser
from pathlib import Path
from typing import Any

_SUBPROCESS_LOCK = threading.Lock()
_ACTIVE_TOOL_SUBPROCESSES: set[subprocess.Popen[Any]] = set()


def _run_interruptible_subprocess(
    cmd: list[str],
    cwd: str,
    timeout_s: float = 20.0,
) -> subprocess.CompletedProcess[str]:
    """Run a child process while tracking it in `_ACTIVE_TOOL_SUBPROCESSES` so emergency stop can terminate it."""
    proc = subprocess.Popen(
        cmd,
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    with _SUBPROCESS_LOCK:
        _ACTIVE_TOOL_SUBPROCESSES.add(proc)
    try:
        stdout_str, stderr_str = proc.communicate(timeout=timeout_s)
        return subprocess.CompletedProcess(
            args=cmd,
            returncode=proc.returncode if proc.returncode is not None else -1,
            stdout=stdout_str or "",
            stderr=stderr_str or "",
        )
    except subprocess.TimeoutExpired:
        proc.terminate()
        try:
            proc.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            proc.kill()
        raise
    finally:
        with _SUBPROCESS_LOCK:
            _ACTIVE_TOOL_SUBPROCESSES.discard(proc)


def terminate_active_tool_subprocesses() -> tuple[int, int]:
    """Terminate all active tool subprocesses and return `(terminated_count, still_running_count)`."""
    with _SUBPROCESS_LOCK:
        active = list(_ACTIVE_TOOL_SUBPROCESSES)

    terminated = 0
    still_running = 0
    for proc in active:
        if proc.poll() is not None:
            continue
        try:
            proc.terminate()
            try:
                proc.wait(timeout=1.5)
            except subprocess.TimeoutExpired:
                proc.kill()
                try:
                    proc.wait(timeout=1.0)
                except subprocess.TimeoutExpired:
                    pass
        except Exception:
            pass

        if proc.poll() is not None:
            terminated += 1
        else:
            still_running += 1
    return terminated, still_running


def _get_pycaw_volume_interface() -> Any:
    """Initialize COM on the calling worker thread and acquire pycaw IAudioEndpointVolume."""
    try:
        import comtypes  # type: ignore[import-not-found]

        comtypes.CoInitialize()
    except Exception:
        pass

    from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume  # type: ignore[import-not-found]

    devices = AudioUtilities.GetSpeakers()
    if hasattr(devices, "EndpointVolume") and devices.EndpointVolume is not None:
        return devices.EndpointVolume

    from comtypes import CLSCTX_ALL  # type: ignore[import-not-found]

    interface = devices.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
    return interface.QueryInterface(IAudioEndpointVolume)


def set_windows_volume(level_percent: int) -> tuple[bool, str]:
    """Set master speaker volume on Windows (0 to 100%) using pycaw."""
    clamped = max(0, min(100, int(level_percent)))
    try:
        volume = _get_pycaw_volume_interface()
        scalar = clamped / 100.0
        volume.SetMasterVolumeLevelScalar(scalar, None)
        return True, f"I set your Windows volume to {clamped} percent."
    except Exception as exc:
        return False, f"I couldn't adjust the Windows volume right now ({exc})."


def adjust_windows_volume(delta_percent: int) -> tuple[bool, str]:
    """Increase or decrease Windows master volume by a percentage-point delta."""
    try:
        volume = _get_pycaw_volume_interface()
        current = int(round(float(volume.GetMasterVolumeLevelScalar()) * 100))
        updated = max(0, min(100, current + int(delta_percent)))
        volume.SetMasterVolumeLevelScalar(updated / 100.0, None)
        direction = "increased" if updated >= current else "decreased"
        return True, f"I {direction} your Windows volume to {updated} percent."
    except Exception as exc:
        return False, f"I couldn't adjust the Windows volume right now ({exc})."


def mute_windows_volume(mute: bool = True) -> tuple[bool, str]:
    """Mute or unmute Windows master audio using pycaw."""
    try:
        volume = _get_pycaw_volume_interface()
        volume.SetMute(1 if mute else 0, None)
        state_word = "muted" if mute else "unmuted"
        return True, f"Okay, I {state_word} your system audio."
    except Exception as exc:
        return False, f"I couldn't change the mute state via pycaw ({exc})."


def open_allowlisted_application(app_key: str, allowlist: dict[str, Any]) -> tuple[bool, str]:
    """Open an application strictly from allowlist.json using os.startfile on Windows."""
    apps = allowlist.get("applications", {})
    entry = apps.get(app_key.lower())
    if not entry:
        return False, f"Sorry, '{app_key}' isn't in my approved application allowlist."

    target: str = str(entry["target"])
    try:
        if sys.platform == "win32" and hasattr(os, "startfile"):
            os.startfile(target)  # type: ignore[attr-defined]
        else:
            subprocess.Popen([target])
        return True, f"Opening {entry.get('description', app_key)} for you now!"
    except Exception as exc:
        return False, f"I tried to open {app_key}, but Windows returned an error: {exc}"


def open_allowlisted_website(site_key: str, allowlist: dict[str, Any]) -> tuple[bool, str]:
    """Open an approved website URL from allowlist.json using webbrowser."""
    sites = allowlist.get("websites", {})
    entry = sites.get(site_key.lower())
    if not entry:
        return False, f"That site ('{site_key}') isn't in my approved website allowlist."

    url: str = str(entry["url"])
    try:
        webbrowser.open(url, new=2)
        return True, f"I opened {entry.get('description', site_key)} in your browser."
    except Exception as exc:
        return False, f"I couldn't open the browser for {site_key}: {exc}"


def _resolve_search_directories(roots: list[str]) -> list[Path]:
    """Resolve user folders including Windows OneDrive-redirected Documents/Desktop directories."""
    home = Path.home()
    candidate_bases: list[Path] = [home]
    for env_key in ("OneDriveConsumer", "OneDrive", "OneDriveCommercial"):
        env_val = os.environ.get(env_key)
        if env_val:
            od_path = Path(env_val)
            if od_path.is_dir() and od_path not in candidate_bases:
                candidate_bases.append(od_path)

    resolved: list[Path] = []
    seen: set[Path] = set()
    for base in candidate_bases:
        for folder_name in roots:
            target = (base / folder_name).resolve()
            if target.is_dir() and target not in seen:
                seen.add(target)
                resolved.append(target)
    return resolved


def search_local_files(
    query: str,
    allowlist: dict[str, Any],
    max_results: int = 5,
    timeout_s: float = 2.0,
    max_visited_files: int = 2500,
) -> tuple[bool, str]:
    """Search local files inside allowlisted user folders (including OneDrive redirection) with a strict deadline."""
    cleaned_q = query.strip().lower()
    if not cleaned_q:
        return False, "Tell me the name of the file you want me to search for."

    roots: list[str] = allowlist.get("search_roots", ["Documents", "Desktop", "Downloads"])
    search_dirs = _resolve_search_directories(roots)
    matches: list[Path] = []
    deadline: float = time.monotonic() + float(timeout_s)
    visited_files: int = 0
    limit_reached: bool = False
    skip_dirs = {".git", "node_modules", ".venv", "venv", "__pycache__", "AppData"}

    for root_dir in search_dirs:
        try:
            for dirpath, dirnames, filenames in os.walk(root_dir):
                dirnames[:] = [d for d in dirnames if d not in skip_dirs and not d.startswith(".")]
                if time.monotonic() >= deadline or visited_files >= max_visited_files:
                    limit_reached = True
                    break
                for fname in filenames:
                    visited_files += 1
                    if cleaned_q in fname.lower():
                        matches.append(Path(dirpath) / fname)
                        if len(matches) >= max_results:
                            break
                    if visited_files >= max_visited_files or time.monotonic() >= deadline:
                        limit_reached = True
                        break
                if len(matches) >= max_results or limit_reached:
                    break
        except PermissionError:
            continue
        if len(matches) >= max_results or limit_reached:
            break

    if not matches:
        if limit_reached:
            return (
                True,
                f"I searched the first {visited_files:,} files before hitting the time/file safety limit and didn't find '{query}' yet.",
            )
        return True, f"I searched your allowed folders, but I didn't find any file matching '{query}'."

    formatted = ", ".join(m.name for m in matches)
    return True, f"I found {len(matches)} matching file(s): {formatted}."


def run_allowlisted_script(script_key: str, allowlist: dict[str, Any], project_root: Path) -> tuple[bool, str]:
    """Run an approved Python script from allowlist.json using an interruptible tracked subprocess."""
    scripts = allowlist.get("scripts", {})
    entry = scripts.get(script_key.lower())
    if not entry:
        return False, f"The script '{script_key}' is not on my approved script allowlist."

    script_path = (project_root / str(entry["path"])).resolve()
    if not script_path.is_file():
        return False, f"Approved script file not found at {script_path}."

    extra_args: list[str] = [str(a) for a in entry.get("args", [])]
    try:
        proc = _run_interruptible_subprocess(
            [sys.executable, str(script_path), *extra_args],
            cwd=str(project_root),
            timeout_s=20.0,
        )
        if proc.returncode == 0:
            return True, f"I ran the approved script '{script_key}' successfully."
        return False, f"The script '{script_key}' exited with code {proc.returncode}."
    except Exception as exc:
        return False, f"Failed running approved script '{script_key}': {exc}"


def perform_desktop_action(action_name: str, allowlist: dict[str, Any], save_dir: Path) -> tuple[bool, str]:
    """Perform basic desktop action; uses PyAutoGUI strictly as a last resort when no OS API suffices."""
    allowed_actions: list[str] = allowlist.get("desktop_actions", [])
    if action_name not in allowed_actions:
        return False, f"Desktop action '{action_name}' is not in my allowlist."

    try:
        import pyautogui  # type: ignore[import-not-found]

        pyautogui.FAILSAFE = True
        if action_name == "minimize_all_windows":
            pyautogui.hotkey("win", "d")
            return True, "I toggled your desktop view."
        if action_name == "maximize_active_window":
            pyautogui.hotkey("win", "up")
            return True, "I maximized the active window."
        if action_name == "minimize_active_window":
            pyautogui.hotkey("win", "down")
            return True, "I minimized the active window."
        if action_name == "switch_window":
            pyautogui.hotkey("alt", "tab")
            return True, "I switched to your previous window."
        if action_name == "take_screenshot":
            save_dir.mkdir(parents=True, exist_ok=True)
            out_file = save_dir / f"lax_screenshot_{int(time.time())}.png"
            img = pyautogui.screenshot()
            img.save(str(out_file))
            return True, f"I saved a screenshot to {out_file.name}."
    except Exception as exc:
        return False, f"I couldn't complete that desktop action ({exc})."

    return False, "Unknown desktop action."


def get_allowed_root_paths(allowlist: dict[str, Any], project_root: Path) -> list[Path]:
    """Return all resolved directory roots that LAX is authorized to access."""
    roots: list[Path] = [project_root.resolve()]
    search_roots = allowlist.get("search_roots", ["Documents", "Desktop", "Downloads"])
    for r in _resolve_search_directories(search_roots):
        if r not in roots:
            roots.append(r)
    return roots


def validate_safe_path(
    raw_path: str | Path,
    allowlist: dict[str, Any],
    project_root: Path,
    must_exist: bool = False,
    check_extension: bool = False,
) -> tuple[bool, Path | None, str]:
    """Validate that a target file or folder path is inside configured boundaries and has no traversal or system access."""
    raw_str = str(raw_path).strip()
    if not raw_str:
        return False, None, "No file or folder path was provided."

    # Reject explicit null bytes or raw parent traversal sequences before resolution
    if "\x00" in raw_str or ".." in Path(raw_str).parts:
        return False, None, f"Blocked unsafe path traversal in '{raw_str}'."

    expanded = Path(raw_str).expanduser()
    if not expanded.is_absolute():
        first_part = expanded.parts[0].lower() if expanded.parts else ""
        user_folders = {p.name.lower(): p for p in _resolve_search_directories(["Documents", "Desktop", "Downloads"])}
        if first_part in user_folders:
            sub_parts = expanded.parts[1:]
            candidate = (
                (user_folders[first_part] / Path(*sub_parts)).resolve() if sub_parts else user_folders[first_part]
            )
        else:
            candidate = (project_root / expanded).resolve()
    else:
        candidate = expanded.resolve()

    allowed_roots = get_allowed_root_paths(allowlist, project_root)
    is_inside = any(candidate == root or root in candidate.parents for root in allowed_roots)
    if not is_inside:
        return (
            False,
            None,
            f"Access denied: '{candidate.name}' is outside your authorized workspace and user folders.",
        )

    # Never allow modifying .git internals or credential files
    forbidden_names = {".env", ".git", "owner_embedding.npy", "id_rsa"}
    if candidate.name.lower() in forbidden_names or ".git" in candidate.parts:
        return False, None, f"Access denied: '{candidate.name}' is a protected configuration or security file."

    if check_extension and candidate.suffix:
        allowed_exts = {
            e.lower() for e in allowlist.get("allowed_file_extensions", [".txt", ".md", ".py", ".json", ".toml"])
        }
        if candidate.suffix.lower() not in allowed_exts:
            return False, None, f"File type '{candidate.suffix}' is not in the approved extension allowlist."

    if must_exist and not candidate.exists():
        return False, candidate, f"The path '{candidate.name}' does not exist."

    return True, candidate, "OK"


def check_application_running(app_key: str, allowlist: dict[str, Any]) -> tuple[bool, str]:
    """Check whether an allowlisted application is currently running using psutil."""
    try:
        import psutil  # type: ignore[import-not-found]
    except ImportError:
        return False, "Process inspection requires psutil to be installed."

    apps = allowlist.get("applications", {})
    entry = apps.get(app_key.lower())
    if not entry:
        return False, f"'{app_key}' is not in my application allowlist."

    proc_names = {n.lower() for n in entry.get("process_names", [str(entry.get("target", "")).lower()])}
    running_pids: list[int] = []
    for proc in psutil.process_iter(["pid", "name"]):
        try:
            pname = (proc.info.get("name") or "").lower()
            if pname in proc_names:
                running_pids.append(int(proc.info["pid"]))
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue

    desc = entry.get("description", app_key)
    if running_pids:
        return True, f"Yes, {desc} is currently running ({len(running_pids)} process instance(s))."
    return True, f"No, {desc} is not running right now."


def close_allowlisted_application(app_key: str, allowlist: dict[str, Any]) -> tuple[bool, str]:
    """Gracefully terminate an allowlisted application that has can_close=true and verify process exit."""
    try:
        import psutil  # type: ignore[import-not-found]
    except ImportError:
        return False, "Closing applications requires psutil to be installed."

    apps = allowlist.get("applications", {})
    entry = apps.get(app_key.lower())
    if not entry:
        return False, f"'{app_key}' is not in my application allowlist."
    if not bool(entry.get("can_close", False)):
        return False, f"Closing '{app_key}' is restricted for system stability."

    proc_names = {n.lower() for n in entry.get("process_names", [str(entry.get("target", "")).lower()])}
    matched_procs: list[Any] = []
    for proc in psutil.process_iter(["pid", "name"]):
        try:
            pname = (proc.info.get("name") or "").lower()
            if pname in proc_names:
                proc.terminate()
                matched_procs.append(proc)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue

    desc = entry.get("description", app_key)
    if not matched_procs:
        return True, f"{desc} wasn't running."

    gone, alive = psutil.wait_procs(matched_procs, timeout=3.0)
    if alive:
        return (
            False,
            f"I requested {desc} to close ({len(gone)} terminated), but {len(alive)} process(es) are still running.",
        )
    return True, f"I closed {desc} ({len(gone)} process(es) verified terminated)."


def open_allowlisted_folder(folder_key_or_path: str, allowlist: dict[str, Any], project_root: Path) -> tuple[bool, str]:
    """Open an allowlisted project or user folder in Windows Explorer or VS Code."""
    folders = allowlist.get("folders", {})
    key = folder_key_or_path.strip().lower().replace(" ", "_")
    if key in folders:
        raw_target = str(folders[key]["path"])
        desc = str(folders[key].get("description", key))
    else:
        raw_target = folder_key_or_path
        desc = folder_key_or_path

    ok, target_path, err = validate_safe_path(raw_target, allowlist, project_root, must_exist=True)
    if not ok or target_path is None:
        return False, err

    try:
        if sys.platform == "win32" and hasattr(os, "startfile"):
            os.startfile(str(target_path))  # type: ignore[attr-defined]
        else:
            subprocess.Popen(["xdg-open", str(target_path)])
        return True, f"I opened {desc} ({target_path.name})."
    except Exception as exc:
        return False, f"I couldn't open folder '{target_path.name}': {exc}"


def check_system_health(detail_type: str = "summary") -> tuple[bool, str]:
    """Report CPU usage, RAM usage, available disk space, or top high-resource processes using psutil (with stdlib fallback)."""
    try:
        import psutil  # type: ignore[import-not-found]
    except ImportError:
        psutil = None

    disk = shutil.disk_usage(str(Path.home()))
    free_disk_gb = disk.free / (1024**3)
    mode = detail_type.strip().lower()

    if mode == "disk" or psutil is None:
        return True, f"You have {free_disk_gb:.1f} GB of free disk space remaining."

    cpu_pct = psutil.cpu_percent(interval=0.15)
    vm = psutil.virtual_memory()
    used_gb = vm.used / (1024**3)
    total_gb = vm.total / (1024**3)
    avail_mb = vm.available / (1024**2)

    if mode in ("top_processes", "processes", "high_resource"):
        procs: list[tuple[float, str]] = []
        for p in psutil.process_iter(["name", "memory_info"]):
            try:
                rss_mb = (p.info["memory_info"].rss if p.info.get("memory_info") else 0) / (1024**2)
                name = p.info.get("name") or "unknown"
                if rss_mb > 15.0:
                    procs.append((rss_mb, name))
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        procs.sort(key=lambda x: x[0], reverse=True)
        top_str = ", ".join(f"{name} ({mb:.0f} MB)" for mb, name in procs[:4]) or "none detected"
        return True, f"Your top memory-consuming processes right now are: {top_str}."

    return (
        True,
        f"CPU load is at {cpu_pct:.0f}%, RAM usage is {used_gb:.1f} of {total_gb:.1f} GB ({avail_mb:.0f} MB free), "
        f"and you have {free_disk_gb:.1f} GB of free disk space.",
    )


def create_safe_folder(folder_path: str, allowlist: dict[str, Any], project_root: Path) -> tuple[bool, str]:
    """Create a new folder inside an authorized workspace or user directory."""
    ok, target, err = validate_safe_path(folder_path, allowlist, project_root, must_exist=False)
    if not ok or target is None:
        return False, err
    try:
        target.mkdir(parents=True, exist_ok=True)
        return True, f"I created the folder '{target.name}'."
    except Exception as exc:
        return False, f"I couldn't create folder '{target.name}': {exc}"


def create_or_write_safe_file(
    file_path: str,
    content: str,
    allowlist: dict[str, Any],
    project_root: Path,
    allow_overwrite: bool = False,
) -> tuple[bool, str]:
    """Create a file (or overwrite when explicitly confirmed) inside authorized boundaries."""
    ok, target, err = validate_safe_path(
        file_path, allowlist, project_root, must_exist=False, check_extension=True
    )
    if not ok or target is None:
        return False, err

    if target.exists() and not allow_overwrite:
        return False, f"File '{target.name}' already exists; overwriting requires confirmation."

    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return True, f"I saved {len(content)} characters to '{target.name}'."
    except Exception as exc:
        return False, f"Failed writing to '{target.name}': {exc}"


def read_safe_file(
    file_path: str,
    allowlist: dict[str, Any],
    project_root: Path,
    max_bytes: int = 32768,
) -> tuple[bool, str]:
    """Read a supported text or code file inside authorized boundaries."""
    ok, target, err = validate_safe_path(
        file_path, allowlist, project_root, must_exist=True, check_extension=True
    )
    if not ok or target is None:
        return False, err
    if not target.is_file():
        return False, f"'{target.name}' is not a regular file."
    try:
        raw = target.read_bytes()[:max_bytes]
        text = raw.decode("utf-8", errors="replace").strip()
        preview = text[:600] + ("..." if len(text) > 600 else "")
        return True, f"Contents of '{target.name}' ({len(raw)} bytes): {preview}"
    except Exception as exc:
        return False, f"Could not read '{target.name}': {exc}"


def copy_or_move_safe_file(
    src_path: str,
    dst_path: str,
    allowlist: dict[str, Any],
    project_root: Path,
    move: bool = False,
    allow_overwrite: bool = False,
) -> tuple[bool, str]:
    """Copy or rename/move a file after validating both source and destination boundaries and overwrite safety."""
    ok_s, src, err_s = validate_safe_path(src_path, allowlist, project_root, must_exist=True, check_extension=True)
    if not ok_s or src is None:
        return False, err_s
    ok_d, dst, err_d = validate_safe_path(dst_path, allowlist, project_root, must_exist=False, check_extension=True)
    if not ok_d or dst is None:
        return False, err_d

    if dst.exists() and not allow_overwrite:
        return False, f"Destination file '{dst.name}' already exists; overwriting requires confirmation."

    try:
        dst.parent.mkdir(parents=True, exist_ok=True)
        if move:
            shutil.move(str(src), str(dst))
            return True, f"I moved/renamed '{src.name}' to '{dst.name}'."
        shutil.copy2(str(src), str(dst))
        return True, f"I copied '{src.name}' to '{dst.name}'."
    except Exception as exc:
        return False, f"File operation failed: {exc}"


def inspect_project_workspace(project_root: Path, target_subdir: str = "") -> tuple[bool, str]:
    """Inspect the LAX or active coding workspace structure without heavy background indexers."""
    base = (project_root / target_subdir).resolve() if target_subdir else project_root.resolve()
    if not (base == project_root.resolve() or project_root.resolve() in base.parents) or not base.is_dir():
        return False, "Requested directory is outside the project workspace."

    ignore = {".git", "node_modules", ".venv", "venv", "__pycache__", "dist", "data", "models"}
    entries: list[str] = []
    for item in sorted(base.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower())):
        if item.name in ignore:
            continue
        suffix = "/" if item.is_dir() else ""
        entries.append(f"{item.name}{suffix}")
        if len(entries) >= 25:
            break
    summary = ", ".join(entries) if entries else "empty directory"
    return True, f"Workspace '{base.name}' contains: {summary}."


def run_developer_check(check_type: str, project_root: Path) -> tuple[bool, str]:
    """Run safe, read-only developer checks: unit tests, syntax compilation, or safe git status/diff."""
    mode = check_type.strip().lower()
    try:
        if mode in ("pytest", "test", "tests", "unittest"):
            proc = _run_interruptible_subprocess(
                [sys.executable, "-m", "unittest", "discover", "-s", "lax/tests", "-p", "test_*.py"],
                cwd=str(project_root),
                timeout_s=25.0,
            )
            out = (proc.stdout + "\n" + proc.stderr).strip()
            last_line = out.splitlines()[-1] if out.splitlines() else "completed"
            if proc.returncode == 0:
                return True, f"All unit tests passed ({last_line})."
            return False, f"Unit tests reported failures: {out[-400:]}"

        if mode in ("syntax", "compile", "check_errors"):
            proc = _run_interruptible_subprocess(
                [
                    sys.executable,
                    "-m",
                    "py_compile",
                    "lax/main.py",
                    "lax/brain/llm_client.py",
                    "lax/automation/registry.py",
                ],
                cwd=str(project_root),
                timeout_s=15.0,
            )
            if proc.returncode == 0:
                return True, "Python syntax check passed with zero compilation errors."
            return False, f"Syntax error detected: {proc.stderr.strip()[:350]}"

        if mode in ("git_status", "git_diff", "git_log"):
            git_cmd = (
                ["git", "status", "--short", "--branch"]
                if mode == "git_status"
                else (["git", "diff", "--stat"] if mode == "git_diff" else ["git", "log", "-n", "5", "--oneline"])
            )
            proc = _run_interruptible_subprocess(
                git_cmd,
                cwd=str(project_root),
                timeout_s=10.0,
            )
            if proc.returncode == 0:
                clean_out = proc.stdout.strip().replace("\n", "; ") or "Working tree clean"
                return True, f"Git {mode.replace('git_', '')}: {clean_out[:350]}."
            return False, f"Git check failed: {proc.stderr.strip()[:250]}"
    except Exception as exc:
        return False, f"Developer check '{mode}' failed: {exc}"

    return False, f"Unsupported developer check '{check_type}'."


def apply_approved_file_patch(
    file_path: str,
    target_snippet: str,
    replacement_snippet: str,
    allowlist: dict[str, Any],
    project_root: Path,
) -> tuple[bool, str]:
    """Apply an exact snippet replacement to a workspace file after user confirmation and verify syntax if Python."""
    ok, target, err = validate_safe_path(file_path, allowlist, project_root, must_exist=True, check_extension=True)
    if not ok or target is None:
        return False, err

    try:
        original = target.read_text(encoding="utf-8")
        if not target_snippet or target_snippet not in original:
            return False, f"Target snippet was not found in '{target.name}'; no changes were made."
        updated = original.replace(target_snippet, replacement_snippet, 1)
        target.write_text(updated, encoding="utf-8")

        if target.suffix == ".py":
            proc = _run_interruptible_subprocess(
                [sys.executable, "-m", "py_compile", str(target)],
                cwd=str(project_root),
                timeout_s=10.0,
            )
            if proc.returncode != 0:
                target.write_text(original, encoding="utf-8")
                return False, f"Patch introduced a Python syntax error, so I rolled back '{target.name}'."
        return True, f"I applied the approved fix to '{target.name}' and verified it cleanly."
    except Exception as exc:
        return False, f"Failed applying patch to '{target.name}': {exc}"


def is_private_or_internal_host(hostname: str) -> bool:
    """Return True if `hostname` is localhost, a local domain, or a private/loopback/link-local/reserved IP literal."""
    cleaned = hostname.strip().strip("[]").lower()
    if not cleaned:
        return True
    if cleaned in ("localhost", "localhost.localdomain") or cleaned.endswith((".local", ".internal", ".lan")):
        return True
    try:
        ip = ipaddress.ip_address(cleaned)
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


def validate_allowlisted_url(
    target_url: str,
    allowlist: dict[str, Any],
    allow_explicit_local_entry: bool = False,
) -> tuple[bool, str]:
    """Validate `target_url` using proper URL parsing, exact hostname boundaries, and SSRF protection."""
    raw = target_url.strip()
    if not raw:
        return False, "Empty URL."

    try:
        parsed = urllib.parse.urlparse(raw)
    except Exception as exc:
        return False, f"Malformed URL: {exc}"

    if parsed.scheme not in ("https", "http"):
        return False, f"Unsupported URL scheme '{parsed.scheme}'; only http/https are allowed."

    if parsed.username or parsed.password:
        return False, "URLs containing embedded user credentials are not allowed."

    host = (parsed.hostname or "").lower()
    if not host:
        return False, "URL is missing a valid hostname."

    is_internal = is_private_or_internal_host(host)
    sites: dict[str, Any] = allowlist.get("websites", {})

    for site_key, entry in sites.items():
        allowed_raw = str(entry.get("url", "")).strip()
        if not allowed_raw:
            continue
        ap = urllib.parse.urlparse(allowed_raw)
        allowed_host = (ap.hostname or "").lower()
        if not allowed_host:
            continue

        # Scheme and port must match the allowlisted entry
        if parsed.scheme != ap.scheme:
            continue
        if parsed.port != ap.port:
            continue

        # Exact hostname boundary check (prevents https://github.com.evil.com spoofing!)
        if is_internal:
            if not allow_explicit_local_entry:
                continue
            if host != allowed_host:
                continue
        else:
            if host != allowed_host and not host.endswith("." + allowed_host):
                continue

        # Path boundary check
        allowed_path = ap.path.rstrip("/")
        target_path = parsed.path or "/"
        if allowed_path and not (target_path == allowed_path or target_path.startswith(allowed_path + "/")):
            continue

        return True, f"Matched allowlisted site '{site_key}' ({allowed_host})."

    if is_internal:
        return False, f"Blocked private or internal network address '{host}'."
    return False, f"Hostname '{host}' is not in your approved website allowlist."


class _SafeAllowlistRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Validates every HTTP redirect target against the domain allowlist and blocks SSRF to private networks."""

    def __init__(self, allowlist: dict[str, Any]) -> None:
        super().__init__()
        self.allowlist = allowlist

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        resolved_url = urllib.parse.urljoin(req.full_url, newurl)
        # Never allow any redirect to an internal/private/loopback address (even if local_docs is in allowlist.json)
        ok, reason = validate_allowlisted_url(
            resolved_url,
            self.allowlist,
            allow_explicit_local_entry=False,
        )
        if not ok:
            raise urllib.error.URLError(f"Blocked unsafe HTTP redirect to '{resolved_url}': {reason}")
        return super().redirect_request(req, fp, code, msg, headers, resolved_url)


def lightweight_browser_search_or_extract(
    action: str,
    query_or_url: str,
    allowlist: dict[str, Any],
) -> tuple[bool, str]:
    """Resource-aware browser helper for 4 GB RAM laptops with strict hostname-boundary and redirect SSRF validation."""
    act = action.strip().lower()
    if act == "web_search":
        q = query_or_url.strip()
        if not q:
            return False, "Please provide a search topic."
        encoded = urllib.parse.quote_plus(q)
        url = f"https://duckduckgo.com/?q={encoded}"
        try:
            webbrowser.open(url, new=2)
            return True, f"I opened a web search for '{q}' in your browser."
        except Exception as exc:
            return False, f"I couldn't open the browser search: {exc}"

    if act == "extract_page":
        sites = allowlist.get("websites", {})
        key = query_or_url.strip().lower()
        is_named_local = key == "local_docs" and key in sites
        target_url = str(sites[key]["url"]) if key in sites else query_or_url.strip()

        ok_url, reason = validate_allowlisted_url(
            target_url,
            allowlist,
            allow_explicit_local_entry=is_named_local,
        )
        if not ok_url:
            return False, f"I can only extract web content from domains in your approved website allowlist ({reason})."

        try:
            opener = urllib.request.build_opener(_SafeAllowlistRedirectHandler(allowlist))
            req = urllib.request.Request(
                target_url,
                headers={"User-Agent": "LAX-Desktop-Agent/2.0"},
                method="GET",
            )
            with opener.open(req, timeout=6.0) as resp:
                raw_bytes = resp.read(48000)
                html = raw_bytes.decode("utf-8", errors="replace")

            title_m = re.search(r"<title[^>]*>(.*?)</title>", html, re.I | re.S)
            title = re.sub(r"\s+", " ", title_m.group(1)).strip() if title_m else target_url
            stripped = re.sub(r"<script.*?</script>|<style.*?</style>|<[^>]+>", " ", html, flags=re.I | re.S)
            clean_text = re.sub(r"\s+", " ", stripped).strip()[:320]
            return True, f"Extracted from '{title}': {clean_text}"
        except Exception as exc:
            return False, f"Couldn't extract page content: {exc}"

    return False, f"Unknown browser operation '{action}'."
