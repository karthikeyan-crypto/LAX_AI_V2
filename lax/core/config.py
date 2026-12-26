"""Configuration loader, local override merger, personalization resolver, and runtime RAM safety monitor using tomllib and psutil."""

from __future__ import annotations

import gc
import os
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    import psutil
except ImportError:
    psutil = None  # type: ignore[assignment]

PLACEHOLDER_TOKENS: frozenset[str] = frozenset(
    {
        "",
        "YOUR_NAME",
        "YOUR_PREFERRED_NAME",
        "YOUR_NICKNAME",
        "YOUR_PREFERRED_NICKNAME",
        "YOUR_GREETING",
        "YOUR_PREFERRED_TERMS",
    }
)


def is_placeholder_value(val: Any) -> bool:
    """Return True if a configuration value is empty or still set to a public template placeholder."""
    if val is None:
        return True
    s = str(val).strip()
    return not s or s.upper() in PLACEHOLDER_TOKENS


def _deep_merge_dict(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge `override` TOML tables into `base` without mutating inputs."""
    merged = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = _deep_merge_dict(merged[k], v)
        else:
            merged[k] = v
    return merged


@dataclass(frozen=True)
class MemoryHealth:
    """Snapshot of LAX process tree and system memory health."""

    lax_rss_mb: float
    system_available_mb: float
    is_warning: bool
    is_critical: bool
    system_total_mb: float = 0.0
    system_used_mb: float = 0.0


class LaxConfig:
    """Thread-safe and process-safe configuration wrapper backed by config.toml with automatic config.local.toml overrides."""

    def __init__(
        self,
        config_path: Path | str = Path("lax/config.toml"),
        local_override_path: Path | str | None = None,
    ) -> None:
        self.config_path: Path = Path(config_path).resolve()
        self.project_root: Path = self.config_path.parent.parent
        if local_override_path is not None:
            self.local_override_path: Path = Path(local_override_path).resolve()
        else:
            self.local_override_path = self.config_path.with_name("config.local.toml")
        self._data: dict[str, Any] = self._load()

    def _load(self) -> dict[str, Any]:
        """Read and parse the base TOML configuration file and merge optional config.local.toml overrides."""
        if not self.config_path.is_file():
            raise FileNotFoundError(f"LAX configuration file missing: {self.config_path}")
        with self.config_path.open("rb") as fp:
            base_data = tomllib.load(fp)

        if self.local_override_path.is_file():
            with self.local_override_path.open("rb") as lfp:
                local_data = tomllib.load(lfp)
            base_data = _deep_merge_dict(base_data, local_data)

        return base_data

    def reload(self) -> None:
        """Reload configuration and local overrides from disk."""
        self._data = self._load()

    def section(self, name: str) -> dict[str, Any]:
        """Return a configuration section dictionary."""
        sec = self._data.get(name)
        if not isinstance(sec, dict):
            return {}
        return dict(sec)

    def get(self, section: str, key: str, default: Any = None) -> Any:
        """Return a specific setting value from a section."""
        return self._data.get(section, {}).get(key, default)

    def resolve_path(self, relative_or_abs: str | Path) -> Path:
        """Resolve a configured path relative to the workspace root using pathlib."""
        p = Path(relative_or_abs)
        if p.is_absolute():
            return p
        return (self.project_root / p).resolve()

    def get_owner_name(self, default: str = "User") -> str:
        """Return the configured owner name, falling back to a neutral default if still a placeholder."""
        candidates = (
            self.get("personalization", "preferred_name"),
            self.get("user", "preferred_name"),
            self.get("personalization", "owner_name"),
            self.get("user", "owner_name"),
            self.get("app", "owner_label"),
        )
        for c in candidates:
            if not is_placeholder_value(c):
                return str(c).strip()
        return default

    def get_preferred_nickname(self, default: str = "") -> str:
        """Return the configured preferred nickname, or fallback to owner name / default if unset."""
        candidates = (
            self.get("personalization", "preferred_nickname"),
            self.get("user", "preferred_nickname"),
            self.get("personalization", "nickname"),
            self.get("user", "nickname"),
        )
        for nick in candidates:
            if not is_placeholder_value(nick):
                return str(nick).strip()
        return self.get_owner_name(default=default or "User")

    def get_terms_of_address(self) -> list[str]:
        """Return configured terms of address, filtering out public template placeholders."""
        for section_name in ("personalization", "user"):
            raw_terms = self.get(section_name, "terms_of_address", [])
            if isinstance(raw_terms, str):
                raw_list = [t.strip() for t in raw_terms.split(",") if t.strip()]
            elif isinstance(raw_terms, list):
                raw_list = [str(t).strip() for t in raw_terms if str(t).strip()]
            else:
                raw_list = []
            valid = [t for t in raw_list if not is_placeholder_value(t)]
            if valid:
                return valid
        return ["friend"]

    def get_primary_term_of_address(self, default: str = "friend") -> str:
        """Return the primary term of address or a warm neutral default."""
        terms = self.get_terms_of_address()
        return terms[0] if terms else default

    def get_custom_greeting(self) -> str:
        """Return the user's custom welcome greeting if configured, or empty string if still a placeholder."""
        candidates = (
            self.get("personalization", "custom_greeting"),
            self.get("user", "custom_greeting"),
            self.get("personalization", "greeting"),
            self.get("user", "greeting"),
        )
        for raw in candidates:
            if not is_placeholder_value(raw):
                return str(raw).strip()
        return ""

    def check_memory_health(self, root_pid: int | None = None) -> MemoryHealth:
        """Measure total LAX process tree RSS across all 4 processes + llama-server and system free RAM."""
        if psutil is None:
            return MemoryHealth(
                lax_rss_mb=0.0,
                system_available_mb=0.0,
                is_warning=False,
                is_critical=False,
            )

        target_proc = psutil.Process(root_pid) if root_pid is not None else psutil.Process(os.getpid())
        try:
            parent = target_proc.parent()
            if root_pid is None and parent is not None and "python" in parent.name().lower():
                target_proc = parent
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass

        rss_bytes: int = 0
        seen_pids: set[int] = set()
        try:
            rss_bytes += target_proc.memory_info().rss
            seen_pids.add(target_proc.pid)
            for child in target_proc.children(recursive=True):
                if child.pid in seen_pids:
                    continue
                seen_pids.add(child.pid)
                try:
                    rss_bytes += child.memory_info().rss
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass

        rss_mb: float = rss_bytes / (1024 * 1024)
        vm = psutil.virtual_memory()
        total_mb: float = vm.total / (1024 * 1024)
        avail_mb: float = vm.available / (1024 * 1024)
        used_mb: float = max(0.0, total_mb - avail_mb)

        warn_mb: float = float(self.get("app", "ram_warning_mb", 1280))
        limit_mb: float = float(self.get("app", "ram_limit_mb", 1480))
        warn_free_mb: float = float(self.get("app", "ram_warning_free_mb", 350))
        crit_free_mb: float = float(self.get("app", "ram_critical_free_mb", 200))

        is_warning: bool = rss_mb >= warn_mb or avail_mb < warn_free_mb
        is_critical: bool = rss_mb >= limit_mb or avail_mb < crit_free_mb

        if is_warning:
            gc.collect()

        return MemoryHealth(
            lax_rss_mb=round(rss_mb, 1),
            system_available_mb=round(avail_mb, 1),
            is_warning=is_warning,
            is_critical=is_critical,
            system_total_mb=round(total_mb, 1),
            system_used_mb=round(used_mb, 1),
        )
