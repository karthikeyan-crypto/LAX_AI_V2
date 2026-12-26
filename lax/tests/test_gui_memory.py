from __future__ import annotations

import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from lax.core.config import LaxConfig
from lax.gui.app import LaxDesktopApp


class _TextVariable:
    def __init__(self) -> None:
        self.value = ""

    def set(self, value: str) -> None:
        self.value = value


class _Label:
    def __init__(self) -> None:
        self.options: dict[str, str] = {}

    def configure(self, **options: str) -> None:
        self.options.update(options)


class TestGuiPhysicalMemory(unittest.TestCase):
    def test_health_snapshot_reports_physical_total_used_and_available(self) -> None:
        class FakeProcess:
            pid = 123

            def parent(self) -> None:
                return None

            def memory_info(self) -> SimpleNamespace:
                return SimpleNamespace(rss=150 * 1024 * 1024)

            def children(self, recursive: bool = False) -> list[object]:
                return []

        fake_psutil = SimpleNamespace(
            Process=lambda _pid: FakeProcess(),
            virtual_memory=lambda: SimpleNamespace(
                total=4 * 1024**3,
                available=1 * 1024**3,
            ),
            NoSuchProcess=ProcessLookupError,
            AccessDenied=PermissionError,
        )
        config = LaxConfig(Path("lax/config.toml"), local_override_path=Path("missing.local.toml"))

        with patch("lax.core.config.psutil", fake_psutil):
            health = config.check_memory_health(root_pid=123)

        self.assertEqual(health.system_total_mb, 4096.0)
        self.assertEqual(health.system_used_mb, 3072.0)
        self.assertEqual(health.system_available_mb, 1024.0)
        self.assertEqual(health.lax_rss_mb, 150.0)

    def test_gui_displays_laptop_ram_instead_of_lax_process_rss(self) -> None:
        app = object.__new__(LaxDesktopApp)
        app.ram_text_var = _TextVariable()
        app.ram_label = _Label()

        app._update_ram_status(
            {
                "rss_mb": 150.0,
                "system_total_mb": 4096.0,
                "system_used_mb": 3072.0,
                "avail_mb": 1024.0,
                "is_warning": False,
                "is_critical": False,
            }
        )

        self.assertEqual(app.ram_text_var.value, "Laptop RAM OK: 3.0/4.0 GB used | 1.0 GB available")
        self.assertNotIn("150", app.ram_text_var.value)
        self.assertEqual(app.ram_label.options["fg"], "#34d399")

    def test_gui_reports_unavailable_physical_memory_telemetry_explicitly(self) -> None:
        app = object.__new__(LaxDesktopApp)
        app.ram_text_var = _TextVariable()
        app.ram_label = _Label()

        app._update_ram_status({"system_total_mb": 0})

        self.assertEqual(app.ram_text_var.value, "Laptop RAM: telemetry unavailable")
        self.assertEqual(app.ram_label.options["fg"], "#64748b")


if __name__ == "__main__":
    unittest.main()
