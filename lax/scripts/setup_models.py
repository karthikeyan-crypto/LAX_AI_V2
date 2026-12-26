"""Local Speech Model Validator & Safe Downloader (`lax/scripts/setup_models.py`).

Uses `lax/model_manifest.json` as the single source of truth for:
- Silero VAD (`models/sherpa/silero_vad.onnx`)
- Whisper Base English (`models/asr/faster-whisper-base.en/*`)
- Piper VITS en_US-amy-medium (`models/piper/en_US-amy-medium.onnx`, `tokens.txt`, `espeak-ng-data`)
- Optional speaker verification (`wespeaker-campp`) and semantic memory encoder (`minilm-l6-v2-int8`)

Never silently substitutes unrelated models, never downloads a local LLM, and extracts archives
with strict path-traversal protection and atomic `.part` file writes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import tarfile
import tempfile
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from lax.core.config import LaxConfig


@dataclass(frozen=True)
class ModelCheckEntry:
    """Validation status for a single manifest model entry."""

    model_id: str
    name: str
    role: str
    target_folder: str
    present: bool
    missing_paths: list[str] = field(default_factory=list)
    invalid_paths: list[str] = field(default_factory=list)


def load_manifest(config: LaxConfig) -> dict[str, Any]:
    """Load `lax/model_manifest.json` from the repository root."""
    manifest_path = config.project_root / "lax" / "model_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Model manifest not found: {manifest_path}")
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def compute_file_sha256(path: Path) -> str:
    """Compute hex SHA-256 checksum of a file in streaming chunks."""
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _validate_required_path(full_path: Path) -> tuple[bool, str]:
    """Return `(ok, reason)` for a required file or directory (rejects empty 0-byte files)."""
    if not full_path.exists():
        return False, "missing"
    if full_path.is_dir():
        try:
            next(full_path.iterdir())
        except StopIteration:
            return False, "empty_directory"
        return True, "ok"
    if full_path.stat().st_size <= 0:
        return False, "empty_file"
    return True, "ok"


def check_required_local_models(
    config: LaxConfig,
    *,
    include_speaker: bool | None = None,
    include_memory: bool = False,
) -> tuple[bool, list[ModelCheckEntry]]:
    """Inspect disk presence and basic integrity of required local speech models.

    Checks `silero-vad-v4`, `whisper-base-en-int8`, and `piper-amy-medium` by default.
    Checks `wespeaker-campp` automatically when `[speaker].enabled = true` (or `include_speaker=True`).
    """
    manifest = load_manifest(config)
    speaker_needed = bool(config.get("speaker", "enabled", False)) if include_speaker is None else include_speaker

    target_ids: set[str] = set()
    for model in manifest.get("models", []):
        role = str(model.get("role", ""))
        mid = str(model.get("id", ""))
        if role == "required_local_speech":
            target_ids.add(mid)
        elif mid == "wespeaker-campp" and speaker_needed:
            target_ids.add(mid)
        elif mid == "minilm-l6-v2-int8" and include_memory:
            target_ids.add(mid)

    results: list[ModelCheckEntry] = []
    all_ok = True
    for model in manifest.get("models", []):
        mid = str(model.get("id", ""))
        if mid not in target_ids:
            continue
        missing: list[str] = []
        invalid: list[str] = []
        for rel in model.get("required_files", []):
            ok, reason = _validate_required_path(config.resolve_path(rel))
            if not ok:
                if reason == "missing":
                    missing.append(rel)
                else:
                    invalid.append(f"{rel} ({reason})")
        entry_ok = not missing and not invalid
        if not entry_ok:
            all_ok = False
        results.append(
            ModelCheckEntry(
                model_id=mid,
                name=str(model.get("name", mid)),
                role=str(model.get("role", "")),
                target_folder=str(model.get("target_folder", "")),
                present=entry_ok,
                missing_paths=missing,
                invalid_paths=invalid,
            )
        )
    return all_ok, results


def format_missing_models_message(entries: list[ModelCheckEntry]) -> str:
    """Format a concise, actionable error message listing missing or invalid model assets."""
    problems: list[str] = []
    for e in entries:
        if e.present:
            continue
        bad = e.missing_paths + e.invalid_paths
        problems.append(f"{e.model_id}: {', '.join(bad)}")
    if not problems:
        return "All required local speech models are present."
    return (
        "Missing or invalid local speech models: "
        + "; ".join(problems)
        + ". Run: python -m lax.scripts.setup_models"
    )


def _safe_extract_tar(archive_path: Path, dest_dir: Path) -> Path:
    """Safely extract a tar archive blocking absolute paths and `..` traversal; returns extracted root."""
    dest_resolved = dest_dir.resolve()
    dest_resolved.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive_path, mode="r:*") as tf:
        members = tf.getmembers()
        for m in members:
            target = (dest_resolved / m.name).resolve()
            try:
                target.relative_to(dest_resolved)
            except ValueError as exc:
                raise ValueError(f"Blocked unsafe archive path traversal: {m.name}") from exc
            if m.issym() or m.islnk():
                raise ValueError(f"Blocked symbolic/hard link in model archive: {m.name}")
        tf.extractall(path=dest_resolved, members=members)

    entries = [p for p in dest_resolved.iterdir()]
    if len(entries) == 1 and entries[0].is_dir():
        return entries[0]
    return dest_resolved


def _download_with_atomic_rename(url: str, dest: Path, expected_sha256: str = "") -> None:
    """Download a single URL over HTTPS to a temporary `.part` file, optionally verify SHA-256, and move into place."""
    if not url.lower().startswith("https://"):
        raise ValueError(f"Refusing non-HTTPS model download URL: {url}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "LAX-ModelSetup/4.0"})
    try:
        with urllib.request.urlopen(req, timeout=120) as resp, part_path.open("wb") as out:
            shutil.copyfileobj(resp, out, length=1024 * 1024)
        if part_path.stat().st_size <= 0:
            raise IOError(f"Downloaded empty file from {url}")
        if expected_sha256:
            actual = compute_file_sha256(part_path)
            if actual.lower() != expected_sha256.strip().lower():
                raise ValueError(f"SHA-256 mismatch for {dest.name}: expected {expected_sha256}, got {actual}")
        part_path.replace(dest)
    except Exception:
        if part_path.exists():
            part_path.unlink(missing_ok=True)
        raise


def install_model_entry(config: LaxConfig, model: dict[str, Any]) -> None:
    """Download and install a single manifest model entry into its exact configured path."""
    mid = str(model["id"])
    repo_id = str(model.get("huggingface_repo_id", "")).strip()
    if repo_id:
        revision = str(model.get("revision", "")).strip()
        if len(revision) != 40 or any(char not in "0123456789abcdefABCDEF" for char in revision):
            raise ValueError(f"Model '{mid}' must pin a 40-character immutable Hugging Face commit.")
        try:
            from huggingface_hub import snapshot_download
        except ImportError as exc:
            raise RuntimeError("Install dependencies from requirements.txt to download the Whisper model.") from exc
        target_folder = config.resolve_path(str(model["target_folder"]))
        target_folder.mkdir(parents=True, exist_ok=True)
        allowed_files = [Path(str(rel)).name for rel in model.get("required_files", [])]
        if not allowed_files:
            raise ValueError(f"Model '{mid}' has no required_files configured.")
        print(f"[download] {mid} @ {revision[:12]} -> {target_folder}")
        snapshot_download(
            repo_id=repo_id,
            revision=revision,
            local_dir=str(target_folder),
            allow_patterns=allowed_files,
            max_workers=1,
        )
        return

    url = str(model.get("source_url", "")).strip()
    if not url or url.endswith("/releases/tag/tts-models"):
        raise ValueError(f"Model '{mid}' does not have a direct archive download URL in lax/model_manifest.json.")

    target_folder = config.resolve_path(str(model["target_folder"]))
    target_folder.mkdir(parents=True, exist_ok=True)
    expected_sha = str(model.get("sha256", "")).strip()
    is_archive = url.lower().endswith((".tar.bz2", ".tar.gz", ".tgz", ".tar.xz", ".tar"))

    if not is_archive:
        req_files = list(model.get("required_files", []))
        if not req_files:
            raise ValueError(f"Model '{mid}' has no required_files configured.")
        dest_file = config.resolve_path(req_files[0])
        print(f"[download] {mid} -> {dest_file}")
        _download_with_atomic_rename(url, dest_file, expected_sha256=expected_sha)
        return

    with tempfile.TemporaryDirectory(prefix=f"lax_model_{mid}_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        archive_file = tmp_path / Path(url).name
        print(f"[download] {mid} -> {archive_file.name}")
        _download_with_atomic_rename(url, archive_file, expected_sha256=expected_sha)
        print(f"[extract]  {mid} -> {target_folder}")
        extracted_root = _safe_extract_tar(archive_file, tmp_path / "extracted")
        for item in extracted_root.iterdir():
            dest_item = target_folder / item.name
            if dest_item.exists():
                if dest_item.is_dir():
                    shutil.rmtree(dest_item)
                else:
                    dest_item.unlink()
            shutil.move(str(item), str(dest_item))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m lax.scripts.setup_models",
        description="Validate or download LAX required local speech models (Silero VAD, Whisper Base ASR, Piper Amy TTS).",
    )
    parser.add_argument("--config", default="lax/config.toml", help="Path to LAX config.toml")
    parser.add_argument("--check-only", action="store_true", help="Only verify model presence; do not download.")
    parser.add_argument("--include-speaker", action="store_true", help="Also verify/download optional WeSpeaker CAM++ model.")
    parser.add_argument("--include-memory", action="store_true", help="Also verify/download optional MiniLM memory encoder.")
    args = parser.parse_args(argv)

    config = LaxConfig(Path(args.config))
    ok, entries = check_required_local_models(
        config,
        include_speaker=True if args.include_speaker else None,
        include_memory=args.include_memory,
    )

    for entry in entries:
        status = "OK" if entry.present else "MISSING"
        print(f"[{status:7s}] {entry.model_id} ({entry.name}) -> {entry.target_folder}")
        for rel in entry.missing_paths:
            print(f"            missing: {rel}")
        for rel in entry.invalid_paths:
            print(f"            invalid: {rel}")

    if args.check_only:
        if not ok:
            print("\n" + format_missing_models_message(entries))
            return 1
        print("\nAll selected local speech models are present and valid.")
        return 0

    if ok:
        print("\nAll selected local speech models are already installed.")
        return 0

    manifest = load_manifest(config)
    by_id = {str(m["id"]): m for m in manifest.get("models", [])}
    for entry in entries:
        if entry.present:
            continue
        model_spec = by_id.get(entry.model_id)
        if not model_spec:
            print(f"[error] Model '{entry.model_id}' not found in manifest.")
            return 1
        try:
            install_model_entry(config, model_spec)
        except Exception as exc:
            print(f"[error] Failed installing '{entry.model_id}': {exc}")
            return 1

    ok_after, entries_after = check_required_local_models(
        config,
        include_speaker=True if args.include_speaker else None,
        include_memory=args.include_memory,
    )
    if not ok_after:
        print("\n" + format_missing_models_message(entries_after))
        return 1
    print("\nModel setup completed successfully.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
