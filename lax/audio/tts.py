"""In-process Piper VITS TTS via sherpa-onnx (no unrequested piper.exe subprocess fallback)."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

from lax.audio import np
from lax.core.config import LaxConfig

try:
    import sherpa_onnx
except ImportError:
    sherpa_onnx = None  # type: ignore[assignment]

EMOJI_STRIP_RE = re.compile(
    "["
    "\U0001F300-\U0001FAFF"
    "\U00002600-\U000027BF"
    "\U0000FE00-\U0000FE0F"
    "\U0000200D"
    "]+",
    flags=re.UNICODE,
)


def sanitize_for_tts(text: str) -> str:
    """Strip emojis and normalize whitespace before passing a sentence to Piper VITS TTS."""
    no_emoji = EMOJI_STRIP_RE.sub("", text)
    return re.sub(r"\s+", " ", no_emoji).strip()


class PiperTtsEngine:
    """Synthesizes speech sentence by sentence in-process using sherpa_onnx.OfflineTts.

    Supports:
    - `piper_amy_int8` (default baseline: `en_US-amy-medium.onnx` @ 22,050 Hz)
    - `supertonic_v3_int8` (optional evaluation candidate with automatic fallback to Piper Amy Medium)
    Propagates actual output sample rate with every synthesized PCM buffer.
    """

    def __init__(self, config: LaxConfig, logger: logging.Logger) -> None:
        self.config = config
        self.logger = logger
        self.engine_name: str = str(self.config.get("tts", "engine", "piper_amy_int8")).strip().lower()
        self.lazy_load: bool = bool(self.config.get("tts", "lazy_load", True))
        self.num_threads: int = max(1, min(2, int(self.config.get("tts", "num_threads", 2))))
        self.model_path: Path = self.config.resolve_path(
            self.config.get("tts", "model_path", "models/piper/en_US-amy-medium.onnx")
        )
        self.tokens_path: Path = self.config.resolve_path(
            self.config.get("tts", "tokens_path", "models/piper/tokens.txt")
        )
        self.espeak_data_dir: Path = self.config.resolve_path(
            self.config.get("tts", "espeak_data_dir", "models/piper/espeak-ng-data")
        )
        self.supertonic_dir: Path = self.config.resolve_path(
            self.config.get(
                "tts",
                "supertonic_dir",
                self.config.get("tts", "candidate_supertonic_dir", "models/tts/sherpa-onnx-supertonic-tts-int8"),
            )
        )
        self.sample_rate: int = int(self.config.get("tts", "sample_rate", 22050))
        self.length_scale: float = float(self.config.get("tts", "length_scale", 0.96))
        self.noise_scale: float = float(self.config.get("tts", "noise_scale", 0.667))
        self.noise_w: float = float(self.config.get("tts", "noise_w", 0.8))

        self._sherpa_tts: Any = None
        self._load_attempted: bool = False
        self.active_engine_name: str = "unloaded"

        if not self.lazy_load:
            self._ensure_loaded()

    def _ensure_loaded(self) -> bool:
        if self._sherpa_tts is not None:
            return True
        if self._load_attempted:
            return False
        self._load_attempted = True
        self._init_in_process_sherpa_tts()
        return self._sherpa_tts is not None

    def unload(self) -> None:
        """Release the loaded TTS engine from RAM."""
        self._sherpa_tts = None
        self._load_attempted = False
        self.active_engine_name = "unloaded"

    def _try_load_vits_dir(self, model_file: Path, tokens_file: Path, data_dir: Path, label: str) -> bool:
        if sherpa_onnx is None or not model_file.is_file() or not tokens_file.is_file() or not data_dir.is_dir():
            return False
        try:
            lexicon_candidate = model_file.parent / "lexicon-en-us.txt"
            vits_cfg = sherpa_onnx.OfflineTtsVitsModelConfig(
                model=str(model_file),
                lexicon=str(lexicon_candidate) if lexicon_candidate.is_file() else "",
                tokens=str(tokens_file),
                data_dir=str(data_dir),
                noise_scale=self.noise_scale,
                noise_scale_w=self.noise_w,
                length_scale=self.length_scale,
            )
            model_cfg = sherpa_onnx.OfflineTtsModelConfig(
                vits=vits_cfg,
                num_threads=self.num_threads,
                debug=False,
                provider="cpu",
            )
            tts_cfg = sherpa_onnx.OfflineTtsConfig(
                model=model_cfg,
                max_num_sentences=1,
            )
            self._sherpa_tts = sherpa_onnx.OfflineTts(tts_cfg)
            self.sample_rate = int(getattr(self._sherpa_tts, "sample_rate", self.sample_rate) or self.sample_rate)
            self.active_engine_name = label
            self.logger.info(
                "Loaded in-process sherpa-onnx TTS engine '%s' (%s @ %d Hz, threads=%d).",
                label,
                model_file.name,
                self.sample_rate,
                self.num_threads,
            )
            return True
        except Exception as exc:
            self.logger.warning("Failed to load TTS candidate '%s' (%s): %s", label, model_file, exc)
            self._sherpa_tts = None
            return False

    def _init_in_process_sherpa_tts(self) -> None:
        """Load the configured TTS engine (with automatic fallback from supertonic_v3_int8 to piper_amy_int8)."""
        if sherpa_onnx is None:
            self.logger.warning("sherpa_onnx not installed; local TTS disabled.")
            return

        if self.engine_name == "supertonic_v3_int8":
            sup_model_name = str(self.config.get("tts", "supertonic_model_name", "model.int8.onnx"))
            sup_model = self.supertonic_dir / sup_model_name
            if not sup_model.is_file():
                sup_model = self.supertonic_dir / "model.onnx"
            sup_tokens = self.supertonic_dir / str(self.config.get("tts", "supertonic_tokens_name", "tokens.txt"))
            sup_data_name = str(self.config.get("tts", "supertonic_data_dir", "espeak-ng-data"))
            sup_espeak = self.supertonic_dir / sup_data_name
            if not sup_espeak.is_dir():
                sup_espeak = self.espeak_data_dir
            if self._try_load_vits_dir(sup_model, sup_tokens, sup_espeak, "supertonic_v3_int8"):
                return
            self.logger.info(
                "Supertonic TTS candidate not available at %s; falling back cleanly to Piper Amy Medium.",
                self.supertonic_dir,
            )

        if not self.model_path.is_file():
            self.logger.warning("sherpa-onnx Piper VITS model not found at %s.", self.model_path)
            return

        tokens_file = self.tokens_path if self.tokens_path.is_file() else (self.model_path.parent / "tokens.txt")
        data_dir = self.espeak_data_dir if self.espeak_data_dir.is_dir() else (self.model_path.parent / "espeak-ng-data")

        if not tokens_file.is_file() or not data_dir.is_dir():
            self.logger.warning(
                "sherpa-onnx Piper VITS package incomplete (missing %s or %s).",
                tokens_file,
                data_dir,
            )
            return

        self._try_load_vits_dir(self.model_path, tokens_file, data_dir, "piper_amy_int8")

    @property
    def is_available(self) -> bool:
        """Return True if an in-process sherpa-onnx TTS model is loaded (or can be lazily loaded)."""
        if self._sherpa_tts is not None:
            return True
        return self._ensure_loaded()

    def synthesize_sentence_with_rate(self, sentence: str) -> tuple[np.ndarray, int]:
        """Sanitize emojis and synthesize a single sentence into (mono_float32_pcm, actual_sample_rate)."""
        cleaned = sanitize_for_tts(sentence)
        if not cleaned or not self.is_available:
            return np.zeros(0, dtype=np.float32), self.sample_rate

        try:
            audio = self._sherpa_tts.generate(cleaned, sid=0, speed=1.0)
            if audio and len(audio.samples) > 0:
                actual_sr = int(getattr(audio, "sample_rate", 0) or getattr(self._sherpa_tts, "sample_rate", 0) or self.sample_rate)
                self.sample_rate = actual_sr
                return np.array(audio.samples, dtype=np.float32), actual_sr
        except Exception as exc:
            self.logger.error("In-process sherpa-onnx TTS error: %s", exc)

        return np.zeros(0, dtype=np.float32), self.sample_rate

    def synthesize_sentence(self, sentence: str) -> np.ndarray:
        """Sanitize emojis and synthesize a single sentence into a mono float32 PCM numpy array."""
        pcm, _ = self.synthesize_sentence_with_rate(sentence)
        return pcm
