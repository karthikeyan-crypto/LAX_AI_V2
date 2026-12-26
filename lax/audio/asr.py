"""Local automatic speech recognition (ASR) using CPU Whisper or sherpa-onnx models."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Callable

from lax.audio import np
from lax.core.config import LaxConfig

try:
    import sherpa_onnx
except ImportError:
    sherpa_onnx = None  # type: ignore[assignment]


SUPPORTED_ASR_ENGINES: tuple[str, ...] = (
    "whisper_base_en_int8",
    "zipformer_20m_int8",
    "zipformer_2023_06_26_int8",
    "moonshine_tiny_int8",
)


class StreamingAsr:
    """Transcribes owner speech incrementally during active VAD speech or across completed utterances.

    Supports:
    - `whisper_base_en_int8` (default English offline recognizer with configurable LAX vocabulary hints)
    - `moonshine_tiny_int8` (optional low-RAM offline English recognizer for short commands)
    - `zipformer_20m_int8` (optional incremental streaming recognizer)
    - `zipformer_2023_06_26_int8` (optional higher-accuracy streaming recognizer)
    Only one ASR recognizer is kept in RAM at any time, with optional lazy loading (`lazy_load = true`).
    """

    def __init__(self, config: LaxConfig, logger: logging.Logger) -> None:
        self.config = config
        self.logger = logger
        self.sample_rate: int = int(self.config.get("audio", "sample_rate", 16000))
        self.chunk_ms: int = int(self.config.get("asr", "chunk_ms", 160))
        self.engine_name: str = str(self.config.get("asr", "engine", "whisper_base_en_int8")).strip().lower()
        self.lazy_load: bool = bool(self.config.get("asr", "lazy_load", True))

        self._recognizer: Any = None
        self._is_offline_recognizer: bool = False
        self._is_faster_whisper: bool = False
        self._load_attempted: bool = False

        # Incremental live stream state
        self._active_stream: Any = None
        self._active_turn_id: int = 0
        self._last_partial: str = ""
        self._streamed_frame_count: int = 0
        self._offline_frame_buffer: list[np.ndarray] = []

        if not self.lazy_load:
            self._ensure_loaded()

    def _resolve_zipformer_dir(self, engine_key: str) -> tuple[Path, bool]:
        if engine_key == "zipformer_2023_06_26_int8":
            candidate = self.config.resolve_path(
                self.config.get(
                    "asr",
                    "alt_zipformer_dir",
                    self.config.get(
                        "asr",
                        "candidate_zipformer_2023_06_26_dir",
                        "models/sherpa/sherpa-onnx-streaming-zipformer-en-2023-06-26",
                    ),
                )
            )
            if candidate.is_dir():
                return candidate, True
            self.logger.warning(
                "Candidate ASR dir %s not found; falling back to default zipformer_20m_int8.",
                candidate,
            )
        return (
            self.config.resolve_path(
                self.config.get("asr", "model_dir", "models/sherpa/streaming-zipformer-en-20M")
            ),
            False,
        )

    def _ensure_loaded(self) -> bool:
        """Lazily initialize the selected ASR model on first use, ensuring at most one model is in RAM."""
        if self._recognizer is not None:
            return True
        if self._load_attempted:
            return False
        self._load_attempted = True
        self._init_recognizer()
        return self._recognizer is not None

    def unload(self) -> None:
        """Release the loaded recognizer from RAM before switching engines or shutting down."""
        self.reset_stream()
        self._recognizer = None
        self._is_offline_recognizer = False
        self._is_faster_whisper = False
        self._load_attempted = False

    def switch_engine(self, new_engine: str) -> bool:
        """Unload current ASR model and switch to a different configured engine."""
        cleaned = new_engine.strip().lower()
        if cleaned not in SUPPORTED_ASR_ENGINES:
            raise ValueError(f"Unsupported ASR engine '{new_engine}'. Supported: {SUPPORTED_ASR_ENGINES}")
        self.unload()
        self.engine_name = cleaned
        return self._ensure_loaded()

    def _init_recognizer(self) -> None:
        num_threads = max(1, min(2, int(self.config.get("asr", "num_threads", 2))))

        if self.engine_name == "whisper_base_en_int8":
            model_dir = self.config.resolve_path(
                self.config.get("asr", "whisper_model_dir", "models/asr/faster-whisper-base.en")
            )
            required_files = ("config.json", "model.bin", "tokenizer.json", "vocabulary.txt")
            missing = [name for name in required_files if not (model_dir / name).is_file()]
            if missing:
                self.logger.error(
                    "Whisper Base English files are missing at %s (%s). Run python -m lax.scripts.setup_models.",
                    model_dir,
                    ", ".join(missing),
                )
                return
            try:
                from faster_whisper import WhisperModel

                self._recognizer = WhisperModel(
                    str(model_dir),
                    device="cpu",
                    compute_type="int8",
                    cpu_threads=num_threads,
                    num_workers=1,
                    local_files_only=True,
                )
                self._is_offline_recognizer = True
                self._is_faster_whisper = True
                self.logger.info(
                    "Initialized local faster-whisper Base English (INT8, CPU, %d threads) from %s.",
                    num_threads,
                    model_dir.name,
                )
                return
            except ImportError:
                self.logger.error("faster-whisper is not installed. Install dependencies from requirements.txt.")
                return
            except Exception as exc:
                self.logger.error("Failed to load local Whisper Base English model at %s: %s", model_dir, exc)
                return

        if sherpa_onnx is None:
            self.logger.info("sherpa_onnx not installed; selected sherpa-onnx ASR engine unavailable.")
            return

        if self.engine_name == "moonshine_tiny_int8":
            moon_dir: Path = self.config.resolve_path(
                self.config.get(
                    "asr",
                    "moonshine_dir",
                    self.config.get("asr", "candidate_moonshine_dir", "models/sherpa/sherpa-onnx-moonshine-tiny-en-int8"),
                )
            )
            preprocess = moon_dir / str(self.config.get("asr", "moonshine_preprocessor", "preprocess.onnx"))
            encode = moon_dir / str(self.config.get("asr", "moonshine_encoder", "encode.int8.onnx"))
            uncached = moon_dir / str(self.config.get("asr", "moonshine_uncached_decoder", "uncached_decode.int8.onnx"))
            cached = moon_dir / str(self.config.get("asr", "moonshine_cached_decoder", "cached_decode.int8.onnx"))
            tokens = moon_dir / str(self.config.get("asr", "moonshine_tokens", "tokens.txt"))
            if (
                hasattr(sherpa_onnx, "OfflineRecognizer")
                and hasattr(sherpa_onnx.OfflineRecognizer, "from_moonshine")
                and preprocess.is_file()
                and encode.is_file()
                and uncached.is_file()
                and cached.is_file()
                and tokens.is_file()
            ):
                try:
                    self._recognizer = sherpa_onnx.OfflineRecognizer.from_moonshine(
                        preprocessor=str(preprocess),
                        encoder=str(encode),
                        uncached_decoder=str(uncached),
                        cached_decoder=str(cached),
                        tokens=str(tokens),
                        num_threads=num_threads,
                        provider="cpu",
                    )
                    self._is_offline_recognizer = True
                    self.logger.info("Initialized sherpa-onnx Moonshine Tiny int8 ASR from %s.", moon_dir.name)
                    return
                except Exception as exc:
                    self.logger.error("Failed to load selected Moonshine Tiny int8 ASR at %s: %s", moon_dir, exc)
                    return
            else:
                self.logger.error(
                    "Selected Moonshine Tiny int8 ASR files are missing at %s. Run python -m lax.scripts.setup_models.",
                    moon_dir,
                )
                return

        model_dir, is_alt_zipformer = self._resolve_zipformer_dir(self.engine_name)
        if is_alt_zipformer:
            encoder = model_dir / str(
                self.config.get("asr", "alt_encoder_name", "encoder-epoch-99-avg-1-chunk-16-left-128.int8.onnx")
            )
            decoder = model_dir / str(
                self.config.get("asr", "alt_decoder_name", "decoder-epoch-99-avg-1-chunk-16-left-128.int8.onnx")
            )
            joiner = model_dir / str(
                self.config.get("asr", "alt_joiner_name", "joiner-epoch-99-avg-1-chunk-16-left-128.int8.onnx")
            )
        else:
            encoder = model_dir / str(self.config.get("asr", "encoder_name", "encoder-epoch-99-avg-1.int8.onnx"))
            decoder = model_dir / str(self.config.get("asr", "decoder_name", "decoder-epoch-99-avg-1.int8.onnx"))
            joiner = model_dir / str(self.config.get("asr", "joiner_name", "joiner-epoch-99-avg-1.int8.onnx"))
        tokens = model_dir / str(self.config.get("asr", "tokens_name", "tokens.txt"))

        if not (encoder.is_file() and decoder.is_file() and joiner.is_file() and tokens.is_file()):
            self.logger.info("sherpa-onnx ASR int8 ONNX files not yet downloaded at %s.", model_dir)
            return

        try:
            self._recognizer = sherpa_onnx.OnlineRecognizer.from_transducer(
                tokens=str(tokens),
                encoder=str(encoder),
                decoder=str(decoder),
                joiner=str(joiner),
                num_threads=num_threads,
                sample_rate=self.sample_rate,
                feature_dim=80,
                decoding_method="greedy_search",
                provider="cpu",
            )
            self._is_offline_recognizer = False
            self.logger.info("Initialized sherpa-onnx int8 StreamingAsr (%s) from %s.", self.engine_name, model_dir.name)
        except Exception as exc:
            self.logger.error("Failed to initialize sherpa-onnx OnlineRecognizer: %s", exc)
            self._recognizer = None

    @property
    def is_available(self) -> bool:
        """Return True if the sherpa-onnx recognizer is loaded (or can be lazily loaded)."""
        if self._recognizer is not None:
            return True
        return self._ensure_loaded()

    @property
    def has_active_stream(self) -> bool:
        """Return True when an incremental utterance stream is currently open."""
        return self._active_stream is not None or len(self._offline_frame_buffer) > 0

    def reset_stream(self) -> None:
        """Reset any in-progress incremental stream (called on barge-in, timeout, or speaker rejection)."""
        self._active_stream = None
        self._last_partial = ""
        self._streamed_frame_count = 0
        self._offline_frame_buffer.clear()

    def start_stream(self, turn_id: int = 0) -> None:
        """Begin a new incremental ASR stream when VAD_SPEECH_START fires."""
        self.reset_stream()
        self._active_turn_id = turn_id
        if not self.is_available:
            return
        if not self._is_offline_recognizer:
            try:
                self._active_stream = self._recognizer.create_stream()
            except Exception as exc:
                self.logger.error("Failed to create incremental ASR stream: %s", exc)
                self._active_stream = None

    def accept_chunk(
        self,
        pcm_chunk: np.ndarray,
        sample_rate: int | None = None,
        on_partial: Callable[[str], None] | None = None,
    ) -> str:
        """Feed an active speech audio frame into the live stream and emit partial text if updated."""
        if pcm_chunk.size == 0 or not self.is_available:
            return ""
        sr = int(sample_rate or self.sample_rate)

        if self._is_offline_recognizer:
            self._offline_frame_buffer.append(pcm_chunk.astype(np.float32))
            self._streamed_frame_count += 1
            return ""

        if self._active_stream is None:
            self.start_stream(turn_id=self._active_turn_id)
        if self._active_stream is None:
            return ""

        try:
            self._active_stream.accept_waveform(sr, pcm_chunk.astype(np.float32).tolist())
            self._streamed_frame_count += 1
            while self._recognizer.is_ready(self._active_stream):
                self._recognizer.decode_stream(self._active_stream)
            partial = str(self._recognizer.get_result(self._active_stream)).strip()
            if partial and partial != self._last_partial:
                self._last_partial = partial
                if on_partial is not None:
                    on_partial(partial)
                return partial
        except Exception as exc:
            self.logger.error("Incremental ASR chunk decode error: %s", exc)
        return ""

    def finalize_stream(
        self,
        final_utterance: np.ndarray | None = None,
        sample_rate: int | None = None,
        on_partial: Callable[[str], None] | None = None,
    ) -> str:
        """Finalize the incremental ASR stream on AUDIO_UTTERANCE_READY and return the final transcript."""
        if not self.is_available:
            self.reset_stream()
            return ""

        sr = int(sample_rate or self.sample_rate)
        try:
            # If frames were already streamed incrementally into OnlineRecognizer, flush tail padding and finish
            if not self._is_offline_recognizer and self._active_stream is not None and self._streamed_frame_count > 0:
                tail_padding = np.zeros(int(sr * 0.35), dtype=np.float32)
                self._active_stream.accept_waveform(sr, tail_padding.tolist())
                self._active_stream.input_finished()
                while self._recognizer.is_ready(self._active_stream):
                    self._recognizer.decode_stream(self._active_stream)
                result = str(self._recognizer.get_result(self._active_stream)).strip()
                self.reset_stream()
                if result:
                    return result

            # Otherwise (offline Moonshine or fallback when no incremental frames arrived), transcribe the full utterance
            if final_utterance is not None and final_utterance.size > 0:
                buf = final_utterance
            elif self._offline_frame_buffer:
                buf = np.concatenate(self._offline_frame_buffer)
            else:
                buf = np.zeros(0, dtype=np.float32)
            self.reset_stream()
            return self.transcribe_utterance(buf, on_partial=on_partial)
        except Exception as exc:
            self.logger.error("Failed finalizing ASR stream: %s", exc)
            self.reset_stream()
            return ""

    def transcribe_utterance(
        self,
        pcm_samples: np.ndarray,
        on_partial: Callable[[str], None] | None = None,
    ) -> str:
        """Stream a complete PCM utterance in chunks through the recognizer, emitting partial callbacks before final text."""
        if not self.is_available or pcm_samples.size == 0:
            return ""

        try:
            if self._is_faster_whisper:
                raw_hints = self.config.get("asr", "phrase_hints", [])
                name_hints = self.config.get("asr", "name_hints", [])
                if isinstance(raw_hints, str):
                    raw_hints = [raw_hints]
                if isinstance(name_hints, str):
                    name_hints = [name_hints]
                cleaned_name_hints = [
                    str(hint).strip()
                    for hint in list(name_hints or [])
                    if str(hint).strip()
                ]
                cleaned_phrase_hints = [
                    str(hint).strip()
                    for hint in list(raw_hints or [])
                    if str(hint).strip()
                ]
                if cleaned_name_hints:
                    initial_prompt = "Person and contact names: " + ", ".join(cleaned_name_hints)
                elif cleaned_phrase_hints:
                    initial_prompt = "LAX voice commands and common phrases: " + ", ".join(cleaned_phrase_hints)
                else:
                    initial_prompt = None
                segments, _ = self._recognizer.transcribe(
                    pcm_samples.astype(np.float32),
                    language="en",
                    task="transcribe",
                    beam_size=max(1, min(5, int(self.config.get("asr", "beam_size", 3)))),
                    temperature=0.0,
                    condition_on_previous_text=False,
                    vad_filter=False,
                    initial_prompt=initial_prompt,
                )
                text = " ".join(segment.text.strip() for segment in segments if segment.text.strip())
                if text and on_partial is not None:
                    on_partial(text)
                return text

            if self._is_offline_recognizer:
                stream = self._recognizer.create_stream()
                stream.accept_waveform(self.sample_rate, pcm_samples.astype(np.float32).tolist())
                self._recognizer.decode_stream(stream)
                text = str(stream.result.text).strip()
                if text and on_partial is not None:
                    on_partial(text)
                return text

            stream = self._recognizer.create_stream()
            step = max(800, int(self.sample_rate * (self.chunk_ms / 1000.0)))
            last_partial = ""

            for offset in range(0, pcm_samples.shape[0], step):
                chunk = pcm_samples[offset : offset + step]
                stream.accept_waveform(self.sample_rate, chunk.tolist())
                while self._recognizer.is_ready(stream):
                    self._recognizer.decode_stream(stream)
                partial = str(self._recognizer.get_result(stream)).strip()
                if partial and partial != last_partial:
                    last_partial = partial
                    if on_partial is not None:
                        on_partial(partial)

            tail_padding = np.zeros(int(self.sample_rate * 0.35), dtype=np.float32)
            stream.accept_waveform(self.sample_rate, tail_padding.tolist())
            stream.input_finished()

            while self._recognizer.is_ready(stream):
                self._recognizer.decode_stream(stream)

            return str(self._recognizer.get_result(stream)).strip()
        except Exception as exc:
            self.logger.error("ASR transcription failed: %s", exc)
            return ""


StreamingAsrEngine = StreamingAsr


