"""Emotional awareness from speech (MFCC, pitch, energy via numpy/scipy + safe .npz classifier) and text (WordPiece + int8 ONNX + nuanced conversational cues)."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    import numpy as np
    from scipy.fftpack import dct
    from scipy.signal import get_window
except ImportError:
    np = None  # type: ignore[assignment]
    dct = None  # type: ignore[assignment]
    get_window = None  # type: ignore[assignment]

from lax.core.config import LaxConfig

try:
    import onnxruntime as ort
except ImportError:
    ort = None  # type: ignore[assignment]

HAPPY_WORDS_RE = re.compile(
    r"\b(happy|great|awesome|love|excited|yay|glad|finally|wonderful|fantastic|amazing|cheered|proud|sweet|good\s+news)\b",
    re.I,
)
EXCITEMENT_WORDS_RE = re.compile(
    r"\b(excited|hyped|pumped|can't\s+wait|cannot\s+wait|guess\s+what|let's\s+go|finally\s+worked|passed\s+all|nailed\s+it|woohoo|yay+)\b",
    re.I,
)
SAD_WORDS_RE = re.compile(
    r"\b(sad|tired|exhausted|lonely|depressed|hurt|crying|miss\s+you|drained|heartbroken|gloomy|hopeless|miserable|(?:feel|feeling|felt)(?:\s+(?:so|really|very|pretty|quite|a\s+bit|kind\s+of|super))?\s+(?:down|low|empty))\b",
    re.I,
)
LONELINESS_WORDS_RE = re.compile(
    r"\b(lonely|all\s+alone|by\s+myself|nobody\s+around|miss\s+you|missed\s+you|wish\s+you\s+were\s+here|feeling\s+isolated|left\s+out|empty\s+room)\b",
    re.I,
)
FRUST_WORDS_RE = re.compile(
    r"\b(angry|annoyed|frustrated|broken|crashing|ugh|hate|stupid|stuck|furious|irritated|failing|buggy|wasted\s+hours)\b",
    re.I,
)
ANGER_WORDS_RE = re.compile(
    r"\b(angry|furious|pissed|enraged|infuriating|sick\s+of\s+this|driving\s+me\s+crazy|mad\s+at|so\s+done\s+with)\b",
    re.I,
)
STRESS_WORDS_RE = re.compile(
    r"\b(stressed|stressful|overwhelmed|burned\s+out|burnout|deadline|under\s+pressure|swamped|anxious|headache|migraine|too\s+much\s+work|exhausting)\b",
    re.I,
)
SARCASM_CUES_RE = re.compile(
    r"(\boh\s+great\b|\byeah\s+right\b|\bjust\s+wonderful\b|\btotally\s+what\s+i\s+needed\b|\blove\s+it\s+when\b.*\b(?:crash|fail|break|error|bug)|\bmy\s+favorite\s+(?:hobby|thing)\b.*\b(?:crash|fault|bug|error)|\bthanks\s+a\s+lot\b.*\b(?:bug|crash))",
    re.I,
)
PLAYFUL_TEASE_RE = re.compile(
    r"\b(haha|hehe|lol|lmao|teasing|just\s+kidding|jk|bet\s+you\s+can't|you\s+wish|silly|dork|admit\s+it|jealous|flirting\s+with\s+me|try\s+to\s+distract)\b",
    re.I,
)
AFFECTION_WORDS_RE = re.compile(
    r"\b(love\s+you|adore\s+you|missed\s+talking\s+to\s+you|you('re|\s+are)\s+(?:so\s+)?(?:cute|adorable|beautiful|pretty|sweet|gorgeous|my\s+favorite|my\s+companion|the\s+best)|sweetheart|babe|darling)\b",
    re.I,
)


def wordpiece_tokenize(text: str, vocab: dict[str, int], max_len: int = 64) -> list[int]:
    """Greedy longest-match-first BERT WordPiece tokenizer supporting subwords (##prefix) without external libraries."""
    cls_id = vocab.get("[CLS]", 101)
    sep_id = vocab.get("[SEP]", 102)
    unk_id = vocab.get("[UNK]", 100)

    basic_tokens = re.findall(r"[a-z0-9]+|[^\s\w]", text.lower())
    wp_ids: list[int] = [cls_id]

    for word in basic_tokens:
        if len(wp_ids) >= max_len - 1:
            break
        if word in vocab:
            wp_ids.append(vocab[word])
            continue

        chars = list(word)
        is_bad = False
        start = 0
        sub_tokens: list[int] = []
        while start < len(chars):
            end = len(chars)
            cur_substr: int | None = None
            while start < end:
                substr = "".join(chars[start:end])
                if start > 0:
                    substr = "##" + substr
                if substr in vocab:
                    cur_substr = vocab[substr]
                    break
                end -= 1
            if cur_substr is None:
                is_bad = True
                break
            sub_tokens.append(cur_substr)
            start = end

        if is_bad:
            wp_ids.append(unk_id)
        else:
            for st in sub_tokens:
                if len(wp_ids) < max_len - 1:
                    wp_ids.append(st)

    wp_ids.append(sep_id)
    return wp_ids


@dataclass(frozen=True)
class EmotionSignal:
    """Soft emotional awareness signal combining speech and text cues with nuanced sub-states."""

    dominant: str  # Canonical 4-class: "neutral" | "happiness" | "sadness" | "frustration"
    neutral: float
    happiness: float
    sadness: float
    frustration: float
    nuance: str = "neutral"  # Fine-grained: "happiness" | "excitement" | "sadness" | "loneliness" | "frustration" | "anger" | "stress" | "sarcasm" | "playfulness" | "affection" | "neutral"
    confidence: float = 0.5


def compute_mfcc_pitch_energy_features(
    audio: np.ndarray,
    sample_rate: int = 16000,
    voiced_rms_threshold: float = 0.015,
) -> np.ndarray:
    """Extract a 30-dimensional feature vector (13 MFCC mean/std, pitch mean/std, RMS energy mean/std) using numpy/scipy."""
    if audio.size < 400:
        return np.zeros(30, dtype=np.float32)

    samples = audio.astype(np.float32)
    emphasized = np.append(samples[0], samples[1:] - 0.97 * samples[:-1])

    frame_len = int(0.025 * sample_rate)
    frame_step = int(0.010 * sample_rate)
    n_fft = 512

    num_samples = emphasized.shape[0]
    num_frames = max(1, 1 + (num_samples - frame_len) // frame_step)
    pad_len = (num_frames - 1) * frame_step + frame_len
    padded = np.pad(emphasized, (0, max(0, pad_len - num_samples)), mode="constant")

    indices = (
        np.tile(np.arange(0, frame_len), (num_frames, 1))
        + np.tile(np.arange(0, num_frames * frame_step, frame_step), (frame_len, 1)).T
    )
    frames = padded[indices]

    frame_rms = np.sqrt(np.mean(frames**2, axis=1) + 1e-10)
    energy_mean = float(np.mean(frame_rms))
    energy_std = float(np.std(frame_rms))

    win = get_window("hamming", frame_len, fftbins=True).astype(np.float32)
    windowed = frames * win
    mag_frames = np.absolute(np.fft.rfft(windowed, n_fft))
    pow_frames = (1.0 / n_fft) * (mag_frames**2)

    n_filt = 26
    low_mel = 0.0
    high_mel = 2595.0 * np.log10(1.0 + (sample_rate / 2.0) / 700.0)
    mel_points = np.linspace(low_mel, high_mel, n_filt + 2)
    hz_points = 700.0 * (10.0 ** (mel_points / 2595.0) - 1.0)
    bin_points = np.floor((n_fft + 1) * hz_points / sample_rate).astype(int)

    fbank = np.zeros((n_filt, int(np.floor(n_fft / 2 + 1))), dtype=np.float32)
    for m in range(1, n_filt + 1):
        f_m_minus = bin_points[m - 1]
        f_m = bin_points[m]
        f_m_plus = bin_points[m + 1]
        for k in range(f_m_minus, f_m):
            fbank[m - 1, k] = (k - f_m_minus) / max(1, (f_m - f_m_minus))
        for k in range(f_m, f_m_plus):
            fbank[m - 1, k] = (f_m_plus - k) / max(1, (f_m_plus - f_m))

    filter_banks = np.dot(pow_frames, fbank.T)
    filter_banks = np.where(filter_banks == 0, np.finfo(float).eps, filter_banks)
    log_fbank = np.log(filter_banks)

    mfcc = dct(log_fbank, type=2, axis=1, norm="ortho")[:, :13]
    mfcc_mean = np.mean(mfcc, axis=0)
    mfcc_std = np.std(mfcc, axis=0)

    min_lag = int(sample_rate / 400.0)
    max_lag = int(sample_rate / 75.0)
    pitches: list[float] = []
    for idx, frame in enumerate(frames):
        if frame_rms[idx] < voiced_rms_threshold:
            continue
        corr = np.correlate(frame, frame, mode="full")[frame_len - 1 :]
        if corr.shape[0] > max_lag:
            segment = corr[min_lag:max_lag]
            peak_lag = int(np.argmax(segment)) + min_lag
            if corr[0] > 1e-8 and (corr[peak_lag] / corr[0]) > 0.30:
                pitches.append(float(sample_rate / peak_lag))

    pitch_mean = float(np.mean(pitches)) if pitches else 0.0
    pitch_std = float(np.std(pitches)) if pitches else 0.0

    features = np.concatenate(
        [
            mfcc_mean.astype(np.float32),
            mfcc_std.astype(np.float32),
            np.array([pitch_mean, pitch_std, energy_mean, energy_std], dtype=np.float32),
        ]
    )
    return features


class EmotionEstimator:
    """Combines int8 ONNX text sentiment (WordPiece), nuanced conversational cue patterns, and trained .npz speech classifier weights."""

    def __init__(self, config: LaxConfig, logger: logging.Logger | None = None) -> None:
        self.config = config
        self.logger = logger or logging.getLogger("lax.emotion")
        self.speech_weight: float = float(self.config.get("emotion", "speech_weight", 0.45))
        self.text_weight: float = float(self.config.get("emotion", "text_weight", 0.55))
        self.dominant_threshold: float = float(self.config.get("emotion", "dominant_threshold", 0.42))
        self.voiced_rms_threshold: float = float(self.config.get("emotion", "voiced_rms_threshold", 0.015))

        self._speech_weights: dict[str, np.ndarray] | None = None
        clf_path: Path = self.config.resolve_path(
            self.config.get("emotion", "speech_classifier_path", "models/emotion/speech_emotion_clf.npz")
        )
        if np is not None and clf_path.is_file():
            try:
                with np.load(str(clf_path), allow_pickle=False) as data:
                    self._speech_weights = {
                        "mean": data["mean"].astype(np.float32),
                        "std": data["std"].astype(np.float32),
                        "weights": data["weights"].astype(np.float32),
                        "bias": data["bias"].astype(np.float32),
                    }
                self.logger.info("Loaded trained speech emotion classifier from %s.", clf_path.name)
            except Exception as exc:
                self.logger.warning("Failed loading speech emotion classifier %s: %s", clf_path, exc)
                self._speech_weights = None
        else:
            self.logger.info(
                "Trained speech emotion classifier not found at %s; speech prosody scoring is inactive until trained with train_emotion.py.",
                clf_path,
            )

        self._text_ort: Any = None
        self._vocab: dict[str, int] = {}
        onnx_path: Path = self.config.resolve_path(
            self.config.get("emotion", "text_sentiment_onnx_path", "models/emotion/text_sentiment_int8.onnx")
        )
        vocab_path: Path = self.config.resolve_path(
            self.config.get("emotion", "text_sentiment_vocab_path", "models/emotion/vocab.txt")
        )
        if ort is not None and onnx_path.is_file() and vocab_path.is_file():
            try:
                self._vocab = {
                    line.strip(): i
                    for i, line in enumerate(vocab_path.read_text(encoding="utf-8").splitlines())
                }
                opts = ort.SessionOptions()
                opts.intra_op_num_threads = 1
                self._text_ort = ort.InferenceSession(
                    str(onnx_path),
                    sess_options=opts,
                    providers=["CPUExecutionProvider"],
                )
            except Exception as exc:
                self.logger.warning("Failed loading text sentiment ONNX model: %s", exc)
                self._text_ort = None

    def estimate(self, user_text: str, audio_pcm: Any = None, sample_rate: int = 16000) -> EmotionSignal:
        """Estimate soft 4-class scores plus fine-grained nuance (excitement, stress, loneliness, anger, sarcasm, playfulness, affection)."""
        t_neu, t_hap, t_sad, t_fru, nuance = self._score_text_with_nuance(user_text)
        if (
            np is not None
            and self._speech_weights is not None
            and audio_pcm is not None
            and getattr(audio_pcm, "size", 0) >= 1600
        ):
            s_neu, s_hap, s_sad, s_fru = self._score_speech(audio_pcm, sample_rate)
            neu = self.text_weight * t_neu + self.speech_weight * s_neu
            hap = self.text_weight * t_hap + self.speech_weight * s_hap
            sad = self.text_weight * t_sad + self.speech_weight * s_sad
            fru = self.text_weight * t_fru + self.speech_weight * s_fru
        else:
            neu, hap, sad, fru = t_neu, t_hap, t_sad, t_fru

        dominant = "neutral"
        best_non_neutral = max(hap, sad, fru)
        if best_non_neutral >= self.dominant_threshold and best_non_neutral > neu:
            if best_non_neutral == hap:
                dominant = "happiness"
            elif best_non_neutral == sad:
                dominant = "sadness"
            else:
                dominant = "frustration"

        if nuance == "neutral" and dominant != "neutral":
            nuance = dominant

        confidence = round(max(neu, hap, sad, fru), 3)
        return EmotionSignal(
            dominant=dominant,
            neutral=round(neu, 3),
            happiness=round(hap, 3),
            sadness=round(sad, 3),
            frustration=round(fru, 3),
            nuance=nuance,
            confidence=confidence,
        )

    def _score_text(self, text: str) -> tuple[float, float, float, float]:
        """Backward-compatible 4-tuple text score helper."""
        neu, hap, sad, fru, _ = self._score_text_with_nuance(text)
        return (neu, hap, sad, fru)

    def _score_text_with_nuance(self, text: str) -> tuple[float, float, float, float, str]:
        """Score text emotion and detect nuanced states (sarcasm, stress, loneliness, anger, excitement, playfulness, affection)."""
        is_sarcastic = bool(SARCASM_CUES_RE.search(text))
        aff_hits = len(AFFECTION_WORDS_RE.findall(text))
        play_hits = len(PLAYFUL_TEASE_RE.findall(text))
        exc_hits = len(EXCITEMENT_WORDS_RE.findall(text))
        lon_hits = len(LONELINESS_WORDS_RE.findall(text))
        str_hits = len(STRESS_WORDS_RE.findall(text))
        ang_hits = len(ANGER_WORDS_RE.findall(text))

        hap_hits = len(HAPPY_WORDS_RE.findall(text)) + aff_hits + exc_hits
        sad_hits = len(SAD_WORDS_RE.findall(text)) + lon_hits
        fru_hits = len(FRUST_WORDS_RE.findall(text)) + str_hits + ang_hits

        if is_sarcastic:
            # Do not let ironic "oh great" or "love it when it crashes" register as genuine happiness
            hap_hits = 0
            fru_hits = max(fru_hits, 2)

        hap = min(1.0, 0.12 + 0.22 * hap_hits)
        sad = min(1.0, 0.12 + 0.22 * sad_hits)
        fru = min(1.0, 0.12 + 0.22 * fru_hits)
        total_hits = hap_hits + sad_hits + fru_hits + play_hits
        neu = 0.65 if total_hits == 0 else (0.36 if max(hap_hits, sad_hits, fru_hits, play_hits) == 1 else 0.18)

        if np is not None and self._text_ort is not None and self._vocab and not is_sarcastic:
            try:
                token_ids = wordpiece_tokenize(text, self._vocab, max_len=64)
                input_ids = np.array([token_ids], dtype=np.int64)
                mask = np.ones_like(input_ids, dtype=np.int64)
                inputs = {"input_ids": input_ids, "attention_mask": mask}
                input_names = {inp.name for inp in self._text_ort.get_inputs()}
                if "token_type_ids" in input_names:
                    inputs["token_type_ids"] = np.zeros_like(input_ids, dtype=np.int64)

                logits = self._text_ort.run(None, inputs)[0][0]
                probs = np.exp(logits - np.max(logits))
                probs = probs / np.sum(probs)
                if probs.size >= 3:
                    sad = 0.5 * sad + 0.5 * float(probs[0])
                    neu = 0.5 * neu + 0.5 * float(probs[1])
                    hap = 0.5 * hap + 0.5 * float(probs[-1])
            except Exception:
                pass

        # Determine fine-grained nuance priority
        nuance = "neutral"
        if is_sarcastic:
            nuance = "sarcasm"
        elif ang_hits > 0 and fru >= sad:
            nuance = "anger"
        elif str_hits > 0 and fru >= hap:
            nuance = "stress"
        elif lon_hits > 0 and sad >= hap:
            nuance = "loneliness"
        elif fru_hits > 0 and fru >= max(hap, sad):
            nuance = "frustration"
        elif sad_hits > 0 and sad >= max(hap, fru):
            nuance = "sadness"
        elif aff_hits > 0:
            nuance = "affection"
        elif exc_hits > 0 or ("!" in text and hap_hits > 0):
            nuance = "excitement"
        elif play_hits > 0:
            nuance = "playfulness"
        elif hap_hits > 0:
            nuance = "happiness"

        return (neu, hap, sad, fru, nuance)

    def _score_speech(self, audio_pcm: np.ndarray, sample_rate: int) -> tuple[float, float, float, float]:
        """Score 4-class speech emotion (0=neutral, 1=happiness, 2=sadness, 3=frustration) using trained .npz weights."""
        if self._speech_weights is None or np is None:
            return (1.0, 0.0, 0.0, 0.0)

        feats = compute_mfcc_pitch_energy_features(
            audio_pcm,
            sample_rate=sample_rate,
            voiced_rms_threshold=self.voiced_rms_threshold,
        )
        try:
            mean = self._speech_weights["mean"]
            std = self._speech_weights["std"]
            norm_x = (feats - mean) / (std + 1e-8)
            logits = np.dot(norm_x, self._speech_weights["weights"]) + self._speech_weights["bias"]
            probs = np.exp(logits - np.max(logits))
            probs = probs / np.sum(probs)
            if probs.size == 4:
                return (float(probs[0]), float(probs[1]), float(probs[2]), float(probs[3]))
            if probs.size == 3:
                return (0.25, float(probs[0]), float(probs[1]), float(probs[2]))
        except Exception as exc:
            self.logger.warning("Speech emotion inference error: %s", exc)

        return (1.0, 0.0, 0.0, 0.0)
