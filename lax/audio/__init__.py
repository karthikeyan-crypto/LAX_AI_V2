"""Audio & Speech Package for LAX (Capture, Playback, Silero VAD, Continuous Listening, Optional Speaker Verification, ASR, Piper TTS, Headphone Barge-In)."""

from __future__ import annotations

import math
from array import array
from typing import Any, Iterable, Sequence

try:
    import numpy as np  # type: ignore[import-not-found]
except ImportError:

    class Float32PcmArray:
        """Lightweight stdlib `array('f')` drop-in for 1-D float32 PCM buffers when NumPy is absent."""

        dtype: str = "float32"
        ndim: int = 1

        def __init__(self, values: Iterable[float] | bytes = ()) -> None:
            if isinstance(values, (bytes, bytearray)):
                arr = array("f")
                arr.frombytes(values)
                self._buf = arr
            elif isinstance(values, Float32PcmArray):
                self._buf = array("f", values._buf)
            else:
                self._buf = array("f", (float(v) for v in values))

        @property
        def size(self) -> int:
            return len(self._buf)

        @property
        def shape(self) -> tuple[int]:
            return (len(self._buf),)

        def __len__(self) -> int:
            return len(self._buf)

        def __getitem__(self, item: int | slice) -> Any:
            if isinstance(item, slice):
                return Float32PcmArray(self._buf[item])
            return self._buf[item]

        def astype(self, _dtype: Any = None) -> Float32PcmArray:
            return Float32PcmArray(self._buf)

        def tolist(self) -> list[float]:
            return list(self._buf)

        def tobytes(self) -> bytes:
            return self._buf.tobytes()

        def reshape(self, * dims: int) -> Float32PcmArray:
            return self

        def mean(self, axis: int | None = None) -> Float32PcmArray:
            return self

    class _StdlibNumpyShim:
        """Minimal 1-D float32 array shim used only when third-party `numpy` is not installed."""

        float32 = "float32"
        ndarray = Float32PcmArray
        pi = math.pi

        @staticmethod
        def zeros(length: int, dtype: Any = None) -> Float32PcmArray:
            return Float32PcmArray([0.0] * max(0, int(length)))

        @staticmethod
        def array(values: Iterable[float], dtype: Any = None) -> Float32PcmArray:
            return Float32PcmArray(values)

        @staticmethod
        def concatenate(buffers: Sequence[Float32PcmArray]) -> Float32PcmArray:
            merged: list[float] = []
            for b in buffers:
                merged.extend(b.tolist())
            return Float32PcmArray(merged)

        @staticmethod
        def linspace(start: float, stop: float, num: int, endpoint: bool = True, dtype: Any = None) -> Float32PcmArray:
            n = max(0, int(num))
            if n == 0:
                return Float32PcmArray()
            if n == 1:
                return Float32PcmArray([float(start)])
            denom = (n - 1) if endpoint else n
            step = (stop - start) / float(denom)
            return Float32PcmArray([start + i * step for i in range(n)])

        @staticmethod
        def sin(arr: Float32PcmArray) -> Float32PcmArray:
            return Float32PcmArray([math.sin(x) for x in arr.tolist()])

        @staticmethod
        def interp(x_new: Float32PcmArray, x_old: Float32PcmArray, y_old: Float32PcmArray) -> Float32PcmArray:
            xs = x_old.tolist()
            ys = y_old.tolist()
            n = len(xs)
            if n == 0:
                return Float32PcmArray()
            if n == 1:
                return Float32PcmArray([ys[0]] * len(x_new))
            out: list[float] = []
            for x in x_new.tolist():
                if x <= xs[0]:
                    out.append(ys[0])
                elif x >= xs[-1]:
                    out.append(ys[-1])
                else:
                    pos = x * (n - 1)
                    idx = min(n - 2, max(0, int(pos)))
                    frac = pos - idx
                    out.append(ys[idx] + frac * (ys[idx + 1] - ys[idx]))
            return Float32PcmArray(out)

    np = _StdlibNumpyShim()  # type: ignore[assignment]
