"""Measure sudden rises in loudness in a stream of sound. Causal.

Only this one number every few milliseconds leaves the module; it cannot be
turned back into speech or music.
"""

from __future__ import annotations

import numpy as np

RATE = 22_050
HOP, WINDOW = 110, 512  # About 5 ms and 23 ms.
HOP_MS = 1000 * HOP / RATE
LOOK_BACK = 2  # Hops between the spectra that are compared.


class OnsetMeter:
    """Feed mono samples at RATE; read one strength per hop."""

    def __init__(self):
        self._shape = np.hanning(WINDOW)
        self._samples = np.zeros(WINDOW - HOP, np.float32)
        self._spectra = [np.zeros(WINDOW // 2 + 1)] * LOOK_BACK
        self._usual = 0.0

    def add(self, samples: np.ndarray) -> list[float]:
        self._samples = np.concatenate([self._samples, samples])
        strengths = []
        while len(self._samples) >= WINDOW:
            window = self._samples[:WINDOW] * self._shape
            self._samples = self._samples[HOP:]
            spectrum = np.log1p(100 * np.abs(np.fft.rfft(window)))
            rise = np.maximum(0, spectrum - self._spectra[0]).mean()
            self._spectra = [*self._spectra[1:], spectrum]
            self._usual += (rise - self._usual) * 0.01
            strengths.append(float(max(0.0, rise - self._usual)))
        return strengths

    @property
    def waiting_ms(self) -> float:
        """Sound taken in that is not part of a finished hop yet."""
        return 1000 * (len(self._samples) - (WINDOW - HOP)) / RATE
