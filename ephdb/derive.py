"""Compute λ, ω_log and ω₂ from α²F(ω).

Trapezoidal rule, frequencies in meV, grid points at ω=0 excluded; divide by k_B to convert to K.
λ=2∫α²F/ω dω; ω_log=exp[(2/λ)∫α²F lnω/ω dω]; ω₂=√[(2/λ)∫α²F ω dω].
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

KB_MEV_PER_K = 0.08617333262  # Boltzmann constant in meV/K


@dataclass(frozen=True)
class Moments:
    lam: float
    wlog_meV: float
    w2_meV: float

    @property
    def wlog_K(self) -> float:
        return self.wlog_meV / KB_MEV_PER_K

    @property
    def w2_K(self) -> float:
        return self.w2_meV / KB_MEV_PER_K


def moments_from_spectrum(freq_meV, a2f) -> Moments:
    w = np.asarray(freq_meV, dtype=float)
    a = np.asarray(a2f, dtype=float)
    if w.shape != a.shape:
        raise ValueError("frequency and α²F lengths differ")
    m = w > 0
    w, a = w[m], a[m]
    if w.size < 2:
        return Moments(math.nan, math.nan, math.nan)
    lam = float(2.0 * np.trapezoid(a / w, w))
    if not (lam > 0 and math.isfinite(lam)):
        return Moments(lam, math.nan, math.nan)
    wlog = float(math.exp(2.0 / lam * np.trapezoid(a / w * np.log(w), w)))
    w2sq = 2.0 / lam * float(np.trapezoid(a * w, w))
    w2 = math.sqrt(w2sq) if w2sq > 0 else math.nan
    return Moments(lam, wlog, w2)
