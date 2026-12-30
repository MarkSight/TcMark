"""Spectral moments and atomic decomposition. Frequencies in meV, temperatures in K.

Library module used by the other epmech modules: clean, moments, partition, overlap, allen_dynes, ceiling.
"""
from __future__ import annotations

import numpy as np

K_PER_MEV = 11.604518


def clean(w, a):
    """Drop points with ω ≤ 0 and set negative α²F to zero; returns (ω, α²F, fraction of ∫|α²F|dω that was cut off)."""
    w, a = np.asarray(w, float), np.asarray(a, float)
    ok = np.isfinite(w) & np.isfinite(a)
    w, a = w[ok], a[ok]
    tot = np.trapezoid(np.abs(a), w)
    k = w > 0
    lost = 1 - np.trapezoid(np.clip(a[k], 0, None), w[k]) / tot if tot > 0 else np.nan
    return w[k], np.clip(a[k], 0, None), float(lost)


def moments(w, a) -> dict:
    """λ, ω_log, ω₂=√⟨ω²⟩, W=λ⟨ω²⟩ (meV²) and the spectral area."""
    lam = 2 * np.trapezoid(a / w, w)
    wlog = np.exp(2 / lam * np.trapezoid(a / w * np.log(w), w))
    W = 2 * np.trapezoid(a * w, w)
    return {"lam": lam, "wlog": wlog, "w2": np.sqrt(W / lam), "W": W, "area": np.trapezoid(a, w)}


def partition(w, a, wp, Fk):
    """Distribute α²F over the atoms with the weights of the atom-projected phonon density of states: returns (n_atom, n_ω). Points with zero total density of states and nonzero α²F take the weights of neighboring valid points."""
    Fi = np.array([np.interp(w, wp, np.clip(f, 0, None)) for f in np.atleast_2d(Fk)])
    tot = Fi.sum(0)
    good = tot > 1e-9 * tot.max()
    x = np.array([np.interp(w, w[good], f[good] / tot[good]) for f in Fi])
    return a * x / x.sum(0)


def overlap(w, pa, k):
    """Spectral overlap of the atom group k with the other atoms: q(ω) is the estimated share of the group in α²F; returns the λ-weighted average of 4q(1−q) (0 for completely separated frequencies, 1 for equal mixing everywhere),
    and the lower and upper bounds of the λ share obtained by assigning all frequencies with 0.1<q<0.9 to the other atoms or to the group."""
    l = pa.sum(0) / w
    q = pa[k].sum(0) / np.maximum(pa.sum(0), 1e-30)
    f = lambda v: float(np.trapezoid(v * l, w) / np.trapezoid(l, w))  # noqa: E731
    return f(4 * q * (1 - q)), f(q > 0.9), f(q > 0.1)


def allen_dynes(lam, wlog, w2, mu=0.10, corrections=True):
    """Allen–Dynes Tc (K); with corrections=False the factors f1 and f2 are omitted. Frequencies in meV."""
    lam, wlog, w2 = (np.asarray(x, float) for x in (lam, wlog, w2))
    den = lam - mu * (1 + 0.62 * lam)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        tc = np.where(den > 0, wlog * K_PER_MEV / 1.2 * np.exp(-1.04 * (1 + lam) / np.where(den > 0, den, 1)), 0.0)
    if corrections:
        l1, l2 = 2.46 * (1 + 3.8 * mu), 1.82 * (1 + 6.3 * mu) * w2 / wlog
        tc = tc * (1 + (lam / l1) ** 1.5) ** (1 / 3) * (1 + (w2 / wlog - 1) * lam**2 / (lam**2 + l2**2))
    return tc


def ceiling(W):
    """Tc (K) in the strong-coupling limit (μ*=0): 0.1827·√W."""
    return 0.1827 * np.sqrt(W) * K_PER_MEV
