"""Linearized isotropic Eliashberg equations (matrix form of Allen and Dynes 1975): Tc, δTc/δα²F(ω) and partial isotope coefficients.

K_mn = λ(m−n) + λ(m+n+1) − 2μ*_N − δ_mn [2m+1 + λ(0) + 2Σ_{l=1..m} λ(l)]; T = Tc when the largest eigenvalue is zero.
Cutoff ω_N = CUT·ω_ph, 1/μ*_N = 1/μ* + ln(ω_ph/ω_N), with ω_ph the highest frequency of α²F.

Library module: use Solver(w, a, mu).tc(), .derivative(T) and isotope(). Frequencies w in meV, temperatures in K.
"""
from __future__ import annotations

import numpy as np
from scipy.fft import irfft, next_fast_len, rfft
from scipy.sparse.linalg import LinearOperator, eigsh

from .moments import K_PER_MEV, allen_dynes, moments

CUT = 8.0
TOP = 1e-3  # ω_ph: highest frequency at which α²F exceeds this fraction of its maximum


def _wt(w):
    d = np.diff(w)
    return np.r_[d / 2, 0] + np.r_[0, d / 2]


class Solver:
    def __init__(self, w, a, mu=0.10):
        self.w, self.a, self.q = np.asarray(w, float), np.asarray(a, float), _wt(np.asarray(w, float))
        self.wph = self.w[self.a > TOP * self.a.max()].max()
        self.mu = mu

    def _size(self, T):
        N = max(int(np.ceil((CUT * self.wph / (np.pi * T / K_PER_MEV) - 1) / 2)), 24)
        wN = (2 * N + 1) * np.pi * T / K_PER_MEV
        if self.mu == 0:
            return N, 0.0
        inv = 1 / self.mu + np.log(self.wph / wN)
        if inv <= 0:
            raise ValueError("μ* is incompatible with the cutoff")
        return N, 1 / inv

    def _kernel(self, T, N):
        nu = 2 * np.pi * T / K_PER_MEV * np.arange(2 * N + 1)
        return 2 * self.w[None] / (self.w[None] ** 2 + nu[:, None] ** 2)  # λ(l) = Σ kernel·α²F·dω

    def _op(self, lam, N, mu):
        """Return (action of the non-diagonal part of K, diagonal D): K = L − D, L contains λ(m−n)+λ(m+n+1)−2μ*. Toeplitz and Hankel parts are applied with FFTs."""
        D = 2 * np.arange(N) + 1 + lam[0] + 2 * np.r_[0, np.cumsum(lam[1:N])]
        n = next_fast_len(3 * N, real=True)
        ft = rfft(np.r_[lam[N - 1:0:-1], lam[:N]], n)  # λ(m−n)
        fh = rfft(lam[1:2 * N], n)  # λ(m+n+1)

        def L(v):
            v = np.asarray(v).ravel()
            t = irfft(ft * rfft(v, n), n)[N - 1:2 * N - 1]
            h = irfft(fh * rfft(v[::-1], n), n)[N - 1:2 * N - 1]
            return t + h - 2 * mu * v.sum()

        return L, D

    def rho(self, T, vec=False):
        """Largest eigenvalue of D^{-1/2} L D^{-1/2} minus one; same sign as the largest eigenvalue of K and crossing zero with it."""
        N, mu = self._size(T)
        ker = self._kernel(T, N)
        L, D = self._op(ker @ (self.a * self.q), N, mu)
        r = 1 / np.sqrt(D)
        A = LinearOperator((N, N), matvec=lambda x: r * L(r * np.ravel(x)), dtype=float)
        e, u = eigsh(A, k=1, which="LA", v0=r, tol=1e-10)
        return (e[0] - 1, u[:, 0] * r, ker, N) if vec else e[0] - 1

    def tc(self, tmin=0.05, tol=1e-5):
        """Tc (K); returns 0 below tmin."""
        m = moments(self.w, self.a)
        t0 = max(float(allen_dynes(m["lam"], m["wlog"], m["w2"], self.mu)), tmin)
        lo, hi = t0 / 1.15, t0 * 1.15
        while self.rho(hi) > 0:
            lo, hi = hi, hi * 1.4
        while self.rho(lo) < 0:
            hi, lo = lo, lo / 1.4
            if hi <= tmin:
                return 0.0
        x0, x1 = np.log(lo), np.log(hi)
        f0, f1 = self.rho(lo), self.rho(hi)
        for _ in range(60):  # regula falsi with a bisection-style safeguard
            x = x1 - f1 * (x1 - x0) / (f1 - f0)
            f = self.rho(np.exp(x))
            if abs(f) < 1e-9 or x1 - x0 < tol:
                return float(np.exp(x))
            if f > 0:
                x0, f0, f1 = x, f, f1 / 2
            else:
                x1, f1, f0 = x, f, f0 / 2
        raise RuntimeError("Tc did not converge")

    def derivative(self, T):
        """R(ω) = δTc/δα²F(ω) (K/meV): −(∂ρ/∂α²F)/(∂ρ/∂T). ∂ρ/∂T is obtained by central differences with μ* at the fixed cutoff frequency (eigenvector fixed)."""
        _, v, ker, N = self.rho(T, vec=True)
        c = np.correlate(v, v, "full")[N - 1:]
        wl = np.zeros(2 * N + 1)
        wl[:N] += c
        wl[1:N] += c[1:]  # Σ_mn v_m v_n λ(|m−n|)
        wl[1:2 * N] += np.convolve(v, v)  # Σ v_m v_n λ(m+n+1)
        tail = np.r_[np.cumsum((v**2)[::-1])[::-1], 0]  # Σ_{m≥l} v_m²
        wl[0] -= tail[0]
        wl[1:N] -= 2 * tail[1:N]
        dr = wl @ ker
        h, f = 1e-3, []
        for t in (T * (1 - h), T * (1 + h)):  # first-order change of vᵀKv at fixed eigenvector
            wN = (2 * N + 1) * np.pi * t / K_PER_MEV
            mu = 0.0 if self.mu == 0 else 1 / (1 / self.mu + np.log(self.wph / wN))
            L, D = self._op(self._kernel(t, N) @ (self.a * self.q), N, mu)
            f.append(v @ L(v) - v @ (D * v))
        return -dr * 2 * h * T / (f[1] - f[0])


def isotope(w, a_parts, R, T):
    """Partial isotope coefficients α_κ = (1/2Tc)∫α²F_κ d[ωR]/dω dω. Their sum is the total isotope coefficient (μ* at the cutoff unchanged)."""
    g = np.gradient(w * R, w)
    return np.trapezoid(np.atleast_2d(a_parts) * g, w, axis=1) / (2 * T)
