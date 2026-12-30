"""Direct test of the atomic decomposition: exact atom-resolved η_κ and W_κ from the Cartesian electron–phonon matrices of ph.x (a2Fq2r.*), compared with the approximation that distributes them by the weights of the phonon density of states at the same frequency.

By completeness of the eigenvectors, W=Σ_κ η_κ/M_κ with η_κ∝Σ_q Σ_a γ_{κa,κa}(q), without any projection approximation. The exact λ_κ is Re[u_κ*(γu)_κ]/ω² (symmetric distribution of the interference terms).
Both job directories (elph_dir/a2Fq2r.*) and flat data-package directories (a2Fq2r.* next to ph.dyn*) can be read directly.

Usage: python -m epmech.partcheck --out results/partition_check.json NAME=JOB_DIRECTORY ...
Convergence checks: add --isig 3 4 5 6 (broadening indices) and --q 1 2 3 (selected q points only); the keys are NAME/isigN.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from .moments import overlap

RY_MEV = 13605.693


def read_blocks(path):
    """The 3N×3N complex matrices of all q of the star in one file."""
    t = Path(path).read_text().splitlines()
    out, i = [], 0
    while i < len(t):
        if "Dynamical  Matrix in cartesian" not in t[i]:
            i += 1
            continue
        q = tuple(float(x) for x in re.findall(r"-?\d+\.\d+", t[i + 2])[:3])
        i += 4
        d = {}
        while i < len(t) and re.fullmatch(r"\s+\d+\s+\d+\s*", t[i]):
            a, b = map(int, t[i].split())
            m = np.array([[float(x) for x in t[i + k].split()] for k in (1, 2, 3)])
            d[a - 1, b - 1] = m[:, ::2] + 1j * m[:, 1::2]
            i += 4
        n = max(a for a, _ in d) + 1
        out.append((q, np.block([[d[a, b] for b in range(n)] for a in range(n)])))
    return out


def masses(path):
    t = Path(path).read_text().splitlines()
    nt, na = map(int, t[2].split()[:2])
    sp = {int(m[1]): (m[2].strip(), float(m[3])) for m in (re.match(r"\s+(\d+)\s+'(.*?)'\s+([\d.]+)", x) for x in t) if m}
    s = next(i for i, x in enumerate(t) if re.match(r"\s+1\s+'", x)) + nt
    at = [int(t[s + i].split()[1]) for i in range(na)]
    return [sp[k][0] for k in at], np.array([sp[k][1] for k in at])  # mass unit m_e/2 (Ry atomic units)


def check(d, isig=4, broad=1.5, qs=None):
    d = Path(d)
    nq = int((d / "ph.dyn0").read_text().split()[3])
    el, M = masses(d / "ph.dyn1")
    n = len(el)
    ms = np.repeat(M, 3)
    w, g, e2, lk, tr, ac = [], [], [], [], np.zeros(n), []
    miss = 0
    for iq in qs or range(1, nq + 1):
        f = d / f"elph_dir/a2Fq2r.{50 + isig}.{iq}"
        f = f if f.exists() else d / f.name
        if not f.exists() or not (d / f"ph.dyn{iq}").exists():
            miss += 1
            continue
        D = {tuple(np.round(q, 6)): m for q, m in read_blocks(d / f"ph.dyn{iq}")}
        for q, G in read_blocks(f):
            H = D[tuple(np.round(q, 6))]
            H = (H + H.conj().T) / 2 / np.sqrt(np.outer(ms, ms))
            G = (G + G.conj().T) / 2
            x, v = np.linalg.eigh(H)
            tr += np.real(np.diag(G)).reshape(n, 3).sum(1)
            om = np.sign(x) * np.sqrt(np.abs(x)) * RY_MEV
            u = v / np.sqrt(ms)[:, None]
            Gu = G @ u
            c = np.real(u.conj() * Gu).reshape(n, 3, -1).sum(1)
            ac.append(np.arange(3 * n) < 3 if np.allclose(q, 0, atol=1e-6) else np.zeros(3 * n, bool))  # the three acoustic branches at Γ: exactly zero frequency, numerical residuals
            w.append(om), g.append(c.sum(0)), lk.append(c.T), e2.append((np.abs(v) ** 2).reshape(n, 3, -1).sum(1).T)
    w, g, lk, e2 = np.concatenate(w), np.concatenate(g), np.concatenate(lk), np.concatenate(e2)
    k = w > 1
    ac = np.concatenate(ac)
    imag, low = int(((w < -1) & ~ac).sum()), int(((w <= 1) & ac).sum())
    w, g, lk, e2 = w[k], np.clip(g[k], 0, None), lk[k], e2[k]
    x = np.linspace(0.5, w.max() + 6, 3000)
    ker = np.exp(-0.5 * ((x[:, None] - w) / broad) ** 2)
    a2f, F = ker @ (g / w), ker @ e2
    pa = a2f[:, None] * F / np.maximum(F.sum(1, keepdims=True), 1e-12)
    els = list(dict.fromkeys(el))
    s = lambda v: np.array([v[[i for i, z in enumerate(el) if z == a]].sum() for a in els])  # noqa: E731
    ov = [round(overlap(x, pa.T, np.array([z == a for z in el]))[0], 3) for a in els]
    nm = lambda v: (v / v.sum()).round(3).tolist()  # noqa: E731
    wk = lk.sum(0)  # sum of the atomic contributions mode by mode; equals tr/M without imaginary modes, and with them both sides count real-frequency modes only
    W_ex, W_ap = s(wk), s(np.trapezoid(pa * x[:, None], x, axis=0))
    eta_ex, eta_ap = s(M * wk), s(M * np.trapezoid(pa * x[:, None], x, axis=0))
    lam_ex, lam_ap = s((lk / w[:, None] ** 2).sum(0)), s(np.trapezoid(pa / x[:, None], x, axis=0))
    scale = np.trapezoid(a2f * x, x) / g.sum()  # normalization between the broadened integral and the sum over modes
    return {"elements": els, "mass_ratio": round(float(M.max() / M.min()), 2), "nq": len(qs or range(nq)), "missing_q": miss, "imaginary": imag, "acoustic_low": low, "modes": int(k.size), "W_sum": float(g.sum()), "lam_sum": float((g / w**2).sum()), "W_exact": nm(W_ex), "W_approx": nm(W_ap), "eta_exact": nm(eta_ex), "eta_approx": nm(eta_ap), "lam_exact": nm(lam_ex), "lam_approx": nm(lam_ap),
            "overlap": ov,
            "eta_total_ratio": round(float(eta_ap.sum() / scale / eta_ex.sum()), 3), "sum_rule": round(float(g.sum() / (tr / M).sum()), 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path), ap.add_argument("jobs", nargs="+")
    ap.add_argument("--isig", nargs="+", type=int, default=[4]), ap.add_argument("--q", nargs="+", type=int)
    a = ap.parse_args()
    r = {}
    for j in a.jobs:
        n, d = j.split("=", 1)
        for s in a.isig:
            k = n if len(a.isig) == 1 else f"{n}/isig{s}"
            r[k] = check(d, isig=s, qs=a.q)
            print(k, json.dumps(r[k], ensure_ascii=False))
    a.out.write_text(json.dumps(r, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
