"""Canonical d-band tight-binding theory: the same hopping integrals give the variation of the Hopfield parameter η and of the on-site force constant Φ with the filling of the d band.

The hopping integrals use Andersen's canonical ratios ddσ:ddπ:ddδ = −6:4:−1 and decay as exp[−q(R/d−1)]; the repulsive energy varies as exp[−p(R/d−1)], with a strength fixed by the equilibrium condition dE/dV=0. q and p take typical values of the second-moment-potential literature, and results are also given over their range.
The matrix element of the perturbation δH from displacing one atom is D(k,k′)=c_k†[G(k′)−G(k)]c_k′ with G(k)=Σ_R ∇t(R)e^{ik·R}; it gives both η=(1/N)Σ|D|²δδ and the second-order energy term.
Energy unit: |ddπ|/4 at unit nearest-neighbor distance; results are given in units of W_d/d² (W_d=√(12μ₂), rectangular band width).

This module is imported by the other epmech modules and has no command line.
"""
from __future__ import annotations

import numpy as np

CANON = (-6.0, 4.0, -1.0)
Q_HOP, P_REP = 2.7, 10.5


def hop(R, q_=Q_HOP):
    """Slater–Koster d–d hopping matrix (xy, yz, zx, x²−y², 3z²−r²) for the real-space vector R, in units of the nearest-neighbor distance."""
    r = np.linalg.norm(R)
    s, p, d = (c * np.exp(-q_ * (r - 1)) for c in CANON)
    # built from the real l=2 spherical tensors: |m⟩ corresponds to a traceless symmetric tensor Q_m, and projection about the bond axis gives the σ, π, δ components
    n = R / r
    q = np.zeros((5, 3, 3))
    a = 1 / np.sqrt(2)
    q[0][0, 1] = q[0][1, 0] = q[1][1, 2] = q[1][2, 1] = q[2][2, 0] = q[2][0, 2] = a
    q[3] = np.diag([a, -a, 0])
    q[4] = np.diag([-1, -1, 2]) / np.sqrt(6)
    nn = np.einsum("mij,i,j->m", q, n, n)  # Q:nn
    v = np.einsum("mij,j->mi", q, n)
    sig = 1.5 * np.outer(nn, nn)
    pi = 2 * (v @ v.T - np.outer(nn, nn))
    return s * sig + p * pi + d * (np.eye(5) - sig - pi)


def deriv(R, q_, h=1e-4):
    """∇t and Tr ∇∇t (central differences)."""
    e = np.eye(3) * h
    f0 = hop(R, q_)
    fp, fm = [hop(R + x, q_) for x in e], [hop(R - x, q_) for x in e]
    return np.array([(a - b) / (2 * h) for a, b in zip(fp, fm)]), sum(a + b - 2 * f0 for a, b in zip(fp, fm)) / h**2


def neighbours(kind):
    if kind == "fcc":
        return [np.array(x, float) / np.sqrt(2) for x in _perm((1, 1, 0))], 1
    if kind == "bcc":
        return [np.array(x, float) / np.sqrt(3) for x in _perm((1, 1, 1)) + _perm((2, 0, 0))], 1
    raise KeyError(kind)


def _perm(v):
    from itertools import permutations, product
    return sorted({tuple(s * x for s, x in zip(sg, p)) for p in permutations(v) for sg in product((1, -1), repeat=3)})


def solve(kind, nk=32, ne=600, sigma=0.02, q=Q_HOP, p=P_REP):
    """Return η and Φ in units of W_d/d², and the DOS, as functions of the number of d electrons (dict of arrays)."""
    Rs, _ = neighbours(kind)
    t = np.array([hop(R, q) for R in Rs])
    g, lap = zip(*(deriv(R, q) for R in Rs))
    g, lap = np.array(g), np.array(lap)
    B = np.array([[-1, 1, 1], [1, -1, 1], [1, 1, -1]]) / np.sqrt(3) if kind == "bcc" else np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]]) / np.sqrt(2)
    rec = 2 * np.pi * np.linalg.inv(B).T
    x = (np.arange(nk) + 0.5) / nk - 0.5
    k = np.stack(np.meshgrid(x, x, x, indexing="ij"), -1).reshape(-1, 3) @ rec
    ph = np.exp(1j * k @ np.array(Rs).T)
    H, G, L = np.einsum("kr,rab->kab", ph, t), np.einsum("kr,rxab->kxab", ph, g), np.einsum("kr,rab->kab", ph, lap)
    e, c = np.linalg.eigh(H)
    n = len(k)
    P = np.einsum("kai,kbi->kiab", c, c.conj()).reshape(-1, 25)
    GP = np.einsum("kxab,kbi,kci->kixac", G, c, c.conj()).reshape(n * 5, -1)
    GPG = np.einsum("kxab,kbi,kci,kxdc->kiad", G, c, c.conj(), G.conj()).reshape(-1, 25)  # summed over x
    LP = np.einsum("kab,kbi,kai->ki", L, c, c.conj()).real.ravel()
    rd = -q * np.array([np.linalg.norm(R) for R in Rs])[:, None, None] * t
    VP = np.einsum("kr,rab,kbi,kai->ki", ph, rd, c, c.conj()).real.ravel()
    e = e.ravel()
    mu2 = np.trace(np.einsum("rab,rbc->ac", t, t.transpose(0, 2, 1))) / 5
    Wd = np.sqrt(12 * mu2)
    E = np.linspace(e.min() - 0.1 * Wd, e.max() + 0.1 * Wd, ne)
    dE = E[1] - E[0]
    # histogram first, then Gaussian broadening
    ib = np.clip(((e - E[0]) / dE + 0.5).astype(int), 0, ne - 1)
    ker = np.exp(-0.5 * ((E[:, None] - E[None]) / (sigma * Wd)) ** 2)
    ker /= ker.sum(0) * dE

    def hist(v):
        out = np.zeros((ne,) + v.shape[1:], complex)
        np.add.at(out, ib, v)
        return np.tensordot(ker, out, 1) / n
    Vx = hist(VP[:, None])[:, 0].real
    A, Bm, C, Lx, N = hist(P).reshape(ne, 5, 5), hist(GPG).reshape(ne, 5, 5), hist(GP).reshape(ne, 3, 5, 5), hist(LP[:, None])[:, 0].real, hist(np.ones((len(e), 1)))[:, 0].real
    # X(E,E′)=Σ_x Σ|c†(G′−G)c′|²δδ; G†=−G
    AB = np.einsum("eab,fba->ef", A, Bm).real
    # cross term −2Re Tr[P G′ P′ G†]=−2Re Tr[(PG†)(G′P′)], where PG†=(GP)†
    CC = np.einsum("exab,fxba->ef", C.conj().transpose(0, 1, 3, 2), C).real
    X = AB + AB.T - 2 * CC
    f = np.cumsum(N) * dE  # filling per spin and atom
    zd = 2 * f
    Eb = 2 * np.cumsum(N * E) * dE
    first = 2 * 2 * np.cumsum(Lx) * dE / 3  # two spins, t(0,R) and t(R,0)
    r_ = np.array([np.linalg.norm(R) for R in Rs])
    u_ = np.exp(-p * (r_ - 1))
    # pressure of the band energy under uniform expansion: dE_b/dlnR=2Σ_occ⟨Σ_R R·∇t⟩, given by Vx from hist; the repulsion strength makes the total pressure zero
    Crep = -(2 * np.cumsum(Vx) * dE) / (0.5 * (-p * r_ * u_).sum())
    rep = Crep * ((p * p - 2 * p / r_) * u_).sum() / 3
    den = E[None] - E[:, None]
    Y = np.where(den > 0.5 * dE, X / np.where(den > 0, den, 1), 0)  # e occupied, f empty
    cum = np.cumsum(np.cumsum(Y, 0)[:, ::-1], 1)[:, ::-1]
    second = np.array([-2 * 2 * cum[i, i + 1] if i + 1 < ne else 0 for i in range(ne)]) * dE**2 / 3
    eta = np.diag(X) / np.maximum(N, 1e-9)
    u = Wd  # d=1
    return {"E": E / Wd, "zd": zd, "N": N * Wd, "eta": eta / u, "first": first / u, "rep": rep / u, "second": second / u, "Phi": (first + rep + second) / u, "Eb": Eb / Wd, "Wd": Wd, "X": X}


def binary(delta, nk=32, ne=500, sigma=0.02, q=Q_HOP):
    """CsCl-ordered bcc lattice: the two kinds of atoms have the same hopping integrals and d levels differing by delta·W_d. Returns N(E_F)·W_d per atom and the compound value η=η_A+η_B (in units of W_d/d²) as functions of the mean number of d electrons.

    The matrix element for displacing atom κ is D=c_κ†(k)y_κ(k′)+y_κ†(k)c_κ(k′), where y is the κ component of G(k)c(k); for delta=0 it reproduces the monatomic lattice.
    """
    Rs, _ = neighbours("bcc")
    odd = np.array([abs(R[0]) > 0.1 and abs(R[1]) > 0.1 for R in Rs])  # the eight nearest neighbors connect unlike atoms, the six second neighbors like atoms
    t, g = np.array([hop(R, q) for R in Rs]), np.array([deriv(R, q)[0] for R in Rs])
    x = (np.arange(nk) + 0.5) / nk - 0.5
    k = np.stack(np.meshgrid(x, x, x, indexing="ij"), -1).reshape(-1, 3) * 2 * np.pi * np.sqrt(3) / 2  # edge of the simple cubic cell 2/√3
    ph, n = np.exp(1j * k @ np.array(Rs).T), len(k)
    Wd = np.sqrt(12 * np.trace(np.einsum("rab,rbc->ac", t, t.transpose(0, 2, 1))) / 5)
    H, G = np.zeros((n, 10, 10), complex), np.zeros((n, 3, 10, 10), complex)
    for m, a, b in ((odd, 0, 5), (odd, 5, 0), (~odd, 0, 0), (~odd, 5, 5)):
        H[:, a:a + 5, b:b + 5] = np.einsum("kr,rab->kab", ph[:, m], t[m])
        G[:, :, a:a + 5, b:b + 5] = np.einsum("kr,rxab->kxab", ph[:, m], g[m])
    H += np.diag(np.r_[np.full(5, -0.5), np.full(5, 0.5)]) * delta * Wd
    e, c = np.linalg.eigh(H)
    y = np.einsum("kxab,kbi->kxai", G, c)
    e = e.ravel()
    E = np.linspace(e.min() - 0.1 * Wd, e.max() + 0.1 * Wd, ne)
    dE = E[1] - E[0]
    ib = np.clip(((e - E[0]) / dE + 0.5).astype(int), 0, ne - 1)
    ker = np.exp(-0.5 * ((E[:, None] - E[None]) / (sigma * Wd)) ** 2)
    ker /= ker.sum(0) * dE

    def hist(v):
        v = v.reshape(len(e), -1)
        o = np.zeros((ne, v.shape[1]), complex)
        for j in range(v.shape[1]):
            o[:, j] = np.bincount(ib, v[:, j].real, ne) + 1j * np.bincount(ib, v[:, j].imag, ne)
        return ker @ o / n
    N, X = hist(np.ones(len(e)))[:, 0].real, np.zeros(ne)
    for s in (slice(0, 5), slice(5, 10)):
        cs, ys = c[:, s], y[:, :, s]
        A = hist(np.einsum("kai,kbi->kiab", cs, cs.conj())).reshape(ne, 5, 5)
        B = hist(np.einsum("kxai,kxbi->kiab", ys, ys.conj())).reshape(ne, 5, 5)
        C = hist(np.einsum("kxai,kbi->kixab", ys, cs.conj())).reshape(ne, 3, 5, 5)
        X += 2 * np.einsum("eab,eba->e", A, B).real + 2 * np.einsum("exab,exba->e", C, C).real
    return {"E": E / Wd, "zd": np.cumsum(N) * dE, "N": N * Wd / 2, "eta": X / np.maximum(N, 1e-9) / Wd}
