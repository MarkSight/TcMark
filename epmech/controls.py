"""Controls for confounding factors: group difference, band shape, bond length, magnetic elements, atomic decomposition, lattice stacking, breakpoint and the conventions of the comparison with experiment.

Usage: python -m epmech.controls --lib --work --dwidth --out results (run after atomic, robust and sensitivity).

Output: results/controls_claims.json and CSV tables; the figure data are written back to <work>/atomic_fig.pkl.
"""
from __future__ import annotations

import argparse
import json
import pickle
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from pymatgen.core import Composition, Element, Structure

from . import dband
from .atomic import AMU, EV_A2, between_within, ci, cv, group, is_tm, r2, ridge, row
from .moments import allen_dynes, moments, overlap, partition, clean
from .robust import _wilson, breakpoint_fit, invert, shares, slope, within

ln = np.log
MAG = {"Cr", "Mn", "Fe", "Co", "Ni"}
FCC_NN = 2 ** (1 / 6)  # nearest-neighbor distance of an fcc crystal with volume v per atom = FCC_NN·v^(1/3)
BCC_NN = 3**0.5 / 2 * 2 ** (1 / 3)
Q = lambda v: [float(x) for x in v]  # noqa: E731


def frac(f):
    q = Composition(f)
    return {str(e): n / q.num_atoms for e, n in q.items()}


def bands(q, dw, d=None):
    """Average bond scale S=Σx_i W_i/d_i²; if d is given, the band width of each metal is converted to the actual bond length as W_i(d/d_i)^(−q_i) (in the second-moment approximation the width averages linearly with composition)."""
    if any(e not in dw.index for e in q):
        return np.nan
    if d is None:
        return sum(x * dw.S[e] for e, x in q.items())
    return sum(x * dw.Wd[e] * (d / dw.d[e]) ** -dw.q[e] for e, x in q.items()) / d**2


def spread(q):
    """Variance and largest difference of the group numbers, weighted by atomic fraction."""
    g = {e: group(e) for e in q}
    m = sum(g[e] * x for e, x in q.items())
    return m, sum(x * (g[e] - m) ** 2 for e, x in q.items()), max(g.values()) - min(g.values())


def ols(X, Y, cl, B=300, seed=0, names=None):
    """Least-squares coefficients (each column of X × each column of Y) and 95% intervals from resampling the groups cl; returns {y: [[coefficient, lower, upper] per x]} and the bootstrap samples."""
    f = lambda i: np.linalg.lstsq(X[i], Y[i], rcond=None)[0]  # noqa: E731
    r = np.random.default_rng(seed)
    b = np.array([f(np.concatenate([cl[k] for k in r.integers(0, len(cl), len(cl))])) for _ in range(B)])
    p = f(slice(None))
    lo, hi = np.quantile(b, [0.025, 0.975], 0)
    return {n: [[float(p[k, j]), float(lo[k, j]), float(hi[k, j])] for k in range(X.shape[1])] for j, n in enumerate(names)}, b


def exponents(v, S="S", Z=(), g=None, B=300):
    """Within-stratum (g) regression of ln{η,Φ,Φ_geo,λ,M̄W} on lnS and the additional variables Z; the compensation 1−β_λ/β_η comes from the same resampling."""
    v = v[np.isfinite(v[S])].reset_index(drop=True)
    g = v.stratum if g is None else g
    dm = lambda u: (u - u.groupby(g).transform("mean")).to_numpy()  # noqa: E731
    X = np.c_[tuple([dm(ln(v[S]))] + [dm(v[z]) for z in Z])]
    nm = ("eta", "Phi", "Pg", "lam", "MW")
    o, b = ols(X, np.c_[tuple(dm(ln(v[k])) for k in nm)], list(v.groupby("sys").indices.values()), B, names=nm)
    n = g.map(g.value_counts())
    d = {k: x[0] for k, x in o.items()} | {"n": int((n > 1).sum()), "n_all": len(v), "strata": int(g.nunique()), "sd_S": float(np.sqrt((X[:, 0] ** 2).sum() / max((n > 1).sum() - g[n > 1].nunique(), 1)))}
    c = 1 - b[:, 0, 3] / b[:, 0, 0]
    d["comp"] = [1 - d["lam"][0] / d["eta"][0], *Q(np.quantile(c, [0.025, 0.975]))]
    return d | ({"Z": {k: x[1:] for k, x in o.items()}} if Z else {})


def pairs_table(p, B=300):
    """Substitution within a group: slopes against ΔlnS (with intercept), cluster-resampled by host (composition without the exchanged metal, space group, number of atoms)."""
    p = p.reset_index(drop=True)
    V = p[["dS", "deta", "dPhi", "dPg", "dlam"]].to_numpy()
    cl = list(p.groupby("host").indices.values())
    f = lambda v: np.r_[np.polyfit(v[:, 0], v[:, 1:], 1)[0], np.corrcoef(v[:, 1], v[:, 2])[0, 1], np.corrcoef(v[:, 1], v[:, 3])[0, 1], np.median(np.abs(v[:, 4]))]  # noqa: E731
    r = np.random.default_rng(1)
    b = np.array([f(V[np.concatenate([cl[k] for k in r.integers(0, len(cl), len(cl))])]) for _ in range(B)])
    lo, hi = np.quantile(b, [0.025, 0.975], 0)
    return {n: [float(a), float(x), float(y)] for n, a, x, y in zip(("eta", "Phi", "Pg", "lam", "r", "r_Pg", "abs_lam"), f(V), lo, hi)} | {"n": len(p), "dS": float(np.median(np.abs(V[:, 0])))}


def bete_dos(work, lib, R):
    """BETE-NET: N(E_F) per spin and atom (eV⁻¹), and the projected density of states of each element relative to the average."""
    P, o = pickle.load(open(work / "bete.pkl", "rb")), {}
    for e in R.entry[R.source == "bete_net"]:
        z = P[e]
        st = Structure.from_file(lib / "raw/bete_net/structures" / f"{z['name']}.cif")
        el = [s.specie.symbol for s in st]
        n = np.interp(0, z["E"], z["N"]) * st.volume * 500  # data are per Å³, both spins, per meV; converted to per cell, per spin, per eV (checked on the 424 structures shared with Bercx, median ratio 1.01)
        k = np.array([np.interp(0, z["E"], v) for v in z["Nk"]])
        loc = {a: float(k[[q == a for q in el]].mean() / k.mean()) for a in set(el)} if len(k) == len(el) and k.sum() > 0 else {}
        o[e] = (n / len(el), loc)
    return o


def shape_fit(t, cols, names, B=400):
    """ln y = a·ln(N W_d) + b·lnS (+c·Var g) + constant; ratio is the ratio of the bond-scale exponents of λ and η (same resampling)."""
    o = {"n": len(t)}
    cl = [np.array([i]) for i in range(len(t))]
    one = np.ones(len(t))
    for nm, Z in (("", ["H", "lS"]), ("_vg", ["H", "lS", "vg"]), ("_S", ["lS", "vg"])):
        r, b = ols(np.c_[t[Z].to_numpy(), one], ln(t[cols]).to_numpy(), cl, B, names=names)
        if not nm:
            o["ratio"] = [r["lam"][1][0] / r["eta"][1][0], *Q(np.quantile(b[:, 1, 2] / b[:, 1, 0], [0.025, 0.975]))]
        o["fit" + nm] = {k: dict(zip(Z, v[:-1])) for k, v in r.items()}
    A = np.c_[t[["H", "lS"]].to_numpy(), one]
    o["R2"] = {n: r2(y, A @ np.linalg.lstsq(A, y, rcond=None)[0]) for n, y in zip(names, ln(t[cols]).to_numpy().T)}
    return o


def bpj(j):
    x, y, f, grid, seed = j
    if seed is not None:
        i = np.random.default_rng(seed).integers(0, len(x), len(x))
        x, y, f = x[i], y[i], f[i]
    return breakpoint_fit(x, y, f, grid)


def tb(j):
    k, q, p = j
    o = dband.solve(k, q=q, p=p)
    z = np.linspace(1, 9, 161)
    return {a: np.interp(z, o["zd"], o[a]) for a in ("eta", "Phi", "second", "rep", "first")}


def mu_ad(lam, wlog_K, T):
    """μ* for which the Allen–Dynes formula without correction factors gives T (K); a negative value means the calculated value is below T even without Coulomb repulsion."""
    L = ln(wlog_K / 1.2 / T)
    return (lam - 1.04 * (1 + lam) / L) / (1 + 0.62 * lam)


def _ovl(j):
    w0, a0, p, el = j
    w, a, _ = clean(w0, a0)
    pa = partition(w, a, p["wp"], p["Fk"])
    el = np.array(el)
    return {e: overlap(w, pa, el == e)[0] for e in set(el)} if len(set(el)) > 1 else {el[0]: 0.0}


def wmed(x, w):
    i = np.argsort(x)
    c = np.cumsum(w[i])
    return float(x[i][np.searchsorted(c, c[-1] / 2)])


def main():
    ap = argparse.ArgumentParser()
    for k in ("lib", "work", "dwidth", "out"):
        ap.add_argument("--" + k, required=True, type=Path)
    a = ap.parse_args()
    fd = pickle.load(open(a.work / "atomic_fig.pkl", "rb"))
    R = fd["R"].reset_index(drop=True)
    dw = pd.read_csv(a.dwidth).set_index("element")
    dw["S"] = dw.Wd / dw.d**2
    fx = [frac(f) for f in R.formula]
    Mb = np.array([Composition(f).weight / Composition(f).num_atoms for f in R.formula])
    R["MW"], R["MK"] = R.W * Mb, R.K * Mb
    c = {}
    pool = Pool(16)
    # 1 confounder controls for the conditional exponents: group difference, actual bond length, exclusion of elements
    T = R[R.lat.notna()].copy()
    tx = [fx[i] for i in T.index]
    T["ea"], T["vg"], T["dg"] = map(np.array, zip(*map(spread, tx)))
    T["S"] = [bands(q, dw) for q in tx]
    T["Sv"] = [bands(q, dw, FCC_NN * v ** (1 / 3)) for q, v in zip(tx, T.vol)]
    T["Sn"] = [bands(q, dw, d * (FCC_NN / BCC_NN if l == "bcc" else 1)) for q, d, l in zip(tx, T.dnn.astype(float), T.lat)]
    T["sys"] = ["-".join(sorted(q)) for q in tx]
    T["stratum"] = T.lat + np.digitize(T.ea, np.arange(2.75, 11.8, 0.25)).astype(str)
    T["mag"], T["g11"] = [bool(set(q) & MAG) for q in tx], [any(group(e) == 11 for e in q) for q in tx]
    T["an"] = [f"{Composition(f).anonymized_formula}|{s}|{n}" for f, s, n in zip(T.formula, T.spacegroup, T.n_sites)]
    v = T[T.S.notna()].reset_index(drop=True)
    dm = lambda u: u - u.groupby(v.stratum).transform("mean")  # noqa: E731
    c["r_S_vg"], c["r_S_Sv"] = float(dm(ln(v.S)).corr(dm(v.vg))), float(dm(ln(v.S)).corr(dm(ln(v.Sv))))
    no = ~v.mag & ~v.g11
    cut = {"base": {}, "vg": {"Z": ["vg"]}, "Sv": {"S": "Sv"}, "Sn": {"S": "Sn"}}
    sub = {"dg2": v.dg <= 2, "dg3": v.dg <= 3, "dg4": v.dg >= 4, "nog11": ~v.g11, "nomag": ~v.mag, "clean": no, "dg2_clean": no & (v.dg <= 2), "bete": v.source == "bete_net"}
    jobs = {k: pool.apply_async(exponents, (v,), kw) for k, kw in cut.items()} | {k: pool.apply_async(exponents, (v[m].reset_index(drop=True),)) for k, m in sub.items()}
    jobs |= {"Sv_dg2": pool.apply_async(exponents, (v[v.dg <= 2].reset_index(drop=True), "Sv")), "nomag_vg": pool.apply_async(exponents, (v[~v.mag].reset_index(drop=True),), {"Z": ["vg"]}), "clean_vg": pool.apply_async(exponents, (v[no].reset_index(drop=True),), {"Z": ["vg"]})}
    c["expo"] = {k: j.get() for k, j in jobs.items()}
    c["dg_counts"] = {int(k): int(n) for k, n in v.dg.value_counts().items()}
    fd["ctl"] = {}
    for k in ("dg4", "dg2"):  # points and regression lines have stratum means removed within the same subsample
        q = v[sub[k]]
        fd["ctl"][k] = pd.DataFrame({n: ln(q[y]) - ln(q[y]).groupby(q.stratum).transform("mean") for n, y in (("xS", "S"), ("xe", "eta"))})[q.stratum.map(q.stratum.value_counts()) > 1]
    # 2 exponents at fixed band shape: Bercx (totals) and BETE-NET (η, Φ)
    E = pd.read_parquet(a.work / "res/entries.parquet")
    B_ = fd["vd"].join(E[["W", "entry"]])
    bx = [frac(f) for f in B_.formula]
    B_["MW"] = B_.W * [Composition(f).weight / Composition(f).num_atoms for f in B_.formula] * EV_A2
    B_["MK"] = B_.MW / B_.lam
    N = bete_dos(a.work, a.lib, R)
    t = R[R.entry.isin(N) & R.lat.notna()].copy()
    t["N"] = [N[e][0] for e in t.entry]
    t["Wd"] = [sum(dw.Wd.get(e, np.nan) * x for e, x in fx[i].items()) for i in t.index]
    t["NW"] = t.N * t.Wd
    for z, q in ((B_, bx), (t, [fx[i] for i in t.index])):
        z["ea"], z["vg"], z["dg"] = map(np.array, zip(*map(spread, q)))
        z["S"] = [bands(u, dw) for u in q]
        z["lS"] = ln(z.S)
        z["mag"] = [bool(set(u) & MAG) for u in q]
    t = t[t.S.notna() & (t.NW > 0)]
    for z in (B_, t):
        z["H"] = ln(z.NW)
    nb, nt = ("eta", "K", "lam"), ("eta", "Phi", "lam")
    c["shape"] = {"bercx": shape_fit(B_, ["MW", "MK", "lam"], nb), "bercx_nomag": shape_fit(B_[~B_.mag], ["MW", "MK", "lam"], nb), "bete": shape_fit(t, list(nt), nt), "bete_nomag": shape_fit(t[~t.mag], list(nt), nt)}
    for nm, z in (("bercx", B_), ("bete", t)):
        g = pd.Series(np.digitize(z.ea, np.arange(2.75, 11.8, 0.5)), index=z.index)
        d = lambda u, g=g: u - u.groupby(g).transform("mean")  # noqa: E731
        c["shape"][nm] |= {"r_H_vg": float(d(z.H).corr(d(z.vg))), "NW_med": float(z.NW.median())}
        # within strata: control the electron count only, then add the band shape
        X1, X2 = d(z.lS).to_numpy()[:, None], np.c_[d(z.lS), d(z.H)]
        k = ["MW", "MK", "lam"] if nm == "bercx" else list(nt)
        Y = np.c_[tuple(d(ln(z[u])) for u in k)]
        cl = [np.array([i]) for i in range(len(z))]
        c["shape"][nm]["strata"] = {q: {n: w[0] for n, w in ols(X, Y, cl, 300, names=nb if nm == "bercx" else nt)[0].items()} for q, X in (("S", X1), ("S_H", X2))}
        # N(E_F) and the bond scale enter separately (so the band width does not appear on both sides)
        c["shape"][nm]["N_S"] = {n: w[:2] for n, w in ols(np.c_[ln(z.N), z.lS, np.ones(len(z))], np.c_[tuple(ln(z[u]) for u in k)], cl, 300, names=nb if nm == "bercx" else nt)[0].items()}
    lo = B_[(B_.NW > 4) & (B_.lam < 0.7)].sort_values("NW")
    c["dos_low"] = {"n": len(lo), "formula": lo.formula.tolist(), "elem": int(sum(len(frac(f)) == 1 for f in lo.formula)), "n_gt4": int((B_.NW > 4).sum())}
    fd["shape"] = {"bercx": B_[["formula", "H", "lS", "vg", "dg", "ea", "MW", "MK", "lam"]], "bete": t[["formula", "H", "lS", "vg", "dg", "ea", "eta", "Phi", "lam"]]}
    # 3 substitution pairs
    p = fd["pairs"]
    p = p[p.tm].copy()
    G = ln(R.Pg.to_numpy(float))
    p["dPg"] = G[p.j] - G[p.i]
    p["mag"] = [bool((set(fx[i]) | set(fx[j])) & MAG) for i, j in zip(p.i, p.j)]
    p["r1"], p["r2"] = [row(e) for e in p.e], [row(e) for e in p.e2]
    I, A = p[p.typ == "iso"], p[p.typ == "adj"]
    ps = {"iso": I, "iso_half": I[I.x >= 0.5], "iso_35": I[(I.r1 == 4) & (I.r2 == 6)], "iso_nomag": I[~I.mag], "adj": A, "adj_nomag": A[~A.mag], "adj_half": A[A.x >= 0.5]}
    c["pairs"] = dict(zip(ps, pool.map(pairs_table, ps.values())))
    # 4 sample dependence of the elemental exponents
    d = fd["el"]
    d = d[d.index.isin(dw.index)].assign(S=dw.S)
    d["g"] = [group(e) for e in d.index]
    es = {"all": d, "nog11": d[d.g < 11], "nomag": d[~d.index.isin(MAG)], "clean": d[(d.g < 11) & ~d.index.isin(MAG)], "g46": d[d.g.between(4, 6)]}
    c["elem"] = {}
    for nm, q in es.items():
        o = {"n": len(q)}
        for k in ("eta", "Phi", "ratio"):
            x, y = ln(q.S), ln(q[k])
            xg, yg = x - x.groupby(q.g).transform("mean"), y - y.groupby(q.g).transform("mean")
            x_, y_ = x.to_numpy(), y.to_numpy()
            o[k] = {"slope": ci(lambda i, x_=x_, y_=y_: float(np.polyfit(x_[i], y_[i], 1)[0]), len(q)), "r": float(x.corr(y)), "within": slope(xg, yg)}
        c["elem"][nm] = o
    # mean group difference between each element and its transition-metal partners, as the second variable of the element-level regression
    pt = pd.DataFrame([(e, np.mean([abs(group(e) - group(b)) for b in q if b in dw.index and b != e])) for q in fx for e in q if e in dw.index and any(b in dw.index and b != e for b in q)], columns=["el", "dg"]).groupby("el").dg.mean()
    X_ = np.c_[ln(d.S), pt[d.index], np.ones(len(d))]
    gm = pt.groupby([group(e) for e in pt.index]).mean()
    c["partner"] = {"g": {int(k): float(z) for k, z in gm.items()}} | {k: {"S": ci(lambda i, y=ln(d[k]).to_numpy(): float(np.linalg.lstsq(X_[i], y[i], rcond=None)[0][0]), len(d))} for k in ("eta", "Phi")}
    # volume convention: bond scale with experimental atomic volumes (band width converted with q)
    if "vol_exp" in dw:
        de = (dw.vol_exp * np.sqrt(2)) ** (1 / 3)
        Se = dw.Wd * (de / dw.d) ** -dw.q / de**2
        x, o = ln(Se[d.index]).to_numpy(), {"r_S": float(ln(Se).corr(ln(dw.S)))}
        for k in ("eta", "Phi", "ratio"):
            y = ln(d[k]).to_numpy()
            o[k] = {"slope": ci(lambda i, y=y: float(np.polyfit(x[i], y[i], 1)[0]), len(x)), "r": float(np.corrcoef(x, y)[0, 1])}
        dx = dw.assign(S=Se)
        v["Sx"] = [bands(frac(f), dx) for f in v.formula]
        o["base"], o["dg2"] = exponents(v, "Sx"), exponents(v[v.dg <= 2].reset_index(drop=True), "Sx")
        c["vol_exp"] = o
    o_ = fd["tb"]["fcc", "mid"]
    c["tb_edge"] = {f"{k}{z_}": float(np.interp(z_, o_["zd"], o_[k])) for k in ("N", "eta") for z_ in (8, 9)}
    # 5 inversion without projection: scatter, representative constants, cancellation between elements
    fr = fd["inv"].eta
    j = [e for e in d.index if e in fr.index]
    h = ln(fr[j] / d.S[j])
    al = [e for e in fr.index if e in fd["el"].index]
    o = {"sd": float(np.exp(h.std()) - 1), "med": ci(lambda i: float(np.median(np.exp(h.to_numpy()[i]))), len(h)), "ratio_low": {e: float(fd["el"].eta[e] / fr[e]) for e in ("Fe", "Co", "Ni", "Pd")}}
    for nm, k in (("all", al), ("d", j)):
        x, q, y = ln(fr[k]), ln(fd["el"].eta[k]), ln(fd["el"].Phi[k])
        o[nm] = {"n": len(k), "r": float(x.corr(y)), "r_proj": float(q.corr(y)), "v": float(x.var()), "v_ratio": float((x - y).var()), "v_proj": float(q.var()), "v_ratio_proj": float((q - y).var())}
    k = [e for e in j if e not in MAG | {"Pd"}]
    x_, y_ = ln(d.S[k]).to_numpy(), ln(fr[k]).to_numpy()
    o["clean"] = {"n": len(k), "slope": ci(lambda i: float(np.polyfit(x_[i], y_[i], 1)[0]), len(k)), "r": float(np.corrcoef(x_, y_)[0, 1]), "sd": float(np.exp((y_ - x_).std()) - 1)}
    c["inv2"] = o
    # shares between elements: atoms with spectral overlap below 0.3 (reliable decomposition)
    D = pd.read_parquet(a.lib / "ephdb_v1.parquet", columns=["entry", "is_primary", "a2f_freq_meV", "a2f"])
    D = D[D.is_primary].set_index("entry")
    P = pickle.load(open(a.work / "bee.pkl", "rb")) | pickle.load(open(a.work / "bete.pkl", "rb"))
    js = []
    for e in R.entry:
        q = P[e]
        el = [Element.from_Z(int(np.argmin(np.abs(AMU - x))) + 1).symbol for x in q["M"]] if "M" in q else [s.specie.symbol for s in Structure.from_file(a.lib / "raw/bete_net/structures" / f"{q['name']}.cif")]
        js.append((D.a2f_freq_meV[e], D.a2f[e], q, el))
    ov = dict(zip(R.entry, pool.map(_ovl, js, chunksize=32)))
    g = fd["atoms"].copy()
    g["ov"] = [ov[e][z] for e, z in zip(g.entry, g.el)]
    nm_ = set(R.entry[[not set(q) & MAG for q in fx]])
    tmx = np.array([is_tm(Element(e)) for e in g.el])
    s = {"low": g.ov < 0.3, "nomag": g.entry.isin(nm_), "tm_low": (g.ov < 0.3) & tmx, "tm_nomag": g.entry.isin(nm_) & tmx}
    for k, m in s.items():
        q = g[m]
        q = q[q.groupby("el").el.transform("size") >= 10]
        c["bw2_" + k] = between_within(q) | {"n": len(q), "n_el": int(q.el.nunique())}
    # 6 local density of states at the Fermi level: whether η_κ/x_κ varies with n_κ/n̄; held-out test without projection, W=Σx f^γ η̂/M
    q = g[g.entry.isin(N)].copy()
    q["f"] = [N[e][1].get(z, np.nan) for e, z in zip(q.entry, q.el)]
    q = q[(q.f > 0) & (q.e > 0)]
    w = lambda u, q: (u - u.groupby(q.el).transform("mean")).to_numpy()  # noqa: E731
    o = {}
    for nm, m in (("all", q.f > 0), ("low", q.ov < 0.3), ("tm", pd.Series([is_tm(Element(e)) for e in q.el], index=q.index))):
        z = q[m]
        x, y = w(ln(z.f), z), w(ln(z.e), z)
        o[nm] = {"n": len(z), "slope": ci(lambda i, x=x, y=y: slope(x[i], y[i]), len(z), 400)}
    b = R[R.entry.isin([e for e in N if N[e][1]])]
    els = sorted({e for i in b.index for e in fx[i]})
    M = np.array([float(Element(e).atomic_mass) for e in els])
    X = np.array([[fx[i].get(e, 0) for e in els] for i in b.index])
    F = np.array([[max(N[e][1].get(z, 1), 1e-3) for z in els] for e in b.entry])
    big = (X > 0).sum(0) >= 5
    use = (X[:, ~big] > 0).sum(1) == 0
    y, fo = ln(b.W.to_numpy())[use], np.random.default_rng(0).integers(0, 10, int(use.sum()))
    o["cv"] = {}
    for gm in (0.0, 0.5, 1.0):
        A_ = (X * F**gm)[use][:, big] / M[big]
        pr = np.zeros(len(y))
        for k, eta in enumerate(pool.starmap(invert, [(A_[fo != k], y[fo != k]) for k in range(10)])):
            pr[fo == k] = ln(A_[fo == k] @ eta)
        o["cv"][f"{gm:g}"] = r2(y, pr)
    c["dilution"] = o | {"n_cv": int(use.sum())}
    # 7 tight binding: stability range when the decay constant takes the first-principles average
    qv = float(dw.q[d.index].mean())
    c["q_mean"] = qv
    pp = [10.5, 11.5, 12.5, 13.0, 13.5, 14.0, 15.0]
    S_ = {(k, p_): x for (k, p_), x in zip([(k, p_) for k in ("bcc", "fcc") for p_ in pp], pool.map(tb, [(k, 4.2, p_) for k in ("bcc", "fcc") for p_ in pp]))}
    z = np.linspace(1, 9, 161)
    for k in ("bcc", "fcc"):
        x = S_[k, 10.5]
        neg = x["Phi"] <= 0
        ed = z[1:][np.diff(neg.astype(int)) != 0]
        st = min((p_ for p_ in pp if (S_[k, p_]["Phi"] > 0).all()), default=None)
        y = S_[k, 14.0]
        c["tb42_" + k] = {"neg": float(neg.mean()), "edges": Q(ed), "Phi": Q(np.interp([2, 6, 7], z, x["Phi"])), "eta_med": float(np.median(x["eta"])), "screen_med": float(np.median(x["second"])), "p_min": st, "r_105": float(np.corrcoef(x["eta"], x["Phi"])[0, 1]), "r_14": float(np.corrcoef(y["eta"], y["Phi"])[0, 1]), "Phi_med_14": float(np.median(y["Phi"]))}
    # 8 lattice bins: normalization by the bond scale, fcc/hcp, equal weight per prototype, exclusion of ABC2 (no. 123)
    T["en"], T["pn"] = T.eta / T.S, T.Phi / T.S
    T["cls"] = T.lat.where(T["stack"].isna(), T["stack"])
    rows = []
    for (l, iv), z in T.groupby(["cls", pd.cut(T.ea, np.arange(2.75, 11.8, 0.5))], observed=True):
        if len(z) < (6 if l != "hcp" else 3) or l == "mixed":
            continue
        q = z[z.an != "ABC2|123|4"]
        r_ = {"cls": l, "lo": iv.left, "hi": iv.right, "ea": z.ea.mean(), "n": len(z), "n_proto": z.an.nunique(), "main_proto": z.an.value_counts().index[0], "main_share": z.an.value_counts().iloc[0] / len(z), "f5": (z.tc >= 5).mean(), "n5": int((z.tc >= 5).sum()), "n_no123": len(q), "vg": z.vg.median()}
        r_["f5_lo"], r_["f5_hi"] = _wilson((z.tc >= 5).sum(), len(z))
        for k in ("lam", "eta", "Phi", "Pg", "en", "pn", "S"):
            m = z[k].notna().to_numpy()
            y = z[k].to_numpy(float)[m]
            if len(y) < 3:
                r_ |= dict.fromkeys((k, k + "_lo", k + "_hi", k + "_eq", k + "_no"), np.nan)
                continue
            r_[k], r_[k + "_lo"], r_[k + "_hi"] = ci(lambda i, y=y: float(np.median(y[i])), len(y), 400)
            r_[k + "_eq"] = wmed(y, (1 / z.an.map(z.an.value_counts())).to_numpy()[m])
            r_[k + "_no"] = float(q[k].median()) if len(q) >= 3 else np.nan
        rows.append(r_)
    L = fd["latcls"] = pd.DataFrame(rows)
    L.round(4).to_csv(a.out / "lattice_bins.csv", index=False, lineterminator="\n")
    at = lambda l, x: {k: (v_.item() if hasattr(v_, "item") else v_) for k, v_ in L[(L.cls == l) & (L.lo < x) & (L.hi >= x)].iloc[0].items()}  # noqa: E731
    c["bin"] = {n: at(l, x) for n, l, x in (("b45", "bcc", 4.5), ("b50", "bcc", 5), ("b55", "bcc", 5.5), ("b60", "bcc", 6), ("b65", "bcc", 6.5), ("b70", "bcc", 7), ("f40", "fcc", 4), ("f70", "fcc", 7), ("f75", "fcc", 7.5), ("h40", "hcp", 4), ("h70", "hcp", 7), ("o65", "other", 6.5), ("o45", "other", 4.5))}
    c["n_stack"] = {k: int(n) for k, n in T["stack"].value_counts().items()}
    z = T[(T.lat == "cp") & (T.ea.round(6) == 4)]
    c["group4"] = {k: Q(z[z["stack"] == k].lam.agg(["min", "median", "max"])) + [int((z["stack"] == k).sum())] for k in ("fcc", "hcp")} | {f"{f}_{k}": float(z.lam[(z.formula == f) & (z["stack"] == k)].median()) for f in ("Ti", "Zr", "Hf") for k in ("fcc", "hcp")}
    f0 = T.cls + np.digitize(T.ea, np.arange(2.75, 11.8, 0.25)).astype(str)
    Xt = np.array([[q.get(e, 0) for e in sorted({e for q in tx for e in q})] for q in tx])
    o = {}
    for nm, m in (("all", np.ones(len(T), bool)), ("nomag", ~T.mag.to_numpy())):
        y = ln(T.lam.to_numpy()[m])
        Zl, Zc = pd.get_dummies(T.stratum[m]).to_numpy(float), pd.get_dummies(f0[m]).to_numpy(float)
        o[nm] = {"n": int(m.sum()), "add": cv(Xt[m], y), "ea_lat": cv(Zl, y), "ea_cls": cv(Zc, y), "ea_lat_vg": cv(np.c_[Zl, T.vg.to_numpy()[m] / 5], y)}
    c["explain"] = o
    # 9 strong coupling: sample dependence of the breakpoint and the four shares
    lam, le = ln(R.lam.to_numpy()), ln(R.eta.to_numpy())
    fam, tm, st = R.chem_family.to_numpy(), R.lat.notna().to_numpy(), (E.set_index("entry").dyn_stable.reindex(R.entry).to_numpy() == "true")
    sets = {"all": lam > ln(0.1), "lt16": (lam > ln(0.1)) & (lam < ln(1.6)), "lt20": (lam > ln(0.1)) & (lam < ln(2)), "tm": (lam > ln(0.1)) & tm, "tmfam": (lam > ln(0.1)) & (fam == "TM"), "nontm": (lam > ln(0.1)) & ~tm, "stable": (lam > ln(0.1)) & st}
    c["bp2"] = {}
    for nm, k in sets.items():
        x, y, f = lam[k], le[k], pd.factorize(fam[k])[0]
        grid = ln(np.arange(0.3, min(1.725, 0.8 * np.exp(x.max())), 0.05))
        z = [r for r in pool.map(bpj, [(x, y, f, grid, s_) for s_ in [None, *range(200)]], chunksize=8) if r]
        q = np.array(z[1:])
        u = x > z[0][0]
        seg = [slope(within(x[m], f[m]), within(y[m], f[m])) for m in (~u, u)]  # separate family intercepts on each side of the breakpoint
        lo, hi = np.quantile(q, [0.025, 0.975], 0)
        c["bp2"][nm] = {"n": int(k.sum()), "b": Q(np.exp([z[0][0], lo[0], hi[0]])), "s1": [float(z[0][1]), float(lo[1]), float(hi[1])], "s2": [float(z[0][2]), float(lo[2]), float(hi[2])], "seg": Q(seg)}
    roll = []
    for m in ln(np.geomspace(0.15, 1.6, 16)):
        k = tm & (np.abs(lam - m) < 0.35)
        x, y, f = lam[k], le[k], pd.factorize(fam[k])[0]
        roll.append((float(np.exp(m)), int(k.sum()), *ci(lambda i: slope(within(x[i], f[i]), within(y[i], f[i])), len(x), 200)))
    fd["roll_tm"] = pd.DataFrame(roll, columns=["lam", "n", "s", "lo", "hi"])
    o = {}
    for nm, (l0, hi) in {"0.8_": (0.8, 9), "0.8_2": (0.8, 2), "0.8_1.2": (0.8, 1.2), "1.0_": (1.0, 9)}.items():
        k = (lam >= ln(l0)) & (lam < ln(hi))
        x, y, f = lam[k], le[k], pd.factorize(fam[k])[0]
        o[nm] = {"n": int(k.sum()), "s": ci(lambda i: slope(within(x[i], f[i]), within(y[i], f[i])), len(x), 300)}
    for h_ in (0.35, 0.2):
        k = np.abs(lam) < h_
        x, y, f = lam[k], le[k], pd.factorize(fam[k])[0]
        o[f"win_{h_}"] = {"n": int(k.sum()), "s": ci(lambda i: slope(within(x[i], f[i]), within(y[i], f[i])), len(x), 300)}
    c["slope_hi"] = o
    nomag = np.array([not set(q) & MAG for q in fx])
    c["n_nomag"] = int(nomag.sum())
    for nm, m in {"stable": st, "tm": tm, "nomag": nomag, "bete": (R.source == "bete_net").to_numpy()}.items():
        for l0, hi in ((0.1, 0.4), (0.4, 0.8), (0.8, 9)):
            k = m & (R.lam >= l0).to_numpy() & (R.lam < hi).to_numpy()
            x, y = shares(R, k)
            c[f"sh_{nm}_{l0}"] = {"n": int(k.sum())} | {t_: ci(lambda i, t_=t_: slope(x[i], y[t_][i]), len(x), 400) for t_ in y} | {"soft": ci(lambda i: slope(x[i], y["Phi"][i] + y["shape"][i]), len(x), 400)}
    # 10 transferability: without magnetic elements, data sets swapped
    els = sorted({e for q in fx for e in q})
    X = np.array([[q.get(e, 0) for e in els] for q in fx])
    o = {}
    for nm, k, (s1, s2), nmin in (("nomag", nomag, ("beenet_hf", "bete_net"), 10), ("swap", nomag | True, ("bete_net", "beenet_hf"), 5)):
        tr, te = (R.source == s1).to_numpy() & k, (R.source == s2).to_numpy() & k
        ok = (X[:, (X[tr] > 0).sum(0) < nmin] > 0).sum(1) == 0
        o[nm] = {"n_train": int((tr & ok).sum()), "n": int((te & ok).sum())}
        for q in ("W", "K", "lam", "eta", "Phi", "MW", "MK"):
            y = ln(R[q].to_numpy())
            pr = ridge(X[tr & ok], y[tr & ok])(X[te & ok])
            o[nm][q] = {"r": float(np.corrcoef(y[te & ok], pr)[0, 1]), "R2": r2(y[te & ok], pr)}
    c["add2"] = o
    q = g[g.entry.str.startswith("bete_net") & g.el.map(g[g.entry.str.startswith("bete_net")].el.value_counts()).ge(5)]
    c["bw2_bete"] = between_within(q) | {"n": len(q)}
    # 11 broadening: the second broadening of BEE-NET (index 5)
    D5 = pd.read_parquet(a.lib / "ephdb_v1.parquet", columns=["entry", "source", "protocol_tag", "a2f_freq_meV", "a2f"])
    D5 = D5[(D5.source == "beenet_hf") & (D5.protocol_tag == "sigma5")].set_index("entry")
    be = R[R.source == "beenet_hf"]
    m5 = pd.DataFrame([moments(*clean(D5.a2f_freq_meV[e], D5.a2f[e])[:2]) if e in D5.index else {"lam": np.nan, "W": np.nan} for e in be.entry], index=be.index)
    k = np.isfinite(m5.lam) & (m5.lam > 0)
    y2, y5 = {"W": ln(be.W[k]), "lam": ln(be.lam[k])}, {"W": ln(m5.W[k]), "lam": ln(m5.lam[k])}
    o = {"n": int(k.sum())} | {f"r_{q}": float(y2[q].corr(y5[q])) for q in y2} | {f"med_{q}": float((y5[q] - y2[q]).abs().median()) for q in y2}
    R5 = R.copy()
    R5.loc[be.index, "lam"], R5.loc[be.index, "W"] = m5.lam, m5.W
    R5["K"] = R5.W / R5.lam
    tr, te = (R.source == "beenet_hf").to_numpy() & np.isfinite(R5.lam) & (R5.lam > 0), (R.source == "bete_net").to_numpy()
    ok = (X[:, (X[tr] > 0).sum(0) < 10] > 0).sum(1) == 0
    for q in ("W", "K", "lam"):
        y = ln(R5[q].where(R5[q] > 0).to_numpy(float))
        o["add_" + q] = float(np.corrcoef(y[te & ok], ridge(X[tr & ok], y[tr & ok])(X[te & ok]))[0, 1])
    vv = v.assign(lam=R5.set_index("entry").lam.reindex(v.entry).to_numpy(), MW=(R5.set_index("entry").W * R.set_index("entry").MW / R.set_index("entry").W).reindex(v.entry).to_numpy())
    vv = vv[vv.lam > 0]
    o["expo_dg2"] = {k_: x for k_, x in exponents(vv[vv.dg <= 2].reset_index(drop=True)).items() if k_ in ("lam", "MW", "n")}
    c["sigma5"] = o
    # 12 comparison with experiment: all 95 materials are solved or below 0.01 K; μ*_AD is inverted one by one, and counts, medians, intervals and the figure use the same non-negative values
    x = pd.read_csv(a.out / "experiment.csv")
    BX = pickle.load(open(a.work / "bercx.pkl", "rb"))
    db = pd.read_parquet(a.lib / "ephdb_v1.parquet", columns=["entry", "source", "formula", "spacegroup", "protocol_tag", "is_primary"])
    db = db[db.source == "bercx_qe"]
    db["key"] = db.entry + ":" + db.protocol_tag
    pk = db[db.is_primary].drop_duplicates(["formula", "spacegroup"]).set_index(["formula", "spacegroup"]).key
    ad = lambda z, i: float(allen_dynes(z[i][1], z[i][3] / 11.604518, 1.0, corrections=False))  # noqa: E731
    x["sig"] = [[ad(BX[pk[k]]["rows"], i) for i in range(5)] if s_ == "bercx_qe" and k in pk.index and pk[k] in BX else None for k, s_ in zip(zip(x.formula, x.spacegroup), x.source)]
    x["mu_ad"] = mu_ad(x.lam, x.wlog * 11.604518, x.tx)
    for cls, z in x.groupby("cls"):
        ok = z.mu_ad[z.mu_ad >= 0].to_numpy()
        q = z[z.sig.notna()]
        c["exp2_" + cls] = {"n": len(z), "ratio_all": float((z.tc_all / z.tx).median()), "n_low": int((z.tc_all <= 0.3).sum()), "ratio_sig": [float((q.sig.str[i] / q.tx).median()) for i in range(5)], "n_sig": len(q), "n_fit": len(ok), "n_neg": len(z) - len(ok), "mu_ad": ci(lambda i, ok=ok: float(np.median(ok[i])), len(ok))}
    neg = x[x.mu_ad < 0]
    r_ = (x.tc_all / x.tx).to_numpy()
    c["exp_all"] = {"n_low": int((x.tc_all <= 0.3).sum()), "n_below": int((x.tc_all == 0).sum()), "below": sorted(x.formula[x.tc_all == 0]), "n_neg": len(neg), "n_neg_PbBi": int(sum(bool({"Pb", "Bi"} & set(frac(f))) for f in neg.formula)), "max_ratio": [x.formula[int(np.argmax(r_))], float(r_.max())], "V3Pd": Q(x.loc[x.formula == "V3Pd", ["tc_all", "tx"]].iloc[0])}
    x.drop(columns="sig").to_csv(a.out / "experiment_mu.csv", index=False, lineterminator="\n")
    fd["exp_mu"] = x.drop(columns="sig")
    o = {}
    for f, sg in (("Ti", 194), ("Zr", 194), ("Hf", 194), ("V", 229), ("Nb", 229), ("Al", 225)):
        q = db[(db.formula == f) & (db.spacegroup == sg)]
        q = [(k_, t_, m_) for k_, t_, m_ in zip(q.key, q.protocol_tag, q.is_primary) if k_ in BX]
        if not q:
            continue
        z = BX[next(k_ for k_, _, m_ in q if m_)]["rows"]
        tx_ = x[(x.formula == f) & (x.spacegroup == sg)].tx.iloc[0]
        mu = [float(mu_ad(r[1], r[3], tx_)) for r in z[:5]]
        o[f] = {"lam_sigma": Q([r[1] for r in z[:5]]), "lam_q": Q(sorted({round(BX[k_]["rows"][0][1], 3) for k_, _, _ in q})), "tc_sigma": [ad(z, i) for i in range(5)], "mu_ad_sigma": mu, "tx": float(tx_)}
    c["mesh"] = o
    # 13 per-entry analysis table: Table 4, Figs. 2 and 5 and the cross-validation can be recomputed from the tables alone
    gz = {"index": False, "lineterminator": "\n", "compression": {"method": "gzip", "mtime": 0}}
    tr = (R.source == "beenet_hf").to_numpy()
    q = R[["entry", "formula", "source", "spacegroup", "n_sites", "chem_family", "lam", "W", "K", "eta", "phi", "Phi", "Pg", "lu", "lJ", "tc_010", "tc_max"]].rename(columns={"phi": "Phi_eff", "Pg": "Phi_geo", "lu": "lam_Phi", "lJ": "lam_J"})
    q["transfer_set"] = np.where((X[:, (X[tr] > 0).sum(0) < 10] > 0).any(1), "excluded", np.where(tr, "train", "test"))
    q = q.join(T[["lat", "stack", "vol", "dnn", "ea", "vg", "dg", "S", "Sv", "Sn", "sys", "stratum", "an"]].rename(columns={"vol": "volume_per_atom", "ea": "electrons", "vg": "group_variance", "dg": "group_difference", "sys": "system", "an": "prototype"}))
    q.loc[T.index, "cv_fold"] = np.random.default_rng(0).integers(0, 10, len(T))
    q["magnetic_element"] = ~nomag
    q.to_csv(a.out / "analysis_table.csv.gz", float_format="%.8g", **gz)
    pd.concat([B_.assign(set="bercx").rename(columns={"MK": "stiffness"}).assign(eta=B_.MW), t.assign(set="bete").rename(columns={"Phi": "stiffness"})]).assign(Wd=lambda z: z.NW / z.N)[["set", "entry", "formula", "N", "Wd", "NW", "S", "ea", "vg", "dg", "eta", "stiffness", "lam"]].to_csv(a.out / "band_shape.csv", index=False, float_format="%.8g", lineterminator="\n")
    pool.close()
    pickle.dump(fd, open(a.work / "atomic_fig.pkl", "wb"))
    (a.out / "controls_claims.json").write_text(json.dumps(c, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(c, ensure_ascii=False))


if __name__ == "__main__":
    main()
