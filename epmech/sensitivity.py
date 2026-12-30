"""Sensitivity tests: bounds of the light-element share; robustness of the four strong-coupling shares against the treatment of low frequencies and the definition of the stiffness; definition and binning of the conditional scaling exponents.

Usage: python -m epmech.sensitivity --lib --work --out results (run after robust; reads its atomic_fig.pkl).

Output: results/sensitivity_claims.json.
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

from .atomic import AMU, EV_A2, ci, group, ridge, r2
from .moments import clean, partition
from .robust import shares, slope

ln = np.log
RANGES = ((0.1, 0.4), (0.4, 0.8), (0.8, 5.0))


def bounds(l, q, lo=0.1, hi=0.9):
    """λ share of an element: the estimate, and the lower and upper bounds when all frequencies where its share lies between lo and hi are assigned to the other atoms or to this element. l=α²F/ω, q=share of the element in α²F. For every compound lower ≤ estimate ≤ upper."""
    m = (q > lo) & (q < hi)
    return tuple(float((l * v).sum() / l.sum()) for v in (q, np.where(m, 0, q), np.where(m, 1, q)))


def debye(w, F, wc):
    """Replace F below ω_c by F(ω_c)(ω/ω_c)² to remove low-frequency noise from grid and interpolation."""
    return np.where(w < wc, np.interp(wc, w, F) * (w / wc) ** 2, F)


def _one(j):
    w0, a0, p, el, M = j
    w, a, _ = clean(w0, a0)
    pa = partition(w, a, p["wp"], p["Fk"])
    l, q = a / w, pa / np.maximum(pa.sum(0), 1e-30)
    el = np.array(el)
    b = {e: bounds(l, q[el == e].sum(0)) for e in ("H", "B", "C", "N") if (el == e).any() and (el != e).any()}
    k = p["wp"] > 0.5
    v, F = p["wp"][k], np.clip(p["Fk"][:, k], 0, None)
    n = np.trapezoid(F, v, axis=1)
    eta = M * 2 * np.trapezoid(pa * w, w, axis=1) * EV_A2
    Phi = M * np.trapezoid(F * v**2, v, axis=1) / n * EV_A2
    J = lambda G: float((eta * np.trapezoid(G / v**2, v, axis=1) / n / M / EV_A2).sum())  # noqa: E731
    lam = 2 * np.trapezoid(l, w)
    o = {"lam0": lam, "J0": J(F), "Pg": float(np.exp(ln(Phi).mean())), "Pa": float(Phi.mean())}
    for wc in (1.0, 2.0, 3.0):
        o[f"lam_c{wc:g}"], o[f"J_c{wc:g}"] = float(2 * np.trapezoid(np.where(w < wc, 0, l), w)), J(np.where(v < wc, 0, F))
    for wc in (3.0, 5.0):
        o[f"lam_d{wc:g}"], o[f"J_d{wc:g}"] = lam, J(np.array([debye(v, f, wc) for f in F]))
    return b, o


def fixed(v, g, B=300):
    """Slopes of lnη, lnΦ, lnλ and ln(spectral factor) against lnS after removing stratum (g) means; resampled by chemical system, with the compensation ratio from the joint distribution of the same resampling."""
    dm = lambda u: (u - u.groupby(g).transform("mean")).to_numpy()  # noqa: E731
    x = dm(ln(v.S))
    Y = {k: dm(ln(v[k])) for k in ("eta", "Phi", "lam")} | {"sf": dm(ln(v.lam / v.lu))}
    f = lambda i: [slope(x[i], y[i]) for y in Y.values()]  # noqa: E731
    cl = list(v.reset_index(drop=True).groupby("sys").indices.values())
    r = np.random.default_rng(4)
    z = np.array([f(np.concatenate([cl[m] for m in r.integers(0, len(cl), len(cl))])) for _ in range(B)])
    z, p = np.c_[z, 1 - z[:, 2] / z[:, 0]], f(slice(None))
    p.append(1 - p[2] / p[0])
    sz = g.groupby(g).transform("size")
    o = {k: [float(a), *map(float, np.quantile(z[:, i], [0.025, 0.975]))] for i, (k, a) in enumerate(zip([*Y, "comp"], p))}
    return o | {"n": len(v), "strata": int(g.nunique()), "n_eff": int((sz > 1).sum()), "sd_S": float(np.sqrt((x**2).sum() / max((sz > 1).sum() - g[sz > 1].nunique(), 1))), "r2_eta": float(np.corrcoef(x, Y["eta"])[0, 1] ** 2), "r2_lam": float(np.corrcoef(x, Y["lam"])[0, 1] ** 2)}


def smooth(v, ea, deg=6):
    """Continuous control: a polynomial of degree deg in the electron count for each lattice, regressed jointly with lnS."""
    P = np.concatenate([np.polynomial.chebyshev.chebvander((ea - 7) / 4.5, deg) * (v.lat == q).to_numpy()[:, None] for q in sorted(v.lat.unique())], 1)
    y = np.c_[ln(v.S), ln(v.eta), ln(v.Phi), ln(v.lam)]
    y = y - P @ np.linalg.lstsq(P, y, rcond=None)[0]
    b = [slope(y[:, 0], y[:, i]) for i in (1, 2, 3)]
    return {"eta": b[0], "Phi": b[1], "lam": b[2], "comp": 1 - b[2] / b[0], "n": len(v)}


def main():
    ap = argparse.ArgumentParser()
    for k in ("lib", "work", "out"):
        ap.add_argument("--" + k, required=True, type=Path)
    a = ap.parse_args()
    fd = pickle.load(open(a.work / "atomic_fig.pkl", "rb"))
    R = fd["R"].reset_index(drop=True)
    D = pd.read_parquet(a.lib / "ephdb_v1.parquet", columns=["entry", "is_primary", "a2f_freq_meV", "a2f"])
    D = D[D.is_primary].set_index("entry")
    P = pickle.load(open(a.work / "bee.pkl", "rb")) | pickle.load(open(a.work / "bete.pkl", "rb"))
    js = []
    for e in R.entry:
        q = P[e]
        st = None if "M" in q else Structure.from_file(a.lib / "raw/bete_net/structures" / f"{q['name']}.cif")
        M = np.asarray(q["M"]) if st is None else np.array([float(s.specie.atomic_mass) for s in st])
        js.append((D.a2f_freq_meV[e], D.a2f[e], q, [Element.from_Z(int(np.argmin(np.abs(AMU - x))) + 1).symbol for x in M], M))
    with Pool(16) as pool:
        res = pool.map(_one, js, chunksize=32)
    c = {}
    # 1 light-element shares
    for z in ("H", "B", "C", "N"):
        v = np.array([b[z] for (b, _), t in zip(res, R.tc) if z in b and t >= 5])
        c["share_" + z] = {"n": len(v)} | dict(zip(("est", "lo", "hi"), map(float, np.median(v, 0))))
    k = np.flatnonzero((R.formula == "HPd") & (R.spacegroup == 225))[0]
    c["share_HPd"] = dict(zip(("est", "lo", "hi"), res[k][0]["H"]))
    # 2 four shares: low-frequency treatment and stiffness definition
    V = pd.DataFrame([o for _, o in res])
    c["check_J"] = float(np.abs(V.J0 / R.lJ - 1).max())
    var = {}
    for nm in ("0", "_c1", "_c2", "_c3", "_d3", "_d5"):
        Q = R.assign(lJ=V["J" + nm], lam=V["lam" + nm])
        for lo, hi in RANGES:
            m = ((R.lam >= lo) & (R.lam < hi) & (Q.lJ > 0) & (Q.lam > 0)).to_numpy()  # compounds with all phonons below ω_c cannot be extrapolated; drop and count them
            x, y = shares(Q, m)
            var[f"{nm.strip('_')}_{lo}"] = {t: ci(lambda i, t=t: slope(x[i], y[t][i]), len(x), 300) for t in y} | {"n": len(x), "soft": ci(lambda i: slope(x[i], y["Phi"][i] + y["shape"][i]), len(x), 300), "dom": ci(lambda i: slope(x[i], y["Phi"][i] + y["shape"][i] - y["eta"][i]), len(x), 300), "diff": ci(lambda i: slope(x[i], y["Phi"][i] - y["shape"][i]), len(x), 300)}
    c["lowfreq_shares"] = var
    for lo, hi in RANGES:
        m = ((R.lam >= lo) & (R.lam < hi)).to_numpy()
        A = {"JP": R.lJ / R.lu, "LJ": R.lam / R.lJ}
        c[f"factors_{lo}"] = {"n": int(m.sum())} | {t: [float(z[m].quantile(q)) for q in (0.25, 0.5, 0.75)] for t, z in A.items()}
        F = R.chem_family[m]
        dm = lambda u: (u[m] - u[m].groupby(F).transform("mean")).to_numpy()  # noqa: E731
        x = dm(ln(R.lam))
        o = {}
        for t in ("Pg", "Pa"):
            y = dm(-ln(V[t]))
            o[t] = ci(lambda i: slope(x[i], y[i]), len(x), 300)
        tm = m & R.lat.notna().to_numpy()
        if tm.sum() > 25:
            u, w_ = (ln(z[tm]) - ln(z[tm]).mean() for z in (R.lam, V.Pg))
            u, w_ = u.to_numpy(), -w_.to_numpy()
            o["Pg_tm"] = ci(lambda i: slope(u[i], w_[i]), len(u), 300) + [len(u)]
        c[f"stiff_{lo}"] = o
    # 3 conditional scaling
    T = R[R.lat.notna()].reset_index(drop=True)
    ct = [Composition(f) for f in T.formula]
    ea = np.array([sum(group(str(e)) * n for e, n in q.items()) / q.num_atoms for q in ct])
    Sd = fd["el"].S.dropna().to_dict()
    S = np.array([sum(n * Sd.get(str(e), np.nan) for e, n in q.items()) / q.num_atoms for q in ct])
    v = T.assign(S=S, ea=ea, sys=["-".join(sorted(str(e) for e in q)) for q in ct])
    out = v[v.S.isna()]
    c["n_lt01"] = int((R.lam < 0.1).sum())
    c["excluded"] = {"n": len(out), "only_g12": bool(all(any(str(e) in ("Zn", "Cd", "Hg", "Mn") for e in Composition(f)) for f in out.formula)), "n_Mn": int(sum("Mn" in f for f in out.formula)), "n_g12": int(sum(any(str(e) in ("Zn", "Cd", "Hg") for e in Composition(f)) for f in out.formula))}
    v = v[v.S.notna()].reset_index(drop=True)
    for h in (0.125, 0.25, 0.5):
        c[f"fix_{h}"] = fixed(v, v.lat + pd.Series(np.digitize(v.ea, np.arange(2.75, 11.8, h)).astype(str)))
    c["fix_exact"] = fixed(v, v.lat + v.ea.round(3).astype(str))
    c["fix_smooth"] = smooth(v, v.ea.to_numpy())
    z = fd["pairs"]
    z = z[z.tm & (z.typ == "iso")]
    c["pair_S"] = {"sd_dS": float(z.dS.std()), "med_abs": float(z.dS.abs().median())}
    pr = pd.Series([f"{q.anonymized_formula}|{s}|{n}" for q, s, n in zip((Composition(f) for f in v.formula), v.spacegroup, v.n_sites)])
    c["fix_proto"] = fixed(v, pr + "|" + pd.Series(np.digitize(v.ea, np.arange(2.75, 11.8, 0.25)).astype(str)))
    q = v.tc_max.quantile([0.05, 0.25, 0.5, 0.75, 0.95])
    c["tcmax_tm"] = {"q": [float(x) for x in q], "max": float(T.tc_max.max()), "max_formula": T.formula[T.tc_max.idxmax()], "n": len(T)}
    # grouped cross-validation baseline using the electron count only
    Tb = np.digitize(ea, np.arange(2.75, 11.8, 0.25)).astype(str)
    y = ln(T.lam.to_numpy())
    gs = {"system": np.array(["-".join(sorted(str(e) for e in q)) for q in ct]), "prototype": np.array([f"{q.anonymized_formula}|{s}|{n}" for q, s, n in zip(ct, T.spacegroup, T.n_sites)])}
    for nm, g in gs.items():
        u, gi = np.unique(g, return_inverse=True)
        f = np.random.default_rng(0).permutation(len(u))[gi] % 10
        for m, lab in (("ea", Tb), ("ea_lat", T.lat.to_numpy() + Tb)):
            Z, p = pd.get_dummies(lab).to_numpy(float), np.zeros(len(y))
            for b in range(10):
                p[f == b] = ridge(Z[f != b], y[f != b])(Z[f == b])
            c[f"gcv_{m}_{nm}"] = r2(y, p)
    # 4 tight binding: covariance contributions of the bond and screening terms with η; positions of the extrema; Δz=0.25
    for s in ("bcc", "fcc"):
        o = fd["tb"][s, "mid"]
        z = np.linspace(1, 9, 161)
        e_, f_, sc = (np.interp(z, o["zd"], o[k]) for k in ("eta", "Phi", "second"))
        g = f_ > 0.5
        m = g[5:] & g[:-5]
        d = lambda x: ln(np.where(g, x, 1)[5:] / np.where(g, x, 1)[:-5])[m]  # noqa: E731
        mid = (z > 3) & (z < 5)
        c["tb_s_" + s] = {"cov_screen": float(np.cov(e_, sc)[0, 1] / np.cov(e_, f_)[0, 1]), "z_eta_min": float(z[mid][e_[mid].argmin()]), "z_Phi_max": float(z[f_.argmax()]), "r_quarter": float(np.corrcoef(d(e_), d(f_))[0, 1]), "neg": float((f_ <= 0.5).mean())}
    (a.out / "sensitivity_claims.json").write_text(json.dumps(c, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(c, ensure_ascii=False, indent=None))


if __name__ == "__main__":
    main()
