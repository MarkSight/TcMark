"""Robustness tests of the conclusions: spectral residual, additivity on external data, substitution pairs, bond-scale controls, strong-coupling decomposition and breakpoint, isotope coefficients, sample flow and inversion without projection.

Usage: python -m epmech.robust --lib --work --split --dwidth --out results (run after atomic).

Output: results/robust_claims.json and CSV tables; the figure data are written back to <work>/atomic_fig.pkl.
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
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

from . import atomic, dband
from .atomic import AMU, EV_A2, ci, group, is_tm, r2, ridge, row
from .eliashberg import Solver, isotope
from .moments import clean, moments, overlap, partition

ln = np.log


def _wyck(j):
    e, cif = j
    try:
        s = Structure.from_str(cif, fmt="cif")
        d = SpacegroupAnalyzer(s, symprec=0.05).get_symmetry_dataset()
        return e, tuple(sorted((str(x.specie.symbol), w) for x, w in zip(s, d.wyckoffs)))
    except Exception:  # noqa: BLE001  structures whose symmetry cannot be determined are left out of the strict subset
        return e, None


def _ov(j):
    """Spectral overlap of the light atoms (mass <20) with the others and the bounds of their λ share; returns None unless both kinds are present."""
    w0, a0, p, el, M = j
    lt = M < 20
    if not 0 < lt.sum() < len(lt):
        return None
    w, a, _ = clean(w0, a0)
    return ("/".join(z for z in ("H", "B", "C", "N", "O", "F") if z in {e for e, m in zip(el, lt) if m}), *overlap(w, partition(w, a, p["wp"], p["Fk"]), lt))


def shares(R, k, fam="chem_family", terms=("eta", "Phi", "shape", "sel")):
    P = {"eta": ln(R.eta), "Phi": -ln(R.Phi), "shape": ln(R.lJ / R.lu), "sel": ln(R.lam / R.lJ)}
    F = R[fam][k] if fam else pd.Series(0, index=R.index[k])
    dm = lambda v: (v[k] - v[k].groupby(F).transform("mean")).to_numpy()  # noqa: E731
    return dm(ln(R.lam)), {q: dm(P[q]) for q in terms}


def within(v, f):
    """Subtract from each column the mean of its group f (integer codes); equivalent to one intercept per group in a regression."""
    v = np.asarray(v, float)
    n = np.maximum(np.bincount(f), 1)
    m = np.stack([np.bincount(f, c) / n for c in np.atleast_2d(v.T)], 1)
    return v - (m[f] if v.ndim > 1 else m[f][:, 0])


def breakpoint_fit(x, y, f, grid):
    """Least-squares breakpoint and the two slopes of lnη=a_f+b₁x+b₂(x−x_b)₊ (one intercept per family)."""
    yy, xx, best = within(y, f), within(x, f), None
    for b in grid:
        h = within(np.maximum(x - b, 0), f)
        A = np.array([[xx @ xx, xx @ h], [xx @ h, h @ h]])
        if np.linalg.det(A) < 1e-9 * A[0, 0] * max(A[1, 1], 1e-30) or A[1, 1] < 1e-12:  # no within-group variation above the breakpoint, so the slope is undetermined
            continue
        c = np.linalg.solve(A, [xx @ yy, h @ yy])
        s = yy @ yy - c @ [xx @ yy, h @ yy]
        if best is None or s < best[0]:
            best = (s, b, c[0], c[0] + c[1])
    return best[1:]


def slope(x, y):
    return float((x * y).sum() / (x * x).sum())


def main():
    ap = argparse.ArgumentParser()
    for k in ("lib", "work", "split", "dwidth", "out"):
        ap.add_argument("--" + k, required=True, type=Path)
    a = ap.parse_args()
    c, fd = {}, pickle.load(open(a.work / "atomic_fig.pkl", "rb"))
    R = fd["R"].reset_index(drop=True)
    p = fd["pairs"]
    E = pd.read_parquet(a.work / "res/entries.parquet")
    D = pd.read_parquet(a.lib / "ephdb_v1.parquet", columns=["entry", "is_primary", "a2f_freq_meV", "a2f", "cif"])
    D = D[D.is_primary].set_index("entry")
    comp = [Composition(f) for f in R.formula]
    dw = pd.read_csv(a.dwidth).set_index("element")
    dw["S"] = dw.Wd / dw.d**2
    # A spectral remainder λ/(η/Φ): distribution and variation with bond scale and substitution
    R["AB"] = R.lam / R.lu
    c["AB_q"] = [float(R.AB.quantile(q)) for q in (0.05, 0.25, 0.5, 0.75, 0.95)]
    c["A_med"], c["B_med"] = float((R.lJ / R.lu).median()), float((R.lam / R.lJ).median())
    c["AB_sd"], c["lu_sd"] = float(ln(R.AB).std()), float(ln(R.lu).std())
    c["r_lu_lam"] = float(np.corrcoef(ln(R.lu), ln(R.lam))[0, 1])
    v = ln(R.AB.to_numpy())
    p["dAB"] = v[p.j] - v[p.i]
    p["dlu"] = p.deta - p.dPhi
    for t in ("iso", "adj"):
        z = p[p.tm & (p.typ == t)]
        c[f"pair_{t}"] = {"abs_lu": float(z.dlu.abs().median()), "sd_lu": float(z.dlu.std()), "sd_AB": float(z.dAB.std()), "r_AB_lu": float(z.dAB.corr(z.dlu)), "x_med": float(z.x.median()), "x_q": [float(z.x.quantile(q)) for q in (0.25, 0.75)]}
    # element level: actual λ_κ/x against S
    el = fd["el"]
    d = el[el.S.notna()]
    pw = lambda x, y: (lambda i: float(np.polyfit(ln(x[i]), ln(y[i]), 1)[0]))  # noqa: E731
    c["S_lam_el"] = ci(pw(d.S.to_numpy(), d.lam.to_numpy()), len(d))
    for k in ("eta", "Phi"):
        q = (d[k] / d.S).to_numpy()
        c[f"const_{k}"] = ci(lambda i, q=q: float(np.median(q[i])), len(q))
    # B covariance of the composition-predictable part (external set)
    els = sorted({str(e) for q in comp for e in q})
    X = np.array([[q.get_atomic_fraction(e) for e in els] for q in comp])
    tr, te = (R.source == "beenet_hf").to_numpy(), (R.source == "bete_net").to_numpy()
    okc = (X[:, (X[tr] > 0).sum(0) < 10] > 0).sum(1) == 0
    i, j = tr & okc, te & okc
    yW, yK = ln(R.W.to_numpy()), ln(R.K.to_numpy())
    pW, pK = ridge(X[i], yW[i])(X[j]), ridge(X[i], yK[i])(X[j])
    rW, rK = yW[j] - pW, yK[j] - pK
    c["cov_ext"] = {"n": int(j.sum()), "var_pW": float(pW.var()), "var_pK": float(pK.var()), "r_p": float(np.corrcoef(pW, pK)[0, 1]), "var_pl": float((pW - pK).var()), "var_rW": float(rW.var()), "var_rK": float(rK.var()), "r_r": float(np.corrcoef(rW, rK)[0, 1]), "var_rl": float((rW - rK).var()), "rms_factor_tcmax": float(np.exp(0.5 * np.sqrt((rW**2).mean())))}
    im = np.array([sum(n / float(Element(str(e)).atomic_mass) for e, n in q.items()) / q.num_atoms for q in comp])
    for k, y in (("W", yW), ("K", yK), ("lam", ln(R.lam.to_numpy()))):
        b = np.polyfit(ln(im[i]), y[i], 1)
        c[f"mass_only_{k}"] = {"r": float(np.corrcoef(y[j], np.polyval(b, ln(im[j])))[0, 1]), "R2": r2(y[j], np.polyval(b, ln(im[j])))}
    mr = np.array([max(float(Element(str(e)).atomic_mass) for e in q) / min(float(Element(str(e)).atomic_mass) for e in q) for q in comp])
    for nm, s in (("near", mr < 1.5), ("far", mr > 3)):
        c["contrast_" + nm] = {"n": int((j & s).sum())} | {k: float(np.corrcoef(y[j & s], ridge(X[i], y[i])(X[j & s]))[0, 1]) for k, y in (("eta", ln(R.eta.to_numpy())), ("Phi", ln(R.Phi.to_numpy())), ("lam", ln(R.lam.to_numpy())))}
    # grouped cross-validation (leaving out chemical systems or chemical families)
    def gcv(Z, y, g, k=10):
        u, gi = np.unique(g, return_inverse=True)
        f = np.random.default_rng(0).permutation(len(u))[gi] % min(k, len(u))
        q = np.zeros(len(y))
        for b in range(f.max() + 1):
            q[f == b] = ridge(Z[f != b], y[f != b])(Z[f == b])
        return r2(y, q)
    cs = np.array(["-".join(sorted(str(e) for e in q)) for q in comp])
    an = np.array([f"{q.anonymized_formula}|{s}|{n}" for q, s, n in zip(comp, R.spacegroup, R.n_sites)])
    for k in ("eta", "Phi", "lam"):
        y = ln(R[k].to_numpy())
        c["gcv_all_" + k] = {"system": gcv(X, y, cs), "family": gcv(X, y, R.chem_family.to_numpy(str), 99), "prototype": gcv(X, y, an)}
    T = R[R.lat.notna()]
    ct = [comp[q] for q in T.index]
    ea = np.array([sum(group(str(e)) * n for e, n in q.items()) / q.num_atoms for q in ct])
    bn = np.digitize(ea, np.arange(2.75, 11.8, 0.25)).astype(str)
    Zl, Xt = pd.get_dummies(T.lat.to_numpy() + bn).to_numpy(float), X[T.index]
    for k in ("eta", "Phi", "lam"):
        y = ln(T[k].to_numpy())
        c["gcv_tm_" + k] = {f"{m}_{g}": gcv(Z, y, w[T.index]) for m, Z in (("add", Xt), ("ea_lat", Zl)) for g, w in (("system", cs), ("prototype", an))}
    ent = R.entry.tolist()
    # C strictly isostructural pairs: identical Wyckoff sequence after mapping the species; cluster bootstrap shared by both ends
    with Pool(16) as pool:
        W = dict(pool.map(_wyck, [(e, D.cif[e]) for e in ent], chunksize=32))
    def same(i_, j_, x, y):
        u, v_ = W[ent[i_]], W[ent[j_]]
        return u is not None and v_ is not None and tuple(sorted((y if s == x else s, w) for s, w in u)) == v_
    p["strict"] = [same(*q) for q in zip(p.i, p.j, p.e, p.e2)]
    t = p.assign(from_entry=[ent[q] for q in p.i], to_entry=[ent[q] for q in p.j], from_formula=R.formula.to_numpy()[p.i], to_formula=R.formula.to_numpy()[p.j], spacegroup=R.spacegroup.to_numpy()[p.i], n_sites=R.n_sites.to_numpy()[p.i])
    t[["typ", "from_entry", "to_entry", "from_formula", "to_formula", "spacegroup", "n_sites", "host", "e", "e2", "x", "deta", "dPhi", "dlam", "dS", "tm", "strict"]].round(6).to_csv(a.out / "substitution_pairs.csv.gz", index=False, lineterminator="\n", compression={"method": "gzip", "mtime": 0})
    for t in ("iso", "adj"):
        for nm, z in (("", p[p.tm & (p.typ == t)]), ("_strict", p[p.tm & p.strict & (p.typ == t)])):
            z = z.reset_index(drop=True)
            cl = list(z.groupby("host").indices.values())
            V = z[["deta", "dPhi", "dlam"]].to_numpy()

            def bs(f, B=400):
                g = np.random.default_rng(2)
                q = [f(V[np.concatenate([cl[m] for m in g.integers(0, len(cl), len(cl))])]) for _ in range(B)]
                return [float(f(V)), *map(float, np.quantile(q, [0.025, 0.975]))]
            c[f"host_{t}{nm}"] = {"n": len(z), "n_host": len(cl), "abs_lam": bs(lambda q: np.median(np.abs(q[:, 2]))), "r": bs(lambda q: np.corrcoef(q[:, 0], q[:, 1])[0, 1])}
    # finite differences in tight binding: Δz = substituted fraction
    for s in ("bcc", "fcc"):
        o = fd["tb"][s, "mid"]
        z = np.linspace(1, 9, 161)
        e_, f_, sc, dr = (np.interp(z, o["zd"], o[k]) for k in ("eta", "Phi", "second", "rep"))
        dr = dr + np.interp(z, o["zd"], o["first"])
        h = 10  # Δz=0.5
        g = f_ > 0.5
        m = g[h:] & g[:-h]
        c[f"tb_fd_{s}"] = {"r_ln": float(np.corrcoef(ln(e_[h:] / e_[:-h])[m], ln(np.where(g, f_, 1)[h:] / np.where(g, f_, 1)[:-h])[m])[0, 1]), "r_lin": float(np.corrcoef(e_[h:] - e_[:-h], f_[h:] - f_[:-h])[0, 1]), "r_all": float(np.corrcoef(e_, f_)[0, 1]), "r_screen": float(np.corrcoef(e_, sc)[0, 1]), "r_bond": float(np.corrcoef(e_, dr)[0, 1])}
    # D additional explanatory power of the bond scale after controlling for group or series
    q = d.assign(g=[group(x) for x in d.index], s=[row(x) for x in d.index])
    for k in ("eta", "Phi"):
        for nm in ("g", "s"):
            f = lambda i_, nm=nm, k=k: _fe(q.iloc[i_], nm, k)  # noqa: E731
            c[f"ctrl_{k}_{nm}"] = {"slope": ci(f, len(q)), "r": _pr(q, nm, k)}
    # E strong-coupling decomposition: sliding window, breakpoint, family definition, mass, source, low-frequency cutoff, stable subset
    N = len(R)
    al = np.ones(N, bool)
    sets = {"all": al, "near_mass": mr < 2, "beenet": tr, "stable": (E.set_index("entry").dyn_stable.reindex(R.entry).to_numpy() == "true")}
    for nm, s in sets.items():
        o = {}
        for lo, hi in ((0.1, 0.4), (0.4, 0.8), (0.8, 5)):
            k = s & (R.lam >= lo).to_numpy() & (R.lam < hi).to_numpy()
            if k.sum() < 25:
                o[f"{lo}"] = {"n": int(k.sum())}
                continue
            x, y = shares(R, k)
            o[f"{lo}"] = {"n": int(k.sum())} | {t: ci(lambda i_, t=t: slope(x[i_], y[t][i_]), len(x), 400) for t in ("eta", "Phi", "shape")}
        c["split_" + nm] = o
    k = (R.lam >= 0.8).to_numpy()
    x, y = shares(R, k)
    c["diff_soft"] = ci(lambda i_: slope(x[i_], y["Phi"][i_] - y["shape"][i_]), len(x))
    x, y = shares(R, k, fam=None)
    c["nofam_eta"] = slope(x, y["eta"])
    F = (ln(R.lam) - ln(R.lam).groupby(R.chem_family).transform("mean")).to_numpy()
    lam, le = ln(R.lam.to_numpy()), ln(R.eta.to_numpy())
    # continuous: local slope centered on ln λ (half width 0.35)
    fam = pd.factorize(R.chem_family)[0]
    roll = []
    for m in ln(np.geomspace(0.15, 1.6, 16)):
        s = np.abs(lam - m) < 0.35
        u, v2, fs = lam[s], le[s], fam[s]
        roll.append((float(np.exp(m)), int(s.sum()), *ci(lambda i_: slope(within(u[i_], fs[i_]), within(v2[i_], fs[i_])), int(s.sum()), 300)))
    fd["roll"] = pd.DataFrame(roll, columns=["lam", "n", "s", "lo", "hi"])
    # breakpoint: piecewise linear regression with one intercept per family, scanned over 0.30–1.70 in steps of 0.05; intercepts and breakpoint are re-estimated in each bootstrap sample
    s = lam > ln(0.1)
    u, v2, fs, grid = lam[s], le[s], fam[s], ln(np.arange(0.3, 1.725, 0.05))
    g = np.random.default_rng(0)
    bp = np.array([breakpoint_fit(u[i_], v2[i_], fs[i_], grid) for i_ in (g.integers(0, len(u), len(u)) for _ in range(500))])
    b0 = breakpoint_fit(u, v2, fs, grid)
    c["breakpoint"] = [float(np.exp(b0[0])), *map(float, np.exp(np.quantile(bp[:, 0], [0.025, 0.975])))]
    c["bp_slopes"] = [float(b0[1]), float(b0[2])]
    c["bp_slopes_ci"] = [[float(q) for q in np.quantile(bp[:, k_], [0.025, 0.975])] for k_ in (1, 2)]
    # low-frequency sensitivity: change of λ_J/λ_Φ and λ after removing ω<ω_c
    ent2 = [q for q, m in zip(ent, k) if m]
    P = pickle.load(open(a.work / "bee.pkl", "rb")) | pickle.load(open(a.work / "bete.pkl", "rb"))
    lo = []
    for e in ent2:
        w, f, _ = clean(D.a2f_freq_meV[e], D.a2f[e])
        t0 = np.trapezoid(f / w, w)
        z = P[e]
        kk = z["wp"] > 0.5
        F0 = np.clip(z["F"][kk], 0, None)
        w2 = z["wp"][kk]
        j0 = np.trapezoid(F0 / w2**2, w2)
        lo.append([np.trapezoid(np.where(w < cc, 0, f / w), w) / t0 for cc in (1, 2)] + [np.trapezoid(np.where(w2 < cc, 0, F0 / w2**2), w2) / j0 for cc in (1, 2)])
    lo = np.array(lo)
    c["lowfreq"] = {"lam_1meV": float(1 - np.median(lo[:, 0])), "lam_2meV": float(1 - np.median(lo[:, 1])), "J_1meV": float(1 - np.median(lo[:, 2])), "J_2meV": float(1 - np.median(lo[:, 3])), "n_lam2_gt10": float((lo[:, 1] < 0.9).mean())}
    # F polymorphs of equal composition: scatter within compositions and overall
    U = pd.read_csv(a.out / "compounds.csv.gz")
    U["rf"] = [Composition(f).reduced_formula for f in U.formula]
    m = U[U.groupby("rf").rf.transform("size") >= 2]
    o = {"n": len(m), "n_comp": int(m.rf.nunique())}
    for k_ in ("W", "K", "lam", "tc_max"):
        y_ = ln(m[k_])
        o["within_" + k_], o["total_" + k_] = float(np.sqrt(((y_ - y_.groupby(m.rf).transform("mean")) ** 2).sum() / (len(m) - m.rf.nunique()))), float(ln(U[k_]).std())
    yy = {k_: (ln(m[k_]) - ln(m[k_]).groupby(m.rf).transform("mean")) for k_ in ("W", "K", "lam")}
    o["slope_W_on_K"], o["r_WK"] = slope(yy["K"], yy["W"]), float(yy["W"].corr(yy["K"]))
    c["poly"] = o
    # G isotope coefficient: finite difference against the analytic expression
    js = [clean(D.a2f_freq_meV[e], D.a2f[e])[:2] for e in ent2[::12]]
    with Pool(16) as pool:
        iso = [q for q in pool.map(_iso_fd, js) if q]
    c["iso_check"] = {"n": len(iso), "max_abs": float(np.max(np.abs(np.array(iso)[:, 0] - np.array(iso)[:, 1])))}
    # transferability after removing compounds whose composition is in the training set
    seen = {q.reduced_formula for q, m in zip(comp, i) if m}
    j2 = j & np.array([q.reduced_formula not in seen for q in comp])
    c["add_new"] = {"n": int(j2.sum()), "n_same": int(j.sum() - j2.sum())}
    for k_ in ("W", "K", "lam"):
        y_ = ln(R[k_].to_numpy())
        c["add_new"][k_] = float(np.corrcoef(y_[j2], ridge(X[i], y_[i])(X[j2]))[0, 1])
    # I flow table by source
    A = pd.read_parquet(a.lib / "ephdb_v1.parquet", columns=["entry", "source", "is_primary", "label_ok", "has_spectrum", "table_mismatch"])
    A = A[A.is_primary & A.label_ok]
    fl = A.groupby("source").agg(entries=("entry", "size"), spectra=("has_spectrum", "sum"))
    fl["mismatch"] = A[A.has_spectrum].groupby("source").table_mismatch.sum()
    st = E.groupby(["source", "status"]).size().unstack(fill_value=0)
    fl["negative"], fl["accepted"] = st.get("negative_part"), st["ok"]
    fl["unique"] = E[E.status == "ok"].assign(p=E.source.map({"beenet_hf": 0, "bete_net": 1, "bercx_qe": 2, "jarvis_3d": 3, "jarvis_2d": 4})).sort_values(["struct_uid", "p", "entry"]).drop_duplicates("struct_uid").groupby("source").size()
    fl.fillna(0).astype(int).to_csv(a.out / "flow.csv", lineterminator="\n")
    # J bins by lattice type and electron count
    T = T.assign(ea=ea, an=an[T.index])
    b = T.groupby(["lat", pd.cut(T.ea, np.arange(2.75, 11.8, 0.5))], observed=True)
    rows = []
    for (l, iv), z in b:
        if len(z) < 6:
            continue
        r_ = {"lat": l, "lo": iv.left, "hi": iv.right, "ea": z.ea.mean(), "n": len(z), "n_proto": z.an.nunique(), "main_proto": z.an.value_counts().index[0], "main_share": z.an.value_counts().iloc[0] / len(z), "f5": (z.tc >= 5).mean()}
        for k_ in ("lam", "eta", "Phi"):
            r_[k_], r_[k_ + "_lo"], r_[k_ + "_hi"] = ci(lambda i_, y=z[k_].to_numpy(): float(np.median(y[i_])), len(z), 400)
        r_["f5_lo"], r_["f5_hi"] = _wilson((z.tc >= 5).sum(), len(z))
        rows.append(r_)
    fd["latbins"] = pd.DataFrame(rows)
    fd["latbins"].round(4).to_csv(a.out / "lattice_bins.csv", index=False, lineterminator="\n")
    # K N(E_F): direct regression of η on N (mean-mass approximation) and the paired interval of the difference in ρ
    v = fd["vd"]
    x1, x2, y1 = (v[k_].rank().to_numpy() for k_ in ("NW", "N", "lam"))
    c["vd_drho"] = ci(lambda i_: float(np.corrcoef(x1[i_], y1[i_])[0, 1] - np.corrcoef(x2[i_], y1[i_])[0, 1]), len(v))
    # O range of validity of the atomic decomposition: distribution of the spectral overlap of light and heavy atoms, and the main correlation without compounds containing light elements
    js = []
    for e in ent:
        q = P[e]
        st = None if "M" in q else Structure.from_file(a.lib / "raw/bete_net/structures" / f"{q['name']}.cif")
        M_ = np.asarray(q["M"]) if st is None else np.array([float(s_.specie.atomic_mass) for s_ in st])
        js.append((D.a2f_freq_meV[e], D.a2f[e], q, [Element.from_Z(int(np.argmin(np.abs(AMU - x))) + 1).symbol for x in M_], M_))
    with Pool(16) as pool:
        O = pd.DataFrame([x or (None,) * 4 for x in pool.map(_ov, js, chunksize=32)], columns=["light", "ov", "lo", "hi"])
    for z in ("H", "B", "C", "N"):
        for t, s_ in (("", O.light == z), ("5", (O.light == z) & (R.tc >= 5))):
            c[f"ov_{z}{t}"] = {"n": int(s_.sum()), "ov": float(O.ov[s_].median()), "sep": float((O.ov[s_] < 0.1).mean()), "lo": float(O.lo[s_].median()), "hi": float(O.hi[s_].median())}
    s_ = O.light.isna()
    c["ov_none"] = {"n": int(s_.sum()), "r_lu_lam": float(np.corrcoef(ln(R.lu[s_]), ln(R.lam[s_]))[0, 1])}
    s_ = (R.formula == "HPd") & (R.spacegroup == 225)
    c["ov_HPd"] = {k_: float(O[k_][s_].iloc[0]) for k_ in ("ov", "lo", "hi")}
    # L elemental η without projection: W=Σ_κ x_κ η̂_κ/M_κ holds exactly for any compound, so η̂ is inverted from the total-spectrum W
    Me = np.array([float(Element(e).atomic_mass) for e in els])
    big = (X > 0).sum(0) >= 10
    use = (X[:, ~big] > 0).sum(1) == 0
    A, Y, eb = X[use][:, big] / Me[big], yW[use], [e for e, b_ in zip(els, big) if b_]
    free = invert(A, Y)
    fr = pd.Series(free, eb) * EV_A2
    j_ = [e for e in eb if e in el.index]
    c["inv_r"] = float(np.corrcoef(ln(fr[j_]), ln(el.eta[j_]))[0, 1])
    c["inv_n"] = len(j_)
    dd = [e for e in d.index if e in fr.index]
    g = np.random.default_rng(3)
    with Pool(16) as pool:
        bs = pool.starmap(invert, [(A[q], Y[q]) for q in (g.integers(0, len(Y), len(Y)) for _ in range(500))], chunksize=8)
    fb = pd.DataFrame(np.array(bs) * EV_A2, columns=eb)
    sS, rS = pw(d.S[dd].to_numpy(), fr[dd].to_numpy()), float(np.corrcoef(ln(d.S[dd]), ln(fr[dd]))[0, 1])
    c["inv_S"] = {"slope": ci(sS, len(dd)), "r": rS, "med": float((fr[dd] / d.S[dd]).median())}
    fd["inv"] = pd.DataFrame({"eta": fr, "lo": fb.quantile(0.025), "hi": fb.quantile(0.975)})
    t_ = X[i][:, big] / Me[big]
    q_ = X[j][:, big] / Me[big] @ invert(t_, yW[i])
    c["inv_ext"] = {"r": float(np.corrcoef(yW[j], ln(q_))[0, 1]), "R2": r2(yW[j], ln(q_)), "n": int(j.sum())}
    # M totals: exponents of η, Φ and λ of transition-metal compounds with respect to the average bond scale (fixed electron count and lattice type; resampled by chemical system)
    Sd = d.S.to_dict()
    v = pd.DataFrame({"S": [sum(n * Sd.get(str(e), np.nan) for e, n in q.items()) / q.num_atoms for q in ct], "ea": bn, "lat": T.lat.to_numpy(), "sys": cs[T.index], "mr": mr[T.index], "eta": T.eta.to_numpy(), "Phi": T.Phi.to_numpy(), "lam": T.lam.to_numpy(), "lu": T.lu.to_numpy(), "W": T.W.to_numpy() * np.array([q.weight / q.num_atoms for q in ct])}).dropna().reset_index(drop=True)
    v["g"] = v.lat + v.ea
    fd["tm_S"] = v
    for nm, q in (("", v), ("_near", v[v.mr < 1.3].reset_index(drop=True))):
        cl = list(q.groupby("sys").indices.values())
        for ctl in ("raw", "fix"):
            dmn = (lambda u: u - u.mean()) if ctl == "raw" else (lambda u, q=q: u - u.groupby(q.g).transform("mean"))
            x_ = dmn(ln(q.S)).to_numpy()
            o = {"n": len(q)}
            for k in ("eta", "Phi", "lam", "lu", "W"):
                y_ = dmn(ln(q[k])).to_numpy()
                g = np.random.default_rng(4)
                z = [slope(x_[u_], y_[u_]) for u_ in (np.concatenate([cl[m] for m in g.integers(0, len(cl), len(cl))]) for _ in range(300))]
                o[k] = [slope(x_, y_), *map(float, np.quantile(z, [0.025, 0.975]))]
                o["r_" + k] = float(np.corrcoef(x_, y_)[0, 1])
            c[f"tmS_{ctl}{nm}"] = o
    # N hopping decay: q=−dlnW_d/dlnd from DFT; relation of η/S and Φ/S to q, and the q dependence of the model at fixed filling
    if "q" in dw:
        z = d.join(dw.q)
        x1, x2 = ln(z.S.to_numpy()), ln(z.q.to_numpy())
        for k in ("eta", "Phi"):
            y = ln(z[k].to_numpy())
            f2 = lambda i_, y=y: np.linalg.lstsq(np.c_[x1[i_], x2[i_], np.ones(len(i_))], y[i_], rcond=None)[0]  # noqa: E731
            c[f"q_{k}"] = {"S": ci(lambda i_, f2=f2: float(f2(i_)[0]), len(z)), "q": ci(lambda i_, f2=f2: float(f2(i_)[1]), len(z))}
        gm = lambda v, w: float(np.median([v[e] for e in w]))  # noqa: E731
        c["q_series"] = [gm(z.q, [e for e in z.index if row(e) == r_]) for r_ in (4, 5, 6)]
        c["q_r_S"] = float(np.corrcoef(x1, x2)[0, 1])
        tb = []
        for q_ in (2.7, 3.2, 3.8, 4.4):
            for kind in ("bcc", "fcc"):
                o = dband.solve(kind, q=q_)
                b_ = (o["zd"] > 1) & (o["zd"] < 9)
                tb.append((kind, q_, float(np.median(o["eta"][b_])), float(np.median(o["Phi"][b_]))))
        t_ = pd.DataFrame(tb, columns=["kind", "q", "eta", "Phi"])
        c["tb_q"] = {f"{kind}_{k}": float(np.polyfit(ln(g_.q), ln(g_[k]), 1)[0]) if (g_[k] > 0).all() else None for kind, g_ in t_.groupby("kind") for k in ("eta", "Phi")}
        c["tb_q_tab"] = t_.round(3).to_numpy().tolist()
    pickle.dump(fd, open(a.work / "atomic_fig.pkl", "wb"))
    (a.out / "robust_claims.json").write_text(json.dumps(c, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(c, ensure_ascii=False))


def invert(A, y, a=0.3):
    """Minimize Σ[ln(Aη̂)−y]²+a²Σ(ln η̂−mean)²; returns η̂ (in the unit of y times the mass unit)."""
    from scipy.optimize import least_squares
    n = A.shape[1]
    f = lambda p: np.r_[ln(A @ np.exp(p[:n])) - y, a * (p[:n] - p[n])]  # noqa: E731

    def J(p):
        B = A * np.exp(p[:n])
        return np.block([[B / B.sum(1, keepdims=True), np.zeros((len(y), 1))], [a * np.eye(n), -a * np.ones((n, 1))]])
    return np.exp(least_squares(f, np.full(n + 1, y.mean() - ln(A.sum(1)).mean()), jac=J).x[:n])


def _wilson(k, n, z=1.96):
    q = k / n
    d = 1 + z * z / n
    m, h = (q + z * z / 2 / n) / d, z * np.sqrt(q * (1 - q) / n + z * z / 4 / n / n) / d
    return m - h, m + h


def _fe(q, nm, k):
    x, y = ln(q.S), ln(q[k])
    x, y = x - x.groupby(q[nm]).transform("mean"), y - y.groupby(q[nm]).transform("mean")
    s = (x * x).sum()
    return float((x * y).sum() / s) if s > 1e-9 else np.nan


def _pr(q, nm, k):
    x, y = ln(q.S), ln(q[k])
    return float((x - x.groupby(q[nm]).transform("mean")).corr(y - y.groupby(q[nm]).transform("mean")))


def _iso_fd(j):
    """Scale all frequencies by 1/√(1.02) (λ unchanged) at fixed μ*_N and ω_N; compare with the analytic isotope coefficient."""
    w, f = j
    s = Solver(w, f, 0.10)
    T = s.tc()
    if not T > 0.3:
        return None
    an_ = float(isotope(w, f, s.derivative(T), T)[0])
    m = 1.02
    s2 = Solver(w / np.sqrt(m), f, 1 / (1 / 0.10 + 0.5 * ln(m)))  # μ* is rescaled with ω_ph so that the pseudopotential at a fixed energy is unchanged
    return an_, float(-ln(s2.tc() / T) / ln(m))


if __name__ == "__main__":
    main()
