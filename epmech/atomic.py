"""Cancellation of the bond scale and amplification by band filling: on-site force constants, additive model, variance between and within elements, substitution pairs, parent-lattice classification.

Usage: python -m epmech.atomic --lib <ephdb> --work <work directory> --split <split_v1.parquet> --dwidth results/dwidth.csv --out results

Output: results/atomic_claims.json, results/element_table.csv, <work>/atomic_fig.pkl (the substitution-pair table is written by robust.py, which adds the strict-match flag).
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
from .moments import K_PER_MEV, clean, partition

EV_A2 = 2.392e-4
AMU = np.array([float(Element.from_Z(z).atomic_mass) for z in range(1, 95)])
ln = np.log
_L = _D = None


def group(e: str) -> int:
    return 3 if e in ("La", "Lu") else Element(e).group


def row(e: str) -> int:
    return 6 if e in ("La", "Lu") else Element(e).row


def is_tm(e) -> bool:
    return e.symbol in ("La", "Lu") or (e.is_transition_metal and not e.is_lanthanoid and not e.is_actinoid)


def force_constants(wp, Fk, M):
    """On-site force constant Φ_κ=M_κ⟨ω²⟩_κ (second moment of the projected phonon density of states; for a harmonic crystal exactly the restoring-force constant for displacing a single atom) and ⟨1/ω²⟩_κ/M_κ, in eV/Å² and its inverse."""
    k = wp > 0.5
    w, F = wp[k], np.clip(Fk[:, k], 0, None)
    n = np.trapezoid(F, w, axis=1)
    return M * np.trapezoid(F * w**2, w, axis=1) / n * EV_A2, np.trapezoid(F / w**2, w, axis=1) / n / M / EV_A2


def shells(s):
    """Coordination class and geometry: returns (lattice type, close-packed stacking, volume per atom, mean nearest-neighbor distance).

    bcc: 7–9 nearest neighbors per atom and 14 first plus second neighbors; cp: 12 nearest neighbors per atom. Close packings are told apart by the inversion symmetry of the neighbor shell: in the cuboctahedron (fcc) all 12 neighbors have an opposite neighbor, in the anticuboctahedron (hcp) only 6.
    """
    u = (s.volume / len(s)) ** (1 / 3)
    V = [np.array([n.coords - a.coords for n in nb]) for a, nb in zip(s, s.get_all_neighbors(1.9 * u))]
    L = [np.linalg.norm(v, axis=1) for v in V]
    c = np.array([[(r < 1.20 * u).sum(), (r < 1.42 * u).sum()] for r in L])
    lat = "bcc" if ((c[:, 0] >= 7) & (c[:, 0] <= 9) & (c[:, 1] == 14)).all() else "cp" if (c[:, 1] == 12).all() else "other"
    st = None
    if lat == "cp":
        n = {int((np.linalg.norm(w[:, None] + w[None], axis=2).min(1) < 0.25 * u).sum()) for w in (v[r < 1.42 * u] for v, r in zip(V, L))}
        st = "fcc" if n == {12} else "hcp" if n == {6} else "mixed"
    return lat, st, s.volume / len(s), float(np.mean([r[r < 1.20 * u].mean() for r in L]))


def _one(j):
    e, w0, a0, p, cif = j
    w, a, _ = clean(w0, a0)
    if "M" in p:
        M = p["M"]
        el = [Element.from_Z(int(np.argmin(np.abs(AMU - x))) + 1).symbol for x in M]
    else:
        st = Structure.from_file(_L / "raw/bete_net/structures" / f"{p['name']}.cif")
        el, M = [s.specie.symbol for s in st], np.array([float(s.specie.atomic_mass) for s in st])
    if len(M) != len(p["Fk"]):
        return None
    Phi, J = force_constants(p["wp"], p["Fk"], M)
    pa = partition(w, a, p["wp"], p["Fk"])
    lam, W = 2 * np.trapezoid(pa / w, w, axis=1), 2 * np.trapezoid(pa * w, w, axis=1)
    eta = M * W * EV_A2
    lat = st = vol = dnn = None
    if all(is_tm(Element(x)) for x in el):
        lat, st, vol, dnn = shells(Structure.from_str(cif, fmt="cif"))
    return dict(entry=e, lam=lam.sum(), eta=eta.sum(), lu=(eta / Phi).sum(), lJ=(eta * J).sum(), Phi=eta.sum() / (eta / Phi).sum(), Pg=np.exp(ln(Phi).mean()), lat=lat, stack=st, vol=vol, dnn=dnn), [dict(entry=e, el=el[i], eta=eta[i], Phi=Phi[i], lam=lam[i], n=len(M)) for i in range(len(M))]


def ridge(X, y, a=1.0):
    mu = y.mean()
    w = np.linalg.solve(X.T @ X + a * np.eye(X.shape[1]), X.T @ (y - mu))
    return lambda Z: mu + Z @ w


def r2(y, p):
    return float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def cv(X, y, k=10, seed=0):
    f = np.random.default_rng(seed).integers(0, k, len(y))
    p = np.zeros(len(y))
    for i in range(k):
        p[f == i] = ridge(X[f != i], y[f != i])(X[f == i])
    return r2(y, p)


def ci(f, n, B=1000, seed=0):
    g = np.random.default_rng(seed)
    v = np.array([f(g.integers(0, n, n)) for _ in range(B)])
    return [float(f(np.arange(n))), *map(float, np.nanquantile(v, [0.025, 0.975]))]


def between_within(g):
    """Decomposition of the covariance of ln η and ln Φ into parts between and within elements."""
    x, y = ln(g.e.to_numpy()), ln(g.Phi.to_numpy())
    c = pd.factorize(g.el)[0]
    n = np.bincount(c)
    mx, my = (np.bincount(c, v) / n for v in (x, y))
    bx, by, wx, wy = mx[c] - x.mean(), my[c] - y.mean(), x - mx[c], y - my[c]
    f = lambda a, b: {"r": float(np.corrcoef(a, b)[0, 1]), "v_eta": float(a.var()), "v_phi": float(b.var()), "v_lam": float((a - b).var())}  # noqa: E731
    d = {"between": f(bx, by), "within": f(wx, wy)}
    d["frac_eta"], d["frac_phi"], d["frac_lam"] = (float(b.var() / (b.var() + w.var())) for b, w in ((bx, wx), (by, wy), (bx - by, wx - wy)))
    return d


def main():
    ap = argparse.ArgumentParser()
    for k in ("lib", "work", "split", "dwidth", "out"):
        ap.add_argument("--" + k, required=True, type=Path)
    a = ap.parse_args()
    global _L
    _L = a.lib
    E = pd.read_parquet(a.work / "res/entries.parquet").merge(pd.read_parquet(a.split)[["entry", "chem_family"]], on="entry")
    E = E[(E.status == "ok") & E.eta.notna()].assign(p=E.source.map({"beenet_hf": 0, "bete_net": 1})).sort_values(["struct_uid", "p", "entry"]).drop_duplicates("struct_uid")
    D = pd.read_parquet(a.lib / "ephdb_v1.parquet", columns=["entry", "is_primary", "a2f_freq_meV", "a2f", "cif"])
    D = D[D.is_primary].set_index("entry")
    P = pickle.load(open(a.work / "bee.pkl", "rb")) | pickle.load(open(a.work / "bete.pkl", "rb"))
    with Pool(16) as pool:
        res = [x for x in pool.map(_one, [(e, D.a2f_freq_meV[e], D.a2f[e], P[e], D.cif[e]) for e in E.entry], chunksize=16) if x]
    R = pd.DataFrame([x[0] for x in res]).merge(E[["entry", "formula", "source", "spacegroup", "n_sites", "chem_family", "W", "tc_010", "tc_max", "wlog"]], on="entry")
    A = pd.DataFrame([y for x in res for y in x[1]])
    R["tc"], R["K"], R["phi"] = R.tc_010.fillna(0), R.W / R.lam, R.eta / R.lam
    comp = [Composition(f) for f in R.formula]
    c, fd = {"n": len(R)}, {}
    # 1 four sources of the increase of λ: η, average bond stiffness Φ, spectral shape (contribution of soft modes at uniform coupling), mode selectivity
    fam = lambda v: v - v.groupby(R.chem_family).transform("mean")  # noqa: E731
    parts = {"eta": ln(R.eta), "Phi": -ln(R.Phi), "shape": ln(R.lJ / R.lu), "sel": ln(R.lam / R.lJ)}
    for lo, hi in ((0.1, 0.4), (0.4, 0.8), (0.8, 5.0)):
        k = ((R.lam >= lo) & (R.lam < hi)).to_numpy()
        F = R.chem_family[k]
        dm = lambda v: (v[k] - v[k].groupby(F).transform("mean")).to_numpy()  # noqa: E731
        x = dm(ln(R.lam))
        for q, v in parts.items():
            y = dm(v)
            c[f"sh4_{q}_{lo}"] = ci(lambda i: float((x[i] * y[i]).sum() / (x[i] * x[i]).sum()), len(x))
    # 2 additive atomic model: fitted on BEE-NET, evaluated on BETE-NET
    els = sorted({str(e) for q in comp for e in q})
    X = np.array([[q.get_atomic_fraction(e) for e in els] for q in comp])
    tr, te = (R.source == "beenet_hf").to_numpy(), (R.source == "bete_net").to_numpy()
    okc = (X[:, (X[tr] > 0).sum(0) < 10] > 0).sum(1) == 0
    tcok = R.tc.to_numpy() > 0.3
    Y = {k: ln(R[k].to_numpy()) for k in ("eta", "Phi", "W", "K", "lam", "tc_max")} | {"r": ln(np.where(tcok, R.tc, 1) / R.tc_max.to_numpy()), "tc": ln(np.where(tcok, R.tc, 1))}
    for k, y in Y.items():
        s = tcok if k in ("r", "tc") else np.ones(len(R), bool)
        i, j = tr & okc & s, te & okc & s
        p = ridge(X[i], y[i])(X[j])
        c[f"add_{k}"] = {"n": int(j.sum()), "r": ci(lambda q: float(np.corrcoef(y[j][q], p[q])[0, 1]), int(j.sum())), "R2": r2(y[j], p), "sd": float(y[j].std())}
        fd["add_" + k] = (np.exp(y[j]), np.exp(p))
    # 3 between and within elements
    g = A.groupby(["entry", "el"]).agg(eta=("eta", "sum"), Phi=("Phi", "mean"), lam=("lam", "sum"), nk=("eta", "size"), n=("n", "first")).reset_index()
    g["x"] = g.nk / g.n
    g["e"], g["l"] = g.eta / g.x, g.lam / g.x
    g = g[(g.e > 0) & (g.groupby("el").el.transform("size") >= 10)].reset_index(drop=True)
    c["bw"], c["bw_tm"] = between_within(g), between_within(g[[is_tm(Element(z)) for z in g.el]])
    c["bw_n_el"], c["bw_n"] = int(g.el.nunique()), len(g)
    for s in ("beenet_hf", "bete_net"):
        q = g[g.entry.str.startswith(s)]
        q = q[q.groupby("el").el.transform("size") >= 5]
        c["bw_" + s] = between_within(q)
    # 4 element table and d bond scale
    dw = pd.read_csv(a.dwidth).set_index("element")
    dw["S"] = dw.Wd / dw.d**2
    t = g.groupby("el").agg(n=("e", "size"), eta=("e", "median"), Phi=("Phi", "median"), lam=("l", "median")).join(dw[["Wd", "d", "S"]])
    t["ratio"] = t.eta / t.Phi
    t["mass"] = [float(Element(z).atomic_mass) for z in t.index]
    t["tcmax"] = 0.1827 * np.sqrt(t.eta / EV_A2 / t.mass) * K_PER_MEV
    t.round(4).to_csv(a.out / "element_table.csv", lineterminator="\n")
    fd["el"] = t
    d = t[t.S.notna()]
    c["n_del"] = len(d)
    pw = lambda x, y: (lambda i: float(np.polyfit(ln(x[i]), ln(y[i]), 1)[0]))  # noqa: E731
    for k in ("eta", "Phi", "ratio"):
        x, y = d.S.to_numpy(), d[k].to_numpy()
        c[f"S_{k}"] = {"slope": ci(pw(x, y), len(d)), "r": float(np.corrcoef(ln(x), ln(y))[0, 1]), "med": float(np.median(y / x)), "sd_raw": float(np.exp(ln(y).std())), "sd_red": float(np.exp(ln(y / x).std())), "lo": float(y.min()), "hi": float(y.max())}
    c["ratio_med"] = float(d.ratio.median())
    # elements and compounds within one period: independent of the atomic decomposition
    nel = np.array([len(q) for q in comp])
    m = R[(nel == 1)].assign(el=[str(q.elements[0]) for q, k in zip(comp, nel) if k == 1])
    m = m[m.el.isin(dw.index) & (m.eta > 0.05)]
    c["n_elem_struct"], c["n_elem"] = len(m), int(m.el.nunique())
    m = m.groupby("el")[["eta", "Phi", "phi", "lam"]].median().join(dw.S)
    fd["elem"] = m
    same = np.array([len(q) > 1 and all(str(e) in dw.index for e in q) and len({row(str(e)) for e in q}) == 1 for q in comp])
    sm = lambda q: sum(dw.S[str(e)] * n for e, n in q.items()) / q.num_atoms  # noqa: E731
    q = R[same].assign(S=[sm(x) for x, k in zip(comp, same) if k])
    c["n_same"] = len(q)
    for nm, z in (("elem", m), ("same", q)):
        for k in ("eta", "Phi", "lam"):
            x, y = z.S.to_numpy(), z[k].to_numpy()
            c[f"S_{nm}_{k}"] = {"slope": ci(pw(x, y), len(z)), "r": float(np.corrcoef(ln(x), ln(y))[0, 1])}
    # additivity test without the mass: ten-fold cross-validation within compounds of one period; for all compounds the mean mass removes 1/M (independent of the atomic decomposition)
    Xs = X[same]
    Mb = np.array([v.weight / v.num_atoms for v in comp])
    c["cv_same"] = {k: cv(Xs, ln(R[k].to_numpy()[same])) for k in ("eta", "Phi", "lam")} | {"WM": cv(Xs, ln((R.W.to_numpy() * Mb)[same])), "KM": cv(Xs, ln((R.K.to_numpy() * Mb)[same]))}
    for k, y in (("WM", ln(R.W.to_numpy() * Mb)), ("KM", ln(R.K.to_numpy() * Mb))):
        i, j = tr & okc, te & okc
        q_ = ridge(X[i], y[i])(X[j])
        c["add_" + k] = {"r": ci(lambda v: float(np.corrcoef(y[j][v], q_[v])[0, 1]), int(j.sum())), "R2": r2(y[j], q_)}
    # 5 substitution pairs: same structure, only one transition metal exchanged
    key = {}
    for i, (x, sg, n) in enumerate(zip(comp, R.spacegroup, R.n_sites)):
        key.setdefault((frozenset((str(e), round(x.get_atomic_fraction(e), 4)) for e in x), sg, n), i)
    G = {e: (group(e), row(e)) for e in dw.index}
    rows = []
    for (fs, sg, n), i in key.items():
        for e, x in fs:
            for e2, (g2, r2_) in G.items() if e in G else ():
                g1, r1 = G[e]
                typ = "iso" if g2 == g1 and r2_ > r1 else "adj" if r2_ == r1 and g2 == g1 + 1 else None
                j = typ and e2 not in dict(fs) and key.get((frozenset([z for z in fs if z[0] != e] + [(e2, x)]), sg, n))
                if j is not None and j is not False:
                    rows.append((typ, i, j, e, e2, x))
    p = pd.DataFrame(sorted(rows), columns=["typ", "i", "j", "e", "e2", "x"])  # set iteration order varies between processes; sorting makes the resampling reproducible
    for k in ("eta", "Phi", "lam"):
        v = R[k].to_numpy()
        p["d" + k], p["a" + k] = ln(v[p.j] / v[p.i]), v[p.j] - v[p.i]
    p["tm"] = [all(str(e) in dw.index for e in comp[i]) for i in p.i]
    p["dS"] = [ln(sm(comp[j]) / sm(comp[i])) if m else np.nan for i, j, m in zip(p.i, p.j, p.tm)]  # ratio of the average bond scales of the compounds; S is undefined if an element is not a d metal
    p["host"] = [f"{R.spacegroup[q]}|{R.n_sites[q]}|{'-'.join(sorted(f'{e}{n:g}' for e, n in comp[q].items() if str(e) != x))}" for q, x in zip(p.i, p.e)]
    p["from"], p["to"] = R.formula.to_numpy()[p.i], R.formula.to_numpy()[p.j]
    fd["pairs"] = p
    rng = np.random.default_rng(0)
    c["rand_dlam"] = float(np.median(np.abs(ln(R.lam.to_numpy())[rng.integers(0, len(R), 20000)] - ln(R.lam.to_numpy())[rng.integers(0, len(R), 20000)])))
    for nm, z0 in (("", p), ("_tm", p[p.tm])):
        for typ in ("iso", "adj"):
            z = z0[z0.typ == typ]
            cl = list(z.reset_index(drop=True).groupby("host").indices.values())
            Z = z[["deta", "dPhi", "dlam", "dS"]].to_numpy()

            def bs(f, B=400):
                gg = np.random.default_rng(1)
                v = [f(Z[np.concatenate([cl[q] for q in gg.integers(0, len(cl), len(cl))])]) for _ in range(B)]
                return [float(f(Z)), *map(float, np.quantile(v, [0.025, 0.975]))]
            o = {"n": len(z), "r": bs(lambda v: np.corrcoef(v[:, 0], v[:, 1])[0, 1])} | {f"abs_{k}": float(np.median(np.abs(Z[:, i]))) for i, k in enumerate(("eta", "Phi", "lam"))} | {f"sd_{k}": float(Z[:, i].std()) for i, k in enumerate(("eta", "Phi", "lam"))}
            if typ == "iso" and nm:
                o |= {f"slope_{k}": bs(lambda v, i=i: np.polyfit(v[:, 3], v[:, i], 1)[0]) for i, k in enumerate(("eta", "Phi", "lam"))}
            c[f"sub_{typ}{nm}"] = o
    # 6 parent lattice and electron count
    T = R[R.lat.notna()].copy()
    ct = [Composition(f) for f in T.formula]
    T["ea"] = [sum(group(str(e)) * n for e, n in q.items()) / q.num_atoms for q in ct]
    T["S"] = [sum(dw.S.get(str(e), np.nan) * n for e, n in q.items()) / q.num_atoms for q in ct]
    c |= {"n_tmproj": len(T)} | {f"n_lat_{k}": int(v) for k, v in T.lat.value_counts().items()}
    fd["lat"] = {l: z.groupby(pd.cut(z.ea, np.arange(2.75, 11.8, 0.5)), observed=True).agg(ea=("ea", "mean"), n=("lam", "size"), lam=("lam", "median"), eta=("eta", "median"), Phi=("Phi", "median"), phi=("phi", "median"), f5=("tc", lambda s: (s >= 5).mean())) for l, z in T.groupby("lat")}
    for l, nm, lo, hi in (("bcc", "b475", 4.25, 4.75), ("bcc", "b5", 4.75, 5.25), ("bcc", "b55", 5.25, 5.75), ("bcc", "b65", 6.25, 6.75), ("bcc", "b7", 6.75, 7.25), ("cp", "c4", 3.75, 4.25), ("cp", "c7", 6.75, 7.25), ("cp", "c8", 7.75, 8.75), ("other", "o65", 6.25, 6.75)):
        z = T[(T.lat == l) & (T.ea > lo) & (T.ea <= hi)]
        c["lat_" + nm] = {"n": len(z), "lam": float(z.lam.median()), "eta": float(z.eta.median()), "Phi": float(z.Phi.median()), "f5": float((z.tc >= 5).mean())}
    bn = np.digitize(T.ea, np.arange(2.75, 11.8, 0.25)).astype(str)
    XT = np.array([[q.get_atomic_fraction(e) for e in sorted({str(e) for v in ct for e in v})] for q in ct])
    Z1, Z2 = pd.get_dummies(bn).to_numpy(float), pd.get_dummies(T.lat.to_numpy() + bn).to_numpy(float)
    for k in ("eta", "Phi", "lam"):
        y = ln(T[k].to_numpy())
        c["exp_" + k] = {"add": cv(XT, y), "ea": cv(Z1, y), "ea_lat": cv(Z2, y), "both": cv(np.c_[XT, Z2], y)}
    # screening coefficient under a change of filling: ΔΦ=−κΔη for the same e/a step (absolute values, eV/Å²)
    z = p[p.tm & (p.typ == "adj")]
    f = lambda i: float((z.aeta.to_numpy()[i] * z.aPhi.to_numpy()[i]).sum() / (z.aeta.to_numpy()[i] ** 2).sum())  # noqa: E731
    c["kappa"] = ci(f, len(z))
    # 7 tight binding
    fd["tb"] = {}
    for s in ("bcc", "fcc"):
        for nm, qh, pr in (("mid", 2.7, 10.5), ("lo", 3.0, 9.5), ("hi", 2.3, 11.5)):
            o = dband.solve(s, q=qh, p=pr)
            fd["tb"][s, nm] = o
            if nm == "mid":
                z9 = np.linspace(1, 9, 161)
                at = lambda y, w=o: np.interp(z9, w["zd"], y)  # noqa: E731
                u, v = at(o["eta"]), at(o["Phi"])
                c["tb_" + s] = {"r": float(np.corrcoef(u, v)[0, 1]), "eta_med": float(np.median(u)), "Phi_med": float(np.median(v)), "Phi_max": float(v.max()), "z_max": float(z9[v.argmax()]), "eta_max": float(u.max()), "kappa": float(np.polyfit(u, v, 1)[0]), "rep_med": float(np.median(at(o["rep"] + o["first"]))), "sec_med": float(np.median(at(o["second"])))}
                g28 = dband.solve(s, nk=28)
                c["tb_" + s]["r_28"] = float(np.corrcoef(at(g28["eta"], g28), at(g28["Phi"], g28))[0, 1])
    # 8 Varma–Dynes relation: dependence of λ on N(E_F) and on N(E_F)·W_d (Bercx data, compounds of transition metals only)
    B = pickle.load(open(a.work / "bercx.pkl", "rb"))
    v = pd.read_parquet(a.work / "res/entries.parquet")
    v = v[(v.status == "ok") & (v.source == "bercx_qe")]
    v = v[[all(str(e) in dw.index for e in Composition(f)) for f in v.formula]].copy()
    v["N"] = [B[f"{e}:{q}"]["rows"][0][2] / 13.6057 / n for e, q, n in zip(v.entry, v.protocol_tag, v.n_sites)]  # per spin, per atom, per eV
    v = v[v.N > 0]
    cv_ = [Composition(f) for f in v.formula]
    av = lambda col: np.array([sum(dw[col][str(e)] * n for e, n in q.items()) / q.num_atoms for q in cv_])  # noqa: E731
    dw["S"] = dw.Wd / dw.d**2
    v["Wd"], v["S"], v["Mb"] = av("Wd"), av("S"), [q.weight / q.num_atoms for q in cv_]
    v["eta_b"] = v.W * v.Mb * EV_A2
    v["NW"] = v.N * v.Wd
    c["vd_n"], c["vd_NW_med"] = len(v), float(v.NW.median())
    for k, x, y in (("rho_N_lam", v.N, v.lam), ("rho_NW_lam", v.NW, v.lam), ("rho_NW_eta", v.NW, v.eta_b / v.S), ("rho_NW_K", v.NW, v.W / v.lam * v.Mb * EV_A2 / v.S)):
        c["vd_" + k] = float(x.corr(y, method="spearman"))
    s_, i_ = np.polyfit(v.NW, v.lam, 1)
    c["vd_slope"], c["vd_icpt"] = float(s_), float(i_)
    h = np.linalg.lstsq(np.c_[ln(v.NW), np.ones(len(v))], np.c_[ln(v.eta_b / v.S), ln(v.W / v.lam * v.Mb * EV_A2 / v.S), ln(v.lam)], rcond=None)[0][0]
    c["vd_exp_eta"], c["vd_exp_K"], c["vd_exp_lam"] = map(float, h)
    fd["vd"] = v[["formula", "NW", "N", "lam", "tc_010"]]
    fd["R"], fd["atoms"] = R, g
    pickle.dump(fd, open(a.work / "atomic_fig.pkl", "wb"))
    (a.out / "atomic_claims.json").write_text(json.dumps(c, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(c, ensure_ascii=False))


if __name__ == "__main__":
    main()
