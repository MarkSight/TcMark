"""Mechanism statistics: from the output of run.py, compute every number quoted in the main text (claims.json) and the data behind the figures (fig_data.pkl).

Usage: python -m epmech.analyze --lib <ephdb> --raw <directory containing 3dsc and roberts> --work <parent directory of the run.py output> --split <split_v1.parquet> --out results

Input: <work>/res (written by run.py), <work>/bee.pkl, bete.pkl, bercx.pkl (written by extract.py), the ephdb tables and the experimental compilations.
Output: results/claims.json, run_meta.json and the CSV tables; <work>/fig_data.pkl.
"""
from __future__ import annotations

import argparse
import json
import pickle
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from pymatgen.core import Composition, Element
from pymatgen.symmetry.groups import SpaceGroup

from .eliashberg import Solver, isotope
from .moments import K_PER_MEV, clean, moments, partition

EV_A2 = 2.392e-4  # meV²·amu -> eV/Å²
PRI = {"beenet_hf": 0, "bete_net": 1, "bercx_qe": 2, "jarvis_3d": 3, "jarvis_2d": 4}
RANGES = ((0.1, 0.4), (0.4, 0.8), (0.8, 5.0))
LBINS = [0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0, 1.25, 1.5, 2.0, 4.0]
MAG3D = {"V", "Cr", "Mn", "Fe", "Co", "Ni"}
LAN = lambda e: e.is_lanthanoid or e.is_actinoid  # noqa: E731
# Tc (K) of the elements: Roberts, J. Phys. Chem. Ref. Data 5, 581 (1976), Table 1(a); (element, space group)
ELEMENT_TC = {("Al", 225): 1.175, ("Cd", 194): 0.517, ("Hf", 194): 0.128, ("In", 139): 3.408, ("Ir", 225): 0.1125, ("La", 194): 4.88, ("Mo", 229): 0.915, ("Nb", 229): 9.25, ("Os", 194): 0.66,
              ("Pb", 225): 7.196, ("Re", 194): 1.697, ("Ru", 194): 0.49, ("Sn", 141): 3.722, ("Ta", 229): 4.47, ("Tc", 194): 7.8, ("Ti", 194): 0.40, ("Tl", 194): 2.38, ("V", 229): 5.40,
              ("Zn", 194): 0.85, ("Zr", 194): 0.61}
CASES = [("Nb", 229, "bete_net"), ("Pb", 225, "bete_net"), ("V3Si", 223, "bercx_qe"), ("NbC", 225, "bete_net"), ("MgB2", 191, "bete_net"), ("HPd", 225, "beenet_hf"), ("LiMoN2", 160, "beenet_hf"), ("KB6", 221, "beenet_hf")]
ln = np.log
_D = None


def slope(d, x, fe=True):
    """Regression slope of ln x on ln λ; fe: subtract the chemical-family means first. Selecting samples by λ does not change the slope of a linear relation."""
    a, b = ln(d[x]), ln(d.lam)
    if fe:
        a, b = a - a.groupby(d.chem_family).transform("mean"), b - b.groupby(d.chem_family).transform("mean")
    else:
        a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / (b * b).sum())


def boot(d, f, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    v = [f(d.iloc[rng.integers(0, len(d), len(d))]) for _ in range(n)]
    return [float(f(d)), *map(float, np.nanquantile(v, [0.025, 0.975]))]


def _case(j):
    f, w, a, wp, Fk, el = j
    s = Solver(w, a, 0.10)
    T = s.tc()
    R = s.derivative(T)
    out = {"formula": f, "w": w, "a": a, "R": R, "tc": T, **moments(w, a), "iso": float(isotope(w, a, R, T)[0])}
    if Fk is not None:
        p = partition(w, a, wp, Fk)
        out["parts"] = {z: p[[i for i, x in enumerate(el) if x == z]].sum(0) for z in dict.fromkeys(el)}
        out["iso_k"] = {z: float(isotope(w, v, R, T)[0]) for z, v in out["parts"].items()}
        out["lam_k"] = {z: float(2 * np.trapezoid(v / w, w)) for z, v in out["parts"].items()}
        out["W_k"] = {z: float(2 * np.trapezoid(v * w, w)) for z, v in out["parts"].items()}
    return out


TC_LOW = 0.01  # lower limit (K) of the solution in the comparison with experiment


def _tc_low(j):
    """The main run does not solve entries with an Allen–Dynes Tc below 0.3 K; materials compared with experiment are solved here. A return value of 0 means below TC_LOW."""
    w0, a0, t = j
    return float(t) if np.isfinite(t) else Solver(*clean(w0, a0)[:2], 0.10).tc(tmin=TC_LOW)


def experiment(ok, raw, D):
    """Database compounds with measured Tc. For compounds, 3DSC (SuperCon) and the Roberts handbook must agree within a factor of 1.3 and their geometric mean is used; elements take Table 1(a) of the handbook."""
    d = pd.read_csv(raw / "3dsc_mp/3DSC_MP.csv", comment="#", low_memory=False)
    d = d[(d.totreldiff == 0) & d.sc_class.isin(["Other", "Carbon", "Chevrel"]) & (d.tc > 0)].copy()
    d["rf"] = [Composition(f).reduced_formula for f in d.formula_sc]

    def sg(s):
        try:
            return SpaceGroup(str(s).replace(" ", "")).int_number
        except ValueError:
            return -1
    d["sg"] = d.spacegroup_2.map(sg)
    x = d.groupby(["rf", "sg"]).tc.median().reset_index()
    r = pd.read_parquet(raw / "roberts1976/roberts1976_table2_rows.parquet")
    r["t"] = pd.to_numeric(r.tc_raw.str.extract(r"(\d+\.?\d*)")[0].astype(object))

    def rf(f):
        try:
            return Composition(str(f)).reduced_formula
        except Exception:  # noqa: BLE001  the handbook has rows that are not chemical formulas
            return None
    r["rf"] = r.formula.map(rf)
    r = r[r.t > 0].groupby("rf").t.median().rename("t_rob").reset_index()
    x = x.merge(r, on="rf")
    n_both = len(x)
    x = x[np.abs(ln(x.tc / x.t_rob)) <= ln(1.3)]
    x["tx"] = np.sqrt(x.tc * x.t_rob)
    x = pd.concat([x[["rf", "sg", "tx"]], pd.DataFrame([(k[0], k[1], v) for k, v in ELEMENT_TC.items()], columns=["rf", "sg", "tx"])]).drop_duplicates(["rf", "sg"], keep="last")
    m = ok.assign(rf=[Composition(f).reduced_formula for f in ok.formula]).merge(x, left_on=["rf", "spacegroup"], right_on=["rf", "sg"])
    m["pp"] = m.source.map({"bercx_qe": 0, "bete_net": 1, "beenet_hf": 2, "jarvis_3d": 3, "jarvis_2d": 4})
    m = m.sort_values(["pp", "entry"]).drop_duplicates(["rf", "spacegroup"]).reset_index(drop=True)
    with Pool(16) as p:
        m["tc_all"] = p.map(_tc_low, [(D.a2f_freq_meV[e], D.a2f[e], t) for e, t in zip(m.entry, m.tc_010)], chunksize=2)

    def cls(f):
        s = {e.symbol for e in Composition(f).elements}
        if s & MAG3D:
            return "3d (V–Ni)"
        if any(e.is_transition_metal and e.group < 11 for e in Composition(f).elements):
            return "4d/5d and early 3d"
        return "sp"
    m["cls"] = m.formula.map(cls)
    return m, n_both


def main():
    ap = argparse.ArgumentParser()
    for k in ("lib", "raw", "work", "split", "out"):
        ap.add_argument("--" + k, required=True, type=Path)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    c, fd = {}, {}
    E = pd.read_parquet(a.work / "res/entries.parquet").merge(pd.read_parquet(a.split)[["entry", "chem_family"]], on="entry")
    L = pd.read_parquet(a.work / "res/elements.parquet")
    meta = json.loads((a.work / "res/run_meta.json").read_text(encoding="utf-8"))
    ok = E[E.status == "ok"].copy()
    ok["K"], ok["tc"], ok["eta"] = ok.w2**2, ok.tc_010.fillna(0), ok.eta * EV_A2
    ok["phi"], ok["r"] = ok.eta / ok.lam, ok.tc / ok.tc_max
    ok["Meff"] = ok.eta / EV_A2 / ok.W
    u = ok.assign(p=ok.source.map(PRI)).sort_values(["struct_uid", "p", "entry"]).drop_duplicates("struct_uid").reset_index(drop=True)
    p = u[u.eta.notna()]
    c |= {"n_usable": meta["usable_entries"], "n_nospec": meta["no_spectrum"], "n_flag": meta["table_integral_mismatch"], "n_neg": meta["status"]["negative_part"], "n_ok": len(ok), "n_u": len(u), "n_proj": len(p)}
    c |= {f"n_src_{k}": int(v) for k, v in u.source.value_counts().items()}
    c |= {f"lam_q{int(q * 100)}": float(u.lam.quantile(q)) for q in (0.05, 0.25, 0.5, 0.75, 0.95)}
    c |= {"n_lam1": int((u.lam > 1).sum()), "n_tc5": int((u.tc >= 5).sum()), "n_tc10": int((u.tc >= 10).sum()), "n_tc20": int((u.tc >= 20).sum()), "tc_top": float(u.tc.max()), "tc_top_formula": u.formula[u.tc.idxmax()]}
    # 1 variance shares and slopes
    c["share_W"] = boot(u, lambda d: slope(d, "W", False))
    c["corr_WK"] = float(ln(u.W).corr(ln(u.K)))
    c["share_eta"], c["corr_etaphi"] = boot(p, lambda d: slope(d, "eta", False)), float(ln(p.eta).corr(ln(p.phi)))
    fd["slopes"] = {}
    for lo, hi in RANGES:
        g, h = u[(u.lam >= lo) & (u.lam < hi)], p[(p.lam >= lo) & (p.lam < hi)]
        c[f"n_{lo}"], c[f"np_{lo}"] = len(g), len(h)
        c[f"sW_{lo}"], c[f"seta_{lo}"], c[f"sWraw_{lo}"] = boot(g, lambda d: slope(d, "W")), boot(h, lambda d: slope(d, "eta")), boot(g, lambda d: slope(d, "W", False))
        for s in ("beenet_hf", "bete_net", "bercx_qe"):
            q = ok[(ok.source == s) & (ok.lam >= lo) & (ok.lam < hi)]
            fd["slopes"][s, lo] = (len(q), *boot(q, lambda d: slope(d, "W")))
    c["x_eta95"] = float(p.eta.quantile(0.95))
    b = pd.cut(p.lam, LBINS)
    fd["bins"] = p.groupby(b, observed=True)[["lam", "eta", "phi", "W", "K", "Meff"]].quantile([0.25, 0.5, 0.75]).unstack()
    for k, lo, hi in (("a", 0.1, 0.15), ("b", 0.7, 0.8), ("c", 0.8, 1.0), ("d", 1.25, 2.0)):
        g = p[(p.lam >= lo) & (p.lam < hi)]
        c[f"eta_{k}"], c[f"phi_{k}"] = float(g.eta.median()), float(g.phi.median())
    # 2 Tc
    t = u[u.tc > 0.3].copy()
    t["g_soft"], t["y"] = t.R_int - t.iso, 0.5 * ln(t.W)
    c["n_t"] = len(t)
    c |= {f"rho_{k}": float(t.tc.corr(t[k], method="spearman")) for k in ("lam", "W", "w2", "wlog", "r")}
    for T0 in (0.3, 5, 10, 15):
        q = t[t.tc >= T0]
        x = ln(q.tc) - ln(q.tc).mean()
        c[f"ceil_share_{T0}"] = float((x * q.y).sum() / (x * x).sum())
        c |= {f"{k}_med_{T0}": float(q[k].median()) for k in ("lam", "W", "w2", "r", "tc_max")}
    for k, lo, hi in (("05", 0.45, 0.55), ("10", 0.9, 1.1), ("15", 1.4, 1.7), ("20", 1.8, 2.6)):
        g = t[(t.lam >= lo) & (t.lam < hi)]
        c |= {f"r_{k}": float(g.r.median()), f"rlo_{k}": float(g.r.quantile(0.25)), f"rhi_{k}": float(g.r.quantile(0.75)), f"gW_{k}": float(g.R_int.median()), f"gs_{k}": float(g.g_soft.median()), f"iso_{k}": float(g.iso.median())}
    c["r_max"], c["r_max_formula"] = float(t.r.max()), t.formula[t.r.idxmax()]
    wo = t.w_opt * K_PER_MEV / t.tc
    c |= {"wopt_med": float(wo.median()), "wopt_lo": float(wo.quantile(0.05)), "wopt_hi": float(wo.quantile(0.95))}
    for T0 in (0.3, 10):
        q = t[t.tc >= T0]
        c |= {f"whalf_{T0}": float((q.w_half / q.wmax).median()), f"whalftc_{T0}": float((q.w_half_tc / q.wmax).median()), f"wpos_{T0}": float((q.w_opt / q.wlog).median())}
    q = t[t.tc > 1]
    for k in ("ad", "mc"):
        z = q.tc_010 / q[f"tc_{k}_010"]
        c |= {f"E_{k}_med": float(z.median()), f"E_{k}_lo": float(z.quantile(0.05)), f"E_{k}_hi": float(z.quantile(0.95))}
    c["mu13_med"] = float((q.tc_013 / q.tc_010).median())
    c["iso_med"] = float(t.iso.median())
    # average spectra
    z = np.load(a.work / "res/curves.npz")
    ix = pd.Series(np.arange(len(z["entry"])), index=z["entry"])
    fd["spec"] = {"x": z["x"]}
    for lo, hi in ((0.3, 0.5), (0.5, 0.8), (0.8, 1.2), (1.2, 4)):
        i = ix.reindex(t.entry[(t.lam >= lo) & (t.lam < hi)]).dropna().astype(int)
        fd["spec"][lo, hi] = (len(i), z["a2f"][i].mean(0), z["tc"][i].mean(0))
    # 3 elements
    Lp = L.merge(p[["entry", "lam", "W", "tc", "n_sites", "iso"]], on="entry", suffixes=("", "_t"))
    Lp["frac"], Lp["sl"], Lp["sW"], Lp["eta_at"] = Lp.n / Lp.n_sites, Lp.lam / Lp.lam_t, Lp.W / Lp.W_t, Lp.eta * EV_A2 / (Lp.n / Lp.n_sites)  # normalized by atomic fraction, independent of cell size; for a pure element this is its η
    Lp["enh"] = Lp.sl / Lp.frac
    fd["elements"] = Lp.groupby("element").agg(n=("entry", "size"), eta=("eta_at", "median"), enh=("enh", "median"))
    rows = []
    for e in ("H", "Be", "B", "C", "N", "O", "Si", "P", "S"):
        g = Lp[Lp.element == e]
        h = g[g.tc >= 5]
        rows.append({"element": e, "n": len(g), "frac": g.frac.median(), "W": g.sW.median(), "lam": g.sl.median(), "n5": len(h), "tc5": h.tc_share.median(), "W5": h.sW.median(), "lam5": h.sl.median(), "iso5": (h.iso / h.iso_t).median()})
        c |= {f"{e}_{k}": float(v) for k, v in rows[-1].items() if k != "element"}
    fd["light"] = pd.DataFrame(rows)
    # 4 density of states at the Fermi level
    B = pickle.load(open(a.work / "bercx.pkl", "rb"))
    f = ok[ok.source == "bercx_qe"].copy()
    f["N"] = [B[f"{e}:{q}"]["rows"][0][2] / 13.6057 / n for e, q, n in zip(f.entry, f.protocol_tag, f.n_sites)]  # per spin, per atom, per eV
    f = f[f.N > 0]
    f["Mb"] = [Composition(x).weight / Composition(x).num_atoms for x in f.formula]
    f["I2"] = f.W * f.Mb * EV_A2 / f.N
    f["eM"] = f.W * f.Mb * EV_A2
    c["n_N"] = len(f)
    for k, s in (("N", 1), ("I2", 1), ("K", -1), ("Mb", -1)):
        x = ln(f.lam) - ln(f.lam).mean()
        c[f"nsh_{k}"] = float(s * (x * ln(f[k])).sum() / (x * x).sum())
    c["nsh_N_ci"] = boot(f, lambda d: slope(d, "N", False))
    A = np.c_[ln(f.N), ln(f.Mb), np.ones(len(f))]
    for k in ("I2", "K", "lam", "W"):
        c[f"nexp_{k}"] = float(np.linalg.lstsq(A, ln(f[k]), rcond=None)[0][0])
    b = pd.qcut(f.N, 10)
    fd["dos"] = f.groupby(b, observed=True)[["N", "lam", "I2", "K", "W", "eM"]].quantile([0.25, 0.5, 0.75]).unstack()
    fd["dos_f5"] = f.groupby(b, observed=True).tc.apply(lambda s: (s >= 5).mean()).to_numpy()
    c["f5_lowN"], c["f5_highN"] = float(fd["dos_f5"][0]), float(fd["dos_f5"][-1])
    c["rho_Nlam"], c["rho_NTc"] = float(f.N.corr(f.lam, method="spearman")), float(f.N.corr(f.tc, method="spearman"))
    # 5 valence electron count
    tm = u[[all(e.is_transition_metal and not LAN(e) or e.symbol in ("La", "Lu") for e in Composition(x).elements) for x in u.formula]].copy()
    tm["ea"] = [sum((3 if LAN(e) else e.group) * n for e, n in Composition(x).items()) / Composition(x).num_atoms for x in tm.formula]
    edges = np.arange(2.75, 11.8, 0.5)
    g = tm.groupby(pd.cut(tm.ea, edges), observed=True)
    fd["ea"] = pd.DataFrame({"x": g.ea.median(), "n": g.size(), "lam": g.lam.median(), "eta": g.eta.median(), "phi": g.phi.median(), "K": g.K.median(), "W": g.W.median(), "f5": g.tc.apply(lambda s: (s >= 5).mean()), "tc": g.tc.median()})
    c["n_tm"] = len(tm)
    for k, lo, hi in (("35_45", 3.5, 4.5), ("475_525", 4.75, 5.25), ("525_575", 5.25, 5.75), ("675_725", 6.75, 7.25), ("775_875", 7.75, 8.75)):
        h = tm[(tm.ea > lo) & (tm.ea <= hi)]
        c |= {f"ea_{k}_n": len(h), f"ea_{k}_f5": float((h.tc >= 5).mean()), f"ea_{k}_eta": float(h.eta.median()), f"ea_{k}_phi": float(h.phi.median()), f"ea_{k}_lam": float(h.lam.median()), f"ea_{k}_w2": float(h.w2.median())}
    # 6 chemical families and structure types
    g = u.groupby("chem_family")
    fd["fam"] = pd.DataFrame({"n": g.size(), "np": g.eta.count(), "lam": g.lam.median(), "eta": g.eta.median(), "phi": g.phi.median(), "W": g.W.median(), "w2": g.w2.median(), "tcmax": g.tc_max.median(), "f5": g.tc.apply(lambda s: (s >= 5).mean()), "f10": g.tc.apply(lambda s: (s >= 10).mean())})
    u["anon"] = [Composition(x).anonymized_formula for x in u.formula]
    g = u.groupby(["anon", "spacegroup", "n_sites"])
    pt = pd.DataFrame({"n": g.size(), "lam": g.lam.median(), "eta": g.eta.median(), "phi": g.phi.median(), "W": g.W.median(), "w2": g.w2.median(), "f5": g.tc.apply(lambda s: (s >= 5).mean()), "tcmax": g.tc.max(), "best": g.tc.apply(lambda s: u.formula[s.idxmax()])}).reset_index()
    fd["proto"] = pt[pt.n >= 25].sort_values("f5", ascending=False)
    # 7 differences between paired records
    q = pd.read_parquet(a.lib / "pairs_v1.parquet")
    o = ok.drop_duplicates("entry").set_index("entry")
    A, Bb = (o.reindex(q[k].str.rsplit(":", n=1).str[0]).reset_index(drop=True) for k in ("rec_a", "rec_b"))
    k = (A.lam.notna() & Bb.lam.notna()).to_numpy()
    A, Bb = A[k], Bb[k]
    c["n_pair"] = int(k.sum())
    fd["pairs"] = {}
    for x in ("lam", "W", "K", "wlog", "tc_max"):
        d = np.abs(ln(A[x] / Bb[x]))
        c[f"dp_{x}"], fd["pairs"][x] = float(d.median()), d.to_numpy()
    k = ((A.tc > 1) & (Bb.tc > 1)).to_numpy()
    d = np.abs(ln(A.tc[k] / Bb.tc[k]))
    c |= {"n_pair_tc": int(k.sum()), "dp_tc": float(d.median()), "dp_tcK": float(np.abs(A.tc[k] - Bb.tc[k]).median())}
    fd["pairs"]["tc"] = d.to_numpy()
    x, y = ln(A.lam / Bb.lam), ln(A.W / Bb.W)
    c["pair_share_W"] = float((x * y).sum() / (x * x).sum())
    # 8 experiment
    D = pd.read_parquet(a.lib / "ephdb_v1.parquet", columns=["entry", "is_primary", "a2f_freq_meV", "a2f"])
    D = D[D.is_primary].set_index("entry")
    m, c["n_exp_both"] = experiment(ok, a.raw, D)
    c["n_exp"], c["rho_exp"] = len(m), float(m.tc_all.corr(m.tx, method="spearman"))
    fd["exp"] = m
    cols = ["entry", "formula", "spacegroup", "source", "lam", "wlog", "W", "tc_all", "tx", "cls", "iso"]
    m.sort_values("tx", ascending=False)[cols].round(6).to_csv(a.out / "experiment.csv", index=False, lineterminator="\n")
    # 9 case studies
    P = pickle.load(open(a.work / "bee.pkl", "rb")) | pickle.load(open(a.work / "bete.pkl", "rb"))
    amu = np.array([float(Element.from_Z(i).atomic_mass) for i in range(1, 95)])
    js = []
    for f_, sg, src in CASES:
        r = ok[(ok.spacegroup == sg) & (ok.source == src) & np.array([Composition(x).reduced_formula == Composition(f_).reduced_formula for x in ok.formula])].iloc[0]
        w, al, _ = clean(D.a2f_freq_meV[r.entry], D.a2f[r.entry])
        pr, wp, Fk, el = P.get(r.entry), None, None, None
        if pr is not None:
            wp, Fk = pr["wp"], pr["Fk"]
            if "M" in pr:
                el = [Element.from_Z(int(np.argmin(np.abs(amu - v))) + 1).symbol for v in pr["M"]]
            else:
                from pymatgen.core import Structure
                el = [x.specie.symbol for x in Structure.from_file(a.lib / "raw/bete_net/structures" / f"{pr['name']}.cif")]
        js.append((f_, w, al, wp, Fk, el))
    with Pool(8) as pool:
        fd["cases"] = pool.map(_case, js)
    for s in fd["cases"]:
        k = s["formula"]
        c[f"case_{k}"] = {x: float(s[x]) for x in ("lam", "wlog", "w2", "W", "tc", "iso")} | {x: s[x] for x in ("iso_k", "lam_k", "W_k") if x in s}
    # supplementary tables
    u["family"] = u.chem_family
    top = u.sort_values("tc", ascending=False).head(60)
    top[["formula", "spacegroup", "source", "dyn_stable", "lam", "wlog", "w2", "W", "eta", "phi", "tc_010", "tc_013", "tc_max", "r", "iso"]].round(3).to_csv(a.out / "top60.csv", index=False, lineterminator="\n")
    fd["proto"].round(3).to_csv(a.out / "prototypes.csv", index=False, lineterminator="\n")
    fd["fam"].round(3).to_csv(a.out / "families.csv", lineterminator="\n")
    fd["elements"].round(4).to_csv(a.out / "elements.csv", lineterminator="\n")
    fd["u"] = u[["entry", "formula", "spacegroup", "chem_family", "lam", "wlog", "w2", "W", "K", "eta", "phi", "tc", "tc_max", "r", "R_int", "iso", "w_opt"]]
    fd["u"].assign(tc=u.tc_010).rename(columns={"phi": "Phi_eff"}).round(5).to_csv(a.out / "compounds.csv.gz", index=False, lineterminator="\n", compression={"method": "gzip", "mtime": 0})
    pickle.dump(fd, open(a.work / "fig_data.pkl", "wb"))
    (a.out / "claims.json").write_text(json.dumps(c, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    (a.out / "run_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    print("OK", len(c))


if __name__ == "__main__":
    main()
