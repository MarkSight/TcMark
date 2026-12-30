"""Further tests of the conclusions, all on existing data without new first-principles calculations.

1 Compensation: ratio of the bond-scale exponents of λ and η, exponent of the spectral factor, and N(E_F), W_d, d as three separate variables.
2 Tight binding: shares of the bond term and the screening term in the opposite changes of Φ and η.
3 Restoring-force relation: slope at fixed electron count, change of Φ/S over the observed range, equal-composition comparison with the actual volume and with a stiffness without electronic weights.
4 Matthias rule: tight-binding model with two kinds of atoms (shifted d levels); change with electron count of bcc-derived and other phases, separated by the group difference of the metals.
5 Transition near λ≈0.8: comparison with a null hypothesis obtained by pairing η and stiffness at random within families.
6 Screening: recall on new compositions and new chemical systems, simple baselines, the two stages in series, variation of the elemental constants with the number of training samples.
7 Scatter of the additive element model; cross-validation of the electron-count/lattice and element descriptions on the same compounds.
8 Ratio of calculated to measured T_c; medians after including calculated values below the lower limit and negative μ*.
9 Comparison of published properties of accepted and rejected spectra; sample flow of the analyses.

Usage: python -m epmech.checks --lib <ephdb> --work <intermediate results> --results results (run after candidates).

Output: results/binary_band.csv, band_dos.csv, element_scale.csv, matthias.csv and checks_claims.json.
"""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from pymatgen.core import Composition
from scipy.optimize import least_squares
from scipy.stats import rankdata

from . import dband
from .candidates import MAG3D, limit_from_elements, quint, same_composition
from .robust import breakpoint_fit

ln = np.log
LEVELS = (0.0, 0.2, 0.4)  # difference of the d levels of the two atoms, in units of the band width
symbols = lambda f: {e.symbol for e in Composition(f).elements}  # noqa: E731


def boot(f, groups, n=500, seed=0):
    """Statistic f(row indices) with its 95% interval from resampling groups."""
    r = np.random.default_rng(seed)
    b = [f(np.concatenate([groups[k] for k in r.integers(len(groups), size=len(groups))])) for _ in range(n)]
    return [float(f(np.concatenate(groups))), *map(float, np.quantile(b, [0.025, 0.975]))]


def coef(X, y, k):
    return lambda i: float(np.linalg.lstsq(X[i], y[i], rcond=None)[0][k])


def auc(h, x):
    """Probability that a hit is ranked above a miss."""
    h, r = np.asarray(h, bool), rankdata(np.asarray(x))
    return float((r[h].sum() - h.sum() * (h.sum() + 1) / 2) / (h.sum() * (~h).sum()))


def compensation(shape, dwidth, R):
    """Two band-shape samples: coefficients of ln X on ln N(E_F), ln W_d and ln d, and of ln(λΦ/η) on lnS."""
    out = {}
    for k, z in shape.items():
        one, g = np.ones(len(z)), [np.array([i]) for i in range(len(z))]
        wd = np.array([sum(x * dwidth.Wd[e.symbol] for e, x in Composition(f).fractional_composition.items()) for f in z.formula])
        X3 = np.c_[z.H - ln(wd), ln(wd), 0.5 * (ln(wd) - z.lS), one]
        e, s = (z.MW, z.MK) if k == "bercx" else (z.eta, z.Phi)
        out[k] = {"tri": {n: [boot(coef(X3, ln(y).to_numpy(), j), g) for j in range(3)] for n, y in (("eta", e), ("Phi", s), ("lam", z.lam))},
                  "spec": boot(coef(np.c_[z.H, z.lS, one], ln(z.lam * s / e).to_numpy(), 1), g), "r": float(z.H.corr(z.lS))}
        X4 = np.c_[z.H, z.lS, X3[:, 2], one]  # add the interatomic distance while also holding N(E_F)W_d fixed
        out[k]["with_d"] = {n: boot(coef(X4, ln(y).to_numpy(), 1), g) for n, y in (("eta", e), ("lam", z.lam))}
        if k == "bete":  # exponents on the same compounds of the same variables as for Bercx (two moments of the total spectrum times the mean mass)
            i = R.index.get_indexer(z.index)
            assert (R.formula.to_numpy()[i] == z.formula.to_numpy()).all()
            m = np.array([Composition(f).weight / Composition(f).num_atoms for f in z.formula])
            for n, u in (("soft", R.lJ / R.lu), ("sel", R.lam / R.lJ)):  # split the spectral factor into the soft-mode and selectivity parts
                out[k][n] = boot(coef(np.c_[z.H, z.lS, one], ln(u.to_numpy()[i]), 1), g)
            out[k]["proxy"] = {n: boot(coef(np.c_[z.H, z.lS, one], ln(R[q].to_numpy()[i] * m), 1), g) for n, q in (("eta", "W"), ("K", "K"))}
        out[k]["vif"] = 1 / (1 - out[k]["r"] ** 2)
    return out


def opposition(tb):
    """Shares of the bond term and the screening term in Cov(Φ,η) and Var(Φ) for 1–9 d electrons per atom."""
    out, z = {}, np.linspace(1, 9, 161)
    for l in ("bcc", "fcc"):
        o = tb[l, "mid"]
        f = lambda k, o=o: np.interp(z, o["zd"], o[k])  # noqa: E731
        P, e, b, s = f("Phi"), f("eta"), f("rep") + f("first"), f("second")
        cv = lambda u, v: float(np.cov(u, v, bias=True)[0, 1])  # noqa: E731
        out[l] = {"screen_cov": cv(s, e) / cv(P, e), "bond_var": cv(b, P) / cv(P, P), "slope": cv(P, e) / cv(e, e), "r": float(np.corrcoef(P, e)[0, 1])}
    return out


def restoring(z):
    """z: transition-metal compounds with x=η/S, y=Φ/S, yg (without electronic weights), electrons, lat, system."""
    out = {}
    for k, q in (("all", z), ("bcc", z[z["lat"] == "bcc"]), ("cp", z[z["lat"] == "cp"]), ("dg2", z[z.group_difference <= 2])):
        q = q.reset_index(drop=True)
        X = np.c_[q.x, *(q.electrons ** p for p in range(5)), pd.get_dummies(q["lat"]).to_numpy(float)[:, 1:]]
        g = list(q.groupby("system").indices.values())
        out[k] = {"g_ea": [-v for v in np.array(boot(coef(X, q.y.to_numpy(), 0), g))[[0, 2, 1]]], "g_ea_geo": [-v for v in np.array(boot(coef(X, q.yg.to_numpy(), 0), g))[[0, 2, 1]]]}
    lo, hi = z[z.x <= 3], z[z.x > 9]
    out["range"] = {"n_hi": len(hi), "lo": float(lo.y.median()), "hi": float(hi.y.median()), "drop": float(1 - hi.y.median() / lo.y.median()), "q05": float(z.y.quantile(0.05))}
    v = z.assign(x=z.eta / z.Sv, y=z.Phi / z.Sv)
    out["same_volume"] = same_composition(v, "x", "y")[0]
    out["same_geo"] = same_composition(z, "x", "yg")[0]
    return out


def matthias(z, width=0.5, least=4):
    """Split bcc-derived phases by group difference into similar (≤2) and distant (≥4) metals; close-packed and other structures use similar metals only."""
    r, rows = np.random.default_rng(0), []
    near, far = z.group_difference <= 2, z.group_difference >= 4
    for k, m in (("bcc_near", (z["lat"] == "bcc") & near), ("bcc_far", (z["lat"] == "bcc") & far), ("cp_near", (z["lat"] == "cp") & near), ("other_near", ~z["lat"].isin(["bcc", "cp"]) & near), ("bcc_near_nomag", (z["lat"] == "bcc") & near & ~z.mag3d), ("bcc_far_nomag", (z["lat"] == "bcc") & far & ~z.mag3d)):
        for a in np.arange(2.75, 11.5, width):
            q = z[m & (z.electrons >= a) & (z.electrons < a + width)]
            if len(q) < least:
                continue
            g = list(q.reset_index(drop=True).groupby("system").indices.values())
            i = [np.concatenate([g[j] for j in r.integers(len(g), size=len(g))]) for _ in range(500)]  # whole chemical systems are resampled together
            d = {"cls": k, "lo": a, "ea": float(q.electrons.median()), "n": len(q), "n_sys": len(g), "n5": int((q.tc_010 >= 5).sum()), "emax": float(q.electrons.max())}
            for n, v in (("en", q.x), ("ph", q.y), ("lam", q.lam)):
                d[n], (d[n + "_lo"], d[n + "_hi"]) = float(v.median()), np.quantile([np.median(v.to_numpy()[j]) for j in i], [0.025, 0.975])
            d["f5"], d["f5_lo"], d["f5_hi"] = quint(q.lam, q.tc_010 >= 5, 1)[0][1:4]
            rows.append(d)
    return pd.DataFrame(rows)


def modes(R):
    """Median and interval of λ_J/λ_Φ in each λ range: contains only the frequency distribution of the phonon density of states (atomic weights η_κ/M_κ), not the shape of α²F."""
    out = {}
    for k, a, b in (("weak", 0.1, 0.4), ("mid", 0.4, 0.8), ("strong", 0.8, 99)):
        v = (R.lJ / R.lu)[(R.lam >= a) & (R.lam < b)].to_numpy()
        r = np.random.default_rng(0)
        out[k] = {"n": len(v), "ratio": [float(np.median(v)), *map(float, np.quantile(np.median(v[r.integers(len(v), size=(500, len(v)))], axis=1), [0.025, 0.975]))]}
    return out


def acceptance(lib, work):
    """Spectra of Bercx et al.: published median λ and ω_log of accepted and rejected entries, and the fraction containing only transition metals."""
    d = pd.read_parquet(lib / "ephdb_v1.parquet", columns=["entry", "source", "has_spectrum", "lam_table", "wlog_table_K", "formula"])
    d = d[(d.source == "bercx_qe") & d.has_spectrum & d.lam_table.notna()].drop_duplicates("entry")
    e = pd.read_parquet(work / "res/entries.parquet", columns=["entry", "status"]).drop_duplicates("entry")
    ok = d.entry.isin(e.entry[e.status == "ok"])
    tm = np.array([all(x.is_transition_metal for x in Composition(f).elements) for f in d.formula])
    return {k: {"n": int(m.sum()), "lam": float(d.lam_table[m].median()), "wlog": float(d.wlog_table_K[m].median()), "tm": float(tm[m].mean())} for k, m in (("yes", ok), ("no", ~ok))}


def crossover(R, n=500):
    """Null hypothesis: pair η and Φ_eff at random within each family (marginal distributions unchanged), recompute λ, then find the breakpoint and the two slopes."""
    e, l = ln(R.eta.to_numpy()), ln(R.lam.to_numpy())
    fam, grid, r = pd.factorize(R.chem_family)[0], ln(np.arange(0.3, 1.725, 0.05)), np.random.default_rng(0)

    def fit(p):
        x = e - p
        k = x > ln(0.1)
        b, lo, hi = breakpoint_fit(x[k], e[k], fam[k], grid)
        return np.exp(b), lo, hi, lo - hi

    p, idx, o = e - l, [np.where(fam == f)[0] for f in range(fam.max() + 1)], []
    for _ in range(n):
        q = p.copy()
        for i in idx:
            q[i] = p[r.permutation(i)]
        o.append(fit(q))
    return {"obs": list(map(float, fit(p))), "null": np.quantile(o, [0.5, 0.025, 0.975], axis=0).T.tolist()}


def sum_rule_scale(c, const):
    """Sum-rule form of the temperature scale T²=Σx_i·t_i² (arithmetic sum), fitted by penalized least squares starting from the geometric-mean constants; returns ln T, NaN if an element has no constant."""
    el = list(const)
    X = np.array([[Composition(f).get_atomic_fraction(e) for e in el] for f in c.formula])
    ok = c.limit.notna().to_numpy()
    tr, y, p0 = ok & (c.source == "beenet_hf").to_numpy(), ln(c.tc_max.to_numpy()), ln(np.array([const[e] for e in el]))
    m = y[tr].mean()

    def res(p):
        return np.r_[0.5 * ln(X[tr] @ np.exp(2 * p)) - y[tr], p - m]

    def jac(p):
        w = X[tr] * np.exp(2 * p)
        return np.r_[w / w.sum(1, keepdims=True), np.eye(len(p))]
    p = least_squares(res, p0, jac=jac).x
    return np.where(ok, 0.5 * ln(np.maximum(X @ np.exp(2 * p), 1e-9)), np.nan)


def screening(c, results, const):
    fr = [Composition(f).fractional_composition for f in c.formula]
    c = c.assign(invm=[sum(x / float(e.atomic_mass) for e, x in q.items()) for q in fr], sys=["-".join(sorted(symbols(f))) for f in c.formula])
    c["sumrule"] = sum_rule_scale(c, const)
    c["direct"] = limit_from_elements(c.assign(tc_max=c.tc.fillna(0) + 0.1))  # additive element fit directly to T_c
    z = c[~c.mag3d & c.limit.notna()]
    tr, hit = z.source == "beenet_hf", z.tc >= 10
    cut = float(np.quantile(z.limit[tr & hit], 0.10))
    p, out = z.limit >= cut, {}
    for k, m in (("all", ~tr), ("new_comp", ~tr & ~z.rf.isin(set(z.rf[tr]))), ("new_sys", ~tr & ~z.sys.isin(set(z.sys[tr])))):
        h, budget = hit[m], p[m].mean()
        o = {"n": int(m.sum()), "hits": int(h.sum()), "kept": float(budget), "recall": quint(z.limit[m & hit], p[m & hit], 1)[0][1:4], "tp": int((p & hit & m).sum()), "fp": int((p & ~hit & m).sum()), "fn": int((~p & hit & m).sum()), "tn": int((~p & ~hit & m).sum())}
        for b in ("limit", "invm", "direct", "sumrule"):  # compared at the same kept fraction
            t = z[b][m].rank(ascending=False) <= budget * m.sum()
            o[b] = {"auc": auc(h, z[b][m]), "recall": float(h[t].sum() / h.sum())}
        out[k] = o
    u = c.drop_duplicates("struct_uid").set_index("struct_uid")
    b = pd.read_csv(results / "band_shape.csv").merge(c.attrs["uid"], on="entry", how="left")
    b["tc"], b["limit"] = b.struct_uid.map(u.tc).fillna(0.0), b.struct_uid.map(u.limit)
    b = b[~b.struct_uid.map(u.mag3d).astype(bool)]
    for t in (5, 10):  # second-stage baselines
        h = b.tc >= t
        out[f"band{t}"] = {"n": len(b), "hits": int(h.sum())} | {k: {"auc": auc(h, b[k]), "recall": float(h[b[k].rank(ascending=False) <= 0.2 * len(b)].sum() / h.sum())} for k in ("NW", "N")}
    r, h, v = np.random.default_rng(0), (b.tc >= 5).to_numpy(), b[["NW", "N"]].to_numpy()
    g = list(b.formula.map(lambda f: "-".join(sorted(symbols(f)))).reset_index(drop=True).to_frame().groupby("formula").indices.values())
    q = [auc(h[i], v[i, 0]) - auc(h[i], v[i, 1]) for i in (np.concatenate([g[k] for k in r.integers(len(g), size=len(g))]) for _ in range(500))]
    out["paired"] = [auc(h, v[:, 0]) - auc(h, v[:, 1]), *map(float, np.quantile(q, [0.025, 0.975]))]
    b = b[b.limit.notna()]
    one, two = b.limit >= cut, b.NW.rank(ascending=False) <= 0.2 * len(b)
    out["cut_NW"] = float(b.NW[two].min())
    out["series_ci"] = {f"h{t}": quint(b.NW[b.tc >= t], (one & two)[b.tc >= t], 1)[0][1:4] for t in (5, 10)}
    out["series"] = {"n": len(b), "stage1": int(one.sum()), "stage2": int((one & two).sum())} | {f"h{t}": [int(((b.tc >= t) & m).sum()) for m in (one | True, one, one & two)] for t in (5, 10)}
    tix, r = np.where(c.source == "beenet_hf")[0], np.random.default_rng(0)
    out["learn"] = {}
    for n in (300, 1200, 4800):
        v = []
        for _ in range(5):
            s = c.source.to_numpy().copy()
            s[np.setdiff1d(tix, r.choice(tix, n, replace=False))] = "omit"
            l = limit_from_elements(c.assign(source=s))
            q = (c.source != "beenet_hf").to_numpy() & np.isfinite(l)
            v.append([float(np.exp(np.std(ln(l[q] / c.tc_max[q])))), q.sum() / (c.source != "beenet_hf").sum()])
        out["learn"][str(n)] = np.mean(v, 0).tolist()
    return out


def describe(z):
    """Cross-validated R² of ln λ and ln Φ (10 folds by chemical system): electron-count bin × lattice versus additive elements, on the same compounds."""
    sysid = pd.factorize(z.system)[0]
    fold = np.random.default_rng(0).integers(10, size=sysid.max() + 1)[sysid]
    A = pd.DataFrame([{e.symbol: x for e, x in Composition(f).fractional_composition.items()} for f in z.formula]).fillna(0.0).to_numpy()
    G = pd.get_dummies(z["lat"] + np.digitize(z.electrons, np.arange(2.75, 11.8, 0.5)).astype(str)).to_numpy(float)
    out = {}
    for n in ("lam", "Phi"):
        y = ln(z[n].to_numpy())
        for k, X in (("filling", G), ("elements", A)):
            p = np.zeros(len(y))
            for f in range(10):
                t, m = fold != f, y[fold != f].mean()
                p[~t] = m + X[~t] @ np.linalg.solve(X[t].T @ X[t] + np.eye(X.shape[1]), X[t].T @ (y[t] - m))
            out[f"{n}_{k}"] = float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())
    return out


def experiment(m):
    out = {}
    for k, q in m[m.tc_all > 0].groupby("cls"):
        v = ln(q.tc_all / q.tx).to_numpy()
        w = boot(lambda i, v=v: float(np.median(v[i])), [np.array([j]) for j in range(len(v))], 1000)
        out[k] = {"n": len(v), "ratio": np.exp(w).tolist(), "abs": float(np.exp(np.median(np.abs(v))))}
    for k, q in m.groupby("cls"):  # calculated values below 0.01 K enter at the minimum, and negative μ* are included
        out[k] |= {"n_all": len(q), "ratio_all": float((q.tc_all / q.tx).median()), "mu_all": float(q.mu_ad.median()), "n_neg": int((q.mu_ad < 0).sum())}
    return out


def main():
    ap = argparse.ArgumentParser()
    for k in ("lib", "work", "results"):
        ap.add_argument("--" + k, required=True, type=Path)
    a = ap.parse_args()
    fd = pickle.load(open(a.work / "atomic_fig.pkl", "rb"))
    d = pd.read_parquet(a.lib / "ephdb_v1.parquet", columns=["entry", "source", "struct_uid"]).drop_duplicates("entry")
    c = pd.read_csv(a.results / "compounds.csv.gz").merge(d, on="entry", how="left", validate="one_to_one")
    c.attrs["uid"] = d[["entry", "struct_uid"]]
    c["mag3d"], c["rf"] = [bool(symbols(f) & MAG3D) for f in c.formula], [Composition(f).reduced_formula for f in c.formula]
    c["limit"], const = limit_from_elements(c, constants=True)
    w = dband.binary
    z_ = np.linspace(1, 9, 161)
    b = {d: w(d, nk=24) for d in LEVELS}
    pd.DataFrame({"d_electrons": z_} | {f"{k}_{d:g}": np.interp(z_, o["zd"], o[k]) for d, o in b.items() for k in ("eta", "N")}).round(4).to_csv(a.results / "binary_band.csv", index=False)
    e_ = np.linspace(-1, 1, 401)  # energy in units of W_d; density of states and cumulative filling of Fig. 1
    pd.DataFrame({"energy": e_} | {f"{k}_{d:g}": np.interp(e_, o["E"], o[k]) for d, o in b.items() for k in ("N", "zd")}).round(4).to_csv(a.results / "band_dos.csv", index=False)
    at = lambda d, x: float(np.interp(x, b[d]["zd"], b[d]["eta"]))  # noqa: E731
    pd.Series(const, name="t_K").rename_axis("element").round(2).to_csv(a.results / "element_scale.csv")
    t = pd.read_csv(a.results / "analysis_table.csv.gz")
    z = t[t["lat"].notna() & t.S.notna()].reset_index(drop=True)
    z = z.assign(x=z.eta / z.S, y=z.Phi / z.S, yg=z.Phi_geo / z.S, mag3d=[bool(symbols(f) & MAG3D) for f in z.formula])
    m = matthias(z)
    m.round(4).to_csv(a.results / "matthias.csv", index=False)
    add = {k: (lambda y, p: {"sd": float(np.std(ln(y))), "res": float(np.std(ln(y / p)))})(*map(np.asarray, fd["add_" + k])) for k in ("W", "K", "lam", "eta", "Phi")}
    out = {"comp6": compensation(fd["shape"], pd.read_csv(a.results / "dwidth.csv").set_index("element"), fd["R"].reset_index(drop=True)), "opp": opposition(fd["tb"]), "rest": restoring(z), "bin": {f"{n}_{d:g}": at(d, x) for d in LEVELS for n, x in (("first", 2.5), ("second", 5.5))}, "const": const, "modes": modes(fd["R"]), "accept": acceptance(a.lib, a.work), "cross": crossover(fd["R"].reset_index(drop=True)),
           "scr6": screening(c, a.results, const), "desc": describe(z), "add6": add, "exp6": experiment(fd["exp_mu"]), "mat": {f"{r.cls}_{r.lo + 0.25:g}": {k: (int(v) if k == "n" else float(v)) for k, v in r._asdict().items() if k not in ("Index", "cls")} for r in m.itertuples()}}
    (a.results / "checks_claims.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("checks OK", len(m))


if __name__ == "__main__":
    main()
