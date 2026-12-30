"""Evidence levels of the candidate materials, and tests of the mechanistic criteria on independent data.

Candidates: structures whose calculated Tc (mu*=0.10) reaches a threshold. Each is flagged for (1) whether the composition appears in the experimental superconductivity compilations (no record does not mean never measured), (2) whether the crystal is taken from an experimental structure database, (3) whether dynamical stability is documented, and
(4) whether it contains V–Ni (calculated values are systematically high; see the comparison with experiment in Section 4.8 of the paper). Only exact compositions are matched; doped and off-stoichiometric phases are not merged.
Criterion test: the elemental contributions to the temperature scale are obtained from BEE-NET only and evaluated on the compounds of BETE-NET and Bercx.

Usage: python -m epmech.candidates --lib <ephdb> --raw <directory of the experimental compilations> --results results

Input: results/compounds.csv.gz, band_shape.csv, analysis_table.csv.gz. Output: results/candidates.csv and candidates_claims.json.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from pymatgen.core import Composition

MAG3D = {"V", "Cr", "Mn", "Fe", "Co", "Ni"}


def reduced(f):
    try:
        c = Composition(str(f))
        return c.reduced_formula if len(c) and all(abs(v - round(v)) < 1e-6 for v in c.values()) else None
    except Exception:  # noqa: BLE001  the compilations have rows that are not chemical formulas
        return None


def measured(raw: Path) -> set:
    """Stoichiometric compositions that appear in the experimental superconductivity compilations (superconducting or not)."""
    out = set(pd.read_csv(raw / "3dsc_mp/3DSC_MP.csv", comment="#", low_memory=False).formula_sc.map(reduced))
    d = pd.read_csv(raw / "supercon_datasheet/20240322_MDR_OAndM.txt", sep="\t", low_memory=False, skiprows=[1])
    out |= set(d["chemical formula"].map(reduced))
    out |= set(pd.read_csv(raw / "supercon_mtg/SuperCon_MTG.csv", low_memory=False).Chemical_Formula.map(reduced))
    s = pd.read_csv(raw / "supercon2/supercon2_v22.12.03.csv", low_memory=False)
    out |= set(s["formula"].map(reduced))
    out |= set(pd.read_parquet(raw / "roberts1976/roberts1976_table2_rows.parquet").formula.map(reduced))
    return out - {None}


def limit_from_elements(c, constants=False):
    """Determine the elemental contributions to ln Tc_max from BEE-NET only (ridge regression, unit penalty, intercept at the mean) and return the predicted upper scale (K) of each compound; compounds with rare elements are not predicted.

    With constants=True the constants t_i=exp(c_0+c_i) (K) of the elements are also returned; the predicted upper scale of a compound is the geometric mean of t_i weighted by atomic fraction.
    """
    X = pd.DataFrame([{e.symbol: v for e, v in Composition(f).fractional_composition.items()} for f in c.formula]).fillna(0.0)
    tr = (c.source == "beenet_hf").to_numpy()
    X = X.loc[:, sorted(X.columns)]
    rare = [e for e in X if (X.loc[tr, e] > 0).sum() < 10]
    ok = (X[rare] == 0).all(axis=1).to_numpy()
    A, y = X.drop(columns=rare).to_numpy(), np.log(c.tc_max.to_numpy())
    m = tr & ok
    b = np.linalg.solve(A[m].T @ A[m] + np.eye(A.shape[1]), A[m].T @ (y[m] - y[m].mean()))
    out = np.where(ok, np.exp(y[m].mean() + A @ b), np.nan)
    return (out, dict(zip(X.drop(columns=rare).columns, np.exp(y[m].mean() + b).tolist()))) if constants else out


def screen(c):
    """Upper-scale criterion: the cut is set on BEE-NET to keep 90% of its high-Tc (>=10 K) compounds and then applied to the compounds of BETE-NET and Bercx et al. (without V–Ni)."""
    z = c[~c.mag3d & c.limit.notna()]
    hit, tr = z.tc >= 10, z.source == "beenet_hf"
    cut = float(np.quantile(z.limit[tr & hit], 0.10))
    out = {"cut": cut, "n_train_hit": int((tr & hit).sum())}
    for k, s in (("test", ~tr), ("bete", z.source == "bete_net"), ("bercx", z.source == "bercx_qe")):
        p = z.limit >= cut
        out[k] = {"n": int(s.sum()), "hits": int((s & hit).sum()), "kept": float(p[s].mean()), "recall": float(p[s & hit].mean()), "rate": float(hit[s].mean()), "rate_kept": float(hit[s & p].mean()), "rate_out": float(hit[s & ~p].mean())}
    return out


def quint(x, hit, k=5):
    """Split into k equal groups by x; hit fraction and 95% Wilson interval of each group."""
    o = []
    for g in np.array_split(np.argsort(x.to_numpy()), k):
        n, p = len(g), hit.to_numpy()[g].mean()
        c, h = (p + 1.92 / n) / (1 + 3.84 / n), 1.96 * np.sqrt(p * (1 - p) / n + 0.96 / n ** 2) / (1 + 3.84 / n)
        o.append([float(np.median(x.to_numpy()[g])), float(p), float(c - h), float(c + h), n])
    return o


def band_stage(c, results):
    """Second-stage criterion: rank transition-metal compounds by N(E_F)W_d (no fit, no phonons); fraction with Tc>=5 K and recall in the top 20%; without V–Ni."""
    b = pd.read_csv(results / "band_shape.csv")
    u = c.drop_duplicates("struct_uid").set_index("struct_uid")
    m = b.merge(c.attrs["uid"], on="entry", how="left")
    m["tc"] = m.struct_uid.map(u.tc).fillna(0.0)
    assert m.struct_uid.isin(u.index).all()
    m = m[[not ({e.symbol for e in Composition(f).elements} & MAG3D) for f in m.formula]]
    hit = m.tc >= 5
    out = {}
    for k, s in (("all", hit | True), ("bercx", m.set == "bercx"), ("bete", m.set == "bete")):
        z, h = m[s], hit[s]
        top = z.NW.rank(ascending=False) <= 0.2 * len(z)
        out[k] = {"n": len(z), "hits": int(h.sum()), "rate": float(h.mean()), "rate_top": float(h[top].mean()), "recall_top": float(h[top].sum() / h.sum()), "rho": float(z.NW.corr(z.tc, method="spearman"))}
    out["quint"] = quint(m.NW, hit)
    return out


def same_composition(z, x, y, n_boot=1000):
    """Slope of y against x among compounds of equal composition and different structure: elements, masses and bond scale are identical, leaving only the effect of structure. Intervals by resampling compositions."""
    z = z[z.groupby("formula")[x].transform("size") > 1]
    k, m = pd.factorize(z.formula)
    d = lambda c: (z[c] - z.groupby("formula")[c].transform("mean")).to_numpy()  # noqa: E731
    X, Y = d(x), d(y)
    p, q = np.bincount(k, X * Y), np.bincount(k, X * X)
    i = np.random.default_rng(0).integers(len(m), size=(n_boot, len(m)))
    return {"n": len(z), "comp": len(m), "slope": [float(p.sum() / q.sum()), *map(float, np.percentile(p[i].sum(1) / q[i].sum(1), [2.5, 97.5]))], "r": float(np.corrcoef(X, Y)[0, 1])}, X, Y


def relation(a, n_boot=500):
    """Material relation Phi/S = b - g*eta/S (transition-metal compounds, S is the bond scale); intervals by resampling chemical systems."""
    z = a[a["lat"].notna() & a.S.notna()].assign(x=lambda q: q.eta / q.S, y=lambda q: q.Phi / q.S, yg=lambda q: q.Phi_geo / q.S)
    rng, out = np.random.default_rng(0), {}
    fit = lambda q, k="y": (lambda p: (p[1], -p[0]))(np.polyfit(q.x, q[k], 1))  # noqa: E731
    sets = {"all": z, "bcc": z[z["lat"] == "bcc"], "cp": z[z["lat"] == "cp"], "other": z[~z["lat"].isin(["bcc", "cp"])], "nomag": z[~z.magnetic_element.astype(bool)], "dg2": z[z.group_difference <= 2], "geo": z}
    for k, q in sets.items():
        col = "yg" if k == "geo" else "y"
        G = [g for _, g in q.groupby("system")]
        B = np.array([fit(pd.concat([G[i] for i in rng.integers(len(G), size=len(G))]), col) for _ in range(n_boot if k in ("all", "bcc", "cp") else 100)])
        e = fit(q, col)
        out[k] = {"n": len(q), "b": [e[0], *np.percentile(B[:, 0], [2.5, 97.5])], "g": [e[1], *np.percentile(B[:, 1], [2.5, 97.5])], "r": float(np.corrcoef(q.x, q[col])[0, 1])}
    z = z.assign(lK=np.log(z.K), lW=np.log(z.W))
    out["same"] = {k: same_composition(q, *c)[0] for k, q, c in (("all", z, ("x", "y")), ("bcc", sets["bcc"], ("x", "y")), ("cp", sets["cp"], ("x", "y")), ("nomag", sets["nomag"], ("x", "y")), ("geo", z, ("x", "yg")), ("total", z, ("lW", "lK")))}
    _, X, Y = same_composition(z, "x", "y")
    out["same"]["points"] = [[round(float(u), 3), round(float(v), 3)] for u, v in zip(X, Y)]
    edges = np.array([0, 2, 3, 4, 5, 6, 7, 8, 12])
    out["bins"] = {k: [[float(np.median(h.x)), *map(float, np.percentile(h.y, [50, 25, 75])), *map(float, np.percentile(h.lam, [50, 25, 75])), len(h)] for i in range(len(edges) - 1) if len(h := q[(q.x > edges[i]) & (q.x <= edges[i + 1])]) >= 10] for k, q in sets.items() if k in ("all", "bcc", "cp", "other")}
    return out


def main():
    ap = argparse.ArgumentParser()
    for k in ("lib", "raw", "results"):
        ap.add_argument("--" + k, required=True, type=Path)
    a = ap.parse_args()
    c = pd.read_csv(a.results / "compounds.csv.gz")
    d = pd.read_parquet(a.lib / "ephdb_v1.parquet", columns=["entry", "dyn_stable", "formula", "spacegroup", "source", "struct_uid"])
    c = c.merge(d.drop_duplicates("entry")[["entry", "source", "struct_uid"]], on="entry", how="left", validate="one_to_one")
    c.attrs["uid"] = d.drop_duplicates("entry")[["entry", "struct_uid"]]
    c["rf"] = c.formula.map(lambda f: Composition(f).reduced_formula)
    known = set(d[d.source == "bercx_qe"].struct_uid)  # the structures of Bercx et al. are all taken from ICSD, MPDS and COD
    ks = {(Composition(f).reduced_formula, s) for f, s in d[d.source == "bercx_qe"][["formula", "spacegroup"]].itertuples(index=False)}
    stab = d[d.dyn_stable == "true"].struct_uid
    c["crystal_known"] = c.struct_uid.isin(known) | np.array([(r, s) in ks for r, s in zip(c.rf, c.spacegroup)])
    c["stable_doc"] = c.struct_uid.isin(set(stab))
    c["measured"] = c.rf.isin(measured(a.raw))
    c["mag3d"] = [bool({e.symbol for e in Composition(f).elements} & MAG3D) for f in c.formula]
    out = {}
    for t in (5, 10, 20):
        z = c[c.tc >= t]
        new = z[~z.measured]
        n = new[~new.mag3d]
        g = n[n.crystal_known | n.stable_doc]
        out[f"tc{t}"] = {"n": len(z), "comp": z.rf.nunique(), "measured": int(z.measured.sum()), "new": len(new), "new_nomag": len(n), "new_nomag_comp": n.rf.nunique(),
                         "known_crystal": int(n.crystal_known.sum()), "stable": int(n.stable_doc.sum()), "either": len(g), "either_comp": g.rf.nunique(), "both": int((n.crystal_known & n.stable_doc).sum())}
    q = c[(c.tc >= 5) & ~c.measured & ~c.mag3d & (c.crystal_known | c.stable_doc)].sort_values("tc", ascending=False)
    q[["formula", "spacegroup", "source", "chem_family", "lam", "wlog", "W", "tc", "tc_max", "r", "crystal_known", "stable_doc"]].round(3).to_csv(a.results / "candidates.csv", index=False)
    c["limit"] = limit_from_elements(c)
    res = {"cand": out, "screen": screen(c), "band": band_stage(c, a.results), "rel": relation(pd.read_csv(a.results / "analysis_table.csv.gz"))}
    z = c[~c.mag3d & c.limit.notna() & (c.source != "beenet_hf")]
    res["screen"]["quint"] = quint(z.limit, z.tc >= 10)
    print("candidates", {k: v["new_nomag_comp"] for k, v in out.items()}, "relation", {k: [round(v["b"][0], 2), round(v["g"][0], 2)] for k, v in res["rel"].items() if "b" in v}, "same composition", res["rel"]["same"]["all"]["slope"])
    (a.results / "candidates_claims.json").write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
