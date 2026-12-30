"""Recompute the main statistics of the paper from the result tables alone and compare them with the *_claims.json files; exit with a nonzero code if any of them differs. Depends only on numpy and pandas.

Usage: python check_tables.py <results directory>

Coverage: transferability (Fig. 2), bond-scale exponents (Table 4), relation between restoring force and scattering strength and the equal-composition test (Fig. 7), slopes of substitution within a group and cross-validation (Section 4.5), the Matthias rule split by group difference (Fig. 8), the two selection criteria and their succession (Section 4.9), counts and medians of Fig. 12.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(sys.argv[1])
ln = np.log
J = {}
for n in ("atomic", "robust", "controls", "candidates", "checks"):
    J |= json.loads((R / f"{n}_claims.json").read_text(encoding="utf-8"))
bad = 0


def same(name, got, want, tol=2e-3):
    global bad
    ok = np.allclose(got, want, atol=tol)
    bad += not ok
    print(f"{'ok  ' if ok else 'DIFF'} {name}: {np.round(got, 4)} / {np.round(want, 4)}")


def composition(f):
    while "(" in f:
        f = re.sub(r"\(([^()]+)\)([\d.]*)", lambda m: "".join(f"{e}{float(n or 1) * float(m[2] or 1):g}" for e, n in re.findall(r"([A-Z][a-z]?)([\d.]*)", m[1])), f)
    d = {}
    for e, n in re.findall(r"([A-Z][a-z]?)([\d.]*)", f):
        d[e] = d.get(e, 0) + float(n or 1)
    return {e: n / sum(d.values()) for e, n in d.items()}


def ridge(X, y):
    w = np.linalg.solve(X.T @ X + np.eye(X.shape[1]), X.T @ (y - y.mean()))
    return lambda Z: y.mean() + Z @ w


def r2(y, p):
    return 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()


A = pd.read_csv(R / "analysis_table.csv.gz")
X = pd.DataFrame([composition(f) for f in A.formula]).fillna(0).to_numpy()
i, j = (A.transfer_set == "train").to_numpy(), (A.transfer_set == "test").to_numpy()
for k, c in (("W", "W"), ("K", "K"), ("lam", "lam"), ("eta", "eta"), ("Phi", "Phi")):
    y = ln(A[c].to_numpy())
    p = ridge(X[i], y[i])(X[j])
    same(f"transfer {k} (n={j.sum()}) r, R2", [np.corrcoef(p, y[j])[0, 1], r2(y[j], p)], [J["add_" + k]["r"][0], J["add_" + k]["R2"]])

T = A[A.lat.notna()].copy()
v = T[T.S.notna()]
near, far, mag = v.group_difference <= 2, v.group_difference >= 4, v.magnetic_element
g11 = np.array([bool({"Cu", "Ag", "Au"} & set(composition(f))) for f in v.formula])
for nm, m, S, Z in (("base", near | True, "S", []), ("vg", near | True, "S", ["group_variance"]), ("dg2", near, "S", []), ("dg4", far, "S", []), ("Sv", near | True, "Sv", []), ("Sn", near | True, "Sn", []), ("Sv_dg2", near, "Sv", []),
                    ("nog11", ~g11, "S", []), ("nomag", ~mag, "S", []), ("dg2_clean", near & ~g11 & ~mag, "S", []), ("bete", v.source == "bete_net", "S", [])):
    q = v[m & v[S].notna()]
    dm = lambda u, q=q: (u - u.groupby(q.stratum).transform("mean")).to_numpy()  # noqa: E731
    D = np.c_[tuple([dm(ln(q[S]))] + [dm(q[z]) for z in Z])]
    b = np.linalg.lstsq(D, np.c_[dm(ln(q.eta)), dm(ln(q.Phi)), dm(ln(q.lam))], rcond=None)[0][0]
    same(f"exponents {nm} (n={int((q.stratum.map(q.stratum.value_counts()) > 1).sum())})", b, [J["expo"][nm][k][0] for k in ("eta", "Phi", "lam")])
B = pd.read_csv(R / "band_shape.csv")
for s, k2 in (("bercx", "K"), ("bete", "Phi")):
    q = B[B.set == s]
    b = np.linalg.lstsq(np.c_[ln(q.NW), ln(q.S), np.ones(len(q))], ln(q[["eta", "stiffness", "lam"]]).to_numpy(), rcond=None)[0][1]
    same(f"exponents at fixed N(E_F)W_d, {s} (n={len(q)})", b, [J["shape"][s]["fit"][k]["lS"][0] for k in ("eta", k2, "lam")])

P = pd.read_csv(R / "substitution_pairs.csv.gz")
q = P[(P.typ == "iso") & P.tm]
S = A.set_index("entry").S
same("dS from the bond scales of both compounds, largest deviation", np.abs(ln(S[q.to_entry].to_numpy() / S[q.from_entry].to_numpy()) - q.dS).max(), 0, 1e-5)
same(f"substitution within a group (n={len(q)}), slopes", np.polyfit(q.dS, q[["deta", "dPhi", "dlam"]].to_numpy(), 1)[0], [J["pairs"]["iso"][k][0] for k in ("eta", "Phi", "lam")])

y, f = ln(T.lam.to_numpy()), T.cv_fold.to_numpy()
for nm, Z in (("add", X[T.index]), ("ea_lat", pd.get_dummies(T.stratum).to_numpy(float))):
    p = np.zeros(len(y))
    for b in range(10):
        p[f == b] = ridge(Z[f != b], y[f != b])(Z[f == b])
    same(f"cross-validation {nm} (n={len(y)}) R2", r2(y, p), J["exp_lam"][nm])

E = pd.read_csv(R / "experiment_mu.csv")
L = ln(E.wlog * 11.604518 / 1.2 / E.tx)
mu = (E.lam - 1.04 * (1 + E.lam) / L) / (1 + 0.62 * E.lam)
for k, z in E.groupby("cls"):
    w, m = J["exp2_" + k], mu[z.index]
    same(f"Fig. 12 {k}: n, n(mu>=0), median mu, median ratio", [len(z), (m >= 0).sum(), m[m >= 0].median(), (z.tc_all / z.tx).median()], [w["n"], w["n_fit"], w["mu_ad"][0], w["ratio_all"]])
Z = A[A["lat"].notna() & A.S.notna()]
x, y = Z.eta / Z.S, Z.Phi / Z.S
g, b = np.polyfit(x, y, 1)
same(f"Fig. 7 restoring force against scattering strength (n={len(Z)}): b, gamma, r", [b, -g, np.corrcoef(x, y)[0, 1]], [J["rel"]["all"]["b"][0], J["rel"]["all"]["g"][0], J["rel"]["all"]["r"]])
m = Z.groupby("formula").formula.transform("size") > 1
u, v = (q[m] - q[m].groupby(Z.formula[m]).transform("mean") for q in (x, y))
same(f"Fig. 7c equal composition (n={m.sum()}): slope, r", [(u * v).sum() / (u * u).sum(), np.corrcoef(u, v)[0, 1]], [J["rel"]["same"]["all"]["slope"][0], J["rel"]["same"]["all"]["r"]])
t5 = Z.tc_010.fillna(0) >= 5
for k, cls, sel in (("bcc_near", "bcc", Z.group_difference <= 2), ("bcc_far", "bcc", Z.group_difference >= 4), ("cp_near", "cp", Z.group_difference <= 2)):
    for c, w in ((q.split("_")[-1], w) for q, w in J["mat"].items() if q.rsplit("_", 1)[0] == k):
        m = (Z["lat"] == cls) & sel & (Z.electrons >= float(c) - 0.25) & (Z.electrons < float(c) + 0.25)
        same(f"Figs. 1 and 8 {k} at {c} electrons: n, lambda, eta/S, Phi/S, fraction with Tc >= 5 K", [m.sum(), Z.lam[m].median(), x[m].median(), y[m].median(), t5[m].mean()], [w["n"], w["lam"], w["en"], w["ph"], w["f5"]])
C, t = pd.read_csv(R / "compounds.csv.gz"), pd.read_csv(R / "element_scale.csv").set_index("element").t_K
C["limit"] = [np.exp(sum(x * ln(t[e]) for e, x in q.items())) if set(q) <= set(t.index) else np.nan for q in map(composition, C.formula)]
C["mag"] = [bool(set(composition(f)) & {"V", "Cr", "Mn", "Fe", "Co", "Ni"}) for f in C.formula]
q = B.merge(C.set_index("entry")[["tc", "limit"]], left_on="entry", right_index=True, how="left")
q["mag"] = [bool(set(composition(f)) & {"V", "Cr", "Mn", "Fe", "Co", "Ni"}) for f in q.formula]
q["limit"] = [np.exp(sum(x * ln(t[e]) for e, x in z.items())) if set(z) <= set(t.index) else np.nan for z in map(composition, q.formula)]
q = q[~q.mag & q.limit.notna()]
one, two, w = q.limit >= J["screen"]["cut"], q.NW.rank(ascending=False) <= 0.2 * len(q), J["scr6"]["series"]
same("both criteria in succession: all, first, second stage", [len(q), one.sum(), (one & two).sum()], [w["n"], w["stage1"], w["stage2"]])
print("differences:", bad)
sys.exit(bool(bad))
