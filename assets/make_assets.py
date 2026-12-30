"""Draw the figures of README.md from results/, in a light and a dark version.

Usage: python assets/make_assets.py        (from the root of the repository; numpy, pandas and matplotlib)
"""
import json
import re
from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RES, OUT = ROOT / "results", ROOT / "assets"
THEME = {"light": dict(bg="#ffffff", ink="#1f2328", soft="#59636e", grid="#e4e7eb", blue="#257de0", orange="#f47230", faint="#9dc8f7"),
         "dark": dict(bg="#0d1117", ink="#f0f6fc", soft="#9198a1", grid="#262c36", blue="#338ced", orange="#e76624", faint="#1b64be")}
S_UNIT = r"$W_d/d^{\,2}$"


def style(t):
    mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "figure.facecolor": t["bg"], "axes.facecolor": t["bg"], "savefig.facecolor": t["bg"], "text.color": t["ink"], "axes.labelcolor": t["soft"], "axes.edgecolor": t["grid"],
                         "xtick.color": t["soft"], "ytick.color": t["soft"], "xtick.major.size": 0, "ytick.major.size": 0, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": t["grid"], "grid.linewidth": .8,
                         "axes.axisbelow": True, "legend.frameon": False, "mathtext.default": "it", "axes.titlesize": 11.5, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 10})


def composition(f):
    while "(" in f:
        f = re.sub(r"\(([^()]+)\)([\d.]*)", lambda m: "".join(f"{e}{float(n or 1) * float(m[2] or 1):g}" for e, n in re.findall(r"([A-Z][a-z]?)([\d.]*)", m[1])), f)
    d = {}
    for e, n in re.findall(r"([A-Z][a-z]?)([\d.]*)", f):
        d[e] = d.get(e, 0) + float(n or 1)
    return {e: n / sum(d.values()) for e, n in d.items()}


def save(f, name):
    f.savefig(OUT / f"{name}.png", dpi=170, facecolor=f.get_facecolor(), metadata={"Software": None})
    plt.close(f)


def banner(c, z):
    """Every compound on the map of coupling constant and temperature scale."""
    bg, ink, soft = "#0b1f3a", "#ffffff", "#b6d5f8"
    f = plt.figure(figsize=(12.8, 3.9), facecolor=bg)
    a = f.add_axes([.47, .15, .51, .78], facecolor=bg)
    q = c.sort_values("tc", na_position="first")
    cm = mpl.colors.LinearSegmentedColormap.from_list("b", ["#1757ac", "#519ced", "#cce3fd", "#ffffff"])
    a.scatter(q.tc_max, q.lam, c=q.tc.fillna(0).clip(0, 25), cmap=cm, s=5 + 1.1 * q.tc.fillna(0).clip(0, 30), alpha=.8, lw=0)
    a.set(xlim=(0, 168), ylim=(0, 3.8), xticks=[0, 50, 100, 150], yticks=[0, 1, 2, 3]), a.grid(False)
    a.set_xlabel("temperature scale (K)  –  bond strength and atomic mass", color=soft, fontsize=9.5), a.set_ylabel("coupling constant λ", color=soft, fontsize=9.5)
    a.tick_params(colors=soft, labelsize=9)
    for s in a.spines.values():
        s.set_color("#2b4a75")
    for n, g, dx, dy in (("PdH", 225, 5, .3), ("V$_3$Si", 223, 6, .45), ("MgB$_2$", 191, 3, .4), ("Nb", 229, -4, 1.75), ("Pb", 225, -8, .9)):
        k = {"PdH": "HPd", "V$_3$Si": "V3Si", "MgB$_2$": "MgB2"}.get(n, n)
        r = c[(c.formula == k) & (c.spacegroup == g)].iloc[0]
        a.annotate(n, (r.tc_max, r.lam), (r.tc_max + dx, r.lam + dy), color=ink, fontsize=10, fontweight="bold", arrowprops=dict(arrowstyle="-", color=ink, lw=.8, shrinkB=2))
    f.text(.035, .70, "TcMark", color=ink, fontsize=44, fontweight="bold")
    f.text(.037, .51, "Why some metals couple strongly,\nand how to tell before the phonons\nare calculated", color=ink, fontsize=14, va="center", linespacing=1.4)
    for x, n, l in ((.037, f"{len(c):,}", "metals\nresolved"), (.155, f"{z['n']} → {z['stage2']}", "phonon calculations\nafter two criteria"), (.305, f"{z['h10'][2]} of {z['h10'][0]}", "compounds with\n$T_c$ ≥ 10 K retained")):
        f.text(x, .235, n, color=ink, fontsize=20, fontweight="bold"), f.text(x, .20, l, color=soft, fontsize=9.5, va="top", linespacing=1.35)
    save(f, "banner")


def pair(c, t):
    """Two metals with nearly the same coupling constant."""
    q = [c[(c.formula == e) & (c.spacegroup == g)].iloc[0] for e, g in (("Pb", 225), ("Nb", 229))]
    f, ax = plt.subplots(1, 4, figsize=(11, 3.1), layout="constrained")
    for a, k, n, d in zip(ax, ("lam", "eta", "Phi_eff", "tc_max"), ("Coupling constant λ", "Scattering η (eV/Å²)", "Stiffness (eV/Å²)", "Temperature scale (K)"), (2, 1, 1, 0)):
        v = [x[k] for x in q]
        a.bar([0, 1], v, width=.42, color=[t["orange"], t["blue"]])
        for i, x in enumerate(v):
            a.text(i, x + max(v) * .03, f"{x:.{d}f}", ha="center", fontsize=13, fontweight="bold")
        a.set(title=n, xticks=[0, 1], yticks=[], xlim=(-.55, 1.55), ylim=(0, max(v) * 1.2)), a.grid(False), a.spines["left"].set_visible(False)
        a.set_xticklabels(["lead", "niobium"], fontsize=11.5)
    return f


def transfer(A, t):
    """Values of independent compounds against those expected from the elements."""
    X = pd.DataFrame([composition(s) for s in A.formula]).fillna(0).to_numpy()
    i, j = (A.transfer_set == "train").to_numpy(), (A.transfer_set == "test").to_numpy()
    f, ax = plt.subplots(1, 3, figsize=(11, 4), layout="constrained")
    for a, k, n, u in zip(ax, ("eta", "Phi", "lam"), ("Scattering strength η", "Bond stiffness Φ", "Coupling constant λ"), (" (eV/Å²)", " (eV/Å²)", "")):
        y = np.log(A[k].to_numpy())
        w = np.linalg.solve(X[i].T @ X[i] + np.eye(X.shape[1]), X[i].T @ (y[i] - y[i].mean()))
        p, v = np.exp(y[i].mean() + X[j] @ w), np.exp(y[j])
        lo, hi = np.percentile(np.r_[p, v], [0, 100]) * [.85, 1.18]
        a.plot([lo, hi], [lo, hi], color=t["soft"], lw=1.2, ls=(0, (6, 4)))
        a.scatter(p, v, s=13, color=t["orange"] if k == "lam" else t["blue"], alpha=.55, lw=0)
        a.set(xscale="log", yscale="log", xlim=(lo, hi), ylim=(lo, hi), title=n, xlabel="expected from the elements" + u)
        ticks = {"eta": [.3, 1, 3, 10], "Phi": [3, 10], "lam": [.05, .2, .5, 1]}[k]
        for q in (a.xaxis, a.yaxis):
            q.set_major_locator(mpl.ticker.FixedLocator(ticks)), q.set_minor_locator(mpl.ticker.NullLocator()), q.set_major_formatter(mpl.ticker.FuncFormatter(lambda x, _: f"{x:g}"))
        a.text(.05, .95, f"r = {np.corrcoef(np.log(p), y[j])[0, 1]:.2f}", transform=a.transAxes, va="top", fontsize=15, fontweight="bold")
        a.set_box_aspect(1)
    ax[0].set_ylabel("first-principles value")
    return f


def restoring(A, rel, t):
    Z = A[A["lat"].notna() & A.S.notna()]
    x, y = Z.eta / Z.S, Z.Phi / Z.S
    f, ax = plt.subplots(1, 2, figsize=(11, 4.3), layout="constrained")
    b, g = rel["all"]["b"][0], rel["all"]["g"][0]
    ax[0].scatter(x, y, s=8, color=t["faint"], alpha=.55, lw=0, label="one compound")
    q = pd.qcut(x, 10)
    ax[0].plot(x.groupby(q, observed=True).median(), y.groupby(q, observed=True).median(), "o", ms=8, color=t["blue"], mec=t["bg"], mew=1.6, zorder=5, label="median of a tenth of the compounds")
    ax[0].plot([.6, 11], [b - g * .6, b - g * 11], color=t["ink"], lw=2, label=f"Φ/S = {b:.1f} − {g:.2f} η/S")
    ax[0].set(xlim=(0, 11.5), ylim=(0, 27), xlabel=f"scattering strength η (units of {S_UNIT})", ylabel=f"bond stiffness Φ (units of {S_UNIT})", title=f"{len(Z):,} transition-metal compounds")
    ax[0].legend(loc="upper right", fontsize=9)
    m = Z.groupby("formula").formula.transform("size") > 1
    u, v = (s[m] - s[m].groupby(Z.formula[m]).transform("mean") for s in (x, y))
    s = rel["same"]["all"]["slope"][0]
    ax[1].scatter(u, v, s=11, color=t["orange"], alpha=.5, lw=0), ax[1].plot([-2.3, 2.3], [-2.3 * s, 2.3 * s], color=t["ink"], lw=2)
    ax[1].set(xlim=(-2.4, 2.4), ylim=(-2.4, 2.4), xticks=range(-2, 3), yticks=range(-2, 3), xlabel=f"change of η (units of {S_UNIT})", ylabel=f"change of Φ (units of {S_UNIT})", title=f"{m.sum()} compounds of equal composition")
    ax[1].text(.97, .95, f"slope {s:.2f}\nbetween structures".replace("-", "−"), transform=ax[1].transAxes, ha="right", va="top", fontsize=12, fontweight="bold", linespacing=1.3)
    return f


def matthias(M, t):
    f, a = plt.subplots(figsize=(11, 4.3), layout="constrained")
    for k, col, lab in (("bcc_near", t["blue"], "metals of neighboring groups (e.g. Mo–Re): common d band"), ("bcc_far", t["orange"], "metals of distant groups (e.g. Zr–Rh): separated d levels")):
        q = M[M.cls == k]
        a.fill_between(q.ea, q.lam_lo, q.lam_hi, color=col, alpha=.13, lw=0), a.plot(q.ea, q.lam, "o-", color=col, lw=2, ms=8, mec=t["bg"], mew=1.6, label=lab)
    for x, y, s, ha in ((5.02, 1.33, "first maximum\n(five electrons, as in Nb)", "left"), (5.75, .05, "minimum near six electrons, as in Mo", "center"), (6.33, .83, "renewed enhancement:\nstrong only with a common d band", "left")):
        a.text(x, y, s, ha=ha, va="bottom" if y > .1 else "center", fontsize=9.5, color=t["ink"], linespacing=1.35)
    a.set(xlim=(4.55, 7.35), ylim=(0, 1.95), xticks=[5, 5.5, 6, 6.5, 7], xlabel="valence electrons per atom", ylabel="coupling constant λ (median, 95% interval)")
    a.legend(loc="upper right", fontsize=9.5)
    return f


def main():
    A, C, M = (pd.read_csv(RES / n) for n in ("analysis_table.csv.gz", "compounds.csv.gz", "matthias.csv"))
    rel = json.loads((RES / "candidates_claims.json").read_text(encoding="utf-8"))["rel"]
    s = json.loads((RES / "checks_claims.json").read_text(encoding="utf-8"))["scr6"]["series"]
    style(THEME["dark"]), banner(C, s)
    for k, t in THEME.items():
        style(t)
        save(pair(C, t), f"pair-{k}")
        save(transfer(A, t), f"transfer-{k}"), save(restoring(A, rel, t), f"restoring-{k}"), save(matthias(M, t), f"matthias-{k}")


if __name__ == "__main__":
    main()
